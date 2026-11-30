"""Day31 07-B: FastAPI와 기존 LangChain Agent의 연결."""

# 요청 처리 결과 및 오류 상태를 민감 정보 노출 없이 기록하기 위한 표준 로깅 모듈 임포트
# - logging : uvicorn 에러 로거에 요청 ID, 상태, 지표 수치만 안전하게 출력
import logging

# 각 Agent 요청을 고유하게 식별해 로그와 응답을 추적하기 위한 UUID 생성기 임포트
# - uuid4 : 동시 요청 간 추적 ID 충돌 방지
from uuid import uuid4

# API 라우터 그룹 정의 및 앱 상태(Runtime) 접근을 위한 FastAPI 핵심 모듈 임포트
# - APIRouter : /api/v1 접두사 하위에 Agent 엔드포인트 등록
# - Request : app.state.get_runtime()을 통해 지연 초기화된 런타임 인스턴스 획득
from fastapi import APIRouter, Request

# 무거운 AI·DB 실행 전 질문 내 보고서 ID 범위를 선제 검증하기 위한 파서 임포트
# - explicit_ids : 잘못된 보고서 ID 입력으로 인한 GPU·DB·LLM 자원 낭비 차단
from app.rag.ids import explicit_ids

# Agent 엔드포인트의 입출력 계약 모델 임포트
# - AskRequest : 사용자 질문 및 선택적 카테고리 필터 요청 스키마
# - AskResponse : 최종 답변, 출처, 실행 추적 정보 검증용 응답 스키마
from app.schemas.agent import AskRequest, AskResponse

# Agent 실행 중 발생한 도메인·계약·한도 오류를 포착해 로깅 후 전파하기 위한 예외 임포트
# - ServiceError : 오류 코드와 현재까지 누적된 지표를 함께 기록하기 위함
from app.services.errors import ServiceError

# 요청 단위 지연 시간 및 모델·도구 호출 횟수 계측을 위한 측정기 임포트
# - Meter : 요청별로 독립된 계측 컨텍스트 생성
from app.services.metrics import Meter

"""
Agent HTTP 라우터 모듈
/api/v1/agent/ask 엔드포인트를 정의하여 명시 ID 사전 검증, 런타임 헬스체크,
요청 단위 request_id·Meter 생성 후 AgentService.ask() 실행 및 안전 수치 로깅을 수행
"""

# API 버전 경로 일관성 유지를 위한 v1 라우터 및 에러 로거 초기화
router = APIRouter(prefix="/api/v1")
logger = logging.getLogger("uvicorn.error")


# 응답 모델을 AskResponse로 고정해 계약 위반 응답의 외부 유출 차단
@router.post("/agent/ask", response_model=AskResponse)
def ask(body: AskRequest, request: Request):
    """
    Agent 질의 처리 엔드포인트
    입력 ID 유효성과 런타임 상태를 먼저 점검한 뒤 요청 전용 ID와 Meter를 발급하여
    AgentService.ask()를 호출하고 민감 원문을 제외한 실행 지표만 로깅
    """
    # 유효하지 않은 사용자 ID는 GPU·DB·LLM 실행 전에 거절한다.
    # 유효하지 않은 보고서 ID는 GPU·DB·LLM 파이프라인 진입 전에 즉시 거절
    explicit_ids(body.question)

    # 지연 DI로 런타임을 획득하고 DB·CUDA·설정 준비 상태 확인
    runtime = request.app.state.get_runtime()
    runtime.health()

    # 요청 간 추적 ID 및 계측기 격리를 위해 매 요청마다 독립 인스턴스 생성
    request_id = str(uuid4())
    meter = Meter(runtime.settings)

    # Agent 실행 중 ServiceError 발생 시 오류 코드와 누적 지표를 경고 로그로 남긴 뒤 전역 핸들러로 전파
    try:
        # BEGIN D31-A07-04
        # TODO D31-A07-04: 현재 Runtime의 Agent에 요청 ID, 요청 Body, Meter를 전달하세요.

        result = runtime.agent.ask(request_id, body, meter)
        # raise ServiceError('NOT_IMPLEMENTED', 'UNIMPLEMENTED_D31-A07-04')
        # END D31-A07-04
    except ServiceError as exc:
        logger.warning(
            "agent request=%s error=%s metrics=%s",
            request_id,
            exc.code,
            meter.summary(),
        )
        raise
    # Ledger 원문이나 Prompt가 아닌 안전한 수치만 기록한다.
    # Ledger 원문이나 프롬프트 내용 대신 상태와 정량 수치만 기록해 민감 정보 노출 방지
    logger.info(
        "agent request=%s status=%s metrics=%s",
        request_id,
        result["status"],
        meter.summary(),
    )
    return result


"""
[설계 의도 및 구조적 강점]
- Direct RAG 라우터와 동일하게 explicit_ids → runtime.health() 사전 방어선을 두어
  잘못된 요청이나 미준비 상태에서 고비용 Agent 루프가 시작되는 것을 차단
- request_id와 Meter를 HTTP 진입점에서 생성·주입해 실패 시에도 부분 실행 지표를 온전히 추적 가능
- 원문·프롬프트 배제 로깅 원칙으로 운영 로그의 보안성과 관측 가능성을 균형 있게 유지
"""
