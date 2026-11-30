# API 라우터 그룹 정의 및 앱 상태(Runtime) 접근을 위한 FastAPI 핵심 모듈 임포트
# - APIRouter : 버전 접두사(/api/v1) 단위로 RAG 엔드포인트를 모듈화하여 등록하기 위함
# - Request : 요청 컨텍스트 내 app.state에서 지연 초기화된 런타임 접근자를 꺼내기 위함
from fastapi import APIRouter, Request

# AI 추론 진입 전 질문 내 명시된 식별자 범위 오류를 선제 검증하기 위한 유틸 임포트
# - explicit_ids : 잘못된 문서·항목 ID 참조로 인한 불필요한 검색 및 LLM 비용 낭비 방지
from app.rag.ids import explicit_ids

# Direct RAG 엔드포인트의 입출력 계약 모델 임포트
# - RagAskRequest : 사전 검증된 질문과 선택적 카테고리 필터를 수신하는 요청 스키마
# - RagAskResponse : 응답 직렬화 및 출력 계약(ResponseValidationError) 검증용 응답 스키마
from app.schemas.rag import RagAskRequest, RagAskResponse

"""
Direct RAG HTTP 라우터 모듈
/api/v1/rag/ask 엔드포인트를 정의하여 입력 스키마 및 명시적 ID 사전 검증,
런타임 헬스체크, 동기 RAG 파이프라인 실행 및 응답 계약 검증 흐름을 연결
"""

# API 버전 경로 일관성 유지를 위한 v1 라우터 인스턴스 생성
router = APIRouter(prefix="/api/v1")


# BEGIN D31-A02-03
# TODO D31-A02-03: RAG 응답 모델을 route의 response_model에 연결하세요.


# 출력 스키마(RagAskResponse)를 명시하여 응답 필드 누락·변조 시 500 계약 오류로 차단
@router.post("/rag/ask", response_model=RagAskResponse)  # UNIMPLEMENTED_D31-A02-03
# END D31-A02-03
def ask(body: RagAskRequest, request: Request):
    """
    Direct RAG 질의 처리 엔드포인트
    요청 스키마 검증을 통과한 질문을 대상으로 명시 ID 유효성과 런타임 가용성을 점검한 뒤
    동기식 DB·GPU·HTTP 기반 RAG 서비스 파이프라인을 실행하여 결과 반환
    """
    # Schema 검증을 통과한 뒤 요청 처리 함수가 호출된다.
    # 비즈니스 로직 및 AI 모델 호출 전에 질문 내 명시된 ID 범위 오류를 선제 차단
    explicit_ids(body.question)  # 명시 ID 범위 오류를 AI 실행 전에 차단
    # 요청 시점 지연 DI(Lazy DI)로 런타임 인스턴스를 획득하고 DB·CUDA·설정 준비 상태 검증
    runtime = request.app.state.get_runtime()
    runtime.health()  # DB·CUDA·설정 준비 상태 검사
    # 현재 Pipeline은 동기 DB·GPU·HTTP 호출을 사용한다.
    # 동기 DB·GPU·HTTP I/O를 블로킹 없이 스레드풀에서 처리하도록 동기 함수 내에서 파이프라인 호출
    return runtime.rag_service.ask(body)


"""
[설계 의도 및 구조적 강점]
- FastAPI의 동기 def 핸들러 특성을 활용해 동기식 DB·GPU·HTTP 파이프라인을 별도 비동기 래핑 없이 안전하게 실행
- 요청 진입 시점에 스키마 검증 → 명시 ID 검증 → 런타임 헬스체크 순으로 방어 계층을 배치해
  비정상 입력이나 미준비 상태에서의 고비용 추론 호출을 원천 차단
- response_model=RagAskResponse 연결을 통해 입출력 계약을 엔드포인트 선언부에서 일관되게 강제
"""
