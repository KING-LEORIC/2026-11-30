# 요청별 실행 지표 및 오류 코드를 민감 정보 없이 기록하기 위한 표준 로깅 모듈 임포트
# - logging : uvicorn 에러 로거에 요청 ID, 상태, 지연 시간 수치만 안전하게 기록
import logging

# 각 Direct RAG 요청을 독립 추적하기 위한 고유 식별자 생성기 임포트
# - uuid4 : 요청별 request_id를 발급해 로그 상관관계 분석 및 장애 추적 지원
from uuid import uuid4

# 파이프라인 반환 딕셔너리가 RagResult 계약을 위반할 때 포착하기 위한 예외 클래스 임포트
# - ValidationError : 내부 결과 스키마 불일치를 OUTPUT_CONTRACT_ERROR로 변환하기 위함
from pydantic import ValidationError

# 원 질문과 검색 질문 간 명시적 보고서 ID 일치 여부를 검증하기 위한 파서 임포트
# - explicit_ids : 검색 질문 재작성 과정에서 의도된 보고서 범위가 변조·이탈되는 것을 차단
from app.rag.ids import explicit_ids

# RAG 파이프라인 내부 반환 계약 검증용 스키마 임포트
# - RagResult : 파이프라인 출력의 상태·질의·답변·출처 구조 일관성 검증
from app.schemas.agent import RagResult

# Direct RAG 엔드포인트 입출력 계약 모델 임포트
# - RagAskRequest : 사용자 질문 및 선택적 카테고리 필터 입력 수신
# - RagAskResponse : 외부 API 계약에 맞춘 최종 응답 스키마 생성
from app.schemas.rag import RagAskRequest, RagAskResponse

# 입력 검증 및 출력 계약 위반 시 일관된 오류 코드를 반환하기 위한 도메인 예외 임포트
# - ServiceError : 422 검증 오류 및 500 계약 오류를 표준 Envelope로 전달
from app.services.errors import ServiceError

# 요청 단위 지연 시간 및 모델·검색 호출 횟수 계측을 위한 측정기 임포트
# - Meter : 요청 간 지표 오염을 막기 위해 매 요청마다 독립 인스턴스 생성
from app.services.metrics import Meter

# 서비스 계층에서도 출처 ID 및 도구 출력 계약을 이중 검증하기 위한 밸리데이터 임포트
# - check_tool_output : 파이프라인 결과를 도구 출력 규격과 대조해 비정상 출처 차단
from app.services.validator import check_tool_output

"""
Direct RAG 서비스 및 공통 업무 오케스트레이션 모듈
HTTP 계층과 분리된 공통 업무 메서드(run)에서 ID 범위·k 상한·파이프라인 출력 계약을 검증하고,
HTTP 전용 진입점(ask)에서 요청별 request_id·Meter 발급 및 외부 응답 상태 매핑을 수행
"""

# 원문·질의 노출 없이 실행 수치만 기록하기 위한 로거 초기화
logger = logging.getLogger("uvicorn.error")


class RagService:
    """
    RAG 파이프라인을 감싸 입력 경계 검증, 출력 계약 이중 확인, 요청 단위 계측을 수행하는 서비스
    Direct RAG(ask)와 Agent 도구(rag_search)가 동일한 run() 업무 계약을 공유하도록 설계
    """

    def __init__(self, settings, pipeline):
        """애플리케이션 설정과 공통 RAG 파이프라인을 주입받아 서비스 초기화"""
        self.settings = settings
        self.pipeline = pipeline

    def run(self, question, query, category_code, k, meter):
        """
        HTTP와 분리된 공통 RAG 실행 및 입출력 계약 검증 메서드
        질문 내 명시 ID 범위 보존, k 허용 범위 검증, 파이프라인 실행 후
        RagResult 스키마·상태 규칙·출처 범위 일관성을 다중 검증하여 반환
        """
        # HTTP와 분리된 업무 메서드. 내일 Tool에서도 호출할 수 있다.
        question_ids = explicit_ids(question)
        query_ids = explicit_ids(query)
        # 명시 ID를 포함한 질문을 다른 보고서 검색으로 바꿔 LLM에 넘기지 않는다.
        # 원 질문에 명시된 보고서 ID 집합과 검색 질문의 ID 집합이 다르면 타 보고서 조회 방지를 위해 차단
        if question_ids and query_ids != question_ids:
            raise ServiceError("VALIDATION_ERROR", "query_id_scope")
        requested_ids = question_ids or query_ids
        # bool은 int의 하위 타입이므로 type(k) is not int로 엄격히 정수형과 허용 상한(최대 5) 검증
        if type(k) is not int or not 1 <= k <= min(5, self.settings.retrieve_k):
            raise ServiceError("VALIDATION_ERROR")
        # BEGIN D31-A07-01
        # TODO D31-A07-01: 공통 업무 함수에서 Pipeline을 호출하고 반환값을 raw에 저장하세요.

        # 공통 파이프라인 실행 결과를 원시 딕셔너리로 수신
        raw = self.pipeline.run(question, query, category_code, k, meter)
        # raise ServiceError('NOT_IMPLEMENTED', 'UNIMPLEMENTED_D31-A07-01')
        # END D31-A07-01
        # 파이프라인 반환값이 RagResult 스키마를 충족하지 못하면 내부 출력 계약 오류로 변환
        try:
            result = RagResult.model_validate(raw)
        except ValidationError:
            raise ServiceError("OUTPUT_CONTRACT_ERROR", "invalid_rag_result") from None

        # 내부 상태값 허용 집합 및 found 상태와 출처 존재 여부 간 논리적 일치성 검증
        if result.status not in ("found", "not_found"):
            raise ServiceError("OUTPUT_CONTRACT_ERROR", "rag_status_rule")
        if (result.status == "found") != bool(result.sources):
            raise ServiceError("OUTPUT_CONTRACT_ERROR", "rag_sources_rule")
        # 공통 Service에서도 Source ID와 실제 검색 범위의 계약을 확인한다.
        # Pipeline 내부 Citation 검사(실제 Context와 대조)를 대신하는 검사는 아니다.
        # 파이프라인 내부 컨텍스트 대조와 별개로 공통 서비스 경계에서 도구 출력 규격 재확인
        try:
            check_tool_output("rag_search", result.model_dump())
        except ServiceError:
            raise ServiceError("OUTPUT_CONTRACT_ERROR", "rag_result_citation") from None
        # 반환된 query 에코가 요청한 검색 질의와 다르면 응답 오염으로 간주
        if result.query != query:
            raise ServiceError("OUTPUT_CONTRACT_ERROR", "rag_query_mismatch")
        # 반환된 출처가 요청된 보고서 ID 또는 지정된 카테고리 범위를 벗어나면 즉시 차단
        if any(
            (requested_ids and s.report_id not in requested_ids)
            or (category_code is not None and s.category_code != category_code)
            for s in result.sources
        ):
            raise ServiceError("OUTPUT_CONTRACT_ERROR", "rag_source_scope")
        return result

    def ask(self, body: RagAskRequest) -> RagAskResponse:
        """
        Direct RAG HTTP 요청을 처리해 외부 계약 모델(RagAskResponse)로 변환 반환
        요청마다 고유 request_id와 독립 Meter를 생성해 동시 요청 간 지표 혼입을 방지하고,
        내부 found/not_found 상태를 외부 completed/insufficient_evidence로 매핑
        """
        # 현재 요청 전용 ID와 Meter: 다른 요청과 공유하지 않는다.
        # 요청 간 추적 ID 및 계측 상태 격리를 위해 매 호출마다 신규 생성
        request_id = str(uuid4())
        meter = Meter(self.settings)
        # Direct RAG는 원 질문을 그대로 검색 질의로 사용하며, 실패 시 오류 코드와 지표만 로깅 후 전파
        try:
            # BEGIN D31-A07-02
            # TODO D31-A07-02: 현재 요청 질문·Category와 설정된 context_k, 요청 전용 Meter로 run을 실행하세요.

            result = self.run(
                body.question,
                body.question,
                body.category_code,
                self.settings.context_k,
                meter,
            )
            # raise ServiceError('NOT_IMPLEMENTED', 'UNIMPLEMENTED_D31-A07-02')
            # END D31-A07-02
        except ServiceError as exc:
            logger.warning(
                "rag request=%s error=%s metrics=%s",
                request_id,
                exc.code,
                meter.summary(),
            )
            raise
        # BEGIN D31-A07-05
        # TODO D31-A07-05: 내부 found/not_found를 외부 completed/insufficient_evidence로 매핑하세요.

        # 내부 파이프라인 상태를 외부 API 명세의 완료/근거 부족 상태로 변환
        status = "completed" if result.status == "found" else "insufficient_evidence"
        # raise ServiceError('NOT_IMPLEMENTED', 'UNIMPLEMENTED_D31-A07-05')
        # END D31-A07-05
        metrics = meter.summary()
        # 원문, 비밀, Query가 아닌 안전한 실행 수치만 기록한다.
        # 개인정보·질의 원문·비밀값 노출 방지를 위해 안전한 실행 수치만 로깅
        logger.info("rag request=%s status=%s metrics=%s", request_id, status, metrics)
        return RagAskResponse(
            request_id=request_id,
            status=status,
            answer=result.answer,
            sources=result.sources,
            latency_ms=float(metrics["latency_ms"]),
        )


"""
[설계 의도 및 구조적 강점]
- HTTP 의존성이 없는 run() 메서드를 중심에 두어 Direct RAG와 Agent Tool이 동일한 범위·계약 검증을 공유
- 명시 ID 변조 차단, k 타입 엄격 검사, RagResult 검증, 출처 스코프 대조를 다층으로 배치해
  파이프라인이나 모델의 비정상 출력이 외부 API 응답으로 유출되는 것을 원천 차단
- 요청 단위 request_id 및 Meter 격리와 비민감 수치 로깅을 통해 동시성 안전성과 관측 가능성 동시 확보
"""
