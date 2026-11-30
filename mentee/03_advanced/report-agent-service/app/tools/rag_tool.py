"""Day31 07-B: 기존 RAG Tool을 RagService.run()에 연결한다."""

# 도구 실행 결과를 Agent에 전달할 JSON 문자열로 직렬화하기 위한 표준 모듈 임포트
# - json : 한글 등 비ASCII 문자 손실 없이 도구 출력을 직렬화하기 위함
import json

# LangChain 도구 호출 ID를 모델 입력 스키마에서 분리·주입하기 위한 타입 어노테이션 임포트
# - Annotated : tool_call_id에 InjectedToolCallId 메타데이터를 결합하기 위함
from typing import Annotated

# 함수를 LangChain Agent 호환 도구로 선언하기 위한 데코레이터 임포트
# - tool : rag_search 함수를 스키마 검증 가능한 Tool 객체로 래핑
from langchain.tools import tool

# 런타임이 자동 주입하는 호출 ID 마커 및 모델 입력 오류 전파용 예외 임포트
# - InjectedToolCallId : 모델이 임의로 tool_call_id를 생성·변조하지 못하도록 차단
# - ToolException : 모델이 잘못된 인수를 넘겼을 때 앱 크래시 대신 Agent 재시도 유도
from langchain_core.tools import InjectedToolCallId, ToolException

# 도구 입력 인수의 엄격한 타입·필드 검증을 위한 Pydantic 유틸 임포트
# - BaseModel : 도구 입력 모델 정의용 베이스 클래스
# - ConfigDict : 정의되지 않은 추가 필드 차단(extra="forbid") 및 엄격 타입 검사 활성화
# - ValidationError : 모델이 전달한 비정상 인수를 ToolException으로 변환하기 위해 포착
from pydantic import BaseModel, ConfigDict, ValidationError

# 원 질문과 모델 생성 검색 질문 내 명시적 보고서 ID를 비교·복원하기 위한 파서 임포트
# - explicit_ids : 모델이 검색 질의에서 사용자 지정 보고서 번호를 누락·변조하는 현상 방지
from app.rag.ids import explicit_ids

# Agent 도메인 공통 제약 타입 재사용을 위한 스키마 임포트
# - Category : 허용된 6개 카테고리 코드 제한
# - K : 조회 문서 수 상한(1~5) 제약
# - Query : 검색 질의 길이(1~300자) 제약
from app.schemas.agent import Category, K, Query

# 치명적 서비스 오류(422/500)와 일반 검증 오류를 구분 처리하기 위한 예외 임포트
# - ServiceError : 도구 실행 중 발생한 치명적 오류를 meter.fatal에 기록해 즉시 중단
from app.services.errors import ServiceError

# 도구 실행 결과가 Agent 계약(출처·형식)을 준수하는지 검증하기 위한 밸리데이터 임포트
# - check_tool_output : 도구 반환값의 출처 및 구조 무결성을 반환 직전 재확인
from app.services.validator import check_tool_output

"""
LangChain Agent용 RAG 검색 도구(rag_search) 팩토리 모듈
모델이 생성한 검색 인수를 원 질문의 보고서 ID·카테고리 제약과 대조해 정규화(resolve_search_args)하고,
공통 RagService.run()을 호출한 뒤 결과를 검증·계측하여 JSON 문자열로 반환
"""


class RagInput(BaseModel):
    """
    LLM이 rag_search 도구 호출 시 생성해야 하는 업무 입력 스키마
    정의 외 필드 주입과 암묵적 형변환을 차단해 모델 출력 오류를 조기에 포착
    """

    model_config = ConfigDict(extra="forbid", strict=True)
    # 1~300자 범위의 검색 질의 문자열
    query: Query
    # 선택적 카테고리 필터 (미지정 시 None)
    category_code: Category | None = None
    # 반환받을 최대 근거 문서 수 (기본 3개)
    k: K = 3


class RagToolInput(RagInput):
    """
    LangChain 런타임 전용 도구 입력 스키마
    서버가 주입하는 tool_call_id를 포함하되 모델이 직접 채우는 업무 인수에서는 분리
    """

    # 서버가 주입하는 호출 ID. 모델이 선택하는 업무 인수에는 포함되지 않는다.
    # 실행 이력(Ledger) 매핑용 호출 식별자
    tool_call_id: Annotated[str, InjectedToolCallId]


def resolve_search_args(question, category, query, category_code, k, retrieve_k):
    """
    사용자 원 질문의 제약(명시 ID·카테고리)을 보존하면서 모델이 넘긴 검색 인수를 검증·보정
    모델이 사용자 지정 ID 일부를 누락하면 복원하되, 다른 ID로 대체하거나 범위를 벗어나면
    ToolException으로 변환해 Agent가 올바른 인수로 재호출하도록 유도
    """
    """사용자 검색 범위를 보존한다. 모델이 요청한 인수 오류는 Tool 오류로 전달한다."""
    # 사용자 원 질문 자체의 ID 범위 오류는 422 ServiceError로 즉시 차단
    original_ids = explicit_ids(question)  # 사용자 오류는 ServiceError(422)
    try:
        args = RagInput.model_validate(
            {"query": query, "category_code": category_code, "k": k}
        )
        # 설정된 retrieve_k 초과 요청 또는 사용자가 지정한 카테고리와 충돌하는 필터 차단
        if args.k > retrieve_k or (
            category is not None and args.category_code not in (None, category)
        ):
            raise ValueError()
        # 모델이 작성한 query의 ID 파싱 오류는 앱 장애가 아닌 도구 입력 오류로 격리
        try:
            query_ids = explicit_ids(args.query)
        except ServiceError as exc:
            if exc.code == "VALIDATION_ERROR":
                raise ValueError() from None
            raise
        # 원 질문에 명시된 ID 집합을 벗어난 임의의 보고서 ID를 모델이 추가한 경우 차단
        if original_ids and not query_ids <= original_ids:
            raise ValueError()
        effective_category = category if category is not None else args.category_code
        # 일부 ID만 누락해도 복원한다. 다른 ID로 바꾸지 않는다.
        # 모델이 원 질문의 일부 보고서 ID를 빠뜨렸다면 다른 ID로 바꾸지 않고 누락분만 앞에 복원
        missing = original_ids - query_ids
        effective_query = (
            (" ".join(f"RPT-{i}" for i in sorted(missing)) + " " + args.query)
            if missing
            else args.query
        )
        # 복원 후 질의 길이가 상한(300자)을 넘으면 모델 재작성 유도를 위해 입력 오류 처리
        if len(effective_query) > 300:
            raise ValueError()
        return effective_query, effective_category, args.k
    except (ValidationError, ValueError):
        raise ToolException("invalid_input") from None


def make_rag_tool(rag_service, settings, question, category, meter):
    """
    요청 컨텍스트(question, category, meter)가 바인딩된 rag_search 도구 생성 팩토리
    Agent 요청 단위의 Meter와 공통 RagService.run()을 공유해
    Direct RAG와 동일한 검색·인용 계약을 유지하기 위함
    """

    @tool(args_schema=RagToolInput)
    def rag_search(
        query: Query,
        tool_call_id: Annotated[str, InjectedToolCallId],
        category_code: Category | None = None,
        k: K = 3,
    ) -> str:
        """보고서의 기술적 내용, 근거, 요약을 실제 검색한다. query 1~300자, category_code는 6개 코드 또는 null, k는 1~5. 지정 보고서 번호를 보존한다. 상태 조회는 별도 도구다."""
        meter.reserve("tool")
        # 도구 실행 중 치명적 ServiceError 발생 시 Agent 루프에서 삼키지 않도록 meter.fatal에 기록
        try:
            effective_query, effective_category, effective_k = resolve_search_args(
                question, category, query, category_code, k, settings.retrieve_k
            )
            # Agent 요청의 Meter를 그대로 전달한다. ask()가 아닌 run()을 공유한다.
            # BEGIN D31-A07-03
            # TODO D31-A07-03: 공통 RagService의 run을 호출하고 Pydantic 결과를 dict로 변환하세요.

            # HTTP ask()가 아닌 공통 run()을 호출해 Agent 요청 Meter와 검색 계약을 그대로 공유
            result = rag_service.run(
                question, effective_query, effective_category, effective_k, meter
            ).model_dump()
            # raise ServiceError('NOT_IMPLEMENTED', 'UNIMPLEMENTED_D31-A07-03')
            # END D31-A07-03
            result = check_tool_output("rag_search", result)
        except ServiceError as exc:
            meter.fatal = exc
            raise
        # 추적 및 최종 검증(trace_from_messages)을 위해 도구 실행 원장과 사용 파라미터 저장
        meter.save_tool(
            tool_call_id,
            "rag_search",
            result,
            {"category_code": effective_category, "k": effective_k},
        )
        return json.dumps(result, ensure_ascii=False)

    # 모델 입력 검증 및 ToolException 발생 시 LLM에게 오류 메시지를 돌려보내 자가 수정 허용
    rag_search.handle_tool_error = True
    rag_search.handle_validation_error = "invalid_input"
    return rag_search


"""
[설계 의도 및 구조적 강점]
- resolve_search_args를 통해 모델이 임의로 보고서 ID나 카테고리를 변조·확장하는 것을 차단하고,
  일부 ID 누락 시 자동 복원하여 사용자 의도와 검색 정합성을 동시에 보호
- RagService.run()과 요청 단위 Meter를 그대로 공유해 Direct RAG와 Agent 간 중복 로직 없이 일관된 계측·검증 달성
- ToolException과 ServiceError(meter.fatal)를 명확히 분리해 모델 실수는 재시도로, 시스템 오류는 즉시 중단으로 처리
"""
