# 타입 메타데이터 결합 및 응답 상태값 리터럴 제한을 위한 표준 typing 유틸 임포트
# - Annotated : 기본 타입에 Pydantic 검증 제약 조건을 결합하기 위함
# - Literal : 응답 상태를 정해진 문자열 집합으로 제한하여 비정상 상태값 반환 방지
from typing import Annotated, Literal

# 문자열 입력값의 엄격한 타입 검사 및 공백·길이 제약을 위한 Pydantic 도구 임포트
# - StringConstraints : 비문자열 차단(strict), 앞뒤 공백 제거, 최소/최대 길이 강제
from pydantic import StringConstraints

# 에이전트 도메인 공통 스키마 규약 및 분류·출처 모델 재사용을 위한 내부 모듈 임포트
# - Category : 검색 범위 제한용 카테고리 코드 유효성 검증
# - Contract : 서비스 전반의 입출력 스키마 일관성을 유지하기 위한 공통 베이스 모델
# - Source : RAG 답변의 근거 문서 출처 정보를 표준 구조로 반환하기 위함
from app.schemas.agent import Category, Contract, Source

"""
Direct RAG 요청·응답 스키마 정의 모듈

별도 질의 재작성 없이 원 질문을 검색에 직접 사용하는 Direct RAG 엔드포인트의
입력 검증 타입(RagQuestion)과 요청(RagAskRequest)·응답(RagAskResponse) 계약 모델을 정의하여
API 경계 단계에서 데이터 정합성과 검색 품질을 보장
"""

# Direct RAG에서는 원 질문을 검색 질문으로 사용한다.
# 공백 입력·비문자열·초단문/초장문 질의로 인한 불필요한 검색 및 LLM 비용 낭비 방지
# (Direct RAG 특성상 원 질문을 그대로 검색에 사용하므로 입력 단계에서 5~300자로 엄격히 제한)
RagQuestion = Annotated[
    str,
    StringConstraints(strict=True, strip_whitespace=True, min_length=5, max_length=300),
]


class RagAskRequest(Contract):
    """
    Direct RAG 질의 요청 스키마
    사전 검증된 원 질문과 선택적 카테고리 필터를 전달받아 검색 범위를 제어하기 위함
    """

    # BEGIN D31-A02-01
    # TODO D31-A02-01: question에 위에서 선언한 검증 타입을 지정하세요.

    # 검증 규칙이 결합된 원 질문 문자열 (비정상 입력 사전 차단)
    question: RagQuestion
    # END D31-A02-01
    # 특정 카테고리로 검색 대상을 좁히기 위한 선택적 필터 (미지정 시 전체 검색)
    category_code: Category | None = None


class RagAskResponse(Contract):
    """
    Direct RAG 질의 응답 스키마

    요청 추적 ID, 근거 충족 상태, 생성 답변, 출처 목록, 처리 지연 시간을 구조화하여 반환
    """

    # 장애 추적 및 로그 상관관계 분석을 위한 요청 고유 식별자
    request_id: str
    # 답변 생성 완료 여부와 근거 부족 상태를 명확히 구분하기 위한 상태값
    status: Literal["completed", "insufficient_evidence"]
    # 검색 근거를 바탕으로 생성된 최종 답변 텍스트
    answer: str
    # 답변 신뢰성 검증 및 환각(Hallucination) 확인용 근거 문서 출처 목록
    sources: list[Source]
    # 성능 모니터링 및 SLA 측정을 위한 엔드포인트 처리 지연 시간(ms)
    latency_ms: float


"""
[설계 의도 및 구조적 강점]
- Annotated와 StringConstraints로 입력 검증 규칙을 타입 수준에 선언적으로 분리해,
  비즈니스 로직 진입 전 잘못된 질의로 발생하는 검색·추론 비용 낭비를 원천 차단
- Contract 상속과 Literal 상태값 및 Source 목록 명세를 통해
  정상 응답뿐 아니라 근거 부족(insufficient_evidence) 상황에서도 일관된 API 계약 유지
"""
