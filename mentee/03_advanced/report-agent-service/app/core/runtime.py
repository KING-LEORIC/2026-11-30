# 에이전트 오케스트레이션 서비스 조립을 위한 도메인 서비스 임포트
# - AgentService : 동일한 RagService와 Repository를 공유하는 에이전트 실행기 구성
from app.agent import AgentService

# 추론 요청 시 LLM 모델 인스턴스를 지연 생성하기 위한 팩토리 함수 임포트
# - make_model : 설정 기반 기본 모델 생성 책임을 팩토리 콜백으로 위임
from app.core.models import make_model

# 런타임 및 외부 의존성 준비 상태를 점검하기 위한 사전 점검 함수 임포트
# - preflight : 설정과 DB 저장소의 정상 동작 여부를 헬스체크 시점에 검증
from app.core.preflight import preflight

# 환경 변수 및 애플리케이션 기본 설정을 로드하기 위한 설정 로더 임포트
# - load_settings : 외부 설정 미주입 시 기본 설정 객체를 구성하기 위함
from app.core.settings import load_settings

# 데이터베이스 연결 수명 주기 관리를 위한 커넥션 래퍼 임포트
# - Database : 기본 Repository 생성 시 필요한 DB 연결 객체 초기화
from app.db.connection import Database

# 문서·메타데이터 영속성 계층 접근을 위한 저장소 클래스 임포트
# - Repository : DB 커넥션을 감싸 검색기와 에이전트에 일관된 데이터 접근 제공
from app.db.repository import Repository

# 질의 및 문서 임베딩 생성을 위한 E5 임베더 임포트
# - E5 : 기본 임베딩 모델 인스턴스 구성을 위함
from app.rag.embeddings import E5

# 검색·재순위·모델 생성을 결합한 RAG 실행 파이프라인 임포트
# - RagPipeline : Direct RAG와 Agent가 공통으로 사용할 검색·생성 흐름 조립
from app.rag.pipeline import RagPipeline

# 초기 검색 결과의 정밀도를 높이기 위한 재순위화(Reranker) 컴포넌트 임포트
# - Reranker : 검색 후보 문서의 관련도 재정렬 담당
from app.rag.reranker import Reranker

# 저장소와 임베더를 결합해 유사 문서 검색을 수행하는 검색기 임포트
# - Retriever : Repository와 E5 임베더를 연결하여 벡터·키워드 검색 수행
from app.rag.retriever import Retriever

# 파이프라인을 감싸 비즈니스 규칙·오류 처리를 수행하는 서비스 계층 임포트
# - RagService : Direct RAG 엔드포인트 및 Agent에서 공유하는 서비스 인터페이스 제공
from app.services.rag_service import RagService

"""
애플리케이션 런타임 조립 및 의존성 주입(DI) 컨테이너 모듈
설정, DB 연결, 저장소, 임베딩·재순위 모델, RAG 파이프라인 및 에이전트 서비스를
단일 Runtime 객체로 조립하고, 테스트 시 각 컴포넌트를 선택적으로 교체할 수 있도록 지원하며
헬스체크 및 종료 시 리소스 정리를 일괄 담당
"""


class Runtime:
    """
    서비스 전역 의존성 그래프를 생성·보관·해제하는 런타임 컨테이너
    운영 환경에서는 기본 구현체를 자동 조립하고, 테스트 환경에서는 생성자 인자로
    목(Mock)이나 대역(Stub)을 주입받아 외부 I/O 없이 독립 검증이 가능하도록 설계
    """

    def __init__(
        self, settings=None, repo=None, embedder=None, reranker=None, model_factory=None
    ):
        """
        런타임 의존성 그래프 초기화 및 서비스 계층 조립
        주입된 의존성이 존재하면 우선 재사용하고, 미지정 항목만 기본 구현체로 지연 구성하여
        테스트 격리성과 운영 환경 일관성을 동시에 확보
        """
        # 외부 설정 미주입 시 기본 환경 설정 로드
        self.settings = settings or load_settings()

        # 외부 repo가 주입된 경우 불필요한 DB 커넥션 생성을 생략해 테스트 시 DB 의존성 제거
        self.db = None if repo is not None else Database(self.settings)
        # BEGIN D31-A03-03
        # TODO D31-A03-03: 주입된 repo가 있으면 재사용하고, 없으면 Database로 Repository를 구성하세요.

        # 주입된 저장소를 우선 재사용하고, 없을 때만 자체 생성한 DB 커넥션으로 Repository 구성
        self.repo = repo if repo is not None else Repository(self.db)
        # raise ServiceError('NOT_IMPLEMENTED', 'UNIMPLEMENTED_D31-A03-03')
        # END D31-A03-03
        # 임베더·재순위 모델의 테스트 대역 교체를 허용하되 미지정 시 기본 모델 로드
        self.embedder = embedder if embedder is not None else E5(self.settings)
        self.reranker = reranker if reranker is not None else Reranker(self.settings)
        # BEGIN D31-A03-04
        # TODO D31-A03-04: 주입된 Model Factory를 우선 사용하고, 없으면 기본 Factory 함수를 준비하세요.

        # 모델 생성 비용·시점을 제어하기 위해 인스턴스 대신 팩토리 콜백 형태로 보관
        self.model_factory = model_factory or (lambda: make_model(self.settings))
        # raise ServiceError('NOT_IMPLEMENTED', 'UNIMPLEMENTED_D31-A03-04')
        # END D31-A03-04
        # 기존 RAG 기능을 조립하고 신규 Service에 전달한다.
        # 검색기·재순위기·모델 팩토리를 결합해 공통 RAG 파이프라인 조립
        self.pipeline = RagPipeline(
            self.settings,
            Retriever(self.repo, self.embedder),
            self.reranker,
            self.model_factory,
        )
        # BEGIN D31-A03-01
        # TODO D31-A03-01: Settings와 준비한 Pipeline으로 RagService를 생성하세요.

        # 설정과 파이프라인을 연결해 Direct RAG 서비스 초기화
        self.rag_service = RagService(self.settings, self.pipeline)
        # raise ServiceError('NOT_IMPLEMENTED', 'UNIMPLEMENTED_D31-A03-01')
        # END D31-A03-01
        # Agent는 동일한 RagService와 Repository를 공유한다. 요청 처리 때 Agent를 구성한다.
        # Agent가 별도 파이프라인을 중복 생성하지 않도록 동일한 RagService와 Repository 공유
        self.agent = AgentService(
            self.settings, self.repo, self.rag_service, self.model_factory
        )

    def health(self):
        """
        설정과 저장소의 사전 점검(preflight) 결과를 반환하여 서비스 준비 상태 확인
        요청 처리 전 DB·CUDA·설정 이상 여부를 조기에 탐지하기 위함
        """
        # BEGIN D31-A03-02
        # TODO D31-A03-02: 기존 preflight 함수로 Settings와 Repository의 준비 상태를 반환하세요.

        return preflight(self.settings, self.repo)
        # raise ServiceError('NOT_IMPLEMENTED', 'UNIMPLEMENTED_D31-A03-02')
        # END D31-A03-02

    def close(self):
        """
        런타임이 직접 생성한 DB 커넥션이 존재할 경우에만 안전하게 종료 처리
        외부에서 repo를 주입받은 테스트 환경 등에서는 소유권이 없는 리소스 종료 방지
        """
        # 자체 생성한 Database 인스턴스가 있을 때만 커넥션 해제 수행
        if self.db:
            self.db.close()


"""
[설계 의도 및 구조적 강점]
- 생성자 기반 선택적 의존성 주입(settings, repo, embedder, reranker, model_factory)을 통해
  운영 환경의 단일 진입점 조립과 테스트 환경의 경량 모킹을 동일한 클래스로 수용
- repo 주입 시 Database 생성을 건너뛰고 close()에서도 self.db 존재 여부만 확인해 리소스 소유권 경계를 명확히 분리
- RagService와 Repository를 Runtime 수준에서 공유하여 Direct RAG와 Agent 간 상태·리소스 중복 생성 방지.
"""
