"""B-05/I-03: 검색 질문과 원래 질문은 구별한다. 명시 ID는 정확히 제한."""

# 정규식 기반 질의 처리 확장 및 모듈 호환성 유지를 위한 표준 모듈 임포트
# - re : 질의 패턴 처리 확장 시 사용하기 위함
import re

# pgvector 검색 단계의 소요 시간을 정밀하게 계측하기 위한 표준 타이머 임포트
# - perf_counter : 단조 증가 고해상도 타이머로 검색 지연 시간 측정
from time import perf_counter

# DB 조회 행(dict)을 파이프라인 표준 Document 객체로 변환하기 위한 변환기 임포트
# - to_document : 저장소 원시 레코드와 상위 RAG 계층 간 데이터 구조 분리
from app.rag.documents import to_document

# 질의 내 명시된 보고서 ID를 추출·검증하기 위한 식별자 파서 임포트
# - explicit_ids : 사용자가 지정한 특정 보고서 범위로 검색 대상을 엄격히 제한
from app.rag.ids import explicit_ids

"""
벡터 기반 후보 문서 검색기 모듈
질의 문자열에서 명시적 보고서 ID를 판별하고 임베딩 벡터를 생성한 뒤,
ID가 지정된 경우에는 해당 보고서로만, 미지정 시에는 전체 범위로 pgvector 후보를 조회하여
거리 오름차순 및 보고서 ID 동점 기준으로 정렬된 상위 Document 목록을 반환
"""


class Retriever:
    """
    저장소와 임베더를 결합해 의미 기반 및 명시 ID 제한 검색을 수행하는 검색기
    검색 질문과 원래 질문을 구분해 전달받을 수 있으며,
    명시 ID가 존재할 경우 다른 보고서로 대체하지 않고 해당 범위 내에서만 후보를 추출
    """

    def __init__(self, repo, embedder):
        """검색 대상 저장소와 질의 임베딩 생성기를 주입받아 검색기 초기화"""
        self.repo = repo
        self.embedder = embedder

    def search(self, query, category_code, top_k, meter, exact_ids=None):
        """
        질의 임베딩 생성 및 pgvector 후보 조회 후 정렬된 상위 top_k 문서 반환

        exact_ids가 외부에서 전달되면 재파싱을 생략해 검색 질문과 원 질문이 분리된 경우에도
        일관된 ID 제한 조건을 유지하기 위함
        """
        # 결정론적 조회 순서 보장을 위해 명시 ID 집합을 오름차순 정렬
        ids = sorted(explicit_ids(query) if exact_ids is None else exact_ids)
        # BEGIN D31-A04-01
        # TODO D31-A04-01: 현재 질문과 Meter를 사용해 E5 인코딩을 호출하세요.

        # 검색용 질의를 벡터로 인코딩하고 임베딩 단계 지표를 meter에 기록
        vector = self.embedder.encode(query, meter)
        # raise ServiceError('NOT_IMPLEMENTED', 'UNIMPLEMENTED_D31-A04-01')
        # END D31-A04-01
        # pgvector 검색 구간 시작 시각 기록
        start = perf_counter()
        rows = []
        # ID 지정 시 다른 보고서로 대체하지 않는다. 지정하지 않았다면 일반 의미 검색.
        # 명시 ID가 있으면 각 ID별로만 조회해 타 보고서 혼입을 차단하고, 없으면 [None]으로 전체 의미 검색 수행
        for rid in ids or [None]:
            # BEGIN D31-A04-02
            # TODO D31-A04-02: Repository 후보 조회 결과를 rows에 추가하세요.

            rows.extend(self.repo.candidates(vector, category_code, top_k, rid))
            # raise ServiceError('NOT_IMPLEMENTED', 'UNIMPLEMENTED_D31-A04-02')
            # END D31-A04-02
        # 전체 후보 조회 구간의 지연 시간을 측정기에 기록
        meter.record("pgvector_retrieval", start)
        # BEGIN D31-A04-03
        # TODO D31-A04-03: 거리 오름차순·ID 동점 기준으로 최대 top_k개를 정렬하고 Document로 반환하세요.

        # 다중 ID 조회 결과를 통합한 뒤 거리(distance) 오름차순·보고서 ID 순으로 상위 top_k만 잘라 Document로 변환
        return [
            to_document(r)
            for r in sorted(rows, key=lambda r: (r["distance"], r["report_id"]))[:top_k]
        ]
        # raise ServiceError('NOT_IMPLEMENTED', 'UNIMPLEMENTED_D31-A04-03')
        # END D31-A04-03


"""
[설계 의도 및 구조적 강점]
- exact_ids 파라미터로 원 질문에서 추출한 ID 제약을 재작성된 검색 질문과 분리해 전달 가능
- ids or [None] 분기로 명시 ID 검색과 일반 의미 검색을 단일 루프에서 처리하면서도
  ID 지정 시 관련 없는 타 보고서로 대체되는 현상을 원천 차단
- 거리 오름차순과 report_id 동점 기준 정렬을 통해 다중 ID 조회 시에도 결정론적인 top_k 결과 보장
"""
