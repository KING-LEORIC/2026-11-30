# 다양한 보고서 ID 표기 형식을 질의 문장에서 추출하기 위한 표준 정규식 모듈 임포트
# - re : 한국어·영어·접두사(RPT-) 패턴을 대소문자 구분 없이 일괄 매칭하기 위함
import re

# 허용되지 않거나 DB 정수 범위를 벗어난 보고서 ID를 422 검증 오류로 차단하기 위한 예외 임포트
# - ServiceError : 잘못된 ID 입력 시 일관된 VALIDATION_ERROR 응답 규격 반환
from app.services.errors import ServiceError

"""
명시적 보고서 ID 추출 및 범위 검증 모듈

질의 문장에 포함된 다양한 보고서 식별자 표기(보고서 번호, RPT-, report id 등)를 추출하고
PostgreSQL 양의 bigint 유효 범위(1 ~ 9223372036854775807) 검증을 강제하여
DB 오버플로 및 비정상 ID 조회로 인한 런타임 오류를 사전에 차단
"""


def explicit_ids(query):
    """
    질의 문자열에서 명시된 보고서 ID 집합을 추출하고 유효 범위 검증

    지원하는 표기 형식의 ID가 범위 밖이더라도 조용히 무시하지 않고 즉시 예외를 발생시켜
    사용자가 의도하지 않은 전체 검색으로 폴백되는 오작동 방지
    """
    # 지원하는 명시 ID 표기만 추출한다. 범위 밖 ID를 무시하지 않는다.
    # 한국어('보고서 번호 #12'), 코드형('RPT-12'), 영문('report id #12') 표기의 부호 포함 정수 추출
    matches = re.findall(
        r"(?:보고서\s*(?:번호\s*)?#?\s*|RPT-|report\s*(?:id\s*)?#?\s*)([+-]?[0-9]+)",
        query,
        re.IGNORECASE,
    )
    ids = set()
    for value in matches:
        # 숫자 문자열 파싱 실패 시 내부 Traceback 대신 도메인 검증 오류로 변환
        try:
            report_id = int(value)
        except ValueError:
            raise ServiceError("VALIDATION_ERROR", "invalid_report_id") from None
        # BEGIN D31-A04-04
        # TODO D31-A04-04: report_id가 양의 PostgreSQL bigint 범위를 벗어나면 VALIDATION_ERROR를 발생시키세요.

        # 0 이하 음수나 PostgreSQL signed 64-bit bigint 최댓값 초과 시 DB 쿼리 오류 예방을 위해 즉시 차단
        if not 1 <= report_id <= 9223372036854775807:
            raise ServiceError("VALIDATION_ERROR", "invalid_report_id")
        # raise ServiceError('NOT_IMPLEMENTED', 'UNIMPLEMENTED_D31-A04-04')
        # END D31-A04-04
        # 중복 표기된 동일 ID 제거를 위해 집합에 누적
        ids.add(report_id)
    return ids


"""
[설계 의도 및 구조적 강점]
- AI 파이프라인 및 DB 조회 진입 전 단계에서 명시 ID의 파싱과 양의 bigint 범위 검증을 완결하여
  SQL 정수 오버플로 및 0·음수 ID로 인한 불필요한 검색 비용 낭비 원천 차단
- 범위 밖 ID를 무시하지 않고 VALIDATION_ERROR로 즉시 실패 처리해 조용한 검색 범위 왜곡 방지
"""
