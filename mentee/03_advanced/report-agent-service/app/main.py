"""B-01/B-12: python -m app.main 또는 uvicorn app.main:app."""

# 미처리 예외 발생 시 스택 트레이스 노출 없이 예외 타입만 기록하기 위한 표준 로깅 모듈 임포트
# - logging : uvicorn 에러 로거에 최소한의 오류 유형 정보만 남기기 위함
import logging

# FastAPI 애플리케이션 수명 주기(시작·종료) 훅을 비동기 컨텍스트 매니저로 정의하기 위함
# - asynccontextmanager : 앱 종료 시 생성된 런타임 리소스를 안전하게 정리하는 lifespan 구성
from contextlib import asynccontextmanager

# 다중 요청 환경에서 지연 초기화되는 런타임 인스턴스의 스레드 안전성을 보장하기 위함
# - Lock : 동시 요청 시 Runtime 객체가 중복 생성되는 경쟁 상태 방지
from threading import Lock

# 웹 API 애플리케이션 인스턴스 생성 및 요청 컨텍스트 참조를 위한 FastAPI 핵심 모듈 임포트
# - FastAPI : 라우터, 예외 핸들러, 미들웨어를 통합 관리하는 앱 팩토리 구성
# - Request : 예외 핸들러 및 HTTP 미들웨어 시그니처에서 요청 객체 수용
from fastapi import FastAPI, Request

# 입출력 스키마 검증 실패 시 공통 에러 규격(Envelope)으로 변환하기 위한 예외 클래스 임포트
# - RequestValidationError : 클라이언트 요청 검증 실패를 422 공통 오류 응답으로 정규화
# - ResponseValidationError : 서버 응답 스키마 계약 위반을 500 내부 계약 오류로 마스킹
from fastapi.exceptions import RequestValidationError, ResponseValidationError

# 모든 예외 및 에러 응답을 일관된 JSON 구조와 HTTP 상태 코드로 반환하기 위함
# - JSONResponse : FastAPI 기본 오류 포맷 대신 커스텀 Error Envelope 응답 생성
from fastapi.responses import JSONResponse

# 에이전트 도메인 API 엔드포인트 그룹을 앱에 마운트하기 위한 내부 라우터 임포트
# - agent_router : 에이전트 질의 및 관련 기능 엔드포인트 등록
from app.api.agent import router as agent_router

# Direct RAG 도메인 API 엔드포인트 그룹을 앱에 마운트하기 위한 내부 라우터 임포트
# - rag_router : Direct RAG 질의 엔드포인트 등록
from app.api.rag import router as rag_router

# 도메인 예외 및 공통 에러 응답 포맷(Envelope)을 통합 처리하기 위한 서비스 에러 클래스 임포트
# - ServiceError : 일관된 HTTP 상태 코드와 에러 코드·메시지 구조 생성
from app.services.errors import ServiceError

"""
FastAPI 애플리케이션 팩토리 및 전역 예외 처리 모듈
지연 초기화(Lazy DI) 기반 Runtime 관리, 수명 주기(lifespan) 리소스 정리,
도메인·검증·미처리 예외의 공통 Error Envelope 변환, RAG·Agent 라우터 등록을 담당
"""


def create_app(runtime_factory=None):
    """
    테스트 및 운영 환경에서 재사용 가능한 FastAPI 애플리케이션 인스턴스 생성
    외부에서 runtime_factory를 주입받아 테스트 대역 교체를 지원하고,
    미주입 시 실제 Runtime을 지연 생성하여 import·문서화·422 검증 단계의 불필요한 의존성 차단
    """
    # 임포트, Swagger 조회, 요청 스키마 422 검증 시 DB·GPU·API 키 없이도 앱 기동을 허용하기 위한 지연 팩토리 기본값 설정
    # Lazy DI: import/Swagger/422 검증에 DB·GPU·키가 없어도 된다.
    if runtime_factory is None:

        def runtime_factory():
            """실제 Runtime 모듈을 호출 시점에만 임포트하여 초기 로딩 부하 및 의존성 결합 지연"""
            from app.core.runtime import Runtime

            return Runtime()

    # 싱글턴 런타임 인스턴스 보관소 및 동시 초기화 방지용 락 생성
    holder = {}
    lock = Lock()

    def get_runtime():
        """
        요청 처리 시점에 Runtime 인스턴스를 스레드 안전하게 지연 초기화하여 반환
        첫 실제 비즈니스 요청 전까지 무거운 리소스 할당을 미루기 위함
        """
        # 다중 스레드 동시 접근 시 Runtime 중복 생성 방지
        with lock:
            if "runtime" not in holder:
                holder["runtime"] = runtime_factory()
            return holder["runtime"]

    @asynccontextmanager
    async def lifespan(app):
        """
        애플리케이션 시작과 종료 구간의 리소스 수명 주기 관리
        앱 종료 시 초기화된 Runtime이 존재할 경우 안전하게 정리하여 커넥션·리소스 누수 방지
        """
        try:
            # 애플리케이션 정상 요청 처리 구간 진입
            yield
        finally:
            # 런타임이 한 번이라도 생성된 경우에만 꺼내어 종료 처리 수행
            if "runtime" in holder:
                holder.pop("runtime").close()

    app = FastAPI(title="Day31 Report Agent Service", version="1.0", lifespan=lifespan)
    # 라우터 핸들러에서 동일한 지연 DI 접근자를 사용할 수 있도록 앱 상태에 바인딩
    app.state.get_runtime = get_runtime

    @app.exception_handler(ServiceError)
    async def known(request, exc):
        """의도된 도메인 예외(ServiceError)를 정의된 HTTP 상태 코드와 공통 Envelope로 직렬화"""
        return JSONResponse(status_code=exc.http_status, content=exc.envelope())

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        """
        요청 스키마 검증 실패를 내부 Pydantic 상세 정보 노출 없이 422 공통 오류로 정규화
        클라이언트에게 일관된 VALIDATION_ERROR 규격만 반환하기 위함
        """
        # BEGIN D31-A02-04
        # TODO D31-A02-04: 요청 검증 오류를 지정한 HTTP 상태 및 공통 Error Envelope로 반환하세요.

        return JSONResponse(
            status_code=422, content=ServiceError("VALIDATION_ERROR").envelope()
        )
        # raise ServiceError('NOT_IMPLEMENTED', 'UNIMPLEMENTED_D31-A02-04')
        # END D31-A02-04

    @app.exception_handler(NotImplementedError)
    async def todo(request, exc):
        """미구현 기능 호출 시 500 상태 코드와 NOT_IMPLEMENTED 공통 오류 반환"""
        return JSONResponse(
            status_code=500, content=ServiceError("NOT_IMPLEMENTED").envelope()
        )

    @app.exception_handler(ResponseValidationError)
    async def invalid_response(request, exc):
        """
        서버 응답이 출력 스키마 계약을 위반했을 때 내부 구조 노출을 차단하고 500 계약 오류 반환
        런타임 응답 불일치로 인한 민감 정보 유출 및 비정형 오류 방지
        """
        return JSONResponse(
            status_code=500,
            content=ServiceError("OUTPUT_CONTRACT_ERROR", "response_schema").envelope(),
        )

    @app.middleware("http")
    async def safe_unexpected_error(request, call_next):
        """
        전역 예외 핸들러를 우회해 ASGI 서버가 원본 traceback을 로그에 남기는 것을 차단하는 안전 미들웨어
        예기치 못한 예외 발생 시 예외 타입명만 기록하고 클라이언트에는 마스킹된 500 내부 오류 반환
        """

        # 일반 Exception 처리기만으로는 ASGI 서버가 원본 traceback을 기록할 수 있다.
        # 현재의 비스트리밍 HTTP API에서는 여기에서 예외를 종료하고 안전한 종류만 기록한다.
        # 비스트리밍 HTTP 요청 전반을 감싸 예기치 못한 런타임 예외 포착
        try:
            return await call_next(request)
        except Exception as exc:
            # 민감한 요청 데이터나 스택 트레이스 대신 예외 클래스명만 로깅하여 보안 사고 예방
            logging.getLogger("uvicorn.error").error(
                "unexpected request error type=%s", type(exc).__name__
            )
            return JSONResponse(
                status_code=500,
                content=ServiceError("INTERNAL_ERROR", "internal_error").envelope(),
            )

    @app.get("/health")
    def health():
        """서비스 및 하위 런타임 상태 점검용 헬스체크 엔드포인트"""
        return get_runtime().health()

    # BEGIN D31-A02-02
    # TODO D31-A02-02: FastAPI app에 RAG Router를 등록하세요.

    # Direct RAG 및 Agent 도메인 라우터 마운트
    app.include_router(rag_router)
    # pass  # UNIMPLEMENTED_D31-A02-02
    # END D31-A02-02
    app.include_router(agent_router)
    return app


# ASGI 서버(uvicorn app.main:app) 진입점용 기본 애플리케이션 인스턴스 생성
app = create_app()
if __name__ == "__main__":
    # 직접 실행(python -m app.main) 시에만 uvicorn을 임포트하여 모듈 임포트 단계 의존성 최소화
    import uvicorn

    # 로컬 개발 환경 바인딩 및 불필요한 액세스 로그 비활성화
    uvicorn.run(app, host="127.0.0.1", port=8000, access_log=False)


"""
[설계 의도 및 구조적 강점]
- create_app 팩토리와 Lock 기반 Lazy DI를 결합해 테스트 주입 용이성과 경량 부팅(Swagger·422 검증 시 무의존성)을 동시에 확보
- RequestValidationError, ResponseValidationError, 미처리 Exception까지 모두 ServiceError Envelope로 통일하여
  내부 스택 트레이스 및 스키마 상세 정보 유출을 원천 차단하고 일관된 API 오류 계약 유지
"""
