"""HTTP 경계 공용 부분: 요청 로그, 오류 응답, SSE 전송(D-26).

설계상 위치: HTTP 계층의 공용 모듈. ``api.create_app``(임상, ``/internal/v1/``)이 ``install_edge``와 ``_stream``을 쓴다.
이 모듈은 서비스·저장소를 import하지 않는다(일반 사용자 API와 함께 쓰려고 분리했고, 그 API는 별도 프로젝트로 옮겼다 — D-43).

역할: 요청 ID와 실패 로그(요청 본문 없음), 검증 실패 → 400 ``INVALID_REQUEST``(입력 값 없이 위치·유형만 로그), 도메인 예외 →
고정 오류 코드, ``/health``, Provider 스트림을 SSE ``meta``/``delta``/``done``/``error``로 보내는 전송과 출력 속도 조절(D-24).
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from time import perf_counter
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from ax_g_ai.errors import ClinicalChatProviderUnavailableError

# Uvicorn의 error 로거를 써서 애플리케이션 경고도 Uvicorn 로그와 같은 컨테이너 표준 로깅 설정으로 나가게 한다.
logger = logging.getLogger("uvicorn.error")


class ErrorBody(BaseModel):
    """오류 응답 본문.

    역할: 안전한 오류 코드와 사용자 안내 문구만 담는다(요청 내용·내부 정보는 담지 않는다).
    """

    code: str
    message: str


def install_edge(app: FastAPI, *, api_prefix: str, errors: Mapping[type[Exception], tuple[int, str, str]]) -> None:
    """요청 로그 미들웨어, 검증·도메인 오류 처리기, ``/health``를 앱에 설치한다.

    입력:
        app: 대상 앱.
        api_prefix: 검증 실패를 400 ``INVALID_REQUEST``로 바꿀 경로 접두사(예: ``/internal/v1/``).
        errors: 도메인 예외 타입 → (HTTP 상태, 오류 코드, 안내 문구).
    출력: 없음.
    """

    @app.middleware("http")
    async def request_logging(request: Request, call_next):
        """안전한 상관관계 ID를 붙이고 실패한 HTTP 요청만 로그에 남긴다.

        요청 본문에는 EMR 데이터·질문·이미지·인증 정보가 있을 수 있으므로 절대 컨테이너 로그로 보내지 않는다.
        대신 요청 ID로 그런 데이터를 남기지 않고도 호출자 로그와 Docker 로그를 맞춰 볼 수 있다.
        """
        request_id = request.headers.get("X-Request-ID", "").strip() or str(uuid4())
        request.state.request_id = request_id
        started_at = perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "api_unhandled_exception request_id=%s method=%s path=%s",
                request_id,
                request.method,
                request.url.path,
            )
            response = _error(500, "INTERNAL_ERROR", "서버 내부 오류가 발생했습니다.")

        response.headers["X-Request-ID"] = request_id
        if response.status_code >= 400 and request.url.path != "/ready":  # /ready는 상태 변화를 직접 로그에 남긴다
            logger.warning(
                "api_request_failed request_id=%s status=%s method=%s path=%s duration_ms=%d",
                request_id,
                response.status_code,
                request.method,
                request.url.path,
                (perf_counter() - started_at) * 1000,
            )
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        """API 경로의 검증 실패는 위치·유형만 로그에 남기고 400 ``INVALID_REQUEST``로 바꾼다."""
        if request.url.path.startswith(api_prefix):
            # Pydantic의 ``input`` 필드는 EMR payload·이미지 전체를 담을 수 있으므로 로그에 남기지 않는다.
            # 잘못된 연동 요청을 찾는 데는 필드 위치와 검증 유형이면 충분하다.
            failures = ",".join(
                f"{'.'.join(str(item) for item in error['loc'])}:{error['type']}"
                for error in exc.errors()
            )
            logger.warning(
                "api_validation_failed request_id=%s method=%s path=%s failures=%s",
                _request_id(request),
                request.method,
                request.url.path,
                failures,
            )
            return _error(400, "INVALID_REQUEST", "요청 형식이 올바르지 않습니다.")
        return JSONResponse(status_code=422, content={"detail": exc.errors()})

    for error_type, (status_code, code, message) in errors.items():
        app.add_exception_handler(error_type, _domain_error_handler(status_code, code, message))

    @app.get("/health", tags=["operations"])
    async def health() -> dict[str, str]:
        """프로세스 생존 확인. 의존성은 확인하지 않는다."""
        return {"status": "ok"}


async def _stream(
    request: Request,
    start: Callable[[], AsyncIterator[str]],
    meta: Mapping[str, object],
    *,
    on_failure: Callable[[], object] | None = None,
) -> StreamingResponse:
    """Provider의 텍스트 조각을 SSE ``meta``/``delta``/``done`` 이벤트로 보낸다.

    역할: HTTP 200을 확정하기 전에 첫 조각을 먼저 받아 두므로, 연결 실패나 첫 토큰 실패는 일반 JSON 502로 응답한다.
    스트리밍 도중 실패하면 ``on_failure``를 호출하고 안전한 SSE ``error`` 이벤트로 끝낸다.
    Provider 스트림은 처음부터 끝까지 한 작업(``_pump``)에서만 읽고, 요청 처리 작업과 응답 전송 작업은 큐에서 꺼내기만 한다.
    Provider 스트림(pydantic-ai·httpx)은 첫 조각부터 끝까지 anyio cancel scope를 잡고 있어, 첫 조각을 받은 작업과 나머지를
    읽는 작업이 다르면 스트림을 닫을 때 ``RuntimeError``(cancel scope)가 나서 모든 스트림이 ``done`` 없이 끊겼다.
    입력:
        request: 현재 요청(로그용 요청 ID·경로).
        start: Provider 스트림(텍스트 조각 비동기 반복자)을 시작하는 함수.
        meta: 첫 ``meta`` 이벤트에 담을 필드.
        on_failure: 실패 시 호출할 동기·비동기 정리 함수(예: 문맥 폐기). 없으면 ``None``.
    출력: ``text/event-stream`` ``StreamingResponse``.
    예외: 스트림이 시작되지 않으면 ``ClinicalChatProviderUnavailableError``.
    """
    pacing: StreamPacing | None = getattr(request.app.state, "stream_pacing", None)
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
    pump = asyncio.create_task(_pump(start, queue))
    kind, first = await queue.get()
    if kind != "delta":
        await _call(on_failure)
        if kind == "end" or isinstance(first, ClinicalChatProviderUnavailableError):
            raise ClinicalChatProviderUnavailableError("stream did not start") from (first if kind == "error" else None)
        raise first

    async def events() -> AsyncIterator[str]:
        try:
            yield _sse("meta", meta)
            async for piece in _paced(first, queue, pacing):
                yield _sse("delta", {"text": piece})
            while True:
                kind, value = await queue.get()
                if kind == "delta":
                    async for piece in _paced(value, queue, pacing):
                        yield _sse("delta", {"text": piece})
                elif kind == "end":
                    yield _sse("done", {})
                    return
                elif isinstance(value, ClinicalChatProviderUnavailableError):
                    # 첫 이벤트 이후 HTTP 상태는 이미 200이다. SSE 오류에 Provider 세부 정보·프롬프트·EMR을 드러내지 않는다.
                    await _call(on_failure)
                    logger.warning(
                        "api_stream_failed request_id=%s path=%s code=AI_PROVIDER_UNAVAILABLE stage=streaming",
                        _request_id(request),
                        request.url.path,
                    )
                    yield _sse("error", {"code": "AI_PROVIDER_UNAVAILABLE", "message": "AI 답변을 준비하는 중 연결이 종료되었습니다."})
                    return
                else:
                    raise value
        finally:
            # 클라이언트가 끊으면 Provider 스트림을 그 스트림을 연 작업 안에서 정리하도록 취소한다.
            if not pump.done():
                pump.cancel()
            with suppress(asyncio.CancelledError):
                await pump

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@dataclass(frozen=True)
class StreamPacing:
    """검증을 통과한 텍스트를 화면용 작은 조각으로 나눠 보내는 설정(D-24, R-N14).

    Attributes:
        chunk_chars: 조각 하나의 기본 글자 수(1 이상).
        interval_seconds: 조각 사이 기본 대기 시간(초).
        max_seconds: 텍스트 하나(문장·서버 블록)를 나눠 보내는 최대 시간(초). 넘으면 조각을 키운다.
    """

    chunk_chars: int
    interval_seconds: float
    max_seconds: float = 1.0


async def _paced(text: str, queue: asyncio.Queue[tuple[str, Any]], pacing: StreamPacing | None) -> AsyncIterator[str]:
    """``text``를 조각으로 나눠 간격을 두고 내놓는다(이어 붙이면 ``text``).

    역할: 문장 검증으로 몰려 나오는 ``delta``를 글자가 이어 나오듯 보이게 한다. Provider 스트림은 ``_pump`` 작업이 계속
        읽으므로 여기서 기다려도 생성·검증은 멈추지 않는다. 첫 조각과 마지막 조각 뒤에는 기다리지 않는다. 조각 크기는
        ``max_seconds`` 안에 끝나도록 키우고, 큐에 다음 항목(다음 문장·끝 표시)이 쌓여 있으면 대기를 그 수만큼 줄인다.
    입력:
        text: 보낼 텍스트(검증을 통과한 문장 또는 서버 블록).
        queue: ``_pump``가 채우는 큐(쌓인 항목 수만 본다).
        pacing: 속도 설정. ``None``이거나 텍스트가 공백뿐이면 나누지 않는다.
    출력: 텍스트 조각 비동기 반복자.
    """
    if pacing is None or not text.strip():
        yield text
        return
    steps = max(1, int(pacing.max_seconds / pacing.interval_seconds))
    size = max(pacing.chunk_chars, math.ceil(len(text) / steps))
    for start in range(0, len(text), size):
        if start:
            await asyncio.sleep(pacing.interval_seconds / (1 + queue.qsize()))
        yield text[start:start + size]


async def _pump(start: Callable[[], AsyncIterator[str]], queue: asyncio.Queue[tuple[str, Any]]) -> None:
    """Provider 스트림을 이 작업 안에서 끝까지 읽어 ``("delta", 텍스트)``·``("end", None)``·``("error", 예외)``로 큐에 넣는다.

    스트림을 시작하다 난 예외(``start()`` 자체의 실패)도 ``error``로 넣는다. 넣지 않으면 이 작업만 끝나고 ``_stream``이 큐를
    영원히 기다려 요청이 응답 없이 멈춘다.
    """
    deltas: AsyncIterator[str] | None = None
    try:
        deltas = start()
        async for delta in deltas:
            await queue.put(("delta", delta))
    except Exception as error:
        await queue.put(("error", error))
    else:
        await queue.put(("end", None))
    finally:
        if isinstance(deltas, AsyncGenerator):  # 서비스 메서드는 비동기 제너레이터다
            await deltas.aclose()


async def _call(callback: Callable[[], object] | None) -> None:
    """동기·비동기 콜백을 실행한다(예: 원격 저장소의 문맥 폐기). ``None``이면 아무것도 하지 않는다."""
    if callback is not None:
        result = callback()
        if inspect.isawaitable(result):
            await result


def _domain_error_handler(status_code: int, code: str, message: str):
    """도메인 예외 하나를 고정된 오류 응답으로 바꾸는 예외 처리기를 만든다.

    역할: 처리기는 요청 ID·경로·오류 코드(``PatientContextUnavailableError``이면 진단 코드 ``failure``도)만 로그에 남기고
    ``ErrorBody`` 응답을 돌려준다.
    입력:
        status_code: HTTP 상태 코드.
        code: 오류 코드.
        message: 사용자 안내 문구.
    출력: FastAPI 예외 처리기(비동기 함수).
    """
    async def handle(request: Request, exc: Exception) -> JSONResponse:
        failure_code = getattr(exc, "failure", None)
        failure = f" failure={failure_code}" if isinstance(failure_code, str) else ""
        logger.warning(
            "api_request_rejected request_id=%s path=%s code=%s%s",
            _request_id(request),
            request.url.path,
            code,
            failure,
        )
        return _error(status_code, code, message)

    return handle


def _request_id(request: Request) -> str:
    """미들웨어가 붙인 요청 ID. 없으면 ``unavailable``."""
    return getattr(request.state, "request_id", "unavailable")


def _error(status_code: int, code: str, message: str) -> JSONResponse:
    """``ErrorBody`` JSON 응답을 만든다."""
    return JSONResponse(status_code=status_code, content=ErrorBody(code=code, message=message).model_dump())


def _sse(event: str, data: Mapping[str, object]) -> str:
    """신뢰된 SSE 이벤트 하나를 Provider payload를 흘리지 않고 직렬화한다."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, separators=(',', ':'))}\n\n"
