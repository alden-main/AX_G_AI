"""일반 사용자(``consumer`` 프로필) API: 건강 질의응답과 처방전 이미지 분석(D-27).

설계상 위치: HTTP 계층. ``runtime.create_runtime_app``이 ``AX_G_API_PROFILE=consumer``일 때 ``create_consumer_app``을 부르며, 호출자는
앱 백엔드다(사용자 인증·요청 제한·이력 관리는 백엔드가 맡는다). 임상 API(``api``)·EMR 변환기·환자 문맥 저장소는 import하지 않는다(R-N18).

역할: ``/v1/consumer/...`` SSE 엔드포인트 두 개와 ``/health``·``/ready``만 올린다. 처방전 이미지는 JSON base64로 받아 크기·서명을 검사한 뒤
OCR 포트로 넘기고, OCR 원문은 코드 추출에만 쓰고 버린다(응답·로그·Provider 입력에 없음, R-N17). 요청 로그·오류 처리·SSE 전송은 ``edge``.
"""

from __future__ import annotations

import base64
import binascii
import logging
import math
from collections.abc import AsyncIterator, Callable, Sequence, Sized
from contextlib import asynccontextmanager
from dataclasses import dataclass
from time import perf_counter
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.concurrency import run_in_threadpool

from ax_g_ai.edge import ErrorBody, StreamPacing, _call, _stream, install_edge
from ax_g_ai.errors import ClinicalChatProviderUnavailableError, OcrFailedError, OcrUnavailableError, PrescriptionNotReadableError
from ax_g_ai.services.clinical_evidence import evidence_payload
from ax_g_ai.services.consumer_health import ConsumerHealthService
from ax_g_ai.services.corpus_snapshot import CorpusSnapshot, CorpusSource, StaticCorpus
from ax_g_ai.services.ports import ImageFormat, OcrClient
from ax_g_ai.services.prescription import analyze, extract_codes

logger = logging.getLogger("uvicorn.error")

DEFAULT_MAX_IMAGE_BYTES = 10 * 1024 * 1024
# 이미지 서명(매직 바이트). 확장자·Content-Type은 믿지 않는다.
_SIGNATURES: tuple[tuple[bytes, ImageFormat], ...] = ((b"\xff\xd8\xff", "jpg"), (b"\x89PNG\r\n\x1a\n", "png"))


class InvalidImageError(ValueError):
    """base64·크기·서명 검사에 실패한 이미지(400 ``INVALID_REQUEST``). 메시지는 분류 문자열만 담는다."""


_ERROR_RESPONSES: dict[type[Exception], tuple[int, str, str]] = {
    InvalidImageError: (400, "INVALID_REQUEST", "이미지 형식이 올바르지 않습니다. JPEG 또는 PNG를 보내 주세요."),
    PrescriptionNotReadableError: (422, "PRESCRIPTION_NOT_READABLE", "처방전에서 약·상병 코드를 읽지 못했습니다. 더 선명한 사진으로 다시 시도해 주세요."),
    ClinicalChatProviderUnavailableError: (502, "AI_PROVIDER_UNAVAILABLE", "AI 답변을 준비할 수 없습니다."),
    OcrFailedError: (502, "OCR_FAILED", "처방전 글자를 읽는 중 오류가 발생했습니다."),
    OcrUnavailableError: (503, "OCR_UNAVAILABLE", "처방전 분석을 사용할 수 없습니다."),
}
NonBlankText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class HistoryTurn(BaseModel):
    """이전 대화 한 턴(호출자가 보낸다, 저장하지 않는다)."""

    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class HealthChatRequestBody(BaseModel):
    """건강 질의응답 요청 본문."""

    model_config = ConfigDict(extra="forbid")
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    history: list[HistoryTurn] = Field(default_factory=list, max_length=10)


class PrescriptionAnalysisRequestBody(BaseModel):
    """처방전 분석 요청 본문. 나이·성별·임신 여부는 DUR 연령·임부·노인 점검에만 쓴다(모르면 병용금기만 판정)."""

    model_config = ConfigDict(extra="forbid")
    image_base64: NonBlankText
    age_years: float | None = Field(default=None, ge=0, le=130)
    sex: Literal["male", "female"] | None = None
    pregnant: bool | None = None


class ConsumerCorpusReadiness(BaseModel):
    """``/ready``의 말뭉치 상태(보고만 한다)."""

    backend: Literal["postgres", "files", "none"]
    database_reachable: bool | None
    release_id: int | None
    evidence_chunks: int
    dur_dataset_id: int | None


class ConsumerReadinessBody(BaseModel):
    """``/ready`` 응답. ``ready``는 AI 설정이 있다는 뜻이다(OCR이 꺼져도 질의응답은 된다)."""

    status: Literal["ready", "not_ready"]
    profile: Literal["consumer"] = "consumer"
    ai_provider: Literal["configured", "not_configured"]
    ocr: Literal["configured", "not_configured"]
    corpus: ConsumerCorpusReadiness
    # 공개 약·상병 데이터(D-34): 적재된 데이터셋 ID와 표별 행 수. 없으면 null(처방전 분석은 이름·성분만).
    drug_info: dict[str, Any] | None = None


@dataclass(frozen=True)
class ConsumerComponents:
    """라우트가 쓰는 구성 요소 묶음(``app.state.components``)."""

    service: ConsumerHealthService | None
    ocr: OcrClient | None
    corpus: CorpusSource
    max_image_bytes: int


def _components(request: Request) -> ConsumerComponents:
    return request.app.state.components


def _service(components: Annotated[ConsumerComponents, Depends(_components)]) -> ConsumerHealthService:
    """AI 서비스를 주입한다. 설정되지 않았으면 ``ClinicalChatProviderUnavailableError``(502)."""
    if components.service is None:
        raise ClinicalChatProviderUnavailableError("AI provider is not configured")
    return components.service


def _snapshot(components: Annotated[ConsumerComponents, Depends(_components)]) -> CorpusSnapshot:
    """요청마다 한 번 읽는다(근거·DUR이 한 릴리스에서 온다)."""
    return components.corpus.current


Components = Annotated[ConsumerComponents, Depends(_components)]
Service = Annotated[ConsumerHealthService, Depends(_service)]
Snapshot = Annotated[CorpusSnapshot, Depends(_snapshot)]


def create_consumer_app(
    service: ConsumerHealthService | None = None,
    ocr: OcrClient | None = None,
    *,
    corpus: CorpusSource | None = None,
    on_shutdown: Sequence[Callable[[], object]] = (),
    stream_pacing: StreamPacing | None = None,
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
) -> FastAPI:
    """일반 사용자 API 앱을 조립한다.

    입력:
        service: 답변 서비스. ``None``이면 fail-closed(답변 요청은 502).
        ocr: OCR 클라이언트. ``None``이면 처방전 분석이 503.
        corpus: 말뭉치 원천(근거·DUR). ``None``이면 빈 스냅샷.
        on_shutdown: 종료 시 호출할 정리 함수들.
        stream_pacing: 스트림 출력 속도 조절(D-24).
        max_image_bytes: 처방전 이미지 최대 크기(바이트).
    출력: FastAPI 앱.
    """

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        for close in on_shutdown:
            try:
                await _call(close)
            except Exception as error:  # 자원 하나가 실패해도 종료 절차는 계속한다
                logger.warning("resource_close_failed error_type=%s", type(error).__name__)

    app = FastAPI(title="AX-G AI Consumer API", version="1", lifespan=lifespan, separate_input_output_schemas=False)
    app.state.components = ConsumerComponents(service, ocr, corpus or StaticCorpus(), max_image_bytes)
    app.state.stream_pacing = stream_pacing
    install_edge(app, api_prefix="/v1/consumer/", errors=_ERROR_RESPONSES)
    last_readiness: list[str] = []
    responses: dict[int | str, dict[str, Any]] = {status: {"model": ErrorBody} for status in (400, 422, 502, 503)}

    @app.get("/ready", response_model=ConsumerReadinessBody, responses={503: {"model": ConsumerReadinessBody}}, tags=["operations"])
    async def ready(components: Components) -> JSONResponse:
        """준비 상태: AI 설정이 없으면 503. OCR·말뭉치 상태는 보고만 한다."""
        body = await _readiness(components)
        if last_readiness != [body.status]:
            (logger.info if body.status == "ready" else logger.warning)(
                "readiness profile=consumer status=%s ai_provider=%s ocr=%s corpus=%s", body.status, body.ai_provider, body.ocr,
                body.corpus.backend,
            )
            last_readiness[:] = [body.status]
        return JSONResponse(body.model_dump(mode="json"), status_code=200 if body.status == "ready" else 503)

    @app.post("/v1/consumer/health-chat/stream", response_model=None, responses=responses, tags=["consumer"])
    async def health_chat_stream(
        body: HealthChatRequestBody, request: Request, service: Service, snapshot: Snapshot,
    ) -> StreamingResponse:
        """건강 질문에 출처가 확인된 근거로 답한다(SSE ``meta``(evidence) → ``delta`` … → ``done``)."""
        evidence = await run_in_threadpool(service.find_evidence, body.question, snapshot.evidence)
        history = [turn.model_dump() for turn in body.history]
        return await _stream(
            request, lambda: service.stream_health_answer(question=body.question, history=history, evidence=evidence),
            _meta(evidence=evidence_payload(evidence) or None),
        )

    @app.post("/v1/consumer/prescription-analysis/stream", response_model=None, responses=responses, tags=["consumer"])
    async def prescription_analysis_stream(
        body: PrescriptionAnalysisRequestBody, request: Request, components: Components, service: Service, snapshot: Snapshot,
    ) -> StreamingResponse:
        """처방전 이미지를 읽어 약·상병을 확인하고 쉬운 설명을 보낸다(``meta.prescription``·``meta.evidence``)."""
        if components.ocr is None:
            raise OcrUnavailableError("ocr is not configured")
        image, image_format = _decode_image(body.image_base64, components.max_image_bytes)
        started = perf_counter()
        text = await components.ocr.extract_text(image, image_format)
        ocr_ms = (perf_counter() - started) * 1000
        if not text.strip():
            raise PrescriptionNotReadableError("no text")
        codes = extract_codes(text)
        del text  # OCR 원문(이름·주민번호 등)은 코드 추출 뒤 쓰지 않는다
        recommender = snapshot.recommender
        analysis = analyze(
            codes, recommender.dur if recommender is not None else None, service.reference_lookup, drug_info=service.drug_info,
            age_years=body.age_years, sex=body.sex, pregnant=body.pregnant,
        )
        evidence = await run_in_threadpool(service.find_evidence, analysis.search_query(), snapshot.evidence)
        alerts = analysis.medication_alerts
        logger.info(
            "consumer_prescription_analyzed request_id=%s medicines=%d unmapped=%d diseases=%d alerts=%s evidence=%d ocr_ms=%d",
            getattr(request.state, "request_id", "unavailable"), len(analysis.medicines), len(analysis.unmapped_codes),
            len(analysis.diseases), len(alerts.alerts) if alerts is not None else "-", len(evidence), ocr_ms,
        )
        return await _stream(
            request, lambda: service.stream_prescription_explanation(analysis=analysis, evidence=evidence),
            _meta(prescription=analysis.payload(), evidence=evidence_payload(evidence) or None),
        )

    return app


def _decode_image(encoded: str, max_bytes: int) -> tuple[bytes, ImageFormat]:
    """base64 이미지를 복호화하고 크기·서명을 검사한다(``data:`` URL 접두사 허용).

    예외: ``InvalidImageError`` — base64 오류, 크기 초과, JPEG·PNG가 아님.
    """
    if encoded.startswith("data:"):
        encoded = encoded.partition(",")[2]
    # 복호화 전에 길이로 크기를 막는다(base64는 3바이트를 4글자로 쓴다).
    if len(encoded) > math.ceil(max_bytes / 3) * 4 + 4:
        raise InvalidImageError("image_too_large")
    try:
        image = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as error:
        raise InvalidImageError("image_not_base64") from error
    if not image or len(image) > max_bytes:
        raise InvalidImageError("image_size")
    for signature, image_format in _SIGNATURES:
        if image.startswith(signature):
            return image, image_format
    raise InvalidImageError("image_not_jpeg_or_png")


def _meta(**fields: object) -> dict[str, object]:
    """SSE ``meta``: 값이 없는 필드는 뺀다."""
    return {key: value for key, value in fields.items() if value is not None}


async def _readiness(components: ConsumerComponents) -> ConsumerReadinessBody:
    """``/ready`` 응답을 만든다(DB 확인은 스레드풀에서)."""
    database_reachable = await run_in_threadpool(components.corpus.database_reachable)
    snapshot = components.corpus.current
    evidence = snapshot.evidence
    backend: Literal["postgres", "files", "none"] = (
        "postgres" if snapshot.release_id is not None else "files" if evidence is not None or snapshot.recommender is not None else "none"
    )
    configured = components.service is not None
    return ConsumerReadinessBody(
        status="ready" if configured else "not_ready",
        ai_provider="configured" if configured else "not_configured",
        ocr="configured" if components.ocr is not None else "not_configured",
        corpus=ConsumerCorpusReadiness(
            backend=backend, database_reachable=database_reachable, release_id=snapshot.release_id,
            evidence_chunks=len(evidence) if isinstance(evidence, Sized) else 0, dur_dataset_id=snapshot.dur_dataset_id,
        ),
        drug_info=_drug_info_readiness(components.service),
    )


def _drug_info_readiness(service: ConsumerHealthService | None) -> dict[str, Any] | None:
    """공개 약·상병 데이터 상태(데이터셋 ID·표별 행 수). 없으면 ``None``."""
    drug_info = service.drug_info if service is not None else None
    if drug_info is None:
        return None
    return {"dataset_id": drug_info.dataset_id, **drug_info.counts()}
