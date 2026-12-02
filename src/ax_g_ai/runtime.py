"""환경 설정으로 API 런타임(임상 Bridge API 또는 일반 사용자 API, ``AX_G_API_PROFILE``)을 조립한다.

설계상 위치: 조립(composition root) 계층. ``ax-g-ai`` 명령과 Uvicorn 팩토리(``ax_g_ai.runtime:create_runtime_app``)가
호출하며, 설정·어댑터·서비스를 묶어 ``api.create_app``에 넘긴다.

역할: 말뭉치(근거 검색·규칙)와 DUR은 하나의 스냅샷(``CorpusSnapshot``)으로 묶는다. PostgreSQL을 쓸 수
있으면 근거와 규칙을 같은 활성 릴리스에서 읽고 ``LiveCorpus``가 릴리스·DUR 데이터셋 변경을 함께
반영한다. DB를 쓸 수 없으면 근거와 규칙을 모두 파일 말뭉치에서 읽어 기동 시점으로 고정한다.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from pathlib import Path

from fastapi import FastAPI

from ax_g_ai.adapters.main_bridge import RawEmrPayloadMapper
from ax_g_ai.adapters.provider import build_provider_client
from ax_g_ai.adapters.sqlite_reference_lookup import SqliteReferenceLookup
from ax_g_ai.adapters.telemetry import instrumentation_from_environment
from ax_g_ai.api import StreamPacing, create_app
from ax_g_ai.config import AISettings, ConfigurationError, RuntimeSettings
from ax_g_ai.consumer_api import create_consumer_app
from ax_g_ai.services.clinical_chat import ClinicalChatService
from ax_g_ai.services.clinical_evidence import EvidenceRetriever, InMemoryEvidenceIndex
from ax_g_ai.services.clinical_recommendation import ClinicalRecommender, RuleCorpus
from ax_g_ai.services.clinical_recommendation import read_rows as read_corpus_rows
from ax_g_ai.services.consumer_health import ConsumerHealthService
from ax_g_ai.services.corpus_snapshot import CorpusSnapshot, CorpusSource, StaticCorpus
from ax_g_ai.services.drug_info import DrugInfo
from ax_g_ai.services.emr_mapping import SiteCodeMap
from ax_g_ai.services.patient_context_store import ContextStore, PatientContextStore
from ax_g_ai.services.ports import OcrClient, SpeechToTextClient
from ax_g_ai.services.speech import SpeechTranscriber

logger = logging.getLogger("uvicorn.error")


def create_runtime_app() -> FastAPI:
    """환경 설정으로 운영용 FastAPI 앱을 조립한다.

    역할: AI·런타임 설정을 읽고 참조 DB 조회기, 말뭉치 원천, 추적 계측, 환자 문맥 저장소를 만들어
    ``create_app``에 넘긴다. ``attributed_sources_only``이면 참조 DB를 쓰지 않는다. 필수 설정이 없거나 잘못되면
    AI를 호출하지 않는 fail-closed 앱(서비스 없음)을 만든다.
    입력: 없음(환경 변수를 읽는다).
    출력: FastAPI 앱. 종료 시 말뭉치 원천을 닫도록 등록되어 있다.
    """
    try:
        ai_settings = AISettings.from_environment()
        runtime_settings = RuntimeSettings.from_environment()
    except ConfigurationError as error:
        # 메시지에는 필드 이름과 사유만 있고 설정값은 없다.
        logger.warning("runtime_configuration_invalid reason=%s", error)
        # 설정을 읽지 못해도 고른 프로필의 라우트만 둔다(D-26). 일반 사용자 프로세스가 임상 라우트를 올리지 않게 한다.
        if os.getenv("AX_G_API_PROFILE", "").strip() == "consumer":
            return create_consumer_app()
        return create_app()
    lookup = _reference_lookup(runtime_settings)
    corpus = _corpus_source(runtime_settings)
    instrumentation = instrumentation_from_environment(include_content=ai_settings.trace_content)
    logger.info("ai_tracing enabled=%s content=%s", instrumentation is not None, instrumentation is not None and ai_settings.trace_content)
    if runtime_settings.api_profile == "consumer":
        return _consumer_app(ai_settings, runtime_settings, lookup, corpus, instrumentation)
    speech = _speech_transcriber(runtime_settings)
    closers: list[Callable[[], object]] = [corpus.close]
    if speech is not None:
        closers.append(speech.client.aclose)
    logger.info("api_profile profile=clinical stt=%s", runtime_settings.stt_provider if speech is not None else "none")
    return create_app(
        ClinicalChatService(
            build_provider_client(ai_settings, instrumentation=instrumentation), lookup, evidence_limit=runtime_settings.evidence_max_chunks,
            allow_general_knowledge=not runtime_settings.attributed_sources_only, prompt_labels=runtime_settings.prompt_data_labels,
            model_profile=runtime_settings.model_profile,
        ),
        RawEmrPayloadMapper(lookup),
        _context_store(runtime_settings),
        corpus=corpus,
        on_shutdown=closers,
        stream_pacing=_stream_pacing(runtime_settings),
        speech=speech,
    )


def _reference_lookup(settings: RuntimeSettings) -> SqliteReferenceLookup | None:
    """참조 DB 조회기. 출처 표시 전용(``attributed_sources_only``)이면 쓰지 않는다."""
    database_path = settings.reference_data_db_path
    if database_path is not None and settings.attributed_sources_only:
        # medicine_dict/disease_dict: 출처·라이선스가 확인되지 않아 출처를 밝힐 수 없다.
        logger.warning("reference_data_disabled reason=attributed_sources_only")
        database_path = None
    return None if database_path is None else SqliteReferenceLookup(database_path)


def _consumer_app(
    ai_settings: AISettings, settings: RuntimeSettings, lookup: SqliteReferenceLookup | None, corpus: CorpusSource, instrumentation,
) -> FastAPI:
    """일반 사용자 프로필 앱(D-26·D-27): EMR 변환기·환자 문맥 저장소·임상 채팅 서비스를 만들지 않는다."""
    ocr = _ocr_client(settings)
    closers: list[Callable[[], object]] = [corpus.close]
    if ocr is not None:
        closers.append(ocr.aclose)
    logger.info("api_profile profile=consumer ocr=%s reference_data=%s", settings.ocr_provider if ocr is not None else "none", lookup is not None)
    return create_consumer_app(
        ConsumerHealthService(
            build_provider_client(ai_settings, instrumentation=instrumentation), lookup, evidence_limit=settings.evidence_max_chunks,
            allow_general_knowledge=not settings.attributed_sources_only, drug_info=_drug_info(settings),
        ),
        ocr, corpus=corpus, on_shutdown=closers, stream_pacing=_stream_pacing(settings), max_image_bytes=settings.ocr_max_image_bytes,
    )


def _drug_info(settings: RuntimeSettings) -> DrugInfo | None:
    """공개 약·상병 데이터(D-34)를 기동 때 한 번 읽는다. 꺼져 있거나 DB·데이터셋이 없으면 경고 후 ``None``(이름·성분만 쓴다)."""
    if not settings.drug_info_enabled:
        return None
    if settings.corpus_database_url is None:
        logger.warning("drug_info_unavailable reason=no_database_url")
        return None
    import psycopg

    from ax_g_ai.drug_info_store.reader import DrugInfoUnavailableError, read_active_drug_info

    try:
        drug_info = read_active_drug_info(settings.corpus_database_url.get_secret_value())
    except DrugInfoUnavailableError as error:
        logger.warning("drug_info_unavailable reason=%s", error)
        return None
    except psycopg.Error as error:
        logger.warning("drug_info_unavailable reason=%s", type(error).__name__)
        return None
    counts = drug_info.counts()
    logger.info("drug_info_loaded dataset_id=%s product_item=%d easy_drug=%d disease=%d", drug_info.dataset_id,
                counts["product_item"], counts["easy_drug"], counts["disease"])
    return drug_info


def _ocr_client(settings: RuntimeSettings) -> OcrClient | None:
    """처방전 OCR 클라이언트(D-30). ``none``이거나 ``openai`` 키가 없으면 만들지 않는다(처방전 분석 503)."""
    if settings.ocr_provider == "openai":
        return _openai_ocr_client(settings)
    if settings.ocr_provider != "ncp_clova":
        return None
    from ax_g_ai.adapters.ncp_ocr import NcpClovaOcrClient

    # 설정 검증(``_profile_boundaries``)이 URL·비밀값이 있음을 보장한다.
    return NcpClovaOcrClient(
        settings.ocr_url or "", settings.ocr_secret.get_secret_value() if settings.ocr_secret else "",
        timeout_seconds=settings.ocr_timeout_seconds,
    )


def _openai_ocr_client(settings: RuntimeSettings) -> OcrClient | None:
    """OpenAI OCR 클라이언트. 키는 ``AX_G_OCR_SECRET``, 없으면 ``OPENAI_API_KEY``(자체 모델 모드에서도 OCR은 OpenAI를 쓸 수 있다)."""
    api_key = settings.ocr_secret.get_secret_value() if settings.ocr_secret else os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        logger.warning("ocr_unavailable provider=openai reason=no_api_key")
        return None
    from ax_g_ai.adapters.openai_ocr import OpenAIOcrClient

    return OpenAIOcrClient(api_key, settings.ocr_model, base_url=settings.ocr_url, timeout_seconds=settings.ocr_timeout_seconds)


def _speech_transcriber(settings: RuntimeSettings) -> SpeechTranscriber | None:
    """의료진 음성 질의 전사(D-36, D-37). 꺼져 있거나(``none``) ``openai`` 키가 없으면 만들지 않는다(전사 API 503)."""
    client = _stt_client(settings)
    if client is None:
        return None
    from ax_g_ai.prompts.speech import DEFAULT_STT_PROMPT, STT_PROMPT_VERSION

    prompt, version = (settings.stt_prompt, "custom") if settings.stt_prompt else (DEFAULT_STT_PROMPT, STT_PROMPT_VERSION)
    return SpeechTranscriber(client, prompt=prompt, prompt_version=version, max_audio_bytes=settings.stt_max_audio_bytes)


def _stt_client(settings: RuntimeSettings) -> SpeechToTextClient | None:
    """STT 클라이언트. ``openai``는 OpenAI(키: ``AX_G_STT_SECRET`` → ``OPENAI_API_KEY``), ``openai_compatible``은 로컬 Whisper 서버다.

    로컬 서버에는 OpenAI 키를 보내지 않는다(``AX_G_STT_SECRET``이 없으면 ``EMPTY``). 설정 검증이 로컬 서버의 주소·모델을 보장한다.
    """
    if settings.stt_provider == "none":
        return None
    from ax_g_ai.adapters.openai_stt import DEFAULT_STT_MODEL, OpenAISpeechToTextClient

    secret = settings.stt_secret.get_secret_value() if settings.stt_secret else ""
    if settings.stt_provider == "openai":
        api_key = secret or os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            logger.warning("stt_unavailable provider=openai reason=no_api_key")
            return None
        model = settings.stt_model or DEFAULT_STT_MODEL
    else:
        api_key, model = secret or "EMPTY", settings.stt_model or ""
    return OpenAISpeechToTextClient(
        api_key, model, base_url=settings.stt_url, timeout_seconds=settings.stt_timeout_seconds, provider=settings.stt_provider,
    )


def _stream_pacing(settings: RuntimeSettings) -> StreamPacing | None:
    """스트림 출력 속도 설정(D-24). 조각 글자 수가 0이면 끈다(문장 단위 전송)."""
    if settings.stream_chunk_chars == 0:
        return None
    return StreamPacing(settings.stream_chunk_chars, settings.stream_chunk_interval_ms / 1000)


def _context_store(settings: RuntimeSettings) -> ContextStore:
    """환자 문맥 저장소를 고른다.

    역할: Redis URL이 설정되어 있고 연결되면 워커들이 공유하는 Redis 저장소를, 아니면 이 프로세스의 메모리
    저장소를 쓴다. 워커가 여럿인데 메모리 저장소를 쓰게 되면 경고를 남긴다.
    입력:
        settings: 런타임 설정.
    출력: ``RedisPatientContextStore`` 또는 ``PatientContextStore``.
    """
    workers = os.getenv("WEB_CONCURRENCY", "1")
    if settings.patient_context_redis_url is not None:
        import redis

        from ax_g_ai.adapters.redis_context_store import RedisPatientContextStore

        url = settings.patient_context_redis_url.get_secret_value()
        try:
            store = RedisPatientContextStore.connect(
                url, ttl_seconds=settings.patient_context_ttl_seconds,
                timeout_seconds=settings.patient_context_store_timeout_seconds,
                wait_seconds=settings.dependency_startup_wait_seconds,
            )
        except redis.RedisError as error:
            # 오류 클래스만 남긴다. URL에는 비밀번호가 들어 있다.
            logger.warning("patient_context_store_unavailable error_type=%s fallback=memory", type(error).__name__)
        else:
            logger.info("patient_context_store backend=redis workers=%s", workers)
            return store
    if workers.strip() not in ("", "1"):
        logger.warning("patient_context_store backend=memory workers=%s: contexts are not shared between workers "
                       "(set AX_G_PATIENT_CONTEXT_REDIS_URL)", workers)
    return PatientContextStore(settings.patient_context_ttl_seconds, settings.patient_context_max_entries)


def _corpus_source(settings: RuntimeSettings) -> CorpusSource:
    """근거·규칙(·DUR)을 제공할 말뭉치 원천을 고른다.

    역할: DB URL이 있고 연결되면 활성 PostgreSQL 릴리스를 계속 반영하는 ``LiveCorpus``를, 아니면 파일 말뭉치를
    한 번 읽어 고정한 ``StaticCorpus``를 쓴다(DUR 없음). 파일 말뭉치 경로도 없으면 근거·규칙이 없는 스냅샷이다.
    입력:
        settings: 런타임 설정.
    출력: ``CorpusSource``.
    """
    if settings.corpus_database_url is not None:
        live = _live_corpus(settings)
        if live is not None:
            return live
    elif settings.dur_enabled:
        logger.warning("dur_unavailable reason=no_database_url")
    evidence: EvidenceRetriever | None = None
    rules: RuleCorpus | None = None
    if settings.evidence_corpus_dir is not None:
        # 말뭉치 파일을 한 번 읽어 근거 색인과 규칙에 함께 쓴다.
        rows = read_corpus_rows(settings.evidence_corpus_dir)
        gate = {"include_unreviewed": settings.evidence_include_unreviewed, "require_license": settings.attributed_sources_only}
        evidence = InMemoryEvidenceIndex.from_rows(rows, **gate)
        logger.info("clinical_evidence_loaded backend=files chunks=%d unreviewed=%d", len(evidence), evidence.unreviewed_count)
        if settings.clinical_rules_enabled:
            rules = RuleCorpus.from_rows(rows, **gate)
    recommender = _recommender(settings, rules, None, backend="files")
    return StaticCorpus(CorpusSnapshot(evidence, recommender))


def _live_corpus(settings: RuntimeSettings) -> CorpusSource | None:
    """PostgreSQL 활성 릴리스를 반영하는 ``LiveCorpus``를 만든다.

    역할: 연결 풀을 열고, 릴리스·DUR 데이터셋 ID로 근거 검색기(어휘 색인 + 선택적 임베딩)·규칙·DUR 점검기를 묶은
    ``CorpusSnapshot``을 만드는 ``build``를 ``LiveCorpus``에 넘긴다. DB를 쓸 수 없으면 열었던 자원을 닫고 ``None``을 돌려준다.
    입력:
        settings: 런타임 설정(``corpus_database_url``이 있어야 한다).
    출력: ``LiveCorpus`` 또는 ``None``(DB 연결 실패 → 호출자가 파일 말뭉치로 대체).
    """
    # DB를 쓰지 않는 배포에서 드라이버를 불러오지 않도록 지연 import한다.
    import psycopg

    from ax_g_ai.corpus_store.embedding import TeiEmbeddingClient
    from ax_g_ai.corpus_store.live import LiveCorpus
    from ax_g_ai.corpus_store.retriever import CorpusUnavailableError, PostgresEvidenceRetriever, open_pool
    from ax_g_ai.corpus_store.rules import read_rows
    from ax_g_ai.dur_store.reader import read_tables
    from ax_g_ai.services.dur_check import DurChecker, DurUnavailableError

    embedder = None if settings.embedding_url is None else TeiEmbeddingClient(
        settings.embedding_url, timeout_seconds=settings.embedding_timeout_seconds,
    )
    include_unreviewed, require_license = settings.evidence_include_unreviewed, settings.attributed_sources_only

    def build(conn: psycopg.Connection, release_id: int, dur_dataset_id: int | None) -> CorpusSnapshot:
        # 릴리스를 한 번 읽어 근거 색인과 규칙에 함께 쓴다(문단과 개념을 한 번만 읽는다).
        rows = read_rows(conn, release_id)
        index = InMemoryEvidenceIndex.from_rows(rows, include_unreviewed=include_unreviewed, require_license=require_license)
        evidence = PostgresEvidenceRetriever(
            pool, release_id, index, embedder=embedder, model_id=settings.embedding_model,
            include_unreviewed=include_unreviewed, similarity_floor=settings.evidence_similarity_floor,
        )
        logger.info(
            "clinical_evidence_loaded backend=postgres release_id=%d chunks=%d unreviewed=%d semantic=%s",
            release_id, len(evidence), evidence.unreviewed_count, embedder is not None,
        )
        rules = None
        if settings.clinical_rules_enabled:
            rules = RuleCorpus.from_rows(rows, include_unreviewed=include_unreviewed, require_license=require_license)
        dur = None
        if settings.dur_enabled:
            if dur_dataset_id is None:
                logger.warning("dur_unavailable reason=no active dur dataset")
            else:
                try:
                    dur = DurChecker(read_tables(conn, dur_dataset_id))
                except DurUnavailableError as error:
                    logger.warning("dur_unavailable reason=%s", error)
                else:
                    logger.info("dur_loaded backend=postgres dataset_id=%s products=%d source=%s",
                                dur.dataset_id, len(dur), dur.source.get("id"))
        recommender = _recommender(settings, rules, dur, backend=f"postgres release_id={release_id}")
        return CorpusSnapshot(evidence, recommender, release_id, dur_dataset_id if dur is not None else None)

    closers: list[Callable[[], None]] = [embedder.close] if embedder is not None else []
    url = settings.corpus_database_url.get_secret_value()  # type: ignore[union-attr]

    try:
        # 풀이 ``dependency_startup_wait_seconds``까지 스스로 다시 연결을 시도한다(API와 함께 시작하는 DB 대비).
        pool = open_pool(url, wait_seconds=settings.dependency_startup_wait_seconds)
        try:
            return LiveCorpus(pool, build, refresh_seconds=settings.corpus_refresh_seconds, watch_dur=settings.dur_enabled,
                              on_close=closers)
        except BaseException:
            pool.close()
            raise
    except (psycopg.Error, CorpusUnavailableError) as error:
        _close_all(closers)
        logger.warning("clinical_corpus_database_unavailable error_type=%s fallback=files", type(error).__name__)
        return None


def _recommender(settings: RuntimeSettings, rules: RuleCorpus | None, dur, *, backend: str) -> ClinicalRecommender | None:
    """규칙 말뭉치로 추천기를 만든다.

    역할: 병원 코드 매핑(설정 시)·DUR 점검기·용량 규칙 사용 여부를 붙여 ``ClinicalRecommender``를 만들고 적재 현황을 로그에 남긴다.
    입력:
        settings: 런타임 설정.
        rules: 규칙 말뭉치. ``None``이면 추천기를 만들지 않는다.
        dur: DUR 점검기(``DurChecker``) 또는 ``None``.
        backend: 로그에 남길 원천 설명(예: ``files``, ``postgres release_id=3``).
    출력: ``ClinicalRecommender`` 또는 ``None``.
    예외: 병원 코드 매핑 파일이 잘못되면 ``SiteCodeMap.load``의 예외가 그대로 전파된다.
    """
    if rules is None:
        return None
    site_map = None
    if settings.site_code_map_path is not None:
        # 잘못된 병원 코드 매핑은 배포 오류다. 기동 시 실패시킨다(이후 릴리스에서 실패하면 현재 스냅샷을 유지한다).
        site_map = SiteCodeMap.load(Path(settings.site_code_map_path), rules.catalog)
    recommender = ClinicalRecommender(
        rules, site_map, max_evidence=settings.recommendation_max_evidence, max_possible=settings.recommendation_max_possible,
        dur=dur, doses=settings.clinical_doses_enabled,
    )
    logger.info(
        "clinical_rules_loaded backend=%s rules=%d unreviewed=%d skipped=%d site_map=%s doses=%s dose_rules=%d dur=%s",
        backend, len(recommender), recommender.unreviewed_count, rules.skipped, site_map is not None,
        settings.clinical_doses_enabled, recommender.dose_rule_count, dur is not None,
    )
    return recommender


def _close_all(closers: list[Callable[[], None]]) -> None:
    """등록된 정리 함수를 차례로 호출한다."""
    for close in closers:
        close()
