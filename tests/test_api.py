from __future__ import annotations

import asyncio
import unittest

from fastapi.testclient import TestClient

from ax_g_ai.adapters.main_bridge import RawEmrPayloadMapper
from ax_g_ai.api import create_app
from ax_g_ai.errors import ClinicalChatProviderUnavailableError, PatientContextNotReadyError
from ax_g_ai.services.patient_context_store import PatientContextStore
from tests.sse import post_stream


class Service:

    def __init__(self) -> None:
        self.called = False
        self.fail_summary = False
        self.question = ""
        self.reference_record: str | None = None

    async def stream_prepared_snapshot(self, *, question: str, snapshot: object, reference_record: str | None = None, grounding=None):
        self.called = True
        self.question = question
        self.reference_record = reference_record
        yield "최근 혈당 "
        yield "추이를 확인하세요."

    async def stream_summary_once(self, *, snapshot: object):
        self.called = True
        if self.fail_summary:
            raise ClinicalChatProviderUnavailableError()
        yield "혈당 기록이 "
        yield "있습니다."


def emr_payload(patient_id: str = "pid-4356") -> dict[str, object]:
    return {
        "patient": {"patientId": patient_id},
        "bloodSugarList": [{"measuredAt": "2026-09-22 10:30:00", "glucoseValue": 120}],
    }


def app_client(service: object | None, store: PatientContextStore | None = None) -> TestClient:
    return TestClient(create_app(service, RawEmrPayloadMapper(), store))  # type: ignore[arg-type]


def is_ready(store: PatientContextStore, patient_id: str) -> bool:
    try:
        asyncio.run(store.get(patient_id))
    except PatientContextNotReadyError:
        return False
    return True


class ClinicalChatApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.service = Service()
        self.client = app_client(self.service)
        self.headers: dict[str, str] = {}

    def test_prepare_then_chat_uses_only_the_new_contract(self) -> None:
        prepared = post_stream(self.client, "/internal/v1/patient-context", headers=self.headers, json={"patient_id": "pid-4356", "emr_payload": emr_payload()})
        self.assertEqual(prepared.status_code, 200)
        self.assertEqual(prepared.json(), {"patient_id": "pid-4356", "status": "ready", "source": "EMR 데이터베이스", "emr_updated_at": "2026-09-22T10:30:00+09:00", "answer": "혈당 기록이 있습니다."})
        response = post_stream(self.client, "/internal/v1/clinical-chat", headers=self.headers, json={"patient_id": "pid-4356", "question": "최근 혈당은 어떤가요?"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"answer": "최근 혈당 추이를 확인하세요.", "source": "EMR 데이터베이스", "emr_updated_at": "2026-09-22T10:30:00+09:00"})
        self.assertEqual(self.service.question, "최근 혈당은 어떤가요?")

    def test_chat_before_prepare_returns_not_ready_without_provider_call(self) -> None:
        response = post_stream(self.client, "/internal/v1/clinical-chat", headers=self.headers, json={"patient_id": "pid-4356", "question": "질문"})
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["code"], "PATIENT_CONTEXT_NOT_READY")
        self.assertFalse(self.service.called)

    def test_stream_chat_emits_normalized_sse_events(self) -> None:
        post_stream(self.client, "/internal/v1/patient-context", json={"patient_id": "pid-4356", "emr_payload": emr_payload()})

        response = self.client.post("/internal/v1/clinical-chat/stream", json={"patient_id": "pid-4356", "question": "복약지도 가이드를 생성해줘"})

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
        self.assertEqual(response.headers["x-accel-buffering"], "no")
        self.assertEqual(response.text, (
            'event: meta\ndata: {"source":"EMR 데이터베이스","emr_updated_at":"2026-09-22T10:30:00+09:00"}\n\n'
            'event: delta\ndata: {"text":"최근 혈당 "}\n\n'
            'event: delta\ndata: {"text":"추이를 확인하세요."}\n\n'
            'event: done\ndata: {}\n\n'
        ))

    def test_stream_chat_before_prepare_returns_json_not_ready(self) -> None:
        response = self.client.post("/internal/v1/clinical-chat/stream", json={"patient_id": "pid-4356", "question": "질문"})
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["code"], "PATIENT_CONTEXT_NOT_READY")

    def test_stream_provider_failure_before_and_after_first_delta(self) -> None:
        class FailingService(Service):
            after_first = False

            async def stream_prepared_snapshot(self, **kwargs):
                if self.after_first:
                    yield "부분 답변"
                raise ClinicalChatProviderUnavailableError()

        service = FailingService()
        client = app_client(service)
        post_stream(client, "/internal/v1/patient-context", json={"patient_id": "pid-4356", "emr_payload": emr_payload()})
        body = {"patient_id": "pid-4356", "question": "질문"}
        response = client.post("/internal/v1/clinical-chat/stream", json=body)
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json()["code"], "AI_PROVIDER_UNAVAILABLE")
        service.after_first = True
        response = client.post("/internal/v1/clinical-chat/stream", json=body)
        self.assertEqual(response.status_code, 200)
        self.assertIn('event: delta\ndata: {"text":"부분 답변"}', response.text)
        self.assertIn('event: error\ndata: {"code":"AI_PROVIDER_UNAVAILABLE"', response.text)
        self.assertNotIn("event: done", response.text)

    def test_a_stream_that_cannot_start_fails_instead_of_hanging(self) -> None:
        # Regression: an exception from starting the stream (not from iterating it) left the request waiting forever.
        class BrokenService(Service):
            def stream_prepared_snapshot(self, **kwargs):  # type: ignore[override]
                raise TypeError("unexpected argument")

        client = TestClient(create_app(BrokenService(), RawEmrPayloadMapper()), raise_server_exceptions=False)  # type: ignore[arg-type]
        post_stream(client, "/internal/v1/patient-context", json={"patient_id": "pid-4356", "emr_payload": emr_payload()})
        response = client.post("/internal/v1/clinical-chat/stream", json={"patient_id": "pid-4356", "question": "질문"})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["code"], "INTERNAL_ERROR")

    def test_stream_prepare_makes_context_ready_before_the_summary_finishes(self) -> None:
        response = self.client.post("/internal/v1/patient-context/stream", json={"patient_id": "pid-4356", "emr_payload": emr_payload()})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.text, (
            'event: meta\ndata: {"patient_id":"pid-4356","status":"ready","source":"EMR 데이터베이스","emr_updated_at":"2026-09-22T10:30:00+09:00"}\n\n'
            'event: delta\ndata: {"text":"혈당 기록이 "}\n\n'
            'event: delta\ndata: {"text":"있습니다."}\n\n'
            'event: done\ndata: {}\n\n'
        ))
        chat = post_stream(self.client, "/internal/v1/clinical-chat", json={"patient_id": "pid-4356", "question": "질문"})
        self.assertEqual(chat.status_code, 200)

    def test_stream_prepare_discards_context_when_the_summary_fails(self) -> None:
        class FailingSummaryService(Service):
            after_first = False

            async def stream_summary_once(self, *, snapshot: object):
                if self.after_first:
                    yield "부분 요약"
                raise ClinicalChatProviderUnavailableError()

        service = FailingSummaryService()
        store = PatientContextStore()
        client = app_client(service, store)
        body = {"patient_id": "pid-4356", "emr_payload": emr_payload()}

        response = client.post("/internal/v1/patient-context/stream", json=body)
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json()["code"], "AI_PROVIDER_UNAVAILABLE")
        self.assertFalse(is_ready(store, "pid-4356"))

        service.after_first = True
        response = client.post("/internal/v1/patient-context/stream", json=body)
        self.assertEqual(response.status_code, 200)
        self.assertIn("event: error", response.text)
        self.assertFalse(is_ready(store, "pid-4356"))

    def test_stream_prepare_and_one_shot_summary_reject_invalid_emr_as_json(self) -> None:
        for path in ("/internal/v1/patient-context/stream", "/internal/v1/emr-summary/stream"):
            mismatch = self.client.post(path, json={"patient_id": "pid-4356", "emr_payload": emr_payload("other")})
            unavailable = self.client.post(path, json={"patient_id": "pid-4356", "emr_payload": {}})
            self.assertEqual((mismatch.status_code, mismatch.json()["code"]), (403, "PATIENT_MISMATCH"))
            self.assertEqual((unavailable.status_code, unavailable.json()["code"]), (502, "EMR_UNAVAILABLE"))

    def test_one_shot_summary_stream_does_not_prepare_chat_context(self) -> None:
        store = PatientContextStore()
        client = app_client(self.service, store)

        response = client.post("/internal/v1/emr-summary/stream", json={"patient_id": "pid-4356", "emr_payload": emr_payload()})

        self.assertEqual(response.status_code, 200)
        self.assertIn('event: delta\ndata: {"text":"혈당 기록이 "}', response.text)
        self.assertTrue(response.text.endswith("event: done\ndata: {}\n\n"))
        self.assertFalse(is_ready(store, "pid-4356"))

    def test_unauthenticated_internal_network_request_and_invalid_request(self) -> None:
        response = post_stream(self.client, "/internal/v1/patient-context", json={"patient_id": "pid-4356", "emr_payload": emr_payload()})
        self.assertEqual(response.status_code, 200)
        with self.assertLogs("uvicorn.error", level="WARNING") as logs:
            invalid = post_stream(self.client,
                "/internal/v1/clinical-chat",
                headers={"X-Request-ID": "diagnostic-request-1"},
                json={"patient_id": "pid-4356", "question": " "},
            )
        self.assertEqual(invalid.status_code, 400)
        self.assertEqual(invalid.json()["code"], "INVALID_REQUEST")
        self.assertEqual(invalid.headers["X-Request-ID"], "diagnostic-request-1")
        self.assertTrue(any("body.question:string_too_short" in line for line in logs.output))
        self.assertTrue(any("request_id=diagnostic-request-1 status=400" in line for line in logs.output))
        extra = post_stream(self.client, "/internal/v1/clinical-chat", headers=self.headers, json={"patient_id": "pid-4356", "question": "질문", "language": "ko"})
        self.assertEqual(extra.status_code, 400)

    def test_prepare_requires_raw_payload_rejects_legacy_snapshot_and_patient_mismatch(self) -> None:
        missing = post_stream(self.client, "/internal/v1/patient-context", headers=self.headers, json={"patient_id": "pid-4356"})
        self.assertEqual(missing.status_code, 400)
        legacy = post_stream(self.client, "/internal/v1/patient-context", headers=self.headers, json={"patient_id": "pid-4356", "emr_snapshot": {}})
        self.assertEqual(legacy.status_code, 400)
        mismatch = post_stream(self.client, "/internal/v1/patient-context", headers=self.headers, json={"patient_id": "pid-4356", "emr_payload": emr_payload("other")})
        self.assertEqual(mismatch.status_code, 403)
        self.assertEqual(mismatch.json()["code"], "PATIENT_MISMATCH")

    def test_emr_schema_failure_logs_the_missing_field_without_logging_payload(self) -> None:
        with self.assertLogs("uvicorn.error", level="WARNING") as logs:
            response = post_stream(self.client,
                "/internal/v1/patient-context",
                headers={"X-Request-ID": "emr-schema-request-1"},
                json={"patient_id": "pid-4356", "emr_payload": {}},
            )

        self.assertEqual(response.status_code, 502)
        self.assertTrue(
            any(
                "request_id=emr-schema-request-1" in line
                and "failure=emr_payload.patient:missing_or_not_object" in line
                for line in logs.output
            )
        )

    def test_soap_summary_uses_the_existing_clinical_chat_endpoint(self) -> None:
        post_stream(self.client, "/internal/v1/patient-context", json={"patient_id": "pid-4356", "emr_payload": emr_payload()})
        response = post_stream(self.client, "/internal/v1/clinical-chat", json={
            "patient_id": "pid-4356",
            "question": "현재 EMR을 SOAP로 요약해줘",
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], "최근 혈당 추이를 확인하세요.")
        self.assertEqual(self.service.question, "현재 EMR을 SOAP로 요약해줘")

    def test_chat_passes_a_request_only_reference_record_without_storing_it(self) -> None:
        post_stream(self.client, "/internal/v1/patient-context", json={"patient_id": "pid-4356", "emr_payload": emr_payload()})
        response = post_stream(self.client, "/internal/v1/clinical-chat", json={
            "patient_id": "pid-4356",
            "question": "이전 SOAP를 참고해 SOAP 초안을 작성해줘",
            "reference_record": "S: 야간 기침 지속\nO: 체온 37.2℃\nA: 경과 관찰\nP: 활력징후 재확인",
        })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.service.reference_record, "S: 야간 기침 지속\nO: 체온 37.2℃\nA: 경과 관찰\nP: 활력징후 재확인")

    def test_the_separate_soap_draft_endpoint_is_not_exposed(self) -> None:
        response = self.client.post("/internal/v1/soap-drafts", json={})
        self.assertEqual(response.status_code, 404)

    def test_only_streaming_endpoints_are_exposed(self) -> None:
        # Bridge uses only the SSE endpoints for answers; the JSON answer endpoints were removed.
        # JSON stays only for the findings list and the speech transcription (R-F42: returns a transcript, never an answer).
        for path in ("patient-context", "emr-summary", "clinical-chat", "clinical-recommendations"):
            self.assertEqual(self.client.post(f"/internal/v1/{path}", json={}).status_code, 404, path)
        paths = set(self.client.get("/openapi.json").json()["paths"])
        self.assertEqual({path for path in paths if path.startswith("/internal/v1/") and not path.endswith("/stream")},
                         {"/internal/v1/clinical-recommendations/findings", "/internal/v1/transcriptions"})


    def test_failed_refresh_discards_the_previous_context(self) -> None:
        store = PatientContextStore()
        client = app_client(self.service, store)
        body = {"patient_id": "pid-4356", "emr_payload": emr_payload()}
        self.assertEqual(post_stream(client, "/internal/v1/patient-context", json=body).status_code, 200)

        self.service.fail_summary = True
        response = post_stream(client, "/internal/v1/patient-context", json=body)

        self.assertEqual((response.status_code, response.json()["code"]), (502, "AI_PROVIDER_UNAVAILABLE"))
        self.assertFalse(is_ready(store, "pid-4356"))

    def test_unconfigured_app_fails_closed_without_storing_context(self) -> None:
        store = PatientContextStore()
        client = app_client(None, store)

        streamed = post_stream(client, "/internal/v1/patient-context", json={"patient_id": "pid-4356", "emr_payload": emr_payload()})

        self.assertEqual((streamed.status_code, streamed.json()["code"]), (502, "AI_PROVIDER_UNAVAILABLE"))
        self.assertFalse(is_ready(store, "pid-4356"))
        self.assertEqual(client.get("/health").json(), {"status": "ok"})



class ProviderStreamTaskTest(unittest.TestCase):
    def test_a_provider_stream_holding_a_cancel_scope_completes_and_keeps_the_context(self) -> None:
        # pydantic-ai/httpx streams hold an anyio cancel scope from the first chunk to the end. When the first chunk was
        # read in the request task and the rest in the response task, closing the stream raised RuntimeError: every stream
        # ended without done and the prepare stream discarded the patient context (chat then returned 404).
        import anyio

        from ax_g_ai.services.clinical_chat import ClinicalChatService

        class ScopedProvider:
            async def stream(self, request):
                with anyio.CancelScope():
                    yield "요약 "
                    yield "끝."

        client = TestClient(create_app(ClinicalChatService(ScopedProvider()), RawEmrPayloadMapper()))  # type: ignore[arg-type]
        prepared = post_stream(client, "/internal/v1/patient-context", json={"patient_id": "pid-4356", "emr_payload": emr_payload()})
        self.assertEqual(prepared.events, ["meta", "delta", "done"])
        chat = post_stream(client, "/internal/v1/clinical-chat", json={"patient_id": "pid-4356", "question": "최근 혈당은?"})
        self.assertEqual((chat.status_code, chat.events[-1], chat.text), (200, "done", "요약 끝."))



class StreamPacingTest(unittest.TestCase):
    """검증된 문장을 화면용 작은 조각으로 나눠 보낸다(R-N14, D-24)."""

    @staticmethod
    def paced(text: str, pacing, queued: int = 0) -> list[str]:
        from ax_g_ai.edge import _paced

        async def run() -> list[str]:
            queue: asyncio.Queue = asyncio.Queue()
            for _ in range(queued):
                queue.put_nowait(("delta", "다음"))
            return [piece async for piece in _paced(text, queue, pacing)]

        return asyncio.run(run())

    def test_splits_a_sentence_into_small_pieces_that_join_back(self) -> None:
        from ax_g_ai.edge import StreamPacing

        text = "최근 혈당은 120 mg/dL입니다.\n"
        pieces = self.paced(text, StreamPacing(4, 0.001))
        self.assertEqual("".join(pieces), text)
        self.assertTrue(len(pieces) > 1 and all(len(piece) <= 4 for piece in pieces))

    def test_off_or_blank_text_is_sent_unchanged(self) -> None:
        from ax_g_ai.edge import StreamPacing

        self.assertEqual(self.paced("한 문장입니다. ", None), ["한 문장입니다. "])
        self.assertEqual(self.paced("\n\n", StreamPacing(4, 0.001)), ["\n\n"])

    def test_a_long_block_grows_its_pieces_to_finish_within_the_limit(self) -> None:
        from ax_g_ai.edge import StreamPacing

        block = "가" * 400  # DUR·기록 블록처럼 긴 서버 텍스트
        pieces = self.paced(block, StreamPacing(4, 0.025, max_seconds=0.05))
        self.assertEqual(("".join(pieces), len(pieces)), (block, 2))

    def test_the_first_piece_does_not_wait_and_a_backlog_shortens_the_wait(self) -> None:
        from unittest.mock import AsyncMock, patch

        from ax_g_ai.edge import StreamPacing

        with patch("ax_g_ai.edge.asyncio.sleep", new=AsyncMock()) as sleep:
            self.paced("가나다라마바", StreamPacing(2, 0.03), queued=2)
        self.assertEqual([call.args[0] for call in sleep.await_args_list], [0.01, 0.01])  # 3조각, 첫 조각 전엔 대기 없음

    def test_sse_stream_sends_pieces_and_keeps_reading_the_provider_while_waiting(self) -> None:
        from time import perf_counter

        from ax_g_ai.edge import StreamPacing

        produced: dict[str, float] = {}

        class PacedService(Service):
            async def stream_prepared_snapshot(self, **_: object):
                produced["start"] = perf_counter()
                yield "첫 문장은 조금 길게 써서 여러 조각으로 나뉘어 나갑니다. "
                produced["second"] = perf_counter()
                yield "두 번째 문장입니다."

        store = PatientContextStore()
        client = TestClient(create_app(
            PacedService(), RawEmrPayloadMapper(), store, stream_pacing=StreamPacing(4, 0.05),  # type: ignore[arg-type]
        ))
        post_stream(client, "/internal/v1/patient-context", json={"patient_id": "pid-4356", "emr_payload": emr_payload()})
        started = perf_counter()
        chat = post_stream(client, "/internal/v1/clinical-chat", json={"patient_id": "pid-4356", "question": "최근 혈당은?"})
        elapsed = perf_counter() - started

        self.assertEqual(chat.text, "첫 문장은 조금 길게 써서 여러 조각으로 나뉘어 나갑니다. 두 번째 문장입니다.")
        self.assertEqual((chat.events[0], chat.events[-1]), ("meta", "done"))
        self.assertGreater(len(chat.deltas), 10)
        self.assertTrue(all(len(delta) <= 4 for delta in chat.deltas))
        # 첫 문장을 나눠 보내는 동안(뒤 문장이 쌓여 대기 0.025초 × 7 이상) 두 번째 문장은 이미 읽혔다.
        self.assertGreater(elapsed, 0.15)
        self.assertLess(produced["second"] - produced["start"], elapsed / 3)

    def test_an_error_after_paced_text_still_ends_with_the_error_event(self) -> None:
        from ax_g_ai.edge import StreamPacing

        class FailingService(Service):
            async def stream_prepared_snapshot(self, **_: object):
                yield "앞 문장입니다. "
                raise ClinicalChatProviderUnavailableError()

        store = PatientContextStore()
        client = TestClient(create_app(
            FailingService(), RawEmrPayloadMapper(), store, stream_pacing=StreamPacing(4, 0.001),  # type: ignore[arg-type]
        ))
        post_stream(client, "/internal/v1/patient-context", json={"patient_id": "pid-4356", "emr_payload": emr_payload()})
        chat = post_stream(client, "/internal/v1/clinical-chat", json={"patient_id": "pid-4356", "question": "최근 혈당은?"})
        self.assertEqual((chat.text, chat.events[-1], chat.error["code"]), ("앞 문장입니다. ", "error", "AI_PROVIDER_UNAVAILABLE"))
        self.assertNotIn("done", chat.events)


class LifespanTest(unittest.TestCase):
    def test_shutdown_closes_every_resource_even_after_a_failure(self) -> None:
        closed: list[str] = []

        def failing() -> None:
            closed.append("failing")
            raise RuntimeError("boom")

        app = create_app(None, on_shutdown=(failing, lambda: closed.append("pool")))
        with TestClient(app) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(closed, [])
        self.assertEqual(closed, ["failing", "pool"])


if __name__ == "__main__":
    unittest.main()
