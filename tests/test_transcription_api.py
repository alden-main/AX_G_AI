"""R-F41·R-F42·R-F46·R-N19·R-N20: 의료진 음성 질의 전사 API(``POST /internal/v1/transcriptions``) 계약.

실제 STT 엔진은 부르지 않는다. 앱 조립(runtime)은 가짜 OpenAI 호환 서버(``httpx.MockTransport``)로 두 엔진을 확인한다.
"""

from __future__ import annotations

import base64
import os
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from ax_g_ai.api import create_app
from ax_g_ai.consumer_api import create_consumer_app
from ax_g_ai.errors import SttFailedError
from ax_g_ai.services.ports import SpeechText
from ax_g_ai.services.speech import SpeechTranscriber

PATH = "/internal/v1/transcriptions"
WEBM = b"\x1a\x45\xdf\xa3" + b"\x00" * 32


class FakeClient:
    provider, model = "openai", "gpt-4o-transcribe"

    def __init__(self, text: str = "", error: Exception | None = None) -> None:
        self.text, self.error, self.calls = text, error, 0

    async def transcribe(self, audio, audio_format, *, language, prompt):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return SpeechText(self.text, language)

    async def aclose(self) -> None:
        return None


def app_with(client: FakeClient, max_audio_bytes: int = 1024) -> TestClient:
    speech = SpeechTranscriber(client, prompt="힌트", prompt_version="test", max_audio_bytes=max_audio_bytes)
    return TestClient(create_app(speech=speech))


def body(audio: bytes = WEBM, **overrides: object) -> dict[str, object]:
    return {"audio_base64": base64.b64encode(audio).decode("ascii"), "audio_format": "webm", **overrides}


class TranscriptionApiTest(unittest.TestCase):
    def test_returns_the_cleaned_and_redacted_transcript_only(self) -> None:
        client = FakeClient("성함은 홍길동이고 010-1234-5678, 메트포르민 500mg 계속할까? 시청해 주셔서 감사합니다.")
        with app_with(client) as http, self.assertLogs("uvicorn.error", level="INFO") as logs:
            response = http.post(PATH, json=body())

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "text": "성함은 [이름]이고 [전화번호], 메트포르민 500mg 계속할까?", "language": "ko", "provider": "openai",
            "model": "gpt-4o-transcribe", "removed_segments": 1, "redaction_count": 2,
        })
        output = "\n".join(logs.output)
        for identifier in ("홍길동", "010-1234-5678"):  # 비식별화 전 값은 응답·로그 어디에도 없다
            self.assertNotIn(identifier, response.text)
            self.assertNotIn(identifier, output)
        self.assertNotIn("메트포르민", output)  # 전사문 본문은 로그에 쓰지 않는다

    def test_language_defaults_to_korean_and_can_be_chosen(self) -> None:
        with app_with(FakeClient("check the dose")) as http:
            self.assertEqual(http.post(PATH, json=body(language="en")).json()["language"], "en")

    def test_invalid_requests_are_rejected_before_calling_the_engine(self) -> None:
        client = FakeClient("말")
        cases = {
            "INVALID_REQUEST": [body(patient_id="p-1"), body(audio_format="aac"), body(language="korean"), {"audio_format": "webm"}],
            "INVALID_AUDIO": [body(audio_base64="not base64!!"), body(audio=b"OggS" + b"\x00" * 32), body(audio=WEBM * 100)],
        }
        with app_with(client) as http:
            for code, requests in cases.items():
                for request in requests:
                    with self.subTest(code=code, request=str(request)[:60]):
                        response = http.post(PATH, json=request)
                        self.assertEqual((response.status_code, response.json()["code"]), (400, code))
        self.assertEqual(client.calls, 0)

    def test_no_speech_engine_failure_and_disabled_stt_have_fixed_codes(self) -> None:
        with app_with(FakeClient("시청해 주셔서 감사합니다.")) as http:
            response = http.post(PATH, json=body())
        self.assertEqual((response.status_code, response.json()["code"]), (422, "SPEECH_NOT_RECOGNIZED"))

        with app_with(FakeClient(error=SttFailedError("stt_http_500"))) as http:
            response = http.post(PATH, json=body())
        self.assertEqual((response.status_code, response.json()["code"]), (502, "STT_FAILED"))
        self.assertNotIn("stt_http_500", response.text)

        with TestClient(create_app()) as http:
            response = http.post(PATH, json=body())
            ready = http.get("/ready").json()
        self.assertEqual((response.status_code, response.json()["code"]), (503, "STT_UNAVAILABLE"))
        self.assertEqual(ready["stt"], "disabled")

    def test_ready_reports_configured_stt_without_changing_the_readiness_decision(self) -> None:
        with app_with(FakeClient("말")) as http:
            ready = http.get("/ready")
        self.assertEqual(ready.json()["stt"], "configured")
        self.assertEqual(ready.json()["status"], "not_ready")  # AI 설정이 없으므로(음성 입력과 무관)

    def test_consumer_profile_has_no_transcription_route(self) -> None:
        with TestClient(create_consumer_app()) as http:
            self.assertEqual(http.post(PATH, json=body()).status_code, 404)


class RuntimeSpeechAssemblyTest(unittest.TestCase):
    """runtime 조립: 꺼짐·키 없음·OpenAI·로컬 Whisper(가짜 서버)."""

    base = {"OPENAI_API_KEY": "sk-ai-key", "AX_G_API_PROFILE": "clinical"}

    def assemble(self, environment: dict[str, str], handler=None):
        from ax_g_ai import runtime
        from ax_g_ai.adapters import openai_stt

        original = openai_stt.OpenAISpeechToTextClient.__init__
        seen: list[httpx.Request] = []

        def recording(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return (handler or (lambda _request: httpx.Response(200, json={"text": "와파린 용량"})))(request)

        def with_transport(self, *args, **kwargs):
            original(self, *args, transport=httpx.MockTransport(recording), **kwargs)

        with patch.dict(os.environ, environment, clear=True), \
                patch.object(openai_stt.OpenAISpeechToTextClient, "__init__", with_transport):
            app = runtime.create_runtime_app()
            with TestClient(app) as http:
                ready = http.get("/ready").json()
                response = http.post(PATH, json=body()) if ready.get("stt") == "configured" else None
        return ready, response, seen

    def test_stt_is_off_by_default(self) -> None:
        ready, _, seen = self.assemble(self.base)
        self.assertEqual(ready["stt"], "disabled")
        self.assertEqual(seen, [])

    def test_openai_without_any_key_turns_only_stt_off(self) -> None:
        with self.assertLogs("uvicorn.error", level="WARNING") as logs:
            ready, _, _ = self.assemble({"AX_G_STT_PROVIDER": "openai", "AI_PROVIDER": "openai_compatible",
                                         "AI_BASE_URL": "http://vllm:8000/v1", "AI_MODEL": "l1"})
        self.assertEqual(ready["stt"], "disabled")
        self.assertTrue(any("stt_unavailable provider=openai reason=no_api_key" in line for line in logs.output))

    def test_openai_uses_the_openai_key_and_default_model(self) -> None:
        ready, response, seen = self.assemble({**self.base, "AX_G_STT_PROVIDER": "openai"})
        self.assertEqual(ready["stt"], "configured")
        self.assertEqual(response.json()["text"], "와파린 용량")  # type: ignore[union-attr]
        self.assertEqual(str(seen[0].url), "https://api.openai.com/v1/audio/transcriptions")
        self.assertEqual(seen[0].headers["Authorization"], "Bearer sk-ai-key")
        self.assertIn(b"gpt-4o-transcribe", seen[0].content)

    def test_local_whisper_never_receives_the_openai_key(self) -> None:
        ready, response, seen = self.assemble({
            **self.base, "AX_G_STT_PROVIDER": "openai_compatible", "AX_G_STT_URL": "http://gpu-host:8000/v1",
            "AX_G_STT_MODEL": "whisper-large-v3-turbo", "AX_G_STT_REQUIRE_LOCAL": "true",
        })
        self.assertEqual(ready["stt"], "configured")
        self.assertEqual(response.json()["provider"], "openai_compatible")  # type: ignore[union-attr]
        self.assertEqual(str(seen[0].url), "http://gpu-host:8000/v1/audio/transcriptions")
        self.assertEqual(seen[0].headers["Authorization"], "Bearer EMPTY")
        self.assertIn(b"whisper-large-v3-turbo", seen[0].content)


if __name__ == "__main__":
    unittest.main()
