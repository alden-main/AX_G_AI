"""R-F41·R-F44·R-N19: OpenAI·로컬 Whisper 전사 어댑터의 요청 형식과 실패 분류(실제 외부 호출 없음, ``httpx.MockTransport``)."""

from __future__ import annotations

import asyncio
import unittest

import httpx

from ax_g_ai.adapters.openai_stt import OpenAISpeechToTextClient
from ax_g_ai.errors import SttFailedError
from ax_g_ai.services.ports import SpeechText

AUDIO = b"\x1a\x45\xdf\xa3-webm-audio"


def client(handler, **kwargs) -> OpenAISpeechToTextClient:
    options = {"timeout_seconds": 5, **kwargs}
    return OpenAISpeechToTextClient(options.pop("api_key", "sk-stt-key"), options.pop("model", "gpt-4o-transcribe"),
                                    transport=httpx.MockTransport(handler), **options)


def run(stt: OpenAISpeechToTextClient, *, language: str | None = "ko", prompt: str | None = "의료진의 임상 질문입니다.") -> SpeechText:
    async def go() -> SpeechText:
        try:
            return await stt.transcribe(AUDIO, "webm", language=language, prompt=prompt)
        finally:
            await stt.aclose()
    return asyncio.run(go())


def form_fields(request: httpx.Request) -> dict[str, str]:
    """multipart 본문에서 텍스트 필드만 꺼낸다(파일 필드는 이름·확장자 확인용으로 ``file`` 키에 헤더를 둔다)."""
    boundary = request.headers["Content-Type"].split("boundary=")[1].encode()
    fields: dict[str, str] = {}
    for part in request.content.split(b"--" + boundary):
        header, _, body = part.partition(b"\r\n\r\n")
        if b'name="' not in header:
            continue
        name = header.split(b'name="')[1].split(b'"')[0].decode()
        fields[name] = header.decode("utf-8", "replace") if name == "file" else body.rstrip(b"\r\n").decode()
    return fields


class OpenAISpeechToTextClientTest(unittest.TestCase):
    def test_sends_one_transcription_request_with_model_language_and_prompt(self) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json={"text": "  메트포르민 용량 확인해 줘  "})

        result = run(client(handler))

        self.assertEqual(result, SpeechText("메트포르민 용량 확인해 줘", "ko"))
        self.assertEqual(len(seen), 1)
        request = seen[0]
        self.assertEqual(str(request.url), "https://api.openai.com/v1/audio/transcriptions")
        self.assertEqual(request.headers["Authorization"], "Bearer sk-stt-key")
        fields = form_fields(request)
        self.assertEqual((fields["model"], fields["language"], fields["response_format"]), ("gpt-4o-transcribe", "ko", "json"))
        self.assertEqual(fields["prompt"], "의료진의 임상 질문입니다.")
        self.assertIn('filename="audio.webm"', fields["file"])
        self.assertIn("audio/webm", fields["file"])

    def test_local_whisper_uses_the_same_request_at_its_own_base_url(self) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json={"text": "메트포르민 용량 확인해 줘"})

        openai_result = run(client(handler))
        local = client(handler, api_key="EMPTY", model="whisper-large-v3-turbo", base_url="http://gpu-host:8000/v1",
                       provider="openai_compatible")
        self.assertEqual((local.provider, local.model), ("openai_compatible", "whisper-large-v3-turbo"))
        local_result = run(local)

        self.assertEqual(local_result, openai_result)
        self.assertEqual(str(seen[1].url), "http://gpu-host:8000/v1/audio/transcriptions")
        self.assertEqual(seen[1].headers["Authorization"], "Bearer EMPTY")
        self.assertEqual(form_fields(seen[1])["model"], "whisper-large-v3-turbo")

    def test_omits_language_and_prompt_when_not_given(self) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json={"text": ""})

        self.assertEqual(run(client(handler), language=None, prompt=None), SpeechText("", None))
        fields = form_fields(seen[0])
        self.assertNotIn("language", fields)
        self.assertNotIn("prompt", fields)

    def test_failures_are_classified_without_retry_or_leaking_content(self) -> None:
        def raises(error: Exception):
            def handler(request: httpx.Request) -> httpx.Response:
                raise error
            return handler

        cases = {
            "stt_timeout": raises(httpx.ReadTimeout("slow")),
            "stt_connection_failed": raises(httpx.ConnectError("refused")),
            "stt_http_500": lambda request: httpx.Response(500, json={"error": {"message": "전사문 원문이 담긴 오류"}}),
            "stt_http_401": lambda request: httpx.Response(401, json={"error": {"message": "bad key"}}),
            "stt_invalid_response": lambda request: httpx.Response(200, json={"segments": []}),
        }
        for reason, handler in cases.items():
            calls: list[int] = []

            def counted(request: httpx.Request, handler=handler, calls=calls) -> httpx.Response:
                calls.append(1)
                return handler(request)

            with self.subTest(reason=reason):
                with self.assertRaises(SttFailedError) as caught:
                    run(client(counted))
                self.assertEqual(str(caught.exception), reason)
                self.assertEqual(len(calls), 1)  # 재시도하지 않는다


if __name__ == "__main__":
    unittest.main()
