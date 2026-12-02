"""R-F37: OpenAI 비전 OCR 어댑터의 요청 형식과 실패 분류(실제 외부 호출 없음, ``httpx.MockTransport``)."""

from __future__ import annotations

import asyncio
import base64
import json
import unittest

import httpx

from ax_g_ai.adapters.openai_ocr import TRANSCRIBE_INSTRUCTIONS, OpenAIOcrClient
from ax_g_ai.errors import OcrFailedError

IMAGE = b"\x89PNG-prescription"


def completion(content: str | None = "처방전\nE119\n645301200", *, finish_reason: str = "stop", refusal: str | None = None) -> dict:
    return {
        "id": "chatcmpl-1", "object": "chat.completion", "created": 0, "model": "gpt-5-mini",
        "choices": [{"index": 0, "finish_reason": finish_reason,
                     "message": {"role": "assistant", "content": content, "refusal": refusal}}],
        "usage": {"prompt_tokens": 900, "completion_tokens": 40, "total_tokens": 940},
    }


def client(handler, **kwargs) -> OpenAIOcrClient:
    return OpenAIOcrClient("sk-ocr-key", "gpt-5-mini", timeout_seconds=5, transport=httpx.MockTransport(handler), **kwargs)


def run(ocr: OpenAIOcrClient, image: bytes = IMAGE, image_format: str = "png") -> str:
    async def go() -> str:
        try:
            return await ocr.extract_text(image, image_format)  # type: ignore[arg-type]
        finally:
            await ocr.aclose()
    return asyncio.run(go())


class OpenAIOcrClientTest(unittest.TestCase):
    def test_sends_one_unstored_chat_completion_with_the_image_and_returns_the_text(self) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json=completion("  처방전\nE119\n645301200  "))

        with self.assertLogs("uvicorn.error", level="INFO") as logs:
            self.assertEqual(run(client(handler)), "처방전\nE119\n645301200")
        self.assertEqual(len(seen), 1)
        request = seen[0]
        self.assertEqual(str(request.url), "https://api.openai.com/v1/chat/completions")
        self.assertEqual(request.headers["Authorization"], "Bearer sk-ocr-key")
        body = json.loads(request.content)
        self.assertEqual((body["model"], body["store"]), ("gpt-5-mini", False))
        self.assertEqual(body["messages"][0], {"role": "system", "content": TRANSCRIBE_INSTRUCTIONS})
        image = body["messages"][1]["content"][0]["image_url"]
        self.assertEqual(image["detail"], "high")
        prefix = "data:image/png;base64,"
        self.assertTrue(image["url"].startswith(prefix))
        self.assertEqual(base64.b64decode(image["url"][len(prefix):]), IMAGE)
        # 로그에는 토큰 수만 남고 옮겨 적은 글자·키는 없다.
        self.assertTrue(any("ocr_usage provider=openai input_tokens=900 output_tokens=40" in line for line in logs.output))
        self.assertFalse(any("645301200" in line or "sk-ocr-key" in line for line in logs.output))

    def test_jpeg_media_type_and_custom_base_url(self) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json=completion(None))

        self.assertEqual(run(client(handler, base_url="http://vision:8000/v1"), image_format="jpg"), "")
        self.assertEqual(str(seen[0].url), "http://vision:8000/v1/chat/completions")
        url = json.loads(seen[0].content)["messages"][1]["content"][0]["image_url"]["url"]
        self.assertTrue(url.startswith("data:image/jpeg;base64,"))

    def test_failures_are_classified_without_retry_or_secrets(self) -> None:
        def timeout(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("slow", request=request)

        def refused_connection(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused", request=request)

        cases = [
            (lambda _r: httpx.Response(429, json={"error": {"message": "rate limited"}}), "ocr_http_429"),
            (lambda _r: httpx.Response(500, json={"error": {"message": "boom"}}), "ocr_http_500"),
            (lambda _r: httpx.Response(200, json=completion("E11", finish_reason="length")), "ocr_incomplete"),
            (lambda _r: httpx.Response(200, json=completion(None, refusal="I can't help")), "ocr_refused"),
            (lambda _r: httpx.Response(200, json={"id": "x", "choices": []}), "ocr_invalid_response"),
            (timeout, "ocr_timeout"),
            (refused_connection, "ocr_connection_failed"),
        ]
        for handler, reason in cases:
            calls: list[int] = []

            def counting(request: httpx.Request, handler=handler, calls=calls) -> httpx.Response:
                calls.append(1)
                return handler(request)

            with self.subTest(reason=reason), self.assertRaises(OcrFailedError) as raised:
                run(client(counting))
            self.assertEqual(str(raised.exception), reason)
            self.assertNotIn("sk-ocr-key", str(raised.exception))
            self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
