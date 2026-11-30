"""R-F37: NCP CLOVA OCR 어댑터의 요청 형식과 실패 분류(실제 외부 호출 없음, ``httpx.MockTransport``)."""

from __future__ import annotations

import asyncio
import base64
import json
import unittest

import httpx

from ax_g_ai.adapters.ncp_ocr import NcpClovaOcrClient
from ax_g_ai.errors import OcrFailedError

URL = "https://ocr.example/custom/v1/1/abc/general"


def client(handler) -> NcpClovaOcrClient:
    return NcpClovaOcrClient(URL, "ocr-secret", timeout_seconds=5, transport=httpx.MockTransport(handler))


def run(ocr: NcpClovaOcrClient, image: bytes = b"\x89PNG-data", image_format: str = "png") -> str:
    async def go() -> str:
        try:
            return await ocr.extract_text(image, image_format)  # type: ignore[arg-type]
        finally:
            await ocr.aclose()
    return asyncio.run(go())


class NcpClovaOcrClientTest(unittest.TestCase):
    def test_sends_a_v2_general_request_and_joins_the_recognized_fields(self) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json={"images": [{"inferResult": "SUCCESS", "fields": [
                {"inferText": "E119"}, {"inferText": "645301200"}, {"inferText": ""}, {"other": 1},
            ]}]})

        self.assertEqual(run(client(handler)), "E119 645301200")
        request = seen[0]
        self.assertEqual(str(request.url), URL)
        self.assertEqual(request.headers["X-OCR-SECRET"], "ocr-secret")
        body = json.loads(request.content)
        self.assertEqual((body["version"], body["lang"]), ("V2", "ko"))
        self.assertEqual(body["images"][0]["format"], "png")
        self.assertEqual(base64.b64decode(body["images"][0]["data"]), b"\x89PNG-data")
        self.assertTrue(body["requestId"] and isinstance(body["timestamp"], int))

    def test_no_fields_is_empty_text(self) -> None:
        self.assertEqual(run(client(lambda request: httpx.Response(200, json={"images": [{"inferResult": "SUCCESS", "fields": []}]}))), "")

    def test_failures_are_classified_without_secrets_or_content(self) -> None:
        cases = {
            "ocr_http_401": lambda request: httpx.Response(401, json={"message": "ocr-secret invalid"}),
            "ocr_infer_failed": lambda request: httpx.Response(200, json={"images": [{"inferResult": "FAILURE", "message": "x"}]}),
            "ocr_invalid_response": lambda request: httpx.Response(200, json={"images": []}),
        }
        for reason, handler in cases.items():
            with self.subTest(reason=reason), self.assertRaises(OcrFailedError) as raised:
                run(client(handler))
            self.assertEqual(str(raised.exception), reason)
        with self.assertRaises(OcrFailedError) as raised:
            run(client(lambda request: httpx.Response(200, content=b"not json")))
        self.assertEqual(str(raised.exception), "ocr_invalid_response")

    def test_timeouts_and_connection_errors_are_not_retried(self) -> None:
        calls: list[int] = []

        def timeout(request: httpx.Request) -> httpx.Response:
            calls.append(1)
            raise httpx.ReadTimeout("slow", request=request)

        with self.assertRaises(OcrFailedError) as raised:
            run(client(timeout))
        self.assertEqual((str(raised.exception), len(calls)), ("ocr_timeout", 1))

        def refused(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused", request=request)

        with self.assertRaises(OcrFailedError) as raised:
            run(client(refused))
        self.assertEqual(str(raised.exception), "ocr_connection_failed")


if __name__ == "__main__":
    unittest.main()
