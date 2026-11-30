"""NCP CLOVA OCR(General, V2) 클라이언트(``services.ports.OcrClient`` 구현, D-30).

설계상 위치: 어댑터 계층의 OCR 경계. ``AX_G_OCR_PROVIDER=ncp_clova``일 때 ``runtime``이 만들어 일반 사용자 처방전 분석
(``consumer_api``)에 넘긴다.

역할: 이미지 하나를 base64로 실어 V2 General API에 보내고 ``images[0].fields[].inferText``를 공백으로 이어 텍스트로 돌려준다.
요청 형식은 예전 ai_health(``app/services/vision/parser.py``)와 같다. 재시도하지 않는다(업로드 1건 = 외부 호출 1건, 과금 단위).
이미지·텍스트·비밀값은 로그와 예외 메시지에 넣지 않는다. 이 어댑터를 켜면 처방전 이미지가 외부로 나가므로 승인 대상이다.
"""

from __future__ import annotations

import base64
import time
import uuid
from collections.abc import Mapping

import httpx

from ax_g_ai.errors import OcrFailedError
from ax_g_ai.services.ports import ImageFormat


class NcpClovaOcrClient:
    """CLOVA OCR General API 클라이언트. 연결 풀을 재사용하며 ``aclose``로 닫는다."""

    def __init__(self, url: str, secret: str, *, timeout_seconds: float = 30.0, transport: httpx.AsyncBaseTransport | None = None) -> None:
        """클라이언트를 만든다.

        입력:
            url: APIGW Invoke URL(``…/general``).
            secret: ``X-OCR-SECRET`` 값.
            timeout_seconds: 요청 제한 시간(초).
            transport: 테스트용 전송 계층(``httpx.MockTransport``).
        """
        self._url = url
        self._client = httpx.AsyncClient(
            timeout=timeout_seconds, transport=transport, headers={"X-OCR-SECRET": secret, "Content-Type": "application/json"},
        )

    async def extract_text(self, image: bytes, image_format: ImageFormat) -> str:
        """이미지의 글자를 읽는다.

        출력: 인식한 글자(필드마다 공백으로 연결). 글자가 없으면 빈 문자열.
        예외: ``OcrFailedError`` — 시간 초과·연결 실패·HTTP 오류·``inferResult`` 실패·응답 형식 오류.
        """
        payload = {
            "version": "V2", "requestId": str(uuid.uuid4()), "timestamp": int(time.time() * 1000), "lang": "ko",
            "images": [{"format": image_format, "name": "prescription", "data": base64.b64encode(image).decode("ascii")}],
        }
        try:
            response = await self._client.post(self._url, json=payload)
        except httpx.TimeoutException as error:
            raise OcrFailedError("ocr_timeout") from error
        except httpx.HTTPError as error:
            raise OcrFailedError("ocr_connection_failed") from error
        if response.status_code != 200:
            raise OcrFailedError(f"ocr_http_{response.status_code}")
        try:
            body = response.json()
        except ValueError as error:
            raise OcrFailedError("ocr_invalid_response") from error
        return _text(body)

    async def aclose(self) -> None:
        """연결 풀을 닫는다."""
        await self._client.aclose()


def _text(body: object) -> str:
    """응답 본문에서 인식한 글자를 꺼낸다(형식이 다르면 ``OcrFailedError``)."""
    images = body.get("images") if isinstance(body, Mapping) else None
    if not isinstance(images, list) or not images or not isinstance(images[0], Mapping):
        raise OcrFailedError("ocr_invalid_response")
    image = images[0]
    result = image.get("inferResult")
    if result is not None and result != "SUCCESS":
        raise OcrFailedError("ocr_infer_failed")
    fields = image.get("fields") or []
    if not isinstance(fields, list):
        raise OcrFailedError("ocr_invalid_response")
    texts = [field.get("inferText") for field in fields if isinstance(field, Mapping)]
    return " ".join(text for text in texts if isinstance(text, str) and text)
