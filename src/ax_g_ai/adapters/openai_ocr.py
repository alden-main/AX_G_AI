"""OpenAI 비전 모델 OCR 클라이언트(``services.ports.OcrClient`` 구현, D-30).

설계상 위치: 어댑터 계층의 OCR 경계. ``AX_G_OCR_PROVIDER=openai``일 때 ``runtime``이 만들어 일반 사용자 처방전 분석
(``consumer_api``)에 넘긴다.

역할: 이미지 하나를 Chat Completions(이미지 입력)로 보내 보이는 글자를 그대로 옮겨 적게 하고 그 글자를 돌려준다.
Responses API가 아니라 Chat Completions를 쓰는 이유는 같은 호출이 OpenAI 호환 비전 엔진(vLLM·SGLang)에서도 동작하기
때문이다(엔진 비고정). 대화는 저장하지 않게(``store=False``) 요청한다. 재시도하지 않는다(업로드 1건 = 외부 호출 1건).
모델이 숫자를 교정·추측할 수 있으므로 결과는 신뢰 원본이 아니다. 약 코드는 DUR 표와 결정적으로 대조한 뒤에만 쓴다(R-F36).
이미지·텍스트·키는 로그와 예외 메시지에 넣지 않는다(토큰 수만 기록).
"""

from __future__ import annotations

import base64
import logging

import httpx
import openai

from ax_g_ai.errors import OcrFailedError
from ax_g_ai.services.ports import ImageFormat

logger = logging.getLogger("uvicorn.error")

DEFAULT_OCR_MODEL = "gpt-5-mini"
TRANSCRIBE_INSTRUCTIONS = (
    "You are an OCR engine for Korean medical documents (prescriptions, medical certificates). "
    "Transcribe every piece of text visible in the image exactly as printed, line by line, in reading order. "
    "Copy digits and codes character by character. Never correct, complete, normalize or guess characters; "
    "if a character is unreadable, write '?' in its place. Do not translate, summarize, explain or add anything. "
    "Output only the transcribed text. If the image contains no text, output nothing."
)
_MEDIA_TYPES: dict[str, str] = {"jpg": "image/jpeg", "png": "image/png"}


class OpenAIOcrClient:
    """OpenAI(또는 OpenAI 호환) 비전 모델로 글자를 읽는 클라이언트. ``aclose``로 연결을 닫는다."""

    def __init__(
        self, api_key: str, model: str = DEFAULT_OCR_MODEL, *, base_url: str | None = None, timeout_seconds: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """클라이언트를 만든다.

        입력:
            api_key: Bearer 키(``AX_G_OCR_SECRET`` 또는 ``OPENAI_API_KEY``).
            model: 비전 입력을 받는 모델 이름.
            base_url: API 기준 주소. ``None``이면 OpenAI 기본 주소.
            timeout_seconds: 요청 제한 시간(초).
            transport: 테스트용 전송 계층(``httpx.MockTransport``).
        """
        self._model = model
        self._client = openai.AsyncOpenAI(
            api_key=api_key, base_url=base_url, timeout=timeout_seconds, max_retries=0,
            http_client=httpx.AsyncClient(transport=transport, timeout=timeout_seconds) if transport is not None else None,
        )

    async def extract_text(self, image: bytes, image_format: ImageFormat) -> str:
        """이미지의 글자를 읽는다.

        출력: 옮겨 적은 글자(앞뒤 공백 제거). 글자가 없으면 빈 문자열.
        예외: ``OcrFailedError`` — 시간 초과·연결 실패·HTTP 오류·잘린 응답·거부·응답 형식 오류.
        """
        data_url = f"data:{_MEDIA_TYPES[image_format]};base64,{base64.b64encode(image).decode('ascii')}"
        try:
            response = await self._client.chat.completions.create(
                model=self._model, store=False,
                messages=[
                    {"role": "system", "content": TRANSCRIBE_INSTRUCTIONS},
                    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url, "detail": "high"}}]},
                ],
            )
        except openai.APITimeoutError as error:
            raise OcrFailedError("ocr_timeout") from error
        except openai.APIConnectionError as error:
            raise OcrFailedError("ocr_connection_failed") from error
        except openai.APIStatusError as error:
            raise OcrFailedError(f"ocr_http_{error.status_code}") from error
        except (openai.APIResponseValidationError, ValueError) as error:
            raise OcrFailedError("ocr_invalid_response") from error
        return _text(response)

    async def aclose(self) -> None:
        """연결을 닫는다."""
        await self._client.close()


def _text(response: object) -> str:
    """응답에서 옮겨 적은 글자를 꺼낸다(잘렸거나 거부했거나 형식이 다르면 ``OcrFailedError``)."""
    choices = getattr(response, "choices", None)
    if not choices:
        raise OcrFailedError("ocr_invalid_response")
    choice = choices[0]
    message = getattr(choice, "message", None)
    if message is not None and getattr(message, "refusal", None):
        raise OcrFailedError("ocr_refused")
    if choice.finish_reason != "stop":
        raise OcrFailedError("ocr_incomplete")
    usage = getattr(response, "usage", None)
    if usage is not None:
        logger.info("ocr_usage provider=openai input_tokens=%s output_tokens=%s", usage.prompt_tokens, usage.completion_tokens)
    content = getattr(message, "content", None)
    if content is not None and not isinstance(content, str):
        raise OcrFailedError("ocr_invalid_response")
    return (content or "").strip()
