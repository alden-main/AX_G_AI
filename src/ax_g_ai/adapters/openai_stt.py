"""OpenAI 전사 API STT 클라이언트(``services.ports.SpeechToTextClient`` 구현, D-36).

설계상 위치: 어댑터 계층의 STT 경계. ``AX_G_STT_PROVIDER``가 ``openai`` 또는 ``openai_compatible``일 때 ``runtime``이 만들어
임상 API의 음성 질의 전사(``services.speech``)에 넘긴다.

역할: 음성 하나를 ``/audio/transcriptions``로 보내 전사문을 돌려준다. ``openai``는 OpenAI, ``openai_compatible``은 같은 API
형식을 내는 로컬 Whisper 서버(별도 GPU 서버, ``base_url``)다. 엔진만 바뀌고 요청·응답 처리는 같다.
재시도하지 않는다(녹음 1건 = 외부 호출 1건). 응답의 ``text``만 읽고, 언어는 요청한 값을 돌려준다(응답 형식 ``json``에는
감지 언어가 없다). 음성·전사문·키는 로그와 예외 메시지에 넣지 않는다.
"""

from __future__ import annotations

from typing import Any

import httpx
import openai

from ax_g_ai.errors import SttFailedError
from ax_g_ai.services.ports import AudioFormat, SpeechText

DEFAULT_STT_MODEL = "gpt-4o-transcribe"
_MEDIA_TYPES: dict[str, str] = {
    "webm": "audio/webm", "ogg": "audio/ogg", "wav": "audio/wav", "mp3": "audio/mpeg",
    "m4a": "audio/mp4", "mp4": "audio/mp4", "flac": "audio/flac",
}


class OpenAISpeechToTextClient:
    """OpenAI(또는 OpenAI 호환 로컬 Whisper) 전사 클라이언트. ``aclose``로 연결을 닫는다."""

    def __init__(
        self, api_key: str, model: str = DEFAULT_STT_MODEL, *, base_url: str | None = None, timeout_seconds: float = 30.0,
        provider: str = "openai", transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """클라이언트를 만든다.

        입력:
            api_key: Bearer 키. 인증 없는 로컬 서버는 아무 값(``EMPTY``)이나 쓴다.
            model: 전사 모델 이름(로컬 서버는 서버가 띄운 모델 이름).
            base_url: API 기준 주소. ``None``이면 OpenAI 기본 주소.
            timeout_seconds: 요청 제한 시간(초).
            provider: 응답·로그에 남길 엔진 이름(``openai``·``openai_compatible``).
            transport: 테스트용 전송 계층(``httpx.MockTransport``).
        """
        self._model = model
        self._provider = provider
        self._client = openai.AsyncOpenAI(
            api_key=api_key, base_url=base_url, timeout=timeout_seconds, max_retries=0,
            http_client=httpx.AsyncClient(transport=transport, timeout=timeout_seconds) if transport is not None else None,
        )

    @property
    def provider(self) -> str:
        return self._provider

    @property
    def model(self) -> str:
        return self._model

    async def transcribe(self, audio: bytes, audio_format: AudioFormat, *, language: str | None, prompt: str | None) -> SpeechText:
        """음성을 전사한다.

        출력: 전사문(앞뒤 공백 제거)과 요청한 언어. 말이 없으면 빈 문자열.
        예외: ``SttFailedError`` — 시간 초과·연결 실패·HTTP 오류·응답 형식 오류.
        """
        request: dict[str, Any] = {
            "model": self._model, "file": (f"audio.{audio_format}", audio, _MEDIA_TYPES[audio_format]), "response_format": "json",
        }
        if language:
            request["language"] = language
        if prompt:
            request["prompt"] = prompt
        try:
            response = await self._client.audio.transcriptions.create(**request)
        except openai.APITimeoutError as error:
            raise SttFailedError("stt_timeout") from error
        except openai.APIConnectionError as error:
            raise SttFailedError("stt_connection_failed") from error
        except openai.APIStatusError as error:
            raise SttFailedError(f"stt_http_{error.status_code}") from error
        except (openai.APIResponseValidationError, ValueError) as error:
            raise SttFailedError("stt_invalid_response") from error
        text = getattr(response, "text", None)
        if not isinstance(text, str):
            raise SttFailedError("stt_invalid_response")
        return SpeechText(text.strip(), language)

    async def aclose(self) -> None:
        """연결을 닫는다."""
        await self._client.close()
