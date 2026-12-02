"""서비스 계층이 정의하고 어댑터가 구현하는 외부 경계(port).

설계상 위치: 서비스 계층과 어댑터 계층 사이의 경계. 임상 채팅 서비스와 EMR 매퍼가 이 타입에 의존하고,
어댑터 모듈이 이를 구현한다.

역할:
- ``ProviderClient``: ``adapters.openai``의 Pydantic AI 기반 Client가 구현한다(Responses·Chat Completions).
  서비스는 이 모듈에만 의존하므로 Provider SDK를 바꿔도 서비스 코드는 바뀌지 않는다.
- ``ReferenceLookup``: ``adapters.sqlite_reference_lookup``의 SQLite 참조 DB(약품·상병명)가 구현한다.
- ``OcrClient``: ``adapters.ncp_ocr``의 NCP CLOVA OCR 클라이언트가 구현한다(일반 사용자 처방전 분석, D-30).
- ``SpeechToTextClient``: ``adapters.openai_stt``가 구현한다(OpenAI 전사 API 또는 같은 형식의 로컬 Whisper 서버, 의료진 음성 질의, D-36).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal, Protocol, TypeVar

from pydantic import BaseModel

OutputT = TypeVar("OutputT", bound=BaseModel)


class OpenAIProviderError(RuntimeError):
    """안전하게 분류된 Provider 호출 또는 응답 검증 실패.

    역할: Provider SDK·프레임워크 오류를 대신하는 공통 예외. 메시지는 로그에 남겨도 되는 분류 문자열만 담는다.
    """


class ProviderOutputError(OpenAIProviderError):
    """호출은 끝났지만 답이 비었거나 잘렸거나 요청한 구조와 맞지 않는 경우.

    역할: 전송 실패와 구분되는 출력 오류(``OpenAIProviderError``의 하위 분류).
    """


class ProviderThinkingExhaustedError(ProviderOutputError):
    """사고(추론)만으로 출력 토큰 한도를 다 써 답을 하나도 만들지 못한 경우(어댑터가 사고 없이 한 번 다시 요청한다)."""


@dataclass(frozen=True)
class OpenAIRequest:
    """Provider에 전달할 고정 지시와 비식별 입력.

    역할: Provider 호출 하나의 입력 단위. ``operation``(예: ``clinical_recommendation``)과 ``prompt_version``은 추적 span의 이름·메타데이터로
    남아 어느 작업·어느 프롬프트 판이 답을 만들었는지 구분한다. 둘 다 환자 데이터를 담지 않는다.
    """

    instructions: str
    input: str
    operation: str = "provider_call"
    prompt_version: str | None = None


@dataclass(frozen=True)
class ProviderAnswer:
    """검증된 모델 텍스트 응답.

    역할: ``ProviderClient.respond``의 결과. 어댑터가 비어 있지 않음을 확인한 답을 담는다.
    """

    answer: str


class ProviderClient(Protocol):
    """서비스 계층이 의존하는 AI Provider 호출 경계.

    역할: 텍스트 답(``respond``), 구조화 출력(``respond_structured``), 스트림(``stream``) 세 가지 호출을 정의한다.
    구현은 ``adapters.openai.PydanticAIProviderClient``다.
    """

    async def respond(self, request: OpenAIRequest) -> ProviderAnswer: ...

    async def respond_structured(self, request: OpenAIRequest, output_type: type[OutputT]) -> OutputT:
        """``output_type``의 JSON Schema로 구조화 출력을 요청하고 그 모델로 검증해 돌려준다."""
        ...

    def stream(self, request: OpenAIRequest) -> AsyncIterator[str]: ...


@dataclass(frozen=True)
class MedicineReference:
    """참조 DB의 약품 한 건(처방 보강용).

    역할: ``ReferenceLookup.medicine``의 결과. EMR 매퍼가 처방의 약품명·효능·주의사항을 보강하는 데 쓴다.
    """

    name_ko: str
    efficacy: str | None
    precautions: str | None


class ReferenceLookup(Protocol):
    """선택 기능인 참조 데이터(약품 효능·주의사항, 상병명) 조회 경계.

    역할: 구현은 읽기 전용이며 환자 데이터를 쓰지 않고, 조회 실패는 예외 대신 빈 결과(``None``·``[]``)로 돌려준다.
    """

    def medicine(self, code: object) -> MedicineReference | None:
        """보험 약품코드 하나에 정확히 대응하는 약품. 없거나 여러 건이면 ``None``."""
        ...

    def disease(self, code: object) -> str | None:
        """상병 코드의 한글명."""
        ...

    def search_question(self, question: str) -> list[dict[str, str]]:
        """질문에 이름이 직접 나온 상병·약품의 참조 항목(개수 제한, 출처 메타데이터 포함)."""
        ...


ImageFormat = Literal["jpg", "png"]


class OcrClient(Protocol):
    """이미지 → 텍스트 변환 경계(D-30).

    역할: 구현은 이미지를 저장하거나 로그에 남기지 않는다. 호출·응답 실패는 ``errors.OcrFailedError``(분류 문자열만)로 알리고,
    글자가 없으면 빈 문자열을 돌려준다.
    """

    async def extract_text(self, image: bytes, image_format: ImageFormat) -> str: ...

    async def aclose(self) -> None: ...


AudioFormat = Literal["webm", "ogg", "wav", "mp3", "m4a", "mp4", "flac"]


@dataclass(frozen=True)
class SpeechText:
    """STT 엔진이 돌려준 전사 결과(정리·비식별화 전). 이 프로세스 밖으로 내보내지 않는다."""

    text: str
    language: str | None


class SpeechToTextClient(Protocol):
    """음성 → 텍스트 변환 경계(D-36).

    역할: 구현은 음성을 저장하거나 로그에 남기지 않는다. 호출·응답 실패는 ``errors.SttFailedError``(분류 문자열만)로 알리고,
    말이 없으면 빈 문자열을 돌려준다. ``provider``·``model``은 응답과 로그에 남기는 엔진 이름이다.
    """

    @property
    def provider(self) -> str: ...

    @property
    def model(self) -> str: ...

    async def transcribe(self, audio: bytes, audio_format: AudioFormat, *, language: str | None, prompt: str | None) -> SpeechText: ...

    async def aclose(self) -> None: ...
