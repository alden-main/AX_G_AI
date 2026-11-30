"""Pydantic AI 기반 AI Provider 어댑터(``ProviderClient`` 구현).

설계상 위치: 어댑터 계층의 AI Provider 경계. ``adapters.provider.build_provider_client``가 Client를 만들고,
서비스 계층은 ``services.ports.ProviderClient``로만 이 구현에 의존한다.

역할: 서비스 계층은 ``ProviderClient``의 ``respond``·``respond_structured``·``stream``만 사용한다. 요청 조립(Responses API의
``instructions``·Chat Completions의 ``system`` 메시지, JSON Schema 구조화 출력), SSE 파싱, OpenTelemetry
계측은 Pydantic AI가 담당하고, 이 모듈은 응답 완결성 검증과 오류 분류만 맡는다.

환자 문맥은 호출자가 만든 비식별 프롬프트만 전달한다. API Key와 Provider 원문 오류는
이 모듈 밖으로 노출하지 않으며, ``OpenAIProviderError`` 메시지는 로그에 남겨도 되는
분류 문자열만 담는다.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import contextmanager, suppress
from typing import Any

import openai
from pydantic_ai import Agent, InstrumentationSettings, NativeOutput
from pydantic_ai.capabilities import Instrumentation
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError, UnexpectedModelBehavior
from pydantic_ai.messages import ModelResponse
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings

# 포트는 서비스 계층이 정의한다. Client를 만드는 호출자를 위해 여기서 다시 내보낸다.
from ax_g_ai.services.ports import (
    OpenAIProviderError,
    OpenAIRequest,
    OutputT,
    ProviderAnswer,
    ProviderClient,
    ProviderOutputError,
    ProviderThinkingExhaustedError,
)

logger = logging.getLogger("uvicorn.error")

__all__ = [
    "OpenAIProviderError", "OpenAIRequest", "ProviderAnswer", "ProviderClient", "ProviderOutputError", "PydanticAIProviderClient",
]


class PydanticAIProviderClient:
    """Pydantic AI ``Agent``로 ``ProviderClient``를 구현한다.

    역할: Provider별 차이(Responses·Chat Completions, 저장 안 함, 사고 모드)는 ``model``의 설정이 맡는다.
    호출 하나는 모델 요청 하나다: 출력 재시도(``retries=0``)를 하지 않고, ``stop``으로 끝나지 않은
    응답(토큰 한도로 잘림, 실패·중단된 스트림)은 오류로 바꾼다. 작업(``operation``)마다 이름이 같은
    Agent를 두어 추적이 ``invoke_agent <operation>``으로 남는다. ``system_prompt_prefix``가 있으면 모든 지시문 앞에 그 줄을 둔다
    (모델이 정렬 학습한 신원 문장을 지시문 앞에 두라는 모델 카드 권장, 예: L1-30B-A5B).
    """

    def __init__(
        self, model: Model, *, instrumentation: InstrumentationSettings | None = None, system_prompt_prefix: str | None = None,
        operation_settings: Mapping[str, ModelSettings] | None = None, thinking_off_settings: ModelSettings | None = None,
    ) -> None:
        self._model = model
        self._prefix = system_prompt_prefix
        # 작업 이름별 요청 설정(예: 환자 요약은 사고 끄기). 모델 설정 위에 덮어쓴다.
        self._operation_settings = dict(operation_settings or {})
        # 사고만 하다 출력 한도를 다 쓴 요청을 다시 보낼 때 쓰는 사고 끔 설정(자체 모델에서 사고가 켜져 있을 때만).
        self._thinking_off = thinking_off_settings
        self._capabilities = [Instrumentation(settings=instrumentation)] if instrumentation is not None else []
        self._agents: dict[str, Agent[None, Any]] = {}
        self._label = type(model).__name__

    async def respond(self, request: OpenAIRequest) -> ProviderAnswer:
        text = await self._run(request, str)
        if not text.strip():
            raise ProviderOutputError(f"{self._label} returned an empty answer")
        return ProviderAnswer(text.strip())

    async def respond_structured(self, request: OpenAIRequest, output_type: type[OutputT]) -> OutputT:
        # 네이티브 JSON Schema 출력: Responses ``text.format`` / Chat ``response_format``(vLLM guided decoding).
        return await self._run(request, NativeOutput(output_type))

    async def stream(self, request: OpenAIRequest) -> AsyncIterator[str]:
        """텍스트 조각을 도착하는 대로 내보낸다(디바운스가 없어 첫 문장이 바로 보인다).

        역할: 작업별 Agent로 스트림을 열어 비어 있지 않은 조각만 내보내고, 끝난 뒤 종료 사유가 ``stop``인지와 조각이
        하나라도 있었는지 확인한다. SDK·프레임워크 오류는 안전한 분류 오류로 바꾼다.
        입력:
            request: 지시문·입력·작업 이름·프롬프트 판을 담은 요청.
        출력: 텍스트 조각(``str``)을 내보내는 비동기 제너레이터.
        예외:
            ProviderOutputError: 응답이 잘렸거나(``finish_reason``이 ``stop``이 아님) 조각이 하나도 없을 때.
            OpenAIProviderError: 지시문·입력이 비었거나 HTTP·전송 오류가 났을 때.
        """
        # Pydantic AI 스트림은 다 읽기 전에 aclose로 닫으면 멈춘다(실행 lifecycle이 작업 취소를 기다린다). 그래서 전용 작업에서
        # 읽어 큐로 넘기고, 호출자가 닫으면(재요청·연결 끊김) 그 작업을 취소한다. 취소하면 HTTP 연결도 끊겨 생성이 멈춘다.
        override: ModelSettings | None = None
        yielded = False
        while True:
            queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
            reader = asyncio.create_task(self._read_stream(request, queue, override))
            try:
                while True:
                    kind, value = await queue.get()
                    if kind == "delta":
                        yielded = True
                        yield value
                    elif kind == "error":
                        if not yielded and override is None and (override := self._retry_settings(request, value)) is not None:
                            break  # 사고만 하다 한도를 다 썼다: 사고 없이 한 번 더
                        raise value
                    else:
                        if not yielded:
                            raise ProviderOutputError(f"{self._label} returned an empty streaming answer")
                        return
            finally:
                if not reader.done():
                    reader.cancel()
                with suppress(asyncio.CancelledError):
                    await reader

    def _retry_settings(self, request: OpenAIRequest, error: Exception) -> ModelSettings | None:
        """사고 소진 오류이고 그 요청에 사고가 켜져 있었으면 사고 끔 설정을, 아니면 ``None``을 돌려준다(경고 로그)."""
        if not isinstance(error, ProviderThinkingExhaustedError) or self._thinking_off is None:
            return None
        if request.operation in self._operation_settings:  # 이미 사고를 끈 작업
            return None
        logger.warning("provider_thinking_exhausted operation=%s retried_without_thinking=true", request.operation)
        return self._thinking_off

    async def _read_stream(
        self, request: OpenAIRequest, queue: asyncio.Queue[tuple[str, Any]], override: ModelSettings | None = None,
    ) -> None:
        """Pydantic AI 스트림을 이 작업 안에서 끝까지 읽어 ``("delta", 조각)``, ``("error", 분류된 예외)``, ``("end", None)``으로 넘긴다."""
        try:
            with _classified_errors(self._label):
                async with self._agent(request).run_stream(request.input, **self._run_options(request, override)) as result:
                    async for delta in result.stream_text(delta=True, debounce_by=None):
                        if delta:
                            await queue.put(("delta", delta))
                    response = result.response
                    _log_usage(request.operation, result)
            _require_complete(response, self._label)
        except OpenAIProviderError as error:
            await queue.put(("error", error))
        else:
            await queue.put(("end", None))

    async def _run(self, request: OpenAIRequest, output_type: Any) -> Any:
        try:
            return await self._run_once(request, output_type, None)
        except ProviderThinkingExhaustedError as error:
            if (override := self._retry_settings(request, error)) is None:
                raise
            return await self._run_once(request, output_type, override)

    async def _run_once(self, request: OpenAIRequest, output_type: Any, override: ModelSettings | None) -> Any:
        with _classified_errors(self._label):
            result = await self._agent(request).run(
                request.input, output_type=output_type, **self._run_options(request, override),
            )
            _log_usage(request.operation, result)
        _require_complete(result.response, self._label)
        return result.output

    def _agent(self, request: OpenAIRequest) -> Agent[None, Any]:
        agent = self._agents.get(request.operation)
        if agent is None:
            agent = self._agents[request.operation] = Agent(
                self._model, name=request.operation, retries=0, capabilities=self._capabilities,
            )
        return agent

    def _run_options(self, request: OpenAIRequest, override: ModelSettings | None = None) -> dict[str, Any]:
        if not request.instructions.strip() or not request.input.strip():
            raise OpenAIProviderError(f"{self._label} request requires instructions and input")
        metadata = {"operation": request.operation}
        if request.prompt_version:
            metadata["prompt_version"] = request.prompt_version
        instructions = f"{self._prefix}\n{request.instructions}" if self._prefix else request.instructions
        options: dict[str, Any] = {"instructions": instructions, "metadata": metadata}
        if (settings := override or self._operation_settings.get(request.operation)) is not None:
            options["model_settings"] = settings
        return options


def _log_usage(operation: str, result: Any) -> None:
    """Provider가 알려 준 사용량을 작업 이름과 함께 남긴다(본문 없음). 사고 토큰은 Provider가 ``reasoning_tokens``를 줄 때만.

    로그는 부가 기능이므로 사용량을 읽지 못해도 요청을 실패시키지 않는다(스트림 결과는 ``usage()`` 메서드, 일반 결과는 속성).
    """
    try:
        usage = result.usage() if callable(result.usage) else result.usage
        reasoning = (usage.details or {}).get("reasoning_tokens")
        logger.info(
            "provider_usage operation=%s input_tokens=%s output_tokens=%s reasoning_tokens=%s",
            operation, usage.input_tokens, usage.output_tokens, "-" if reasoning is None else reasoning,
        )
    except Exception as error:  # 사용량 기록 실패가 답변을 막으면 안 된다
        logger.debug("provider_usage_unavailable operation=%s error_type=%s", operation, type(error).__name__)


def _require_complete(response: ModelResponse, label: str) -> None:
    if response.finish_reason != "stop":
        raise ProviderOutputError(f"{label} answer was incomplete (finish_reason={response.finish_reason})")


@contextmanager
def _classified_errors(label: str) -> Iterator[None]:
    """SDK·프레임워크 오류(Provider 응답 본문을 담을 수 있음)를 안전한 분류 오류로 바꾼다.

    역할: ``with`` 블록 안의 예외를 분류한다. ``OpenAIProviderError``(하위 클래스 포함)는 그대로 두고, HTTP 오류는 상태
    코드만 남기며, ``UnexpectedModelBehavior``는 ``ProviderOutputError``로, 시간 초과는 별도 메시지로, 그 밖의 예외는
    전송 실패로 바꾼다. 원래 예외는 ``__cause__``로 연결된다.
    입력:
        label: 오류 메시지에 넣을 모델 클래스 이름.
    출력: 컨텍스트 관리자(값을 내보내지 않음).
    예외:
        OpenAIProviderError: 분류된 호출 실패.
        ProviderOutputError: 비었거나 잘못된 응답.
    """
    try:
        yield
    except OpenAIProviderError:
        raise
    except ModelHTTPError as error:
        raise OpenAIProviderError(f"{label} returned a non-success status (status={error.status_code})") from error
    except UnexpectedModelBehavior as error:
        message = str(error).lower()
        if "token limit" in message and "before any response" in message:
            raise ProviderThinkingExhaustedError(f"{label} used the output token limit before answering") from error
        raise ProviderOutputError(f"{label} returned an empty or invalid answer") from error
    except ModelAPIError as error:
        if isinstance(error.__cause__, openai.APITimeoutError):
            raise OpenAIProviderError(f"{label} request timed out") from error
        raise OpenAIProviderError(f"{label} transport failed") from error
    except Exception as error:
        raise OpenAIProviderError(f"{label} transport failed") from error
