"""외부 시스템과 내부 도메인 사이의 경계(어댑터 패키지).

설계상 위치: 어댑터 계층의 패키지 진입점. 서비스 계층이 정의한 포트(``services.ports``)를 외부 시스템(Bridge EMR,
AI Provider, Redis, SQLite 참조 DB, OCR, OpenTelemetry)에 맞춰 구현하는 모듈들을 묶는다.

역할: 자주 쓰는 ``RawEmrPayloadMapper``(Bridge 원문 EMR → 비식별 문맥)와 Provider 호출 타입
(``ProviderClient``, ``PydanticAIProviderClient``, ``OpenAIRequest``, ``OpenAIProviderError``)을 다시 내보낸다.
처음 접근할 때 불러온다(PEP 562): 일반 사용자 프로필이 ``adapters.ncp_ocr``만 써도 EMR 변환기가 import되지 않게 한다(R-N18).
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "RawEmrPayloadMapper": ".main_bridge",
    "OpenAIProviderError": ".openai",
    "OpenAIRequest": ".openai",
    "ProviderClient": ".openai",
    "PydanticAIProviderClient": ".openai",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(_EXPORTS[name], __name__), name)
