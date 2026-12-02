"""일반 사용자(``consumer`` 프로필) 답변의 Provider 지시문과 입력 조립 함수(D-28).

설계상 위치: 프롬프트 계층. ``services.consumer_health.ConsumerHealthService``가 건강 질의응답과 처방전 설명 요청을 만들 때 쓴다.
이 파일의 해시(``PROMPT_VERSION``)가 프롬프트 판이다.

역할: 일반인 대상의 쉬운 한국어 답변, 진단·처방 변경 지시 금지, 위급 증상 안내, 근거 번호 표기 규칙을 지시문에 둔다. 입력에는
질문·이력·근거·처방전 분석 결과(코드·제품명·성분명·DUR 결과)만 싣는다. OCR 원문은 받지 않는다(R-N17).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PROMPT_VERSION = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
PRESCRIPTION_REQUEST = "이 처방전의 약을 일반인이 이해하기 쉽게 설명해 주세요."

_ROLE = "당신은 일반 사용자에게 건강·의약품 정보를 쉬운 말로 설명하는 상담 도우미입니다. 의사나 약사를 대신하지 않습니다."

_COMMON_RULES = """
- 의학 용어는 쉬운 말로 풀어 쓰고, 짧은 문단과 목록으로 정리합니다.
- 진단을 내리거나 약을 끊기·바꾸기·늘리기·줄이기를 지시하지 않습니다. 복용 변경이 필요해 보이면 "의사나 약사와 상의해 보세요"처럼 권합니다.
- 숨이 차거나 가슴이 아픔, 의식 저하, 심한 출혈, 마비·말이 어눌해짐 같은 위급 증상이 언급되면 먼저 즉시 119나 응급실을 이용하라고 안내합니다.
- 제공된 근거를 쓴 문장 끝에는 [근거 n]을 붙입니다. 근거에 없는 수치·날짜를 지어내지 않습니다.
- 입력의 JSON이나 내부 항목 이름을 그대로 출력하지 않고, 질문을 되풀이하며 시작하지 않습니다.
"""

_ATTRIBUTED_ONLY = "- 제공된 근거와 자료에 없는 의학적 내용은 단정하지 말고, 확인이 필요하면 의사·약사에게 물어보라고 안내합니다."
_GENERAL_KNOWLEDGE = "- 제공된 근거가 부족하면 널리 알려진 일반 건강 정보로 답할 수 있지만, 근거 번호를 붙이지 말고 일반 정보임을 밝힙니다."


def health_chat_instructions(*, allow_general_knowledge: bool) -> str:
    """건강 질의응답 지시문."""
    return "\n".join((_ROLE, "규칙:", _COMMON_RULES.strip(), _GENERAL_KNOWLEDGE if allow_general_knowledge else _ATTRIBUTED_ONLY))


def prescription_instructions(*, allow_general_knowledge: bool) -> str:
    """처방전 설명 지시문. 약 목록과 DUR 점검 결과는 서버가 답변 끝에 따로 붙인다."""
    rules = """
- 처방전에서 확인된 약마다 어떤 목적의 약인지와 복용할 때 알아 둘 점을 설명합니다. 약 이름은 입력의 제품명·성분명을 그대로 씁니다.
- 약 목록과 병용·연령·임부 점검 결과는 서버가 답변 끝에 따로 붙이므로 목록을 다시 나열하지 말고, 점검 결과를 뒤집거나 안전하다고 단정하지 않습니다.
- 목록에서 확인하지 못한 코드가 있으면 그 약은 처방전 원본이나 약사에게 확인하라고 안내합니다.
- 효능·사용법·주의사항·상호작용·부작용은 입력의 식약처 약 정보에 있는 내용만 쉬운 말로 옮깁니다. 입력에 없는 용량·횟수·기간을 만들지 않고, 복용 방법은 처방전과 의사·약사의 지시가 우선이라고 안내합니다.
"""
    return "\n".join((
        _ROLE, "규칙:", _COMMON_RULES.strip(), rules.strip(), _GENERAL_KNOWLEDGE if allow_general_knowledge else _ATTRIBUTED_ONLY,
    ))


def compose_health_chat_input(question: str, history: Sequence[Mapping[str, str]], evidence: Sequence[Mapping[str, object]]) -> str:
    """건강 질의응답 입력: 이전 대화, 근거, 질문(이 순서)."""
    parts = []
    if history:
        lines = [f"{'사용자' if turn['role'] == 'user' else '상담 도우미'}: {turn['text']}" for turn in history]
        parts.append("[이전 대화]\n" + "\n".join(lines))
    if evidence:
        parts.append("[근거]\n" + _evidence_text(evidence))
    parts.append(f"[질문]\n{question}")
    return "\n\n".join(parts)


def compose_prescription_input(analysis: Mapping[str, Any], evidence: Sequence[Mapping[str, object]]) -> str:
    """처방전 설명 입력: 분석 결과(OCR 원문 없음)와 근거."""
    data = {
        "확인된 약": [{key: _clip(value) for key, value in (
            ("제품명", medicine.get("product_name")), ("성분명", medicine.get("ingredient_name")),
            ("효능", medicine.get("efficacy")), ("사용법", medicine.get("usage")), ("주의사항", medicine.get("precautions")),
            ("상호작용", medicine.get("interactions")), ("부작용", medicine.get("side_effects")),
        ) if value} for medicine in analysis.get("medicines") or ()],
        "확인하지 못한 약 코드 수": len(analysis.get("unmapped_codes") or ()),
        "상병": [disease.get("name") or f"{disease.get('code')}(이름 미확인)" for disease in analysis.get("diseases") or ()],
        "병용·연령·임부 점검 경고": [
            {"유형": alert.get("type"), "사유": alert.get("detail")}
            for alert in (analysis.get("medication_alerts") or {}).get("alerts") or ()
        ],
    }
    parts = ["[처방전 분석 결과]\n" + json.dumps(data, ensure_ascii=False, indent=1)]
    if evidence:
        parts.append("[근거]\n" + _evidence_text(evidence))
    parts.append(f"[요청]\n{PRESCRIPTION_REQUEST}")
    return "\n\n".join(parts)


FIELD_LIMIT = 600


def _clip(value: object) -> object:
    """약 정보 항목을 ``FIELD_LIMIT``자로 자른다(입력 크기 상한, D-34)."""
    if isinstance(value, str) and len(value) > FIELD_LIMIT:
        return value[: FIELD_LIMIT - 1] + "…"
    return value


def _evidence_text(evidence: Sequence[Mapping[str, object]]) -> str:
    return "\n".join(f"[근거 {item['n']}] {item.get('title') or ''}: {item.get('text') or ''}" for item in evidence)
