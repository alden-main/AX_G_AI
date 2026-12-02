"""출처 있는 공개 약·상병 정보 조회(메모리, 읽기 전용, D-34).

설계상 위치: 서비스 계층. ``drug_info_store.reader``가 활성 데이터셋을 읽어 만들고, 일반 사용자 처방전 분석(``services.prescription``)이 쓴다.
DB·파일 접근 없이 표 행만 받으므로 테스트에서 바로 만들 수 있다.

역할: 9자리 제품코드 → 품목기준코드(약가마스터) → 일반인용 약 정보(e약은요), 상병 코드 → 한글명(상병마스터). 출처 있는
공개 데이터라 출처 표시 전용 설정에서도 쓴다. 문장은 원문 그대로 돌려준다.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

_FIRST_SENTENCE = re.compile(r"^.+?(?:[.!?。](?=\s|$)|다\.|$)", re.S)
PURPOSE_LIMIT = 120


@dataclass(frozen=True)
class DrugLeaflet:
    """e약은요 한 품목의 일반인용 정보(원문). ``source``는 출처 정보."""

    item_seq: str
    item_name: str | None
    efficacy: str | None
    usage: str | None
    warning: str | None
    precautions: str | None
    interactions: str | None
    side_effects: str | None
    storage: str | None
    source: Mapping[str, str]

    @property
    def cautions(self) -> str | None:
        """경고와 주의사항을 이은 것(둘 다 없으면 ``None``)."""
        parts = [part for part in (self.warning, self.precautions) if part]
        return "\n".join(parts) or None

    @property
    def purpose(self) -> str | None:
        """효능의 첫 문장(요약용, ``PURPOSE_LIMIT``자 상한)."""
        if not self.efficacy:
            return None
        first = self.efficacy.strip().splitlines()[0]
        match = _FIRST_SENTENCE.match(first)
        sentence = (match.group(0) if match else first).strip()
        return sentence if len(sentence) <= PURPOSE_LIMIT else sentence[: PURPOSE_LIMIT - 1].rstrip() + "…"


class DrugInfo:
    """공개 약·상병 정보 표(메모리). 조회 실패는 ``None``."""

    def __init__(
        self, sources: Mapping[str, Mapping[str, str]], product_items: Iterable[Mapping[str, Any]],
        easy_drugs: Iterable[Mapping[str, Any]], diseases: Iterable[Mapping[str, Any]], *, dataset_id: int | None = None,
    ) -> None:
        """표 행으로 만든다.

        입력:
            sources: 표 이름(``product_item``·``easy_drug``·``disease``) → 출처 정보. 실린 원천만 있다.
            product_items, easy_drugs, diseases: ``drug_info_store.snapshot.TABLE_COLUMNS`` 열을 가진 행.
            dataset_id: DB 데이터셋 ID(``/ready`` 표시용).
        """
        self.sources = {name: dict(source) for name, source in sources.items()}
        self.dataset_id = dataset_id
        self._items = {str(row["product_code"]): str(row["item_seq"]) for row in product_items}
        easy_source = self.sources.get("easy_drug", {})
        self._leaflets = {
            str(row["item_seq"]): DrugLeaflet(
                item_seq=str(row["item_seq"]), item_name=row.get("item_name"), efficacy=row.get("efficacy"), usage=row.get("usage"),
                warning=row.get("warning"), precautions=row.get("precautions"), interactions=row.get("interactions"),
                side_effects=row.get("side_effects"), storage=row.get("storage"), source=easy_source,
            )
            for row in easy_drugs
        }
        self._diseases = {str(row["code"]): str(row["name_ko"]) for row in diseases}

    def counts(self) -> dict[str, int]:
        """표별 행 수."""
        return {"product_item": len(self._items), "easy_drug": len(self._leaflets), "disease": len(self._diseases)}

    def leaflet(self, product_code: object) -> DrugLeaflet | None:
        """제품코드 하나의 e약은요 정보(연결표나 e약은요에 없으면 ``None``)."""
        item_seq = self._items.get(str(product_code or "").strip())
        return self._leaflets.get(item_seq) if item_seq else None

    def disease(self, code: object) -> str | None:
        """상병 코드(점·대소문자 무관)의 한글명."""
        return self._diseases.get(str(code or "").replace(".", "").strip().upper())
