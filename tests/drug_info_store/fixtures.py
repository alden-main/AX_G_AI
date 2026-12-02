"""공개 약·상병 원본 픽스처(실제 공공데이터 열 이름, 값은 시험용)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

PRODUCT_CSV = (
    "한글상품명,업체명,약품규격,품목기준코드,대표코드,표준코드,제품코드(개정후),일반명코드(성분명코드)\n"
    "가나정10mg,가나제약,10mg,200000001,8800000000001,8800000000018,111111111,100101ATB\n"
    "가나정10mg(포장2),가나제약,10mg,200000001,8800000000001,8800000000025,111111111,100101ATB\n"
    "다라캡슐,다라제약,1캡슐,200000002,8800000000002,8800000000032,222222222,100201ACH\n"
    "코드없음정,마바제약,1정,200000003,8800000000003,8800000000049,,100301ATB\n"
    "모호정,사아제약,1정,200000004,8800000000004,8800000000056,333333333,100401ATB\n"
    "모호정(변경),사아제약,1정,200000005,8800000000005,8800000000063,333333333,100401ATB\n"
)
DISEASE_CSV = (
    "상병기호,한글명,영문명,완전코드구분,주상병사용구분\n"
    "E11.9,합병증을 동반하지 않은 2형 당뇨병,Type 2 diabetes mellitus without complications,1,1\n"
    "J00,급성 비인두염[감기],Acute nasopharyngitis [common cold],1,1\n"
    "??,잘못된 코드,,1,1\n"
)
EASY_DRUGS = [
    {"entpName": "가나제약", "itemName": "가나정10mg", "itemSeq": "200000001",
     "efcyQesitm": "<p>이 약은 고혈압에 사용합니다.</p><p>의사의 지시를 따르십시오.</p>",
     "useMethodQesitm": "<p>성인은 1회 1정, 1일 1회 복용합니다.</p>", "atpnWarnQesitm": None,
     "atpnQesitm": "<p>임신 중이면 의사와 상의하십시오.</p>", "intrcQesitm": "<p>다른 혈압약과 함께 먹을 때 주의하십시오.</p>",
     "seQesitm": "<p>어지러움이 나타날 수 있습니다.</p>", "depositMethodQesitm": "<p>실온에서 보관하십시오.</p>",
     "openDe": "2024-01-01 00:00:00", "updateDe": "20240101", "itemImage": None},
    {"entpName": "다라제약", "itemName": "다라캡슐", "itemSeq": "200000002", "efcyQesitm": "이 약은 위염에 사용합니다.",
     "useMethodQesitm": None, "atpnWarnQesitm": "이 약을 먹기 전에 알레르기가 있으면 알리십시오.", "atpnQesitm": None,
     "intrcQesitm": None, "seQesitm": None, "depositMethodQesitm": None, "updateDe": "20230101"},
]


def write_inputs(directory: Path, *, product: bool = True, disease: bool = True, easy: bool = True, encoding: str = "cp949") -> Path:
    """원본 폴더를 만든다(약가마스터·상병마스터는 공공데이터포털처럼 cp949)."""
    directory.mkdir(parents=True, exist_ok=True)
    if product:
        (directory / "건강보험심사평가원_약가마스터_의약품표준코드_20260831.csv").write_text(PRODUCT_CSV, encoding=encoding)
    if disease:
        (directory / "상병마스터.csv").write_text(DISEASE_CSV, encoding=encoding)
    if easy:
        (directory / "easy_drug.jsonl").write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in EASY_DRUGS),
                                                   encoding="utf-8")
    return directory


def built_snapshot() -> Path:
    """세 원천을 모두 넣어 만든 스냅샷 폴더(호출자가 ``parent``를 지운다)."""
    from ax_g_ai.drug_info_store.snapshot import build

    root = Path(tempfile.mkdtemp())
    build(write_inputs(root / "drug_info"), root / "snapshot")
    return root / "snapshot"
