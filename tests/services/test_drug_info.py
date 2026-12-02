"""R-F39·R-F40: 공개 약·상병 정보 조회(제품코드 → 품목기준코드 → e약은요, 상병명, 용도 첫 문장)."""

from __future__ import annotations

import shutil
import unittest

from ax_g_ai.drug_info_store.snapshot import read_snapshot
from ax_g_ai.services.drug_info import PURPOSE_LIMIT, DrugInfo, DrugLeaflet
from tests.drug_info_store.fixtures import built_snapshot


def fixture_drug_info() -> DrugInfo:
    """픽스처 원본 세 가지로 만든 ``DrugInfo``(111111111 → 고혈압약, 222222222 → 위염약, E119·J00)."""
    directory = built_snapshot()
    try:
        snapshot = read_snapshot(directory)
    finally:
        shutil.rmtree(directory.parent)
    rows = snapshot.rows
    return DrugInfo(snapshot.sources, rows["product_item"], rows["easy_drug"], rows["disease"], dataset_id=7)


def leaflet(efficacy: str | None) -> DrugLeaflet:
    return DrugLeaflet("1", None, efficacy, None, None, None, None, None, None, {})


class DrugInfoTest(unittest.TestCase):
    def test_product_code_reaches_the_easy_drug_leaflet_through_the_item_code(self) -> None:
        info = fixture_drug_info()
        found = info.leaflet(" 111111111 ")
        assert found is not None
        self.assertEqual(found.item_seq, "200000001")
        self.assertEqual(found.usage, "성인은 1회 1정, 1일 1회 복용합니다.")
        self.assertEqual(found.cautions, "임신 중이면 의사와 상의하십시오.")
        self.assertEqual(info.leaflet("222222222").cautions, "이 약을 먹기 전에 알레르기가 있으면 알리십시오.")  # type: ignore[union-attr]
        self.assertIn("제한 없음", found.source["license"])
        self.assertIsNone(info.leaflet("999999999"))
        self.assertIsNone(info.leaflet(None))
        self.assertEqual(info.counts(), {"product_item": 2, "easy_drug": 2, "disease": 2})

    def test_disease_names_accept_dotted_and_lowercase_codes(self) -> None:
        info = fixture_drug_info()
        self.assertEqual(info.disease("e11.9"), "합병증을 동반하지 않은 2형 당뇨병")
        self.assertEqual(info.disease("J00"), "급성 비인두염[감기]")
        self.assertIsNone(info.disease("I10"))

    def test_purpose_is_the_first_sentence_with_a_limit(self) -> None:
        self.assertEqual(leaflet("이 약은 고혈압에 사용합니다.\n의사의 지시를 따르십시오.").purpose, "이 약은 고혈압에 사용합니다.")
        self.assertEqual(leaflet("이 약은 위염, 위궤양에 사용합니다. 그 밖의 증상에도 씁니다.").purpose, "이 약은 위염, 위궤양에 사용합니다.")
        long = leaflet("가" * 300).purpose
        assert long is not None
        self.assertEqual(len(long), PURPOSE_LIMIT)
        self.assertTrue(long.endswith("…"))
        self.assertIsNone(leaflet(None).purpose)


if __name__ == "__main__":
    unittest.main()
