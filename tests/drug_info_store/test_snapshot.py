"""R-F38: 공개 약·상병 원본 → 스냅샷 변환(헤더 판별, 제외 건수, 태그 제거, 일부 원천, 무결성 검사)."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from ax_g_ai.drug_info_store.snapshot import DrugInfoDataError, build, clean_text, main, read_snapshot
from tests.drug_info_store.fixtures import write_inputs


class SnapshotTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)

    def test_builds_all_three_sources_with_rejections_and_attribution(self) -> None:
        manifest = build(write_inputs(self.root / "in"), self.root / "out")
        snapshot = read_snapshot(self.root / "out")
        self.assertEqual(snapshot.rows["product_item"], [
            {"product_code": "111111111", "item_seq": "200000001", "product_name": "가나정10mg"},
            {"product_code": "222222222", "item_seq": "200000002", "product_name": "다라캡슐"},
        ])
        self.assertEqual(manifest["rejected"]["product_item"],
                         {"invalid_product_code": 1, "missing_item_seq": 0, "ambiguous_product_code": 1})
        first = snapshot.rows["easy_drug"][0]
        self.assertEqual(first["efficacy"], "이 약은 고혈압에 사용합니다.\n의사의 지시를 따르십시오.")
        self.assertEqual(first["usage"], "성인은 1회 1정, 1일 1회 복용합니다.")
        self.assertIsNone(first["warning"])
        self.assertEqual([row["code"] for row in snapshot.rows["disease"]], ["E119", "J00"])
        self.assertEqual(manifest["rejected"]["disease"]["invalid_code"], 1)
        self.assertEqual(set(snapshot.sources), {"product_item", "easy_drug", "disease"})
        self.assertIn("공공누리 제1유형", snapshot.sources["product_item"]["license"])
        self.assertIn("제한 없음", snapshot.sources["easy_drug"]["license"])

    def test_utf8_and_partial_sources(self) -> None:
        build(write_inputs(self.root / "in", easy=False, product=False, encoding="utf-8-sig"), self.root / "out")
        snapshot = read_snapshot(self.root / "out")
        self.assertEqual(set(snapshot.sources), {"disease"})
        self.assertEqual((len(snapshot.rows["product_item"]), len(snapshot.rows["easy_drug"]), len(snapshot.rows["disease"])), (0, 0, 2))

    def test_missing_or_unknown_inputs_fail(self) -> None:
        (self.root / "in").mkdir()
        (self.root / "in" / "other.csv").write_text("a,b\n1,2\n", encoding="utf-8")
        with self.assertRaises(DrugInfoDataError):
            build(self.root / "in", self.root / "out")
        (self.root / "in" / "bad.jsonl").write_text('{"foo": 1}\n', encoding="utf-8")
        with self.assertRaises(DrugInfoDataError):
            build(self.root / "in", self.root / "out")

    def test_tampered_snapshot_is_rejected(self) -> None:
        build(write_inputs(self.root / "in"), self.root / "out")
        path = self.root / "out" / "disease.jsonl"
        path.write_text(path.read_text(encoding="utf-8").replace("감기", "독감"), encoding="utf-8")
        with self.assertRaises(DrugInfoDataError):
            read_snapshot(self.root / "out")

    def test_same_content_gives_the_same_hash_and_cli_refuses_to_overwrite(self) -> None:
        first = build(write_inputs(self.root / "in"), self.root / "a")
        second = build(self.root / "in", self.root / "b")
        self.assertEqual(first["content_sha256"], second["content_sha256"])
        self.assertEqual(main(["--input", str(self.root / "in"), "--output", str(self.root / "a")]), 1)
        self.assertEqual(main(["--input", str(self.root / "in"), "--output", str(self.root / "a"), "--replace"]), 0)
        self.assertEqual(json.loads((self.root / "a" / "manifest.json").read_text())["format"], "ax-g-drug-info-snapshot/1")

    def test_clean_text_only_strips_markup(self) -> None:
        self.assertEqual(clean_text("<p>1일 3회&nbsp;복용</p>\n\n<br/>식후"), "1일 3회\xa0복용\n식후")
        self.assertIsNone(clean_text("<p> </p>"))


if __name__ == "__main__":
    unittest.main()
