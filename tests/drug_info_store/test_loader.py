"""R-F38: ``drug_info`` 적재기(스냅샷 없음 → 건너뜀, 재사용, 활성 전환·롤백, 읽기). DB 테스트는 일회용 DB가 있을 때만."""

from __future__ import annotations

import contextlib
import io
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.drug_info_store.fixtures import built_snapshot, write_inputs

TEST_DATABASE_URL = os.environ.get("AX_G_TEST_DATABASE_URL")


class LoaderCliTest(unittest.TestCase):
    def test_missing_snapshot_is_skipped_with_exit_0(self) -> None:
        from ax_g_ai.drug_info_store.loader import main

        empty = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, empty)
        environment = {"AX_G_CORPUS_DATABASE_URL": "postgresql://u:very-secret@db:5432/x"}
        with patch.dict(os.environ, environment, clear=True), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["--snapshot-dir", str(empty)]), 0)
        self.assertIn("skipped", out.getvalue())
        self.assertNotIn("very-secret", out.getvalue())

    def test_without_database_url_exits_2(self) -> None:
        from ax_g_ai.drug_info_store.loader import main

        with patch.dict(os.environ, {}, clear=True), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(main([]), 2)
        self.assertIn("AX_G_CORPUS_DATABASE_URL", err.getvalue())


@unittest.skipUnless(TEST_DATABASE_URL, "AX_G_TEST_DATABASE_URL not set (needs a disposable PostgreSQL database)")
class PostgresDrugInfoStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        import psycopg

        self.conn = psycopg.connect(TEST_DATABASE_URL, autocommit=True)
        self.conn.execute("DROP SCHEMA IF EXISTS drug_info CASCADE")
        self.addCleanup(self.conn.close)
        self.addCleanup(lambda: self.conn.execute("DROP SCHEMA IF EXISTS drug_info CASCADE"))
        self.snapshot_dir = built_snapshot()
        self.addCleanup(shutil.rmtree, self.snapshot_dir.parent)

    def test_load_reuse_read_and_rollback(self) -> None:
        from ax_g_ai.drug_info_store.loader import DrugInfoLoadError, activate, load_drug_info
        from ax_g_ai.drug_info_store.reader import read_drug_info
        from ax_g_ai.drug_info_store.snapshot import build

        first = load_drug_info(self.conn, self.snapshot_dir)
        self.assertEqual((first.reused, first.counts), (False, {"product_item": 2, "easy_drug": 2, "disease": 2}))
        self.assertTrue(load_drug_info(self.conn, self.snapshot_dir).reused)
        info = read_drug_info(self.conn)
        self.assertEqual(info.dataset_id, first.dataset_id)
        self.assertEqual(info.leaflet("111111111").usage, "성인은 1회 1정, 1일 1회 복용합니다.")  # type: ignore[union-attr]
        self.assertEqual(info.disease("E11.9"), "합병증을 동반하지 않은 2형 당뇨병")
        self.assertIn("공공누리", info.sources["disease"]["license"])

        partial = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, partial)
        build(write_inputs(partial / "in", easy=False, product=False), partial / "out")
        second = load_drug_info(self.conn, partial / "out")
        self.assertIsNone(read_drug_info(self.conn).leaflet("111111111"))
        activate(self.conn, first.dataset_id)
        self.assertIsNotNone(read_drug_info(self.conn).leaflet("111111111"))
        self.assertNotEqual(second.dataset_id, first.dataset_id)
        with self.assertRaises(DrugInfoLoadError):
            activate(self.conn, 9999)


if __name__ == "__main__":
    unittest.main()
