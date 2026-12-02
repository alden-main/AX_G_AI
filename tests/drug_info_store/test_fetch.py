"""R-F38: e약은요 받기 도구(페이지 순회, 오류 분류, 키 비노출, 실패 시 기존 파일 보존). 실제 호출 없음."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import httpx

from ax_g_ai.drug_info_store import fetch as fetch_module
from ax_g_ai.drug_info_store.fetch import FetchError, fetch


def page(items: list[dict], total: int, *, nested: bool = False) -> dict:
    return {"header": {"resultCode": "00", "resultMsg": "NORMAL SERVICE."},
            "body": {"pageNo": 1, "totalCount": total, "numOfRows": 2, "items": {"item": items} if nested else items}}


class FetchTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        original = fetch_module.PAGE_SIZE
        fetch_module.PAGE_SIZE = 2
        self.addCleanup(setattr, fetch_module, "PAGE_SIZE", original)

    def client(self, handler) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(handler))

    def test_pages_until_total_and_writes_items_verbatim(self) -> None:
        seen: list[httpx.Request] = []
        pages = {1: page([{"itemSeq": "1"}, {"itemSeq": "2"}], 3), 2: page([{"itemSeq": "3"}], 3, nested=True)}

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json=pages[int(request.url.params["pageNo"])])

        output = self.root / "easy.jsonl"
        self.assertEqual(fetch(output, "secret-key", client=self.client(handler)), 3)
        self.assertEqual([json.loads(line)["itemSeq"] for line in output.read_text().splitlines()], ["1", "2", "3"])
        self.assertEqual([request.url.params["pageNo"] for request in seen], ["1", "2"])
        self.assertEqual((seen[0].url.params["type"], seen[0].url.params["numOfRows"]), ("json", "2"))

    def test_errors_keep_the_previous_file_and_hide_the_key(self) -> None:
        output = self.root / "easy.jsonl"
        output.write_text("previous\n")
        cases = [
            lambda _r: httpx.Response(200, text="<OpenAPI_ServiceResponse>SERVICE_KEY_IS_NOT_REGISTERED_ERROR</OpenAPI_ServiceResponse>"),
            lambda _r: httpx.Response(500),
            lambda _r: httpx.Response(200, json={"header": {"resultCode": "30", "resultMsg": "SERVICE KEY ERROR"}}),
            lambda _r: httpx.Response(200, json=page([], 0)),
        ]
        for handler in cases:
            with self.assertRaises(FetchError) as raised:
                fetch(output, "secret-key", client=self.client(handler))
            self.assertNotIn("secret-key", str(raised.exception))
            self.assertEqual(output.read_text(), "previous\n")
            self.assertFalse((self.root / "easy.jsonl.tmp").exists())


if __name__ == "__main__":
    unittest.main()
