"""식약처 의약품개요정보(e약은요) OpenAPI 전체를 원본 JSONL로 받는 CLI(``ax-g-ai-fetch-easy-drug``, D-33).

설계상 위치: ``drug_info`` 저장 계층의 원본 받기 도구(오프라인, 운영자가 실행). 결과 파일은 원본 폴더(``drug_info/``)에 두고
``snapshot``이 스냅샷으로 변환한다. 서비스 런타임은 이 모듈을 쓰지 않는다.

역할: 공공데이터포털 인증키(환경 변수 ``MFDS_SERVICE_KEY``, 포털의 "일반 인증키(Decoding)")로 ``getDrbEasyDrugList``를 100건씩
페이지 순서대로 받아 API 항목을 한 줄에 하나씩 그대로 쓴다. 임시 파일에 다 받은 뒤 교체하므로 중간 실패가 기존 파일을 망치지 않는다.
키는 출력·예외 메시지에 쓰지 않는다. 출처: 식품의약품안전처, 공공데이터포털 이용허락범위 제한 없음.

사용법::

    MFDS_SERVICE_KEY=... uv run ax-g-ai-fetch-easy-drug --output drug_info/easy_drug.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import httpx

ENDPOINT = "https://apis.data.go.kr/1471000/DrbEasyDrugInfoService/getDrbEasyDrugList"
PAGE_SIZE = 100
MAX_PAGES = 1000  # 약 10만 건. 응답의 totalCount가 이상해도 끝없이 돌지 않게 한다.


class FetchError(RuntimeError):
    """API 오류·응답 형식 오류(메시지에 키를 넣지 않는다)."""


def _items(body: Mapping[str, Any]) -> tuple[list[dict[str, Any]], int]:
    """응답에서 항목 목록과 전체 건수를 꺼낸다(``items``가 목록이거나 ``{"item": …}``인 두 형식 모두)."""
    header = body.get("header") or {}
    if str(header.get("resultCode", "00")) != "00":
        raise FetchError(f"API 오류 resultCode={header.get('resultCode')} {header.get('resultMsg') or ''}".strip())
    payload = body.get("body")
    if not isinstance(payload, Mapping):
        raise FetchError("응답에 body가 없음")
    items: Any = payload.get("items") or []
    if isinstance(items, Mapping):
        items = items.get("item") or []
    if isinstance(items, Mapping):
        items = [items]
    if not isinstance(items, list):
        raise FetchError("응답 items 형식이 다름")
    return [dict(item) for item in items if isinstance(item, Mapping)], int(payload.get("totalCount") or 0)


def iter_items(client: httpx.Client, service_key: str) -> Iterator[dict[str, Any]]:
    """모든 페이지의 항목을 차례로 내보낸다."""
    total = None
    for page in range(1, MAX_PAGES + 1):
        try:
            response = client.get(ENDPOINT, params={"serviceKey": service_key, "type": "json", "pageNo": page, "numOfRows": PAGE_SIZE})
        except httpx.HTTPError as error:
            raise FetchError(f"{page}쪽 요청 실패: {type(error).__name__}") from error
        if response.status_code != 200:
            raise FetchError(f"{page}쪽 HTTP {response.status_code}")
        try:
            body = response.json()
        except ValueError as error:
            # 인증키 오류는 XML(OpenAPI_ServiceResponse)로 온다.
            raise FetchError(f"{page}쪽 JSON이 아님(인증키·서비스 신청 상태 확인)") from error
        items, count = _items(body)
        total = count if total is None else total
        yield from items
        if not items or page * PAGE_SIZE >= total:
            return
    raise FetchError(f"{MAX_PAGES}쪽을 넘음(totalCount={total})")


def fetch(output: Path, service_key: str, *, client: httpx.Client | None = None) -> int:
    """전체를 받아 ``output``에 쓴다. 출력: 항목 수."""
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    own = client is None
    http = client or httpx.Client(timeout=30)
    count = 0
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for item in iter_items(http, service_key):
                handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
                count += 1
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    finally:
        if own:
            http.close()
    if count == 0:
        temporary.unlink(missing_ok=True)
        raise FetchError("받은 항목이 없음")
    os.replace(temporary, output)
    return count


def main(argv: list[str] | None = None) -> int:
    """``ax-g-ai-fetch-easy-drug`` CLI. 성공 0, 받기 실패 1, 키 없음 2."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("drug_info/easy_drug.jsonl"), help="결과 JSONL 파일")
    args = parser.parse_args(argv)
    service_key = os.getenv("MFDS_SERVICE_KEY", "").strip()
    if not service_key:
        print("MFDS_SERVICE_KEY(공공데이터포털 일반 인증키, Decoding)가 필요합니다", file=sys.stderr)
        return 2
    try:
        count = fetch(args.output, service_key)
    except FetchError as error:
        print(f"받기 실패: {error}", file=sys.stderr)
        return 1
    print(f"{args.output}: e약은요 {count}건")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
