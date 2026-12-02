"""공개 약·상병 원본(약가마스터·상병마스터 CSV, e약은요 JSONL)을 적재용 스냅샷으로 변환하는 모듈과 CLI(D-33).

설계상 위치: ``drug_info`` 저장 계층의 빌드 단계(오프라인 도구 ``ax-g-ai-build-drug-info``). 만든 스냅샷(``data/drug_info``)은 이미지에 실리고
``loader``가 PostgreSQL에 적재한다. 원본 폴더(``drug_info/``)는 이미지·저장소에 넣지 않는다.

역할: 파일 이름이 아니라 헤더로 원본을 판별한다(공공데이터포털 파일 이름은 기준일마다 바뀐다). 원천은 하나 이상 있으면 되고, 없는 원천의
표는 0행이다. 9자리 숫자가 아니거나 품목기준코드가 여럿인 제품코드는 제외하고 건수를 manifest ``rejected``에 남긴다. e약은요 문장은
HTML 태그만 지우고 고치지 않는다(식약처 이용 안내: 내용의 임의 가공 금지).

사용법(프로젝트 루트)::

    uv run ax-g-ai-fetch-easy-drug --output drug_info/easy_drug.jsonl   # e약은요(MFDS_SERVICE_KEY 필요)
    uv run ax-g-ai-build-drug-info --input drug_info --output data/drug_info [--replace]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
import re
import shutil
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ax_g_ai.jsonl import parse_jsonl

FORMAT = "ax-g-drug-info-snapshot/1"
MANIFEST = "manifest.json"
SOURCES: dict[str, dict[str, str]] = {
    "product_item": {
        "id": "KR-HIRA-DRUG-STANDARD-CODE",
        "title": "건강보험심사평가원 약가마스터 의약품표준코드 — 공공데이터포털",
        "url": "https://www.data.go.kr/data/15067462/fileData.do",
        "license": "KOGL Type 1 (공공누리 제1유형 — 출처표시)",
        "region": "KR",
    },
    "easy_drug": {
        "id": "KR-MFDS-EASY-DRUG",
        "title": "식품의약품안전처 의약품개요정보(e약은요) — 공공데이터포털",
        "url": "https://www.data.go.kr/data/15075057/openapi.do",
        "license": "공공데이터포털 이용허락범위 제한 없음(출처: 식품의약품안전처)",
        "region": "KR",
    },
    "disease": {
        "id": "KR-HIRA-DISEASE-MASTER",
        "title": "건강보험심사평가원 상병마스터 — 공공데이터포털",
        "url": "https://www.data.go.kr/data/15067467/fileData.do",
        "license": "KOGL Type 1 (공공누리 제1유형 — 출처표시)",
        "region": "KR",
    },
}
# 스냅샷 파일 = PostgreSQL 표 ``drug_info.<name>``. 적재기와 리더가 이 열 목록을 쓴다.
TABLE_COLUMNS: dict[str, tuple[str, ...]] = {
    "product_item": ("product_code", "item_seq", "product_name"),
    "easy_drug": ("item_seq", "item_name", "company", "efficacy", "usage", "warning", "precautions", "interactions",
                  "side_effects", "storage", "updated"),
    "disease": ("code", "name_ko", "name_en"),
}
_PRODUCT_HEADERS = {"품목기준코드", "제품코드(개정후)", "한글상품명"}
_DISEASE_HEADERS = {"상병기호", "한글명"}
_EASY_DRUG_FIELDS = {  # 스냅샷 열 → e약은요 API 항목
    "item_seq": "itemSeq", "item_name": "itemName", "company": "entpName", "efficacy": "efcyQesitm", "usage": "useMethodQesitm",
    "warning": "atpnWarnQesitm", "precautions": "atpnQesitm", "interactions": "intrcQesitm", "side_effects": "seQesitm",
    "storage": "depositMethodQesitm", "updated": "updateDe",
}
_PRODUCT_CODE = re.compile(r"\d{9}")
_DISEASE_CODE = re.compile(r"[A-Z][0-9A-Z]{2,6}")
_TAG = re.compile(r"<[^>]+>")
_BLANK_LINES = re.compile(r"\n\s*\n+")


class DrugInfoDataError(ValueError):
    """원본이 없거나 열이 예상과 다르거나 스냅샷이 일관되지 않을 때의 오류(빌드·적재 CLI가 종료 코드 1로 보고)."""


@dataclass(frozen=True)
class Snapshot:
    """검증을 마친 스냅샷(manifest + 표별 행)."""

    manifest: Mapping[str, Any]
    rows: Mapping[str, list[dict[str, Any]]]

    @property
    def sources(self) -> Mapping[str, Mapping[str, str]]:
        """실린 원천만의 출처 정보(표 이름 → 출처)."""
        return self.manifest["sources"]

    @property
    def content_sha256(self) -> str:
        """데이터셋 동일성 해시(빌드 시각 제외)."""
        return self.manifest["content_sha256"]


def clean_text(value: object) -> str | None:
    """e약은요 문장의 HTML 태그·엔티티만 지우고 줄바꿈을 정리한다(문장은 고치지 않는다). 비면 ``None``."""
    if value is None:
        return None
    text = html.unescape(_TAG.sub("\n", str(value)))
    text = _BLANK_LINES.sub("\n", "\n".join(line.strip() for line in text.splitlines())).strip()
    return text or None


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """CSV를 UTF-8(BOM 허용)로, 실패하면 cp949로 읽는다. 값은 앞뒤 공백을 지운다."""
    for encoding in ("utf-8-sig", "cp949"):
        try:
            with path.open(encoding=encoding, errors="strict", newline="") as handle:
                reader = csv.DictReader(handle)
                header = [name.strip() for name in reader.fieldnames or ()]
                reader.fieldnames = header
                rows = [{key: (value or "").strip() for key, value in row.items() if key is not None} for row in reader]
            return header, rows
        except UnicodeDecodeError:
            continue
    raise DrugInfoDataError(f"{path.name}: UTF-8·cp949 어느 쪽으로도 읽을 수 없음")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_inputs(directory: Path) -> dict[str, Path]:
    """원본 폴더에서 원천별 파일을 헤더로 찾는다(``product_item``·``disease``는 CSV, ``easy_drug``는 JSONL).

    예외: 폴더가 없거나 원천이 하나도 없거나 같은 원천 파일이 둘이면 ``DrugInfoDataError``.
    """
    if not directory.is_dir():
        raise DrugInfoDataError(f"원본 폴더 없음: {directory}")
    found: dict[str, Path] = {}

    def add(kind: str, path: Path) -> None:
        if kind in found:
            raise DrugInfoDataError(f"{kind} 원본이 둘: {found[kind].name}, {path.name}")
        found[kind] = path

    for path in sorted(directory.iterdir()):
        suffix = path.suffix.lower()
        if suffix == ".csv":
            header = set(_read_csv(path)[0])
            if _PRODUCT_HEADERS <= header:
                add("product_item", path)
            elif _DISEASE_HEADERS <= header:
                add("disease", path)
        elif suffix == ".jsonl":
            add("easy_drug", path)
    if not found:
        raise DrugInfoDataError(f"{directory}: 약가마스터·상병마스터 CSV, e약은요 JSONL 중 아무것도 없음")
    return found


def _product_items(path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """약가마스터 → 제품코드(9자리)별 품목기준코드. 형식이 틀리거나 품목기준코드가 여럿인 코드는 제외하고 건수를 센다."""
    _header, rows = _read_csv(path)
    seen: dict[str, dict[str, Any]] = {}
    ambiguous: set[str] = set()
    rejected = {"invalid_product_code": 0, "missing_item_seq": 0}
    for row in rows:
        code, item_seq = row.get("제품코드(개정후)", ""), row.get("품목기준코드", "")
        if not _PRODUCT_CODE.fullmatch(code):
            rejected["invalid_product_code"] += 1
            continue
        if not item_seq:
            rejected["missing_item_seq"] += 1
            continue
        previous = seen.get(code)
        if previous is not None and previous["item_seq"] != item_seq:
            ambiguous.add(code)
        elif previous is None:
            seen[code] = {"product_code": code, "item_seq": item_seq, "product_name": row.get("한글상품명") or None}
    rejected["ambiguous_product_code"] = len(ambiguous)
    return [seen[code] for code in sorted(seen) if code not in ambiguous], rejected


def _easy_drugs(path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """e약은요 API 항목(JSONL) → 품목기준코드별 한 행. 품목기준코드가 없거나 중복이면 제외(중복은 마지막 수정일 행을 남긴다)."""
    try:
        items = parse_jsonl(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise DrugInfoDataError(f"{path.name}: JSONL 형식 오류 — {error}") from error
    if items and "itemSeq" not in items[0]:
        raise DrugInfoDataError(f"{path.name}: e약은요 항목(itemSeq) 형식이 아님")
    rows: dict[str, dict[str, Any]] = {}
    rejected = {"missing_item_seq": 0, "duplicate_item_seq": 0}
    for item in items:
        item_seq = str(item.get("itemSeq") or "").strip()
        if not item_seq:
            rejected["missing_item_seq"] += 1
            continue
        row = {column: clean_text(item.get(field)) for column, field in _EASY_DRUG_FIELDS.items()}
        row["item_seq"] = item_seq
        previous = rows.get(item_seq)
        if previous is not None:
            rejected["duplicate_item_seq"] += 1
            if (previous["updated"] or "") > (row["updated"] or ""):
                continue
        rows[item_seq] = row
    return [rows[key] for key in sorted(rows)], rejected


def _diseases(path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """상병마스터 → 코드(대문자·점 없음)별 한글명·영문명. 형식이 틀리거나 이름이 없으면 제외."""
    _header, rows = _read_csv(path)
    result: dict[str, dict[str, Any]] = {}
    rejected = {"invalid_code": 0, "missing_name": 0}
    for row in rows:
        code = row.get("상병기호", "").replace(".", "").upper()
        if not _DISEASE_CODE.fullmatch(code):
            rejected["invalid_code"] += 1
            continue
        if not row.get("한글명"):
            rejected["missing_name"] += 1
            continue
        result.setdefault(code, {"code": code, "name_ko": row["한글명"], "name_en": row.get("영문명") or None})
    return [result[key] for key in sorted(result)], rejected


_CONVERTERS = {"product_item": _product_items, "easy_drug": _easy_drugs, "disease": _diseases}


def _table_bytes(rows: list[dict[str, Any]], columns: tuple[str, ...]) -> bytes:
    return "".join(
        json.dumps({column: row[column] for column in columns}, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows
    ).encode("utf-8")


def _content_sha(sources: Mapping[str, Any], tables: Mapping[str, Mapping[str, Any]]) -> str:
    identity = {"sources": sources, "tables": {name: [info["count"], info["sha256"]] for name, info in tables.items()}}
    return hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def build(directory: Path, output: Path) -> dict[str, Any]:
    """원본 폴더를 스냅샷 폴더로 변환한다(임시 폴더에 쓴 뒤 교체).

    출력: manifest(표별 행 수·제외 건수 포함).
    예외: ``DrugInfoDataError``.
    """
    inputs = find_inputs(directory)
    tables: dict[str, list[dict[str, Any]]] = {name: [] for name in TABLE_COLUMNS}
    rejected: dict[str, dict[str, int]] = {}
    for kind, path in inputs.items():
        tables[kind], rejected[kind] = _CONVERTERS[kind](path)
    temporary = output.with_name(output.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    table_info: dict[str, dict[str, Any]] = {}
    for name, columns in TABLE_COLUMNS.items():
        data = _table_bytes(tables[name], columns)
        (temporary / f"{name}.jsonl").write_bytes(data)
        table_info[name] = {"file": f"{name}.jsonl", "count": len(tables[name]), "sha256": hashlib.sha256(data).hexdigest()}
    sources = {kind: SOURCES[kind] for kind in sorted(inputs)}
    manifest = {
        "format": FORMAT, "built_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "sources": sources,
        "inputs": {kind: {"file": path.name, "sha256": _sha256_file(path)} for kind, path in sorted(inputs.items())},
        "rejected": rejected, "tables": table_info, "content_sha256": _content_sha(sources, table_info),
    }
    (temporary / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if output.exists():
        shutil.rmtree(output)
    os.replace(temporary, output)
    return manifest


def has_snapshot(directory: Path) -> bool:
    """스냅샷 manifest가 있는지(원본을 아직 받지 않은 배포는 빈 폴더만 있다)."""
    return (directory / MANIFEST).is_file()


def read_snapshot(directory: Path) -> Snapshot:
    """스냅샷을 읽고 검증한다(형식, 표별 SHA-256·행 수·열, 내용 해시). 실패하면 ``DrugInfoDataError``."""
    path = directory / MANIFEST
    if not path.is_file():
        raise DrugInfoDataError(f"약 정보 스냅샷 없음: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT:
        raise DrugInfoDataError(f"지원하지 않는 약 정보 스냅샷 형식: {manifest.get('format')!r}")
    rows: dict[str, list[dict[str, Any]]] = {}
    for name, columns in TABLE_COLUMNS.items():
        info = (manifest.get("tables") or {}).get(name)
        if not isinstance(info, Mapping):
            raise DrugInfoDataError(f"약 정보 스냅샷에 {name} 표가 없음")
        data = (directory / info["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != info["sha256"]:
            raise DrugInfoDataError(f"{info['file']}: SHA-256 불일치(스냅샷 손상 또는 수기 편집)")
        rows[name] = parse_jsonl(data.decode("utf-8"))
        if len(rows[name]) != info["count"]:
            raise DrugInfoDataError(f"{info['file']}: {len(rows[name])}행, manifest {info['count']}행")
        if rows[name] and set(rows[name][0]) != set(columns):
            raise DrugInfoDataError(f"{info['file']}: 열이 {list(columns)}와 다름")
    if _content_sha(manifest["sources"], manifest["tables"]) != manifest.get("content_sha256"):
        raise DrugInfoDataError("manifest content_sha256 불일치")
    return Snapshot(manifest, rows)


def iter_summary(manifest: Mapping[str, Any]) -> Iterator[str]:
    """빌드 결과 출력 줄(표별 행 수, 제외 건수)."""
    for name, info in manifest["tables"].items():
        yield f"{name}: {info['count']}"
    for kind, counts in manifest["rejected"].items():
        skipped = {key: value for key, value in counts.items() if value}
        if skipped:
            yield f"  {kind} 제외: " + ", ".join(f"{key} {value}" for key, value in skipped.items())


def main(argv: list[str] | None = None) -> int:
    """``ax-g-ai-build-drug-info`` CLI. 성공 0, 출력 폴더 존재·변환 실패 1."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=Path("drug_info"), help="원본 폴더(약가마스터·상병마스터 CSV, e약은요 JSONL)")
    parser.add_argument("--output", type=Path, default=Path("data/drug_info"), help="스냅샷 폴더")
    parser.add_argument("--replace", action="store_true", help="기존 스냅샷을 교체")
    args = parser.parse_args(argv)
    if has_snapshot(args.output) and not args.replace:
        print(f"{args.output} 에 스냅샷이 이미 있습니다. 교체하려면 --replace", file=sys.stderr)
        return 1
    try:
        manifest = build(args.input, args.output)
    except DrugInfoDataError as error:
        print(f"변환 실패: {error}", file=sys.stderr)
        return 1
    print(f"{args.output}:")
    for line in iter_summary(manifest):
        print(f"  {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
