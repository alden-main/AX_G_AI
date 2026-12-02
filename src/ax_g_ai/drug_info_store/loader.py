"""공개 약·상병 스냅샷(``data/drug_info``)을 PostgreSQL ``drug_info`` 스키마에 데이터셋으로 적재하는 모듈과 CLI(D-33).

설계상 위치: ``drug_info`` 저장 계층의 쓰기 경로. compose 일회성 서비스 ``drug-info-loader``(``ax-g-ai-load-drug-info``)가 실행하며,
런타임은 결과를 ``reader``로 읽는다. 흐름은 DUR 적재기(``dur_store.loader``)와 같다: 검증 → 스키마 보장 → 같은 내용이면 재사용,
아니면 새 비활성 데이터셋 COPY → 행 수 검증 → 원자적 활성화 → 오래된 데이터셋 정리.

스냅샷이 없으면(원본을 아직 받지 않은 배포) 건너뛰고 0으로 끝난다. 그래야 이 서비스에 의존하는 consumer 기동을 막지 않는다.

CLI::

    ax-g-ai-load-drug-info                    # 환경 변수: AX_G_CORPUS_DATABASE_URL, AX_G_DRUG_INFO_SNAPSHOT_DIR
    ax-g-ai-load-drug-info --activate 2       # 데이터셋 2로 되돌리기
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import psycopg
from psycopg.types.json import Jsonb

from ax_g_ai.config import ConfigurationError, LoaderSettings
from ax_g_ai.drug_info_store.snapshot import TABLE_COLUMNS, DrugInfoDataError, Snapshot, has_snapshot, read_snapshot
from ax_g_ai.pg_release import ReleaseTable, scalar

logger = logging.getLogger("ax_g_ai.drug_info_store")

KEEP_DATASETS = 3


class DrugInfoLoadError(RuntimeError):
    """적재한 데이터셋이 검증에 실패했거나 요청한 데이터셋이 없을 때의 오류."""


@dataclass
class DrugInfoLoadResult:
    """적재 한 번의 결과(데이터셋 ID, 재사용 여부, 표별 행 수)."""

    dataset_id: int
    reused: bool
    counts: dict[str, int]


DATASETS = ReleaseTable("drug_info", "dataset", "dataset_id", "ax_g_ai.drug_info_store", KEEP_DATASETS, DrugInfoLoadError, "dataset")
ensure_schema = DATASETS.ensure_schema
activate = DATASETS.activate


def load_drug_info(conn: psycopg.Connection, snapshot_dir: Path) -> DrugInfoLoadResult:
    """스냅샷 폴더를 데이터셋으로 적재하고 활성화한다(autocommit 연결)."""
    snapshot = read_snapshot(snapshot_dir)
    ensure_schema(conn)
    counts = {name: len(rows) for name, rows in snapshot.rows.items()}
    existing = conn.execute(
        "SELECT dataset_id FROM drug_info.dataset WHERE content_sha256 = %s ORDER BY dataset_id DESC LIMIT 1",
        (snapshot.content_sha256,),
    ).fetchone()
    if existing is not None:
        dataset_id, reused = existing[0], True
    else:
        with conn.transaction():
            dataset_id = _insert_dataset(conn, snapshot)
        reused = False
    for table, expected in counts.items():
        actual = scalar(conn.execute(f"SELECT count(*) FROM drug_info.{table} WHERE dataset_id = %s", (dataset_id,)))
        if actual != expected:
            raise DrugInfoLoadError(f"dataset {dataset_id}: {table} has {actual} rows, expected {expected}")
    activate(conn, dataset_id)
    DATASETS.prune(conn)
    return DrugInfoLoadResult(dataset_id, reused, counts)


def _insert_dataset(conn: psycopg.Connection, snapshot: Snapshot) -> int:
    """데이터셋 행을 만들고 표마다 COPY로 행을 넣는다(호출자가 트랜잭션을 연다)."""
    manifest = snapshot.manifest
    dataset_id = scalar(conn.execute(
        "INSERT INTO drug_info.dataset (sources, built_at, inputs, rejected, counts, content_sha256) "
        "VALUES (%s, %s, %s, %s, %s, %s) RETURNING dataset_id",
        (Jsonb(dict(snapshot.sources)), manifest["built_at"], Jsonb(manifest.get("inputs") or {}), Jsonb(manifest.get("rejected") or {}),
         Jsonb({name: len(rows) for name, rows in snapshot.rows.items()}), snapshot.content_sha256),
    ))
    with conn.cursor() as cur:
        for table, columns in TABLE_COLUMNS.items():
            with cur.copy(f"COPY drug_info.{table} (dataset_id, {', '.join(columns)}) FROM STDIN") as copy:
                for row in snapshot.rows[table]:
                    copy.write_row((dataset_id, *(row[column] for column in columns)))
    return dataset_id


def main(argv: list[str] | None = None) -> int:
    """``ax-g-ai-load-drug-info`` CLI. 성공·건너뜀 0, 적재 실패 1, 설정 오류 2. DB URL은 출력하지 않는다."""
    parser = argparse.ArgumentParser(description="Load the public drug/disease snapshot into PostgreSQL (schema drug_info).")
    parser.add_argument("--snapshot-dir", type=Path, help="snapshot folder (default: AX_G_DRUG_INFO_SNAPSHOT_DIR or data/drug_info)")
    parser.add_argument("--activate", type=int, metavar="DATASET_ID", help="activate an existing dataset (rollback) and exit")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        settings = LoaderSettings.from_environment()
    except ConfigurationError as error:
        print(f"invalid configuration: {error}", file=sys.stderr)
        return 2
    snapshot_dir = args.snapshot_dir or settings.drug_info_snapshot_dir
    if args.activate is None and not has_snapshot(snapshot_dir):
        print(f"drug_info snapshot not found in {snapshot_dir}; skipped (see docs/linux_docker_build.md)")
        return 0
    try:
        with psycopg.connect(settings.corpus_database_url.get_secret_value(), autocommit=True, connect_timeout=10) as conn:
            if args.activate is not None:
                ensure_schema(conn)
                activate(conn, args.activate)
                print(f"activated drug_info dataset {args.activate}")
                return 0
            result = load_drug_info(conn, snapshot_dir)
    except (psycopg.Error, DrugInfoLoadError, DrugInfoDataError, OSError) as error:
        print(f"drug_info load failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(f"drug_info dataset {result.dataset_id} active ({'reused' if result.reused else 'new'}): "
          + ", ".join(f"{name} {count}" for name, count in result.counts.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
