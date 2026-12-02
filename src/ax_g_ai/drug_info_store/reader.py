"""PostgreSQL의 활성 ``drug_info`` 데이터셋을 메모리(``DrugInfo``)로 읽는 모듈(D-34).

설계상 위치: ``drug_info`` 저장 계층의 런타임 읽기 경로. 일반 사용자 프로필 조립(``runtime``)이 기동 때 한 번 쓴다.
새 데이터셋은 consumer 재기동 때 반영한다(compose에서는 적재기가 먼저 끝난 뒤 기동한다).
"""

from __future__ import annotations

import psycopg
from psycopg.rows import dict_row

from ax_g_ai.drug_info_store.snapshot import TABLE_COLUMNS
from ax_g_ai.services.drug_info import DrugInfo


class DrugInfoUnavailableError(RuntimeError):
    """스키마가 없거나 활성 데이터셋이 없을 때(호출자는 경고 후 약 정보 없이 동작)."""


def active_dataset_id(conn: psycopg.Connection) -> int:
    """활성 데이터셋 ID. 스키마·활성 데이터셋이 없으면 ``DrugInfoUnavailableError``."""
    with conn.cursor(row_factory=dict_row) as cur:
        if cur.execute("SELECT to_regclass('drug_info.dataset') AS t").fetchone()["t"] is None:  # type: ignore[index]
            raise DrugInfoUnavailableError("drug_info schema not loaded (run ax-g-ai-load-drug-info)")
        row = cur.execute("SELECT dataset_id FROM drug_info.dataset WHERE is_active").fetchone()
    if row is None:
        raise DrugInfoUnavailableError("no active drug_info dataset")
    return int(row["dataset_id"])


def read_drug_info(conn: psycopg.Connection, dataset_id: int | None = None) -> DrugInfo:
    """데이터셋(기본: 활성) 하나를 ``DrugInfo``로 읽는다."""
    dataset_id = active_dataset_id(conn) if dataset_id is None else dataset_id
    with conn.cursor(row_factory=dict_row) as cur:
        dataset = cur.execute("SELECT sources FROM drug_info.dataset WHERE dataset_id = %s", (dataset_id,)).fetchone()
        if dataset is None:
            raise DrugInfoUnavailableError(f"drug_info dataset {dataset_id} not found")
        rows = {
            table: list(cur.execute(f"SELECT {', '.join(columns)} FROM drug_info.{table} WHERE dataset_id = %s", (dataset_id,)))
            for table, columns in TABLE_COLUMNS.items()
        }
    return DrugInfo(dataset["sources"], rows["product_item"], rows["easy_drug"], rows["disease"], dataset_id=dataset_id)


def read_active_drug_info(database_url: str, *, connect_timeout: float = 5) -> DrugInfo:
    """일회용 연결로 활성 데이터셋을 읽는다(런타임 기동 때)."""
    with psycopg.connect(database_url, autocommit=True, connect_timeout=int(connect_timeout)) as conn:
        return read_drug_info(conn)
