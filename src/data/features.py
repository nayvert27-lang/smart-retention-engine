"""Строит витрину признаков клиентов: DuckDB выполняет SQL прямо поверх файлов Parquet."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import duckdb
import pandas as pd

from src.config import PROCESSED_DIR, RAW_DIR, SNAPSHOT_DATE, SQL_DIR


def render_sql(raw_dir: Path = RAW_DIR, snapshot: str = SNAPSHOT_DATE, sql_path: Path = SQL_DIR / "features.sql") -> str:
    sql = Path(sql_path).read_text()
    return sql.replace("{{RAW_DIR}}", str(Path(raw_dir).resolve())).replace("{{SNAPSHOT}}", snapshot)


def build_features(
    raw_dir: Path = RAW_DIR, snapshot: str = SNAPSHOT_DATE, out_path: Optional[Path] = PROCESSED_DIR / "features.parquet"
) -> pd.DataFrame:
    con = duckdb.connect()
    try:
        df = con.execute(render_sql(raw_dir, snapshot)).df()
    finally:
        con.close()
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_path, index=False)
    return df


if __name__ == "__main__":
    f = build_features()
    print(f"feature store: {f.shape[0]:,} customers x {f.shape[1]} columns")
