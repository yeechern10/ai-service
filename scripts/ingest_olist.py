"""Load the Olist CSVs into the read-only `olist` schema.

Usage:
    uv run python scripts/ingest_olist.py [--folder data/olist-brazilian-ecommerce]
                                          [--drop-existing] [--with-geolocation]

- Idempotent: refuses to load into non-empty tables unless --drop-existing.
- Validates expected row counts per table (canonical Olist release, Oct 2021).
- The ~1M-row geolocation CSV is skipped by default (no demo value).
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import sqlalchemy as sql
from sqlalchemy import text

from ai_service.db.base import Base
from ai_service.db.engine import make_owner_engine
from ai_service.logging import configure_logging, get_logger

CSV_FILES = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}
GEOLOCATION_CSV = "olist_geolocation_dataset.csv"

# Canonical Olist release row counts.
EXPECTED_COUNTS = {
    "orders": 99_441,
    "order_items": 112_650,
    "order_payments": 103_886,
    "order_reviews": 99_224,
    "customers": 99_441,
    "products": 32_951,
    "sellers": 3_095,
    "category_translation": 71,
}


def _convert_dtypes(df: pd.DataFrame, table_name: str) -> pd.DataFrame:
    """Convert raw string columns to the types declared in the Olist mappings.

    CSVs are read with dtype=str (preserves ids/zip prefixes verbatim); this
    converts timestamps/numerics so PostgreSQL accepts them without implicit casts.
    """
    table = Base.metadata.tables[f"olist.{table_name}"]
    for col in table.columns:
        if col.name not in df.columns:
            continue  # e.g. geolocation.id (autoincrement, not in the CSV)
        if isinstance(col.type, sql.DateTime):
            df[col.name] = pd.to_datetime(df[col.name])
        elif isinstance(col.type, sql.Integer):
            df[col.name] = pd.to_numeric(df[col.name]).astype("Int64")
        elif isinstance(col.type, (sql.Float, sql.Numeric)):
            df[col.name] = pd.to_numeric(df[col.name])
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--folder", default="data/olist-brazilian-ecommerce", help="Folder containing the Olist CSVs"
    )
    parser.add_argument(
        "--drop-existing", action="store_true", help="Drop and recreate olist tables before loading"
    )
    parser.add_argument(
        "--with-geolocation", action="store_true", help="Also load the ~1M-row geolocation CSV"
    )
    args = parser.parse_args()

    configure_logging()
    log = get_logger("ingest_olist")
    folder = Path(args.folder)
    if not folder.is_dir():
        log.error("folder_not_found", folder=str(folder))
        return 1

    files = dict(CSV_FILES)
    if args.with_geolocation:
        files["geolocation"] = GEOLOCATION_CSV
    missing = [name for name, fname in files.items() if not (folder / fname).is_file()]
    if missing:
        log.error("csv_files_missing", tables=missing, folder=str(folder))
        return 1

    engine = make_owner_engine()
    olist_tables = [t for t in Base.metadata.tables.values() if t.schema == "olist"]
    if args.drop_existing:
        log.info("dropping_existing_tables")
        # demo_order_aliases has an FK into olist.orders — drop it first.
        # Re-run scripts/seed_demo.py afterwards to restore the alias.
        from ai_service.db.models import DemoOrderAlias

        Base.metadata.drop_all(engine, tables=[DemoOrderAlias.__table__], checkfirst=True)
        Base.metadata.drop_all(engine, tables=olist_tables)
    Base.metadata.create_all(engine, tables=olist_tables)

    with engine.connect() as conn:
        for table in files:
            count = conn.execute(text(f'SELECT COUNT(*) FROM olist."{table}"')).scalar_one()  # noqa: S608 - table names are our own constants
            if count > 0:
                log.error("table_not_empty", table=table, count=count, hint="use --drop-existing to reload")
                return 1

    failures: list[str] = []
    for table, fname in files.items():
        started = time.perf_counter()
        # dtype=str keeps ids and zip prefixes verbatim; empty fields stay NaN -> NULL.
        df = pd.read_csv(folder / fname, dtype=str)
        df = _convert_dtypes(df, table)
        df.to_sql(
            table, engine, schema="olist", if_exists="append", index=False, chunksize=5_000, method="multi"
        )
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        with engine.connect() as conn:
            loaded = conn.execute(text(f'SELECT COUNT(*) FROM olist."{table}"')).scalar_one()  # noqa: S608
        expected = EXPECTED_COUNTS.get(table)
        status = "ok"
        if expected is not None and loaded != expected:
            status = "count_mismatch"
            failures.append(f"{table}: expected {expected}, loaded {loaded}")
        log.info(
            "table_loaded", table=table, rows=loaded, expected=expected, status=status, elapsed_ms=elapsed_ms
        )

    if failures:
        log.error("ingestion_failed_validation", failures=failures)
        return 1
    log.info("ingestion_complete", tables=len(files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
