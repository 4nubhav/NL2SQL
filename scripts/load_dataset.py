"""
Load the real Olist Brazilian E-Commerce CSV files into a SQLite database.

Usage:
    python scripts/load_dataset.py                 # data/raw -> data/database/olist.db
    python scripts/load_dataset.py --raw-dir DIR --db PATH

Behaviour:
* Only real CSV files are loaded. Nothing is synthesised: if files are missing the
  script prints download instructions and loads only what exists (or exits).
* A Kaggle zip archive (``brazilian-ecommerce.zip``/``archive.zip``) placed in the raw
  directory is extracted automatically.
* Columns get proper SQLite types; empty strings become NULL; timestamps are normalised
  to ISO ``YYYY-MM-DD HH:MM:SS`` so SQLite date functions work; zip prefixes keep
  their leading zeros.
* Primary keys, foreign keys and indexes are created. Duplicate primary keys are
  dropped (and reported). Foreign-key orphans are reported but kept, because they are
  part of the real data.
* The database is written to a temporary file and atomically moved into place.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import settings  # noqa: E402
from modules.olist_schema import (  # noqa: E402
    EXPECTED_CSV_FILES,
    TABLE_SPECS,
    TableSpec,
    create_index_sql,
    create_table_sql,
)

KAGGLE_URL = "https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce"

DOWNLOAD_INSTRUCTIONS = f"""
The Olist dataset CSV files were not found.

How to get them:
  1. Open {KAGGLE_URL}
  2. Sign in to Kaggle and click "Download" (you get a zip archive).
  3. Extract the CSV files (or just drop the zip) into:
         {{raw_dir}}
  4. Run again:  python scripts/load_dataset.py

Alternatively, with the Kaggle CLI configured (~/.kaggle/kaggle.json):
  kaggle datasets download -d olistbr/brazilian-ecommerce -p data/raw --unzip

Expected files:
""" + "\n".join(f"  - {name}" for name in EXPECTED_CSV_FILES)


@dataclass
class TableLoadReport:
    table: str
    csv_file: str
    rows_read: int = 0
    rows_loaded: int = 0
    duplicate_keys_dropped: int = 0
    null_counts: dict[str, int] = field(default_factory=dict)
    unparseable_dates: dict[str, int] = field(default_factory=dict)


@dataclass
class LoadReport:
    database_path: Path
    tables: list[TableLoadReport] = field(default_factory=list)
    missing_files: list[str] = field(default_factory=list)
    orphan_foreign_keys: dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0

    @property
    def total_rows(self) -> int:
        return sum(t.rows_loaded for t in self.tables)


def find_missing_files(raw_dir: Path) -> list[str]:
    return [name for name in EXPECTED_CSV_FILES if not (raw_dir / name).is_file()]


def extract_archives(raw_dir: Path) -> list[str]:
    """Extract any Kaggle zip archive in raw_dir that contains the expected CSV files."""
    extracted: list[str] = []
    for archive in sorted(raw_dir.glob("*.zip")):
        try:
            with zipfile.ZipFile(archive) as zf:
                for member in zf.namelist():
                    base = Path(member).name
                    # Only extract the known CSV names; never write paths taken from the archive.
                    if base in EXPECTED_CSV_FILES and not (raw_dir / base).exists():
                        with zf.open(member) as src, open(raw_dir / base, "wb") as dst:
                            dst.write(src.read())
                        extracted.append(base)
        except zipfile.BadZipFile:
            print(f"[warn] {archive.name} is not a valid zip archive; skipped.")
    return extracted


def _clean_frame(df: pd.DataFrame, spec: TableSpec, report: TableLoadReport) -> pd.DataFrame:
    """Rename, type-convert and normalise one raw CSV frame according to its spec."""
    df.columns = [str(c).strip().lstrip("﻿") for c in df.columns]
    rename = {c.source_name: c.name for c in spec.columns if c.source_name}
    df = df.rename(columns=rename)

    missing_cols = [c.name for c in spec.columns if c.name not in df.columns]
    if missing_cols:
        raise ValueError(f"{spec.csv_file} is missing expected columns: {missing_cols}")
    df = df[[c.name for c in spec.columns]].copy()

    for col in spec.columns:
        series = df[col.name]
        if col.sql_type == "TEXT":
            series = series.astype("string").str.strip()
            series = series.mask(series == "", pd.NA)
            if col.zero_pad:
                series = series.str.zfill(col.zero_pad)
            if col.is_date:
                parsed = pd.to_datetime(series, errors="coerce", format="ISO8601")
                bad = int((series.notna() & parsed.isna()).sum())
                if bad:
                    report.unparseable_dates[col.name] = bad
                series = parsed.dt.strftime("%Y-%m-%d %H:%M:%S").astype("string")
                series = series.mask(parsed.isna(), pd.NA)
        elif col.sql_type == "INTEGER":
            series = pd.to_numeric(series, errors="coerce").round().astype("Int64")
        elif col.sql_type == "REAL":
            series = pd.to_numeric(series, errors="coerce").astype("Float64")
        df[col.name] = series

    # Drop rows whose primary key is incomplete, then duplicate keys.
    if spec.primary_key:
        before = len(df)
        df = df.dropna(subset=list(spec.primary_key))
        df = df.drop_duplicates(subset=list(spec.primary_key), keep="first")
        report.duplicate_keys_dropped = before - len(df)

    report.null_counts = {c: int(n) for c, n in df.isna().sum().items() if n}
    return df


def _to_records(df: pd.DataFrame) -> list[tuple]:
    """Convert a frame to python tuples with None for missing values."""
    obj = df.astype(object).where(df.notna(), None)
    return [tuple(row) for row in obj.itertuples(index=False, name=None)]


def load_table(conn: sqlite3.Connection, spec: TableSpec, csv_path: Path, chunk_size: int = 50_000) -> TableLoadReport:
    report = TableLoadReport(table=spec.name, csv_file=spec.csv_file)
    raw = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    report.rows_read = len(raw)
    df = _clean_frame(raw, spec, report)

    conn.execute(create_table_sql(spec))
    placeholders = ", ".join("?" for _ in spec.columns)
    columns = ", ".join(f'"{c.name}"' for c in spec.columns)
    insert_sql = f'INSERT INTO "{spec.name}" ({columns}) VALUES ({placeholders})'
    for start in range(0, len(df), chunk_size):
        conn.executemany(insert_sql, _to_records(df.iloc[start:start + chunk_size]))
    for stmt in create_index_sql(spec):
        conn.execute(stmt)
    report.rows_loaded = len(df)
    return report


def count_orphans(conn: sqlite3.Connection, loaded_tables: set[str]) -> dict[str, int]:
    """Count foreign-key values that do not resolve (reported, not deleted)."""
    orphans: dict[str, int] = {}
    for spec in TABLE_SPECS:
        if spec.name not in loaded_tables:
            continue
        for column, ref_table, ref_column in spec.foreign_keys:
            if ref_table not in loaded_tables:
                continue
            sql = (
                f'SELECT COUNT(*) FROM "{spec.name}" t WHERE t."{column}" IS NOT NULL '
                f'AND NOT EXISTS (SELECT 1 FROM "{ref_table}" r WHERE r."{ref_column}" = t."{column}")'
            )
            n = conn.execute(sql).fetchone()[0]
            if n:
                orphans[f"{spec.name}.{column} -> {ref_table}.{ref_column}"] = n
    return orphans


def build_database(raw_dir: Path, db_path: Path, allow_partial: bool = True) -> LoadReport:
    """Build olist.db from the CSV files in raw_dir. Raises FileNotFoundError if none exist."""
    start = time.perf_counter()
    raw_dir.mkdir(parents=True, exist_ok=True)
    extract_archives(raw_dir)
    missing = find_missing_files(raw_dir)
    report = LoadReport(database_path=db_path, missing_files=missing)

    if len(missing) == len(EXPECTED_CSV_FILES):
        raise FileNotFoundError(DOWNLOAD_INSTRUCTIONS.format(raw_dir=raw_dir))
    if missing and not allow_partial:
        raise FileNotFoundError(
            "Some CSV files are missing: " + ", ".join(missing) + "\n" + DOWNLOAD_INSTRUCTIONS.format(raw_dir=raw_dir)
        )

    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.with_suffix(db_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    conn = sqlite3.connect(tmp_path)
    try:
        conn.execute("PRAGMA foreign_keys = OFF")  # real data contains a few orphans; we report them
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("PRAGMA synchronous = OFF")
        loaded: set[str] = set()
        for spec in TABLE_SPECS:
            csv_path = raw_dir / spec.csv_file
            if not csv_path.is_file():
                continue
            print(f"[load] {spec.csv_file:45s} -> {spec.name}")
            table_report = load_table(conn, spec, csv_path)
            report.tables.append(table_report)
            loaded.add(spec.name)
            conn.commit()
        report.orphan_foreign_keys = count_orphans(conn, loaded)
        conn.execute("ANALYZE")
        conn.commit()
    except Exception:
        conn.close()
        tmp_path.unlink(missing_ok=True)
        raise
    conn.close()
    os.replace(tmp_path, db_path)
    report.seconds = time.perf_counter() - start
    return report


def print_report(report: LoadReport) -> None:
    print("\n=== Load report ===")
    print(f"Database: {report.database_path}")
    print(f"{'table':38s} {'read':>9s} {'loaded':>9s} {'dup-keys':>9s}")
    for t in report.tables:
        print(f"{t.table:38s} {t.rows_read:9,d} {t.rows_loaded:9,d} {t.duplicate_keys_dropped:9,d}")
        if t.unparseable_dates:
            print(f"    unparseable dates set to NULL: {t.unparseable_dates}")
    print(f"Total rows loaded: {report.total_rows:,d} in {report.seconds:.1f}s")
    if report.orphan_foreign_keys:
        print("Foreign-key values without a matching parent (kept, as in the source data):")
        for k, v in report.orphan_foreign_keys.items():
            print(f"    {k}: {v:,d}")
    if report.missing_files:
        print("[warn] Missing CSV files (tables not created): " + ", ".join(report.missing_files))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Load Olist CSV files into SQLite.")
    parser.add_argument("--raw-dir", type=Path, default=settings.raw_data_dir)
    parser.add_argument("--db", type=Path, default=settings.database_path)
    parser.add_argument("--strict", action="store_true", help="fail if any CSV file is missing")
    args = parser.parse_args(argv)
    try:
        report = build_database(args.raw_dir, args.db, allow_partial=not args.strict)
    except FileNotFoundError as exc:
        print(str(exc))
        return 1
    except ValueError as exc:
        print(f"[error] {exc}")
        return 2
    print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
