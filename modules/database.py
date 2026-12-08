"""
Database connectivity with defence-in-depth for LLM-generated SQL.

Two kinds of connection are provided:

* ``connect_for_inspection`` – read-only connection used by the schema inspector
  (PRAGMA access is needed to read table/column/key metadata).
* ``connect_for_queries`` – read-only connection used to run user/LLM queries.
  On top of the ``mode=ro`` URI it installs:
    - a SQLite *authorizer* that allows only SELECT/READ/FUNCTION/RECURSIVE actions,
      blocks reads of internal ``sqlite_*`` tables and dangerous functions;
    - a *progress handler* that aborts queries exceeding the timeout;
    - ``PRAGMA query_only`` as a further write barrier.
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

# Authorizer action codes (constant values from sqlite3.h; read from the module when present)
_SQLITE_SELECT = getattr(sqlite3, "SQLITE_SELECT", 21)
_SQLITE_READ = getattr(sqlite3, "SQLITE_READ", 20)
_SQLITE_FUNCTION = getattr(sqlite3, "SQLITE_FUNCTION", 31)
_SQLITE_RECURSIVE = getattr(sqlite3, "SQLITE_RECURSIVE", 33)

ALLOWED_ACTIONS = {_SQLITE_SELECT, _SQLITE_READ, _SQLITE_FUNCTION, _SQLITE_RECURSIVE}

BLOCKED_FUNCTIONS = {
    "load_extension", "readfile", "writefile", "edit", "fts3_tokenizer",
    "sqlite_compileoption_get", "sqlite_compileoption_used", "sqlite_offset",
    "zipfile", "sqlar_compress", "sqlar_uncompress",
}


class DatabaseNotFoundError(FileNotFoundError):
    """Raised when olist.db has not been created yet."""


class QueryTimeoutError(sqlite3.OperationalError):
    """Raised when a query exceeds the configured execution time."""


def _ro_uri(db_path: Path) -> str:
    return f"{Path(db_path).resolve().as_uri()}?mode=ro"


def _ensure_exists(db_path: Path) -> None:
    if not Path(db_path).is_file():
        raise DatabaseNotFoundError(
            f"Database not found at {db_path}. Place the Olist CSV files in data/raw "
            "and run: python scripts/load_dataset.py"
        )


def query_authorizer(action: int, arg1, arg2, db_name, trigger) -> int:
    """SQLite authorizer callback: permit only read-only analytical operations."""
    if action not in ALLOWED_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == _SQLITE_READ and arg1 and str(arg1).lower().startswith("sqlite_"):
        return sqlite3.SQLITE_DENY  # no access to internal catalog tables
    if action == _SQLITE_FUNCTION and arg2 and str(arg2).lower() in BLOCKED_FUNCTIONS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def connect_for_inspection(db_path: Path) -> sqlite3.Connection:
    _ensure_exists(db_path)
    conn = sqlite3.connect(_ro_uri(db_path), uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def connect_for_queries(db_path: Path) -> sqlite3.Connection:
    """Read-only, authorizer-protected connection for executing analytical SQL."""
    _ensure_exists(db_path)
    conn = sqlite3.connect(_ro_uri(db_path), uri=True, check_same_thread=False)
    conn.execute("PRAGMA query_only = ON")  # executed before the authorizer is installed
    try:
        conn.enable_load_extension(False)
    except (AttributeError, sqlite3.NotSupportedError):
        pass
    conn.set_authorizer(query_authorizer)
    return conn


@contextmanager
def query_timeout(conn: sqlite3.Connection, seconds: float) -> Iterator[None]:
    """Abort the running statement once ``seconds`` have elapsed."""
    deadline = time.monotonic() + seconds

    def _handler() -> int:
        return 1 if time.monotonic() > deadline else 0

    conn.set_progress_handler(_handler, 10_000)
    try:
        yield
    finally:
        conn.set_progress_handler(None, 0)


@dataclass
class DatabaseStatus:
    connected: bool
    path: str
    message: str
    tables: dict[str, int] = field(default_factory=dict)  # table -> row count
    size_mb: float = 0.0

    @property
    def table_count(self) -> int:
        return len(self.tables)

    @property
    def total_rows(self) -> int:
        return sum(self.tables.values())


def get_database_status(db_path: Path) -> DatabaseStatus:
    """Connection check plus per-table row counts (used by the dashboard sidebar)."""
    db_path = Path(db_path)
    if not db_path.is_file():
        return DatabaseStatus(
            connected=False,
            path=str(db_path),
            message="Database not found. Download the Olist CSV files into data/raw and run scripts/load_dataset.py.",
        )
    try:
        with connect_for_inspection(db_path) as conn:
            names = [
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                )
            ]
            counts = {n: conn.execute(f'SELECT COUNT(*) FROM "{n}"').fetchone()[0] for n in names}
        return DatabaseStatus(
            connected=True,
            path=str(db_path),
            message="Connected (read-only)",
            tables=counts,
            size_mb=round(db_path.stat().st_size / 1_048_576, 1),
        )
    except sqlite3.Error as exc:
        return DatabaseStatus(connected=False, path=str(db_path), message=f"Database error: {exc}")
