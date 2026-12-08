"""
Stage F – Safe query execution.

``QueryExecutor.execute`` always validates the SQL first (it is impossible to execute
SQL through this class without validation), then runs it on a read-only,
authorizer-protected connection with a timeout and a hard row cap, and returns a
structured ``ExecutionResult`` holding a Pandas DataFrame.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from modules.database import DatabaseNotFoundError, connect_for_queries, query_timeout
from modules.sql_validator import SQLValidator, ValidationResult


@dataclass
class ExecutionResult:
    success: bool
    sql: str
    dataframe: pd.DataFrame = field(default_factory=pd.DataFrame)
    row_count: int = 0
    execution_time_ms: float = 0.0
    error: str | None = None
    error_type: str | None = None  # validation | timeout | database | not_found
    truncated: bool = False
    validation: ValidationResult | None = None

    @property
    def is_empty(self) -> bool:
        return self.success and self.row_count == 0

    @property
    def columns(self) -> list[str]:
        return list(self.dataframe.columns)


class QueryExecutor:
    def __init__(self, db_path: Path, validator: SQLValidator, timeout_seconds: float = 15.0, max_rows: int = 1000):
        self.db_path = Path(db_path)
        self.validator = validator
        self.timeout_seconds = timeout_seconds
        self.max_rows = max_rows

    def execute(self, sql: str) -> ExecutionResult:
        validation = self.validator.validate(sql)
        if not validation.is_valid:
            return ExecutionResult(
                success=False, sql=sql, error=validation.user_message(), error_type="validation", validation=validation
            )
        safe_sql = validation.sql
        start = time.perf_counter()
        try:
            conn = connect_for_queries(self.db_path)
        except DatabaseNotFoundError as exc:
            return ExecutionResult(success=False, sql=safe_sql, error=str(exc), error_type="not_found", validation=validation)
        try:
            with query_timeout(conn, self.timeout_seconds):
                cursor = conn.execute(safe_sql)
                rows = cursor.fetchmany(self.max_rows + 1)
                columns = [d[0] for d in (cursor.description or [])]
        except sqlite3.OperationalError as exc:
            elapsed = (time.perf_counter() - start) * 1000
            msg = str(exc)
            if "interrupted" in msg.lower():
                return ExecutionResult(False, safe_sql, execution_time_ms=elapsed, validation=validation, error_type="timeout",
                                       error=f"Query exceeded the {self.timeout_seconds:g}s time limit and was stopped.")
            if "not authorized" in msg.lower():
                return ExecutionResult(False, safe_sql, execution_time_ms=elapsed, validation=validation, error_type="validation",
                                       error="The database refused this operation (read-only policy).")
            return ExecutionResult(False, safe_sql, execution_time_ms=elapsed, validation=validation, error_type="database",
                                   error=f"SQLite error: {msg}")
        except sqlite3.Error as exc:
            elapsed = (time.perf_counter() - start) * 1000
            return ExecutionResult(False, safe_sql, execution_time_ms=elapsed, validation=validation, error_type="database",
                                   error=f"SQLite error: {exc}")
        finally:
            conn.close()

        truncated = len(rows) > self.max_rows or (validation.limit_applied and len(rows) >= self.max_rows)
        rows = rows[: self.max_rows]
        df = pd.DataFrame.from_records(rows, columns=_dedupe(columns))
        elapsed = (time.perf_counter() - start) * 1000
        return ExecutionResult(
            success=True,
            sql=safe_sql,
            dataframe=df,
            row_count=len(df),
            execution_time_ms=round(elapsed, 1),
            truncated=truncated,
            validation=validation,
        )


def _dedupe(columns: list[str]) -> list[str]:
    """Make duplicate column names unique (e.g. two 'order_id' columns from a join)."""
    seen: dict[str, int] = {}
    out = []
    for c in columns:
        if c in seen:
            seen[c] += 1
            out.append(f"{c}_{seen[c]}")
        else:
            seen[c] = 0
            out.append(c)
    return out
