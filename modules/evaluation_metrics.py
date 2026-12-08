"""
Evaluation metrics for NL2SQL.

Exact string match under-counts correct queries (equivalent SQL can be written many
ways), so the main metric is *execution accuracy*: the generated query and the gold
query are both executed and their results compared.

* ``normalized_sql``     – canonical SQL via SQLGlot (for exact-match statistics).
* ``results_match``      – execution-based comparison with several match modes:
    result          every gold column has a value-equivalent column in the prediction
                    (multiset of values, numbers rounded) and row counts are equal;
                    extra predicted columns are allowed; column names are ignored.
    ordered         as ``result`` and the first gold column has the same order.
    row_count       only the number of rows must be equal.
    characteristics only the expected characteristics must hold.
"""

from __future__ import annotations

from collections import Counter

import pandas as pd
import sqlglot


def normalized_sql(sql: str) -> str:
    try:
        tree = sqlglot.parse_one(sql.strip().rstrip(";"), read="sqlite")
        return " ".join(tree.sql(dialect="sqlite", normalize=True).lower().split())
    except Exception:
        return " ".join(sql.lower().strip().rstrip(";").split())


def exact_match(predicted: str, gold: str) -> bool:
    return normalized_sql(predicted) == normalized_sql(gold)


def _canon(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (int, float)):
        return round(float(value), 2)
    try:
        return round(float(value), 2)  # numeric strings such as '2017'
    except (TypeError, ValueError):
        return str(value).strip().lower()


def _column_values(df: pd.DataFrame, col) -> list:
    return [_canon(v) for v in df[col].tolist()]


def _find_matching_column(gold_vals: list, pred: pd.DataFrame, used: set) -> str | None:
    target = Counter(gold_vals)
    for col in pred.columns:
        if col in used:
            continue
        if Counter(_column_values(pred, col)) == target:
            return col
    return None


def check_characteristics(pred: pd.DataFrame, expected: dict) -> tuple[bool, str]:
    n = len(pred)
    if "rows" in expected and n != expected["rows"]:
        return False, f"expected {expected['rows']} rows, got {n}"
    if "min_rows" in expected and n < expected["min_rows"]:
        return False, f"expected at least {expected['min_rows']} rows, got {n}"
    if "max_rows" in expected and n > expected["max_rows"]:
        return False, f"expected at most {expected['max_rows']} rows, got {n}"
    if "numeric_columns_min" in expected:
        numeric = sum(1 for c in pred.columns if pd.to_numeric(pred[c], errors="coerce").notna().any())
        if numeric < expected["numeric_columns_min"]:
            return False, "not enough numeric columns"
    return True, "characteristics satisfied"


def results_match(pred: pd.DataFrame, gold: pd.DataFrame, mode: str = "result", expected: dict | None = None) -> tuple[bool, str]:
    expected = expected or {}
    if mode == "characteristics":
        return check_characteristics(pred, expected)
    if mode == "row_count":
        return (len(pred) == len(gold), f"rows {len(pred)} vs gold {len(gold)}")
    if len(pred) != len(gold):
        return False, f"row count differs ({len(pred)} vs gold {len(gold)})"
    used: set = set()
    first_match = None
    for i, gcol in enumerate(gold.columns):
        match = _find_matching_column(_column_values(gold, gcol), pred, used)
        if match is None:
            return False, f"no column in the prediction matches gold column '{gcol}'"
        used.add(match)
        if i == 0:
            first_match = match
    if mode == "ordered" and first_match is not None:
        if _column_values(pred, first_match) != _column_values(gold, gold.columns[0]):
            return False, "same values but different order"
    return True, "results match"
