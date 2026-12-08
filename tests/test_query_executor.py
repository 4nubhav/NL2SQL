"""Tests for safe execution, database-level protection, joins, charts and insights."""

import sqlite3

import pandas as pd
import pytest

from modules.chart_generator import available_charts, build_chart, recommend_chart
from modules.database import connect_for_queries
from modules.insight_generator import InsightGenerator, compute_result_facts, rule_based_insights
from modules.query_executor import QueryExecutor


def test_execute_returns_dataframe(executor):
    r = executor.execute("SELECT order_status, COUNT(*) AS n FROM orders GROUP BY order_status ORDER BY n DESC")
    assert r.success and isinstance(r.dataframe, pd.DataFrame)
    assert r.columns == ["order_status", "n"]
    assert r.dataframe.iloc[0].to_dict() == {"order_status": "delivered", "n": 5}
    assert r.execution_time_ms >= 0


def test_empty_result(executor):
    r = executor.execute("SELECT * FROM orders WHERE order_status = 'nonexistent'")
    assert r.success and r.is_empty and r.row_count == 0


def test_executor_never_runs_unvalidated_sql(executor, fixture_db):
    r = executor.execute("DELETE FROM orders")
    assert not r.success and r.error_type == "validation"
    assert sqlite3.connect(fixture_db).execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 7


def test_runtime_error_is_captured(executor):
    r = executor.execute("SELECT CAST(order_id AS INTEGER) / 0 FROM orders WHERE missing_fn(order_id) > 1")
    assert not r.success and r.error_type == "database"
    assert "SQLite error" in r.error


def test_row_limit_enforced(fixture_db, schema):
    from modules.sql_validator import SQLValidator

    ex = QueryExecutor(fixture_db, SQLValidator(schema, max_rows=3), timeout_seconds=5, max_rows=3)
    r = ex.execute("SELECT * FROM order_items")
    assert r.success and r.row_count == 3 and r.truncated


def test_timeout(fixture_db, schema):
    from modules.sql_validator import SQLValidator

    ex = QueryExecutor(fixture_db, SQLValidator(schema), timeout_seconds=0.2, max_rows=10)
    slow = ("WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n WHERE x < 100000000) "
            "SELECT COUNT(*) AS c FROM n")
    r = ex.execute(slow)
    assert not r.success and r.error_type == "timeout"


def test_readonly_connection_and_authorizer_block_writes(fixture_db):
    conn = connect_for_queries(fixture_db)
    for stmt in ("DELETE FROM orders", "CREATE TABLE x(a)", "PRAGMA writable_schema = 1",
                 "ATTACH DATABASE ':memory:' AS m", "SELECT * FROM sqlite_master"):
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute(stmt)
    assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 7
    conn.close()


def test_multi_table_join_without_double_counting(executor):
    # Order to1 has 2 items and 2 payments: naive join would double count.
    naive = executor.execute("SELECT SUM(oi.price) AS s FROM order_items oi JOIN order_payments op ON op.order_id = oi.order_id WHERE oi.order_id = 'to1'")
    correct = executor.execute("WITH p AS (SELECT order_id, SUM(payment_value) AS v FROM order_payments GROUP BY order_id) "
                               "SELECT SUM(oi.price) AS items, MAX(p.v) AS paid FROM order_items oi JOIN p ON p.order_id = oi.order_id WHERE oi.order_id = 'to1'")
    assert naive.dataframe.iloc[0]["s"] == 600.0
    assert correct.dataframe.iloc[0]["items"] == 300.0 and correct.dataframe.iloc[0]["paid"] == 325.0


def test_four_table_join(executor):
    r = executor.execute(
        "SELECT c.customer_state, COALESCE(t.product_category_name_english, 'unknown') AS category, SUM(oi.price) AS revenue "
        "FROM order_items oi JOIN orders o ON o.order_id = oi.order_id JOIN customers c ON c.customer_id = o.customer_id "
        "JOIN products p ON p.product_id = oi.product_id LEFT JOIN product_category_name_translation t "
        "ON t.product_category_name = p.product_category_name GROUP BY 1, 2 ORDER BY revenue DESC")
    assert r.success and r.row_count >= 4


def test_few_shot_examples_are_valid_sql(executor):
    from modules.few_shot_examples import EXAMPLES

    for ex in EXAMPLES:
        r = executor.execute(ex.sql)
        assert r.success, (ex.question, r.error)


def test_benchmark_gold_sql_valid_against_schema(executor):
    import json

    from config import settings

    bench = json.loads(settings.benchmark_path.read_text())
    assert len(bench["questions"]) >= 40
    assert {q["level"] for q in bench["questions"]} == {1, 2, 3, 4, 5}
    for q in bench["questions"]:
        r = executor.execute(q["gold_sql"])
        assert r.success, (q["id"], r.error)


# ---------------------------------------------------------------- charts
@pytest.mark.parametrize("df,question,expected", [
    (pd.DataFrame({"month": ["2017-01", "2017-02", "2017-03"], "revenue": [1.0, 2.0, 3.0]}), "Show monthly revenue trends", "line"),
    (pd.DataFrame({"payment_type": ["credit_card", "boleto", "voucher"], "n": [10, 5, 2]}), "Which payment methods are most popular?", "bar"),
    (pd.DataFrame({"order_status": ["delivered", "shipped", "canceled"], "n": [90, 5, 5]}), "Show the distribution of orders by status", "donut"),
    (pd.DataFrame({"seller_id": [f"s{i}" for i in range(10)], "revenue": list(range(10, 0, -1))}), "Compare the top 10 sellers by revenue", "horizontal_bar"),
    (pd.DataFrame({"avg_delivery_days": [12.5]}), "average delivery time", "metric"),
    (pd.DataFrame({"price": [1.0, 2.0, 5.0], "freight": [0.5, 0.7, 1.1]}), "price vs freight", "scatter"),
    (pd.DataFrame({"total_spent": [10.0, 20.0, 35.0, 50.0]}), "spend distribution", "histogram"),
    (pd.DataFrame({"city": ["a", "b"]}), "list cities", "table"),
])
def test_chart_recommendation(df, question, expected):
    assert recommend_chart(df, question) == expected


def test_chart_build_and_manual_options():
    df = pd.DataFrame({"category": ["a", "b", "c"], "revenue": [3.0, 2.0, 1.0]})
    options = available_charts(df)
    assert {"bar", "horizontal_bar", "pie", "donut"} <= set(options)
    assert "scatter" not in options
    for c in options:
        assert build_chart(df, c) is not None
    neg = pd.DataFrame({"category": ["a", "b"], "delta": [-1.0, 2.0]})
    assert build_chart(neg, "pie") is None
    assert build_chart(pd.DataFrame(), "bar") is None


# ---------------------------------------------------------------- insights
def test_insight_facts_and_rules_reflect_data():
    df = pd.DataFrame({"city": ["sao paulo", "rio de janeiro", "belo horizonte"], "customers": [15000, 8000, 5000]})
    facts = compute_result_facts(df)
    assert facts["top"]["label"] == "sao paulo"
    assert facts["runner_up"]["top_to_runner_up_ratio"] == 1.88
    ins = rule_based_insights("top cities", df, facts)
    assert "sao paulo" in ins.main_finding and "15,000" in ins.main_finding


def test_insights_for_trend_empty_and_single_value():
    trend = pd.DataFrame({"month": ["2017-01", "2017-02", "2017-03"], "revenue": [100.0, 150.0, 120.0]})
    ins = InsightGenerator(None).generate("monthly revenue", "SELECT ...", trend)
    assert "+20.0%" in ins.main_finding and ins.trends
    empty = InsightGenerator(None).generate("q", "SELECT ...", pd.DataFrame({"a": []}))
    assert "insufficient" in empty.main_finding.lower()
    single = InsightGenerator(None).generate("q", "SELECT ...", pd.DataFrame({"avg_days": [12.34]}))
    assert "12.34" in single.main_finding
