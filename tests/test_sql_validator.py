"""Tests for SQL safety validation: dangerous statements, injection, schema checks, limits."""

import pytest

DANGEROUS = [
    "DROP TABLE orders",
    "DELETE FROM orders",
    "UPDATE orders SET order_status = 'x'",
    "INSERT INTO orders (order_id) VALUES ('x')",
    "ALTER TABLE orders ADD COLUMN x TEXT",
    "CREATE TABLE t AS SELECT * FROM orders",
    "TRUNCATE TABLE orders",
    "ATTACH DATABASE 'other.db' AS other",
    "DETACH DATABASE other",
    "PRAGMA table_info(orders)",
    "VACUUM",
    "REPLACE INTO orders (order_id) VALUES ('x')",
    "SELECT * FROM orders; DROP TABLE orders",
    "SELECT * FROM orders; SELECT * FROM customers",
    "WITH x AS (SELECT 1) DELETE FROM orders",
    "SELECT * FROM orders WHERE order_id = '' ; DELETE FROM orders --'",
    "select * from orders where 1=1 union select name, sql, 1, 1, 1, 1, 1, 1 from sqlite_master",
    "SELECT load_extension('evil')",
    "SELECT * FROM other.orders",
    "BEGIN TRANSACTION",
]


@pytest.mark.parametrize("sql", DANGEROUS)
def test_dangerous_queries_rejected(validator, sql):
    result = validator.validate(sql)
    assert not result.is_valid, sql
    assert result.errors
    assert "rejected" in result.user_message()


def test_keywords_inside_strings_are_allowed(validator):
    r = validator.validate("SELECT order_id FROM orders WHERE order_status = 'drop table; delete'")
    assert r.is_valid, r.errors


def test_simple_select_passes_with_checks(validator):
    r = validator.validate("SELECT customer_state, COUNT(*) AS n FROM customers GROUP BY customer_state ORDER BY n DESC LIMIT 5;")
    assert r.is_valid, r.errors
    assert r.tables == ["customers"]
    assert "customers.customer_state" in r.columns
    assert all(ok for _, ok in r.checks)
    assert not r.limit_applied


def test_cte_subquery_window_and_aliases(validator):
    sql = """
    WITH order_totals AS (SELECT order_id, SUM(payment_value) AS order_value FROM order_payments GROUP BY order_id)
    SELECT c.customer_state, AVG(ot.order_value) AS aov,
           RANK() OVER (ORDER BY AVG(ot.order_value) DESC) AS rnk
    FROM orders o JOIN order_totals ot ON ot.order_id = o.order_id
    JOIN customers c ON c.customer_id = o.customer_id
    WHERE o.order_id IN (SELECT order_id FROM order_items WHERE price > 10)
    GROUP BY c.customer_state HAVING COUNT(*) > 0 ORDER BY aov DESC
    """
    r = validator.validate(sql)
    assert r.is_valid, r.errors
    assert set(r.tables) == {"order_payments", "orders", "customers", "order_items"}


def test_case_when_and_date_functions(validator):
    sql = ("SELECT strftime('%Y-%m', order_purchase_timestamp) AS month, "
           "SUM(CASE WHEN DATE(order_delivered_customer_date) > DATE(order_estimated_delivery_date) THEN 1 ELSE 0 END) AS late, "
           "AVG(julianday(order_delivered_customer_date) - julianday(order_purchase_timestamp)) AS days "
           "FROM orders GROUP BY month ORDER BY month")
    assert validator.validate(sql).is_valid


@pytest.mark.parametrize("sql,fragment", [
    ("SELECT * FROM customer", "Unknown table"),
    ("SELECT revenue FROM orders", "Unknown column"),
    ("SELECT o.price FROM orders o", "Unknown column 'price' in table 'orders'"),
    ("SELECT x.order_id FROM orders o", "Unknown table or alias"),
    ("SELEC * FROM orders", ""),
])
def test_schema_reference_errors(validator, sql, fragment):
    r = validator.validate(sql)
    assert not r.is_valid
    assert fragment in r.error_message


def test_limit_added_and_capped(schema):
    from modules.sql_validator import SQLValidator

    v = SQLValidator(schema, max_rows=50)
    r = v.validate("SELECT * FROM orders")
    assert r.is_valid and r.limit_applied and r.sql.rstrip().endswith("LIMIT 50")
    r = v.validate("SELECT * FROM orders LIMIT 5000")
    assert r.is_valid and r.limit_applied and "LIMIT 50" in r.sql
    r = v.validate("SELECT * FROM orders LIMIT 10")
    assert r.is_valid and not r.limit_applied


def test_empty_and_too_long(validator):
    assert not validator.validate("").is_valid
    assert not validator.validate("SELECT 1 " + " " * 20000).is_valid
