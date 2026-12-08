"""Tests for dataset loading, dynamic schema inspection and schema retrieval."""

import sqlite3

import pytest

from modules.nlp_processor import normalize_question
from modules.schema_retriever import SchemaInspector, SchemaRetriever
from scripts.load_dataset import build_database
from tests.conftest import write_fixture_csvs


def test_loader_types_dates_keys(fixture_db):
    conn = sqlite3.connect(fixture_db)
    # renamed typo columns, zero-padded zips, ISO dates, NULL for empty strings
    assert conn.execute("SELECT product_name_length FROM products WHERE product_id='tp1'").fetchone()[0] == 40
    assert conn.execute("SELECT customer_zip_code_prefix FROM customers WHERE customer_id='tc1'").fetchone()[0] == "01001"
    assert conn.execute("SELECT order_approved_at FROM orders WHERE order_id='to4'").fetchone()[0] is None
    assert conn.execute("SELECT typeof(price) FROM order_items LIMIT 1").fetchone()[0] == "real"
    # duplicate review primary key was dropped
    assert conn.execute("SELECT COUNT(*) FROM order_reviews WHERE review_id='tr5'").fetchone()[0] == 1
    # BOM in the translation header handled
    assert conn.execute("SELECT COUNT(*) FROM product_category_name_translation").fetchone()[0] == 3
    indexes = [r[1] for r in conn.execute("PRAGMA index_list('order_items')")]
    assert any("seller_id" in i for i in indexes)


def test_loader_missing_all_files_gives_instructions(tmp_path):
    with pytest.raises(FileNotFoundError) as exc:
        build_database(tmp_path / "raw", tmp_path / "x.db")
    assert "kaggle.com/datasets/olistbr/brazilian-ecommerce" in str(exc.value)
    assert not (tmp_path / "x.db").exists()


def test_loader_partial_files_creates_only_available_tables(tmp_path):
    raw = write_fixture_csvs(tmp_path / "raw", skip=("olist_geolocation_dataset.csv", "olist_sellers_dataset.csv"))
    report = build_database(raw, tmp_path / "p.db")
    assert set(report.missing_files) == {"olist_geolocation_dataset.csv", "olist_sellers_dataset.csv"}
    schema = SchemaInspector(tmp_path / "p.db").inspect()
    assert not schema.has_table("sellers")
    # FK to a table that was not loaded is not reported
    assert all(fk.ref_table != "sellers" for fk in schema.foreign_keys)


def test_inspector_reads_schema_dynamically(schema):
    assert set(schema.table_names) == {
        "customers", "orders", "order_items", "order_payments", "order_reviews",
        "products", "sellers", "geolocation", "product_category_name_translation",
    }
    items = schema.get_table("order_items")
    assert items.primary_key == ["order_id", "order_item_id"]
    assert {(f.column, f.ref_table) for f in items.foreign_keys} == {("order_id", "orders"), ("product_id", "products"), ("seller_id", "sellers")}
    assert items.column("price").data_type == "REAL"
    assert items.column("price").description
    assert schema.get_table("orders").row_count == 7


def test_join_path_finds_bridge_tables(schema):
    r = SchemaRetriever(schema)
    path = r.shortest_join_path("customers", "products")
    tables = {t for fk in path for t in (fk.table, fk.ref_table)}
    assert tables == {"customers", "orders", "order_items", "products"}


@pytest.mark.parametrize("question,hints,must_have", [
    ("Which states have the highest number of customers?", ["customers"], {"customers"}),
    ("Which product categories generate the highest revenue?", ["order_items", "products"], {"order_items", "products", "product_category_name_translation"}),
    ("Revenue by customer state", ["order_items", "customers"], {"order_items", "orders", "customers"}),
    ("Which payment method is most commonly used?", [], {"order_payments"}),
])
def test_retrieval_selects_minimal_connected_tables(schema, question, hints, must_have):
    p = normalize_question(question)
    rs = SchemaRetriever(schema).retrieve(p.normalized, p.stems, hints)
    assert must_have <= set(rs.table_names)
    assert "geolocation" not in rs.table_names
    assert len(rs.table_names) <= 5
    text = rs.to_prompt_text()
    assert "TABLE" in text and (len(rs.table_names) == 1 or "JOIN RELATIONSHIPS" in text)


def test_retrieval_without_hints_uses_keywords(schema):
    p = normalize_question("average review score")
    rs = SchemaRetriever(schema).retrieve(p.normalized, p.stems)
    assert rs.table_names[0] == "order_reviews"
    assert "order_reviews.review_score" in rs.relevant_columns
