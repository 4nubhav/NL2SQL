"""Tests for question normalisation, intent classification and entity extraction."""

import pytest

from modules.entity_extractor import EntityExtractor
from modules.intent_classifier import IntentClassifier
from modules.nlp_processor import QuestionProcessingError, normalize_question, stem


def analyse(q):
    p = normalize_question(q)
    i = IntentClassifier().classify(p)
    return p, i, EntityExtractor().extract(p, i)


def test_normalisation_preserves_meaning():
    p = normalize_question("  What’s   the  top five   sellers??  ")
    assert p.normalized == "What is the top 5 sellers?"
    assert "converted number words to digits" in p.transformations
    assert 5.0 in p.numbers


def test_normalisation_rejects_empty_and_oversized():
    with pytest.raises(QuestionProcessingError):
        normalize_question("   ")
    with pytest.raises(QuestionProcessingError):
        normalize_question("x" * 5000)


def test_stemmer():
    assert stem("categories") == "category"
    assert stem("sellers") == "seller"
    assert stem("status") == "status"


def test_spec_example_frame():
    _, intent, frame = analyse("Show the top 5 cities with the highest number of customers.")
    assert intent.primary == "ranking"
    assert frame.entity == "customers"
    assert frame.metric == "customer_count"
    assert frame.group_by == ["customer_city"]
    assert frame.aggregation == "COUNT"
    assert frame.sort == "DESC"
    assert frame.limit == 5


@pytest.mark.parametrize("question,intent", [
    ("Show monthly revenue trends.", "trend_analysis"),
    ("How many unique customers are there?", "counting"),
    ("Compare review scores for early and late deliveries.", "comparison"),
    ("What is the relationship between delivery delays and review scores?", "comparison"),
    ("Which sellers generate the highest revenue?", "ranking"),
    ("Calculate the average delivery time.", "aggregation"),
    ("Which states have the longest average delivery times?", "ranking"),
    ("List orders placed in 2017 with status canceled", "time_based"),
])
def test_intent_classification(question, intent):
    _, i, _ = analyse(question)
    assert i.primary == intent, (i.primary, i.scores)


@pytest.mark.parametrize("question,metric,group", [
    ("Show monthly revenue trends.", "revenue", "purchase_month"),
    ("Which payment methods are most popular?", "payment_count", "payment_type"),
    ("Calculate average payment value by payment type.", "avg_payment_value", "payment_type"),
    ("Which states have the longest average delivery times?", "avg_delivery_days", "customer_state"),
    ("Which sellers generate the highest revenue?", "revenue", "seller"),
    ("Which product categories generate the highest revenue?", "revenue", "product_category"),
    ("Show the number of sellers by state", "seller_count", "seller_state"),
])
def test_metric_and_grouping(question, metric, group):
    _, _, f = analyse(question)
    assert f.metric == metric
    assert group in f.group_by


def test_filters_and_time_period():
    _, _, f = analyse("How many delivered orders paid by credit card were placed in 2018 by customers in SP?")
    values = {(x["column"], x["value"]) for x in f.filters}
    assert ("orders.order_status", "delivered") in values
    assert ("order_payments.payment_type", "credit_card") in values
    assert ("customers.customer_state", "SP") in values
    assert f.time_period["years"] == [2018]
    assert {"orders", "order_payments", "customers"} <= set(f.relevant_tables)


def test_ascending_sort_and_limit_after_number():
    _, _, f = analyse("Show the 3 lowest rated product categories")
    assert f.sort == "ASC"
    assert f.limit == 3


def test_how_many_overrides_other_metrics():
    _, _, f = analyse("How many customers placed orders in 2017?")
    assert f.metric == "customer_count"
