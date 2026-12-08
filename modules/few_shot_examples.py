"""
Few-shot NL -> SQL examples for the Olist schema, plus a similarity-based selector.

The examples demonstrate the project's business-metric conventions, in particular
how to avoid double counting in one-to-many joins (pre-aggregating payments and
reviews per order in CTEs before joining them to items).
"""

from __future__ import annotations

from dataclasses import dataclass

from modules.nlp_processor import content_stems


@dataclass(frozen=True)
class FewShotExample:
    question: str
    sql: str
    intent: str
    tables: tuple[str, ...]
    chart: str


EXAMPLES: tuple[FewShotExample, ...] = (
    FewShotExample(
        "Which states have the highest number of customers?",
        "SELECT customer_state, COUNT(DISTINCT customer_unique_id) AS customer_count\n"
        "FROM customers\nGROUP BY customer_state\nORDER BY customer_count DESC\nLIMIT 10;",
        "ranking", ("customers",), "bar",
    ),
    FewShotExample(
        "Show the top 5 product categories by revenue.",
        "SELECT COALESCE(t.product_category_name_english, p.product_category_name, 'unknown') AS category,\n"
        "       ROUND(SUM(oi.price), 2) AS revenue\n"
        "FROM order_items oi\n"
        "JOIN orders o ON o.order_id = oi.order_id\n"
        "JOIN products p ON p.product_id = oi.product_id\n"
        "LEFT JOIN product_category_name_translation t ON t.product_category_name = p.product_category_name\n"
        "WHERE o.order_status NOT IN ('canceled', 'unavailable')\n"
        "GROUP BY category\nORDER BY revenue DESC\nLIMIT 5;",
        "ranking", ("order_items", "orders", "products", "product_category_name_translation"), "horizontal_bar",
    ),
    FewShotExample(
        "Show monthly revenue trends.",
        "SELECT strftime('%Y-%m', o.order_purchase_timestamp) AS month,\n"
        "       ROUND(SUM(oi.price), 2) AS revenue\n"
        "FROM orders o\nJOIN order_items oi ON oi.order_id = o.order_id\n"
        "WHERE o.order_status NOT IN ('canceled', 'unavailable')\n"
        "GROUP BY month\nORDER BY month;",
        "trend_analysis", ("orders", "order_items"), "line",
    ),
    FewShotExample(
        "Calculate the average delivery time.",
        "SELECT ROUND(AVG(julianday(order_delivered_customer_date) - julianday(order_purchase_timestamp)), 2) AS avg_delivery_days\n"
        "FROM orders\nWHERE order_status = 'delivered' AND order_delivered_customer_date IS NOT NULL;",
        "aggregation", ("orders",), "metric",
    ),
    FewShotExample(
        "Which payment method is most commonly used?",
        "SELECT payment_type, COUNT(*) AS payment_count, COUNT(DISTINCT order_id) AS order_count\n"
        "FROM order_payments\nGROUP BY payment_type\nORDER BY payment_count DESC;",
        "ranking", ("order_payments",), "bar",
    ),
    FewShotExample(
        "Find the percentage of orders delivered late.",
        "SELECT ROUND(100.0 * AVG(CASE WHEN DATE(order_delivered_customer_date) > DATE(order_estimated_delivery_date)\n"
        "                              THEN 1.0 ELSE 0.0 END), 2) AS late_delivery_pct\n"
        "FROM orders\nWHERE order_status = 'delivered'\n"
        "  AND order_delivered_customer_date IS NOT NULL\n  AND order_estimated_delivery_date IS NOT NULL;",
        "aggregation", ("orders",), "metric",
    ),
    FewShotExample(
        "Compare review scores for early and late deliveries.",
        "WITH order_review AS (\n"
        "    SELECT order_id, AVG(review_score) AS review_score FROM order_reviews GROUP BY order_id\n"
        "), delivered AS (\n"
        "    SELECT order_id,\n"
        "           CASE WHEN DATE(order_delivered_customer_date) > DATE(order_estimated_delivery_date)\n"
        "                THEN 'late' ELSE 'on time or early' END AS delivery_status\n"
        "    FROM orders\n"
        "    WHERE order_status = 'delivered' AND order_delivered_customer_date IS NOT NULL\n"
        ")\n"
        "SELECT d.delivery_status, COUNT(*) AS orders, ROUND(AVG(r.review_score), 3) AS avg_review_score\n"
        "FROM delivered d JOIN order_review r ON r.order_id = d.order_id\n"
        "GROUP BY d.delivery_status;",
        "comparison", ("orders", "order_reviews"), "bar",
    ),
    FewShotExample(
        "Which sellers generate the highest revenue?",
        "SELECT s.seller_id, s.seller_city, s.seller_state,\n"
        "       ROUND(SUM(oi.price), 2) AS revenue, COUNT(DISTINCT oi.order_id) AS orders\n"
        "FROM order_items oi\nJOIN orders o ON o.order_id = oi.order_id\nJOIN sellers s ON s.seller_id = oi.seller_id\n"
        "WHERE o.order_status NOT IN ('canceled', 'unavailable')\n"
        "GROUP BY s.seller_id, s.seller_city, s.seller_state\nORDER BY revenue DESC\nLIMIT 10;",
        "ranking", ("order_items", "orders", "sellers"), "horizontal_bar",
    ),
    FewShotExample(
        "What is the average order value by customer state?",
        "WITH order_totals AS (\n"
        "    SELECT order_id, SUM(payment_value) AS order_value FROM order_payments GROUP BY order_id\n"
        ")\n"
        "SELECT c.customer_state, COUNT(*) AS orders, ROUND(AVG(ot.order_value), 2) AS avg_order_value\n"
        "FROM orders o\nJOIN order_totals ot ON ot.order_id = o.order_id\nJOIN customers c ON c.customer_id = o.customer_id\n"
        "GROUP BY c.customer_state\nORDER BY avg_order_value DESC;",
        "aggregation", ("orders", "order_payments", "customers"), "bar",
    ),
    FewShotExample(
        "Which product categories have the highest review scores?",
        "WITH order_review AS (\n"
        "    SELECT order_id, AVG(review_score) AS review_score FROM order_reviews GROUP BY order_id\n"
        "), order_category AS (\n"
        "    SELECT DISTINCT oi.order_id,\n"
        "           COALESCE(t.product_category_name_english, p.product_category_name, 'unknown') AS category\n"
        "    FROM order_items oi\n"
        "    JOIN products p ON p.product_id = oi.product_id\n"
        "    LEFT JOIN product_category_name_translation t ON t.product_category_name = p.product_category_name\n"
        ")\n"
        "SELECT oc.category, COUNT(*) AS reviewed_orders, ROUND(AVG(r.review_score), 3) AS avg_review_score\n"
        "FROM order_category oc JOIN order_review r ON r.order_id = oc.order_id\n"
        "GROUP BY oc.category\nHAVING COUNT(*) >= 100\nORDER BY avg_review_score DESC\nLIMIT 10;",
        "ranking", ("order_items", "products", "product_category_name_translation", "order_reviews"), "horizontal_bar",
    ),
    FewShotExample(
        "How many orders were placed in 2017?",
        "SELECT COUNT(*) AS order_count\nFROM orders\nWHERE strftime('%Y', order_purchase_timestamp) = '2017';",
        "counting", ("orders",), "metric",
    ),
    FewShotExample(
        "Show the distribution of orders by status.",
        "SELECT order_status, COUNT(*) AS order_count\nFROM orders\nGROUP BY order_status\nORDER BY order_count DESC;",
        "aggregation", ("orders",), "donut",
    ),
    FewShotExample(
        "Compare monthly order counts in 2017 and 2018.",
        "SELECT strftime('%m', order_purchase_timestamp) AS month,\n"
        "       SUM(CASE WHEN strftime('%Y', order_purchase_timestamp) = '2017' THEN 1 ELSE 0 END) AS orders_2017,\n"
        "       SUM(CASE WHEN strftime('%Y', order_purchase_timestamp) = '2018' THEN 1 ELSE 0 END) AS orders_2018\n"
        "FROM orders\nWHERE strftime('%Y', order_purchase_timestamp) IN ('2017', '2018')\n"
        "GROUP BY month\nORDER BY month;",
        "comparison", ("orders",), "line",
    ),
    FewShotExample(
        "Which customers spent more than the average customer?",
        "WITH customer_spend AS (\n"
        "    SELECT c.customer_unique_id, SUM(op.payment_value) AS total_spent\n"
        "    FROM customers c\n"
        "    JOIN orders o ON o.customer_id = c.customer_id\n"
        "    JOIN order_payments op ON op.order_id = o.order_id\n"
        "    GROUP BY c.customer_unique_id\n"
        ")\n"
        "SELECT customer_unique_id, ROUND(total_spent, 2) AS total_spent\n"
        "FROM customer_spend\nWHERE total_spent > (SELECT AVG(total_spent) FROM customer_spend)\n"
        "ORDER BY total_spent DESC\nLIMIT 100;",
        "filtering", ("customers", "orders", "order_payments"), "histogram",
    ),
)


def select_examples(question: str, intent: str | None, tables: list[str], k: int = 3) -> list[FewShotExample]:
    """Pick the k most similar examples (Jaccard on stems + intent/table overlap)."""
    q = set(content_stems(question))
    table_set = set(tables)
    scored = []
    for ex in EXAMPLES:
        e = set(content_stems(ex.question))
        jaccard = len(q & e) / len(q | e) if q | e else 0.0
        score = 2.0 * jaccard
        score += 0.5 if intent and ex.intent == intent else 0.0
        score += 0.3 * (len(table_set & set(ex.tables)) / max(1, len(ex.tables)))
        scored.append((score, ex))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [ex for _, ex in scored[:k]]
