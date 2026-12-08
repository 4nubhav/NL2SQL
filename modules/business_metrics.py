"""
Business metric and dimension catalog.

Each metric has an explicit, documented SQL definition and calculation assumptions.
The catalog is used in three places:

1. Entity extraction – mapping phrases such as "revenue" or "late deliveries" to a metric.
2. Schema retrieval – a metric declares the tables it needs.
3. Context assembly – the definitions are passed to the LLM so that generated SQL uses
   consistent business logic (and avoids double counting in one-to-many joins).
"""

from __future__ import annotations

from dataclasses import dataclass, field

VALID_ORDER_FILTER = "o.order_status NOT IN ('canceled', 'unavailable')"


@dataclass(frozen=True)
class Metric:
    name: str
    label: str
    aggregation: str
    sql: str
    tables: tuple[str, ...]
    phrases: tuple[str, ...]
    assumption: str
    entity: str
    columns: tuple[str, ...] = field(default_factory=tuple)  # table.column pairs used


METRICS: tuple[Metric, ...] = (
    Metric(
        "late_delivery_rate", "Late delivery rate (%)", "AVG",
        "100.0 * AVG(CASE WHEN DATE(o.order_delivered_customer_date) > DATE(o.order_estimated_delivery_date) THEN 1.0 ELSE 0.0 END)",
        ("orders",),
        ("late delivery rate", "percentage of orders delivered late", "delivered late", "late deliveries", "late delivery",
         "delayed", "delay", "delays", "late", "on time", "on-time"),
        "Only delivered orders with both delivery and estimated dates. Late = delivered on a later calendar day than estimated.",
        "orders", ("orders.order_delivered_customer_date", "orders.order_estimated_delivery_date"),
    ),
    Metric(
        "avg_delivery_days", "Average delivery time (days)", "AVG",
        "AVG(julianday(o.order_delivered_customer_date) - julianday(o.order_purchase_timestamp))",
        ("orders",),
        ("average delivery time", "delivery time", "delivery times", "delivery days", "days to deliver", "time to deliver",
         "shipping time", "how long", "delivery duration", "fastest delivery", "longest delivery"),
        "Days from purchase to delivery, for orders with status 'delivered' and a non-NULL delivery date.",
        "deliveries", ("orders.order_delivered_customer_date", "orders.order_purchase_timestamp"),
    ),
    Metric(
        "avg_review_score", "Average review score", "AVG",
        "AVG(r.review_score)", ("order_reviews",),
        ("average review score", "review score", "review scores", "rating", "ratings", "satisfaction", "reviews", "stars"),
        "Scores range 1-5. When joining reviews to items, first average reviews per order to avoid double counting.",
        "reviews", ("order_reviews.review_score",),
    ),
    Metric(
        "avg_order_value", "Average order value (BRL)", "AVG",
        "AVG(order_total) where order_total = SUM(op.payment_value) per order", ("order_payments",),
        ("average order value", "aov", "average basket", "basket size", "average spend per order", "average ticket"),
        "Payments are first summed per order, then averaged across orders.",
        "orders", ("order_payments.payment_value",),
    ),
    Metric(
        "avg_payment_value", "Average payment value (BRL)", "AVG",
        "AVG(op.payment_value)", ("order_payments",),
        ("average payment value", "average payment", "mean payment", "avg payment"),
        "Average per payment transaction (an order can have several payment rows).",
        "payments", ("order_payments.payment_value",),
    ),
    Metric(
        "total_payment_value", "Total payment value (BRL)", "SUM",
        "SUM(op.payment_value)", ("order_payments",),
        ("total order payment value", "total payment value", "payment value", "total paid", "amount paid", "total payments",
         "money paid", "payment amount"),
        "Sum over payment rows; includes freight and vouchers. Do not join with order_items before aggregating.",
        "payments", ("order_payments.payment_value",),
    ),
    Metric(
        "avg_installments", "Average installments", "AVG",
        "AVG(op.payment_installments)", ("order_payments",),
        ("average installments", "average number of installments", "mean installments"),
        "Average over payment rows.", "payments", ("order_payments.payment_installments",),
    ),
    Metric(
        "freight_value", "Freight value (BRL)", "SUM",
        "SUM(oi.freight_value)", ("order_items",),
        ("freight value", "freight cost", "shipping cost", "freight", "shipping fee"),
        "Sum of freight_value over order items.", "orders", ("order_items.freight_value",),
    ),
    Metric(
        "gmv", "Gross merchandise value incl. freight (BRL)", "SUM",
        "SUM(oi.price + oi.freight_value)", ("order_items", "orders"),
        ("gmv", "gross merchandise value", "including freight", "with freight"),
        "Item price plus freight, excluding canceled/unavailable orders.", "sales",
        ("order_items.price", "order_items.freight_value"),
    ),
    Metric(
        "revenue", "Revenue (BRL)", "SUM",
        "SUM(oi.price)", ("order_items", "orders"),
        ("total sales value", "sales value", "revenue", "revenues", "sales", "turnover", "income", "earnings", "sold value",
         "money", "generate the highest", "best selling", "best-selling", "top selling", "top-selling"),
        f"Product revenue = SUM(order_items.price), excluding freight, for orders where {VALID_ORDER_FILTER}.",
        "sales", ("order_items.price",),
    ),
    Metric(
        "items_sold", "Items sold", "COUNT",
        "COUNT(*) over order_items", ("order_items",),
        ("items sold", "units sold", "number of items", "quantity sold", "products sold", "most sold", "most popular products"),
        "Each order_items row is one unit sold.", "products", ("order_items.order_item_id",),
    ),
    Metric(
        "customer_count", "Customers", "COUNT",
        "COUNT(DISTINCT c.customer_unique_id)", ("customers",),
        ("unique customers", "number of customers", "customer count", "how many customers", "customers", "buyers", "clients"),
        "Real people are counted with customer_unique_id (customer_id is per order).", "customers",
        ("customers.customer_unique_id",),
    ),
    Metric(
        "seller_count", "Sellers", "COUNT",
        "COUNT(DISTINCT s.seller_id)", ("sellers",),
        ("number of sellers", "how many sellers", "seller count"),
        "Distinct seller_id values.", "sellers", ("sellers.seller_id",),
    ),
    Metric(
        "product_count", "Products", "COUNT",
        "COUNT(DISTINCT p.product_id)", ("products",),
        ("number of products", "how many products", "product count"),
        "Distinct product_id values.", "products", ("products.product_id",),
    ),
    Metric(
        "payment_count", "Payments", "COUNT",
        "COUNT(*) over order_payments", ("order_payments",),
        ("most commonly used", "most common payment", "popular payment", "most popular", "usage", "number of payments"),
        "Each order_payments row is one payment transaction.", "payments", ("order_payments.payment_type",),
    ),
    Metric(
        "order_count", "Orders", "COUNT",
        "COUNT(DISTINCT o.order_id)", ("orders",),
        ("number of orders", "how many orders", "order count", "order volume", "orders", "purchases", "handled"),
        "Distinct order_id values.", "orders", ("orders.order_id",),
    ),
)

METRIC_BY_NAME = {m.name: m for m in METRICS}


@dataclass(frozen=True)
class Dimension:
    name: str
    column: str  # table.column (or expression)
    phrases: tuple[str, ...]
    tables: tuple[str, ...]
    context: str | None = None  # "seller" -> applies when the question is about sellers


DIMENSIONS: tuple[Dimension, ...] = (
    Dimension("seller_state", "sellers.seller_state", ("state", "states", "region", "regions"), ("sellers",), context="seller"),
    Dimension("seller_city", "sellers.seller_city", ("city", "cities"), ("sellers",), context="seller"),
    Dimension("customer_state", "customers.customer_state", ("state", "states", "region", "regions"), ("customers",)),
    Dimension("customer_city", "customers.customer_city", ("city", "cities"), ("customers",)),
    Dimension("product_category", "product_category_name_translation.product_category_name_english",
              ("product category", "product categories", "category", "categories"),
              ("products", "product_category_name_translation")),
    Dimension("payment_type", "order_payments.payment_type",
              ("payment method", "payment methods", "payment type", "payment types", "payment option"), ("order_payments",)),
    Dimension("payment_installments", "order_payments.payment_installments",
              ("installments", "installment", "number of installments"), ("order_payments",)),
    Dimension("order_status", "orders.order_status", ("order status", "status", "statuses"), ("orders",)),
    Dimension("review_score", "order_reviews.review_score", ("review score distribution", "distribution of review scores", "each score", "per score", "score"), ("order_reviews",)),
    Dimension("purchase_month", "strftime('%Y-%m', orders.order_purchase_timestamp)",
              ("monthly", "per month", "by month", "each month", "month", "months"), ("orders",)),
    Dimension("purchase_year", "strftime('%Y', orders.order_purchase_timestamp)",
              ("yearly", "per year", "by year", "each year", "annual", "annually", "year over year"), ("orders",)),
    Dimension("purchase_weekday", "strftime('%w', orders.order_purchase_timestamp)",
              ("day of week", "day of the week", "weekday", "weekdays"), ("orders",)),
    Dimension("purchase_hour", "strftime('%H', orders.order_purchase_timestamp)",
              ("hour of day", "hour of the day", "per hour", "by hour", "hourly"), ("orders",)),
    Dimension("seller", "sellers.seller_id", ("seller", "sellers", "merchant", "merchants", "vendor", "vendors"), ("sellers",)),
    Dimension("product", "products.product_id", ("product", "products"), ("products",)),
)

BRAZILIAN_STATES = {
    "AC", "AL", "AP", "AM", "BA", "CE", "DF", "ES", "GO", "MA", "MT", "MS", "MG", "PA", "PB", "PR",
    "PE", "PI", "RJ", "RN", "RS", "RO", "RR", "SC", "SP", "SE", "TO",
}

ORDER_STATUSES = ("delivered", "shipped", "canceled", "cancelled", "unavailable", "invoiced", "processing", "created", "approved")

PAYMENT_TYPES = {
    "credit card": "credit_card", "credit_card": "credit_card", "boleto": "boleto", "voucher": "voucher",
    "vouchers": "voucher", "debit card": "debit_card", "debit_card": "debit_card",
}


def metric_definitions_text(metric_names: list[str] | None = None) -> str:
    """Human-readable metric definitions for the LLM prompt."""
    selected = [METRIC_BY_NAME[n] for n in metric_names if n in METRIC_BY_NAME] if metric_names else list(METRICS)
    lines = []
    for m in selected:
        lines.append(f"- {m.name} ({m.label}): {m.sql}. Assumption: {m.assumption}")
    return "\n".join(lines)
