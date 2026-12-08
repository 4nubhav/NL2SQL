"""
Stage B (part 2) – Entity, metric and slot extraction.

Turns a processed question into a structured *interpretation* (a semantic frame):

    {"intent": "ranking", "entity": "customers", "metric": "customer_count",
     "group_by": ["customer_city"], "aggregation": "COUNT", "sort": "DESC", "limit": 5, ...}

Techniques used (all deterministic and explainable):
* gazetteer / phrase matching against the business metric & dimension catalog
  (longest match wins, so "average payment value" beats "payment value");
* regular-expression slot filling for limits, sort direction, years, months,
  numeric thresholds and categorical filter values (order status, payment type, state);
* context rules, e.g. "states" means seller_state when the question is about sellers.

The frame is shown in the NLP Analysis panel and is also passed to the LLM as a hint.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from modules.business_metrics import (
    BRAZILIAN_STATES,
    DIMENSIONS,
    METRIC_BY_NAME,
    METRICS,
    ORDER_STATUSES,
    PAYMENT_TYPES,
    Dimension,
    Metric,
)
from modules.intent_classifier import IntentResult
from modules.nlp_processor import ProcessedQuestion

ENTITY_PATTERNS: dict[str, str] = {
    "customers": r"\b(customers?|buyers?|clients?)\b",
    "orders": r"\b(orders?|purchases?)\b",
    "products": r"\b(products?|items?|categor(y|ies))\b",
    "sellers": r"\b(sellers?|merchants?|vendors?|stores?|shops?)\b",
    "payments": r"\b(payments?|installments?|boleto|credit card|vouchers?)\b",
    "reviews": r"\b(reviews?|ratings?|scores?|satisfaction)\b",
    "deliveries": r"\b(deliver(y|ies|ed)|shipping|delays?|late)\b",
    "geolocation": r"\b(latitude|longitude|geolocation|coordinates)\b",
}

ENTITY_TABLES = {
    "customers": ["customers"], "orders": ["orders"], "products": ["products"], "sellers": ["sellers"],
    "payments": ["order_payments"], "reviews": ["order_reviews"], "deliveries": ["orders"], "geolocation": ["geolocation"],
}

DESC_WORDS = r"top|highest|most|largest|biggest|best|longest|slowest|greatest|maximum|leading"
ASC_WORDS = r"bottom|lowest|least|fewest|smallest|worst|shortest|fastest|minimum"

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"], 1)}


@dataclass
class Interpretation:
    intent: str
    secondary_intents: list[str] = field(default_factory=list)
    entity: str | None = None
    entities: list[str] = field(default_factory=list)
    metric: str | None = None
    metrics: list[str] = field(default_factory=list)
    aggregation: str | None = None
    group_by: list[str] = field(default_factory=list)
    filters: list[dict] = field(default_factory=list)
    sort: str | None = None
    limit: int | None = None
    time_period: dict = field(default_factory=dict)
    relevant_tables: list[str] = field(default_factory=list)
    relevant_columns: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def compact(self) -> dict:
        """Only populated slots (used in the prompt and the UI)."""
        return {k: v for k, v in self.to_dict().items() if v not in (None, [], {}, "")}


def _find_phrases(text: str, phrases: tuple[str, ...]) -> list[str]:
    return [p for p in phrases if re.search(r"\b" + re.escape(p) + r"\b", text)]


class EntityExtractor:
    def extract(self, question: ProcessedQuestion, intent: IntentResult) -> Interpretation:
        text = question.lower
        interp = Interpretation(intent=intent.primary, secondary_intents=list(intent.secondary))

        # --- entities ----------------------------------------------------------
        entity_hits: list[tuple[int, str]] = []
        for entity, pattern in ENTITY_PATTERNS.items():
            m = re.search(pattern, text)
            if m:
                entity_hits.append((m.start(), entity))
        interp.entities = [e for _, e in sorted(entity_hits)]

        # --- metrics (longest phrase wins) ----------------------------------------
        metric_hits: list[tuple[int, int, Metric]] = []
        for order, metric in enumerate(METRICS):
            for phrase in _find_phrases(text, metric.phrases):
                metric_hits.append((len(phrase), -order, metric))
        metric_hits.sort(key=lambda x: (x[0], x[1]), reverse=True)
        seen: list[str] = []
        for _, _, metric in metric_hits:
            if metric.name not in seen:
                seen.append(metric.name)
        interp.metrics = seen
        primary_metric = METRIC_BY_NAME[seen[0]] if seen else None

        # "how many customers" -> counting customers, even if "orders" also appears later
        how_many = re.search(r"\bhow many (unique |distinct )?(\w+)", text)
        if how_many:
            noun = how_many.group(2)
            count_map = {"customer": "customer_count", "seller": "seller_count", "product": "product_count",
                         "order": "order_count", "payment": "payment_count", "item": "items_sold", "review": "avg_review_score"}
            for prefix, name in count_map.items():
                if noun.startswith(prefix) and name.endswith(("count", "sold")):
                    primary_metric = METRIC_BY_NAME[name]
                    if name in interp.metrics:
                        interp.metrics.remove(name)
                    interp.metrics.insert(0, name)
                    break

        if primary_metric:
            interp.metric = primary_metric.name
            interp.aggregation = primary_metric.aggregation
        else:
            interp.aggregation = self._aggregation_from_words(text)

        # --- main entity --------------------------------------------------------
        interp.entity = primary_metric.entity if primary_metric else (interp.entities[0] if interp.entities else None)
        if primary_metric and primary_metric.entity not in interp.entities:
            interp.entities.insert(0, primary_metric.entity)

        # --- group by -----------------------------------------------------------------
        seller_context = "sellers" in interp.entities and re.search(r"\b(sellers?|merchants?|vendors?)\b", text)
        groups: list[Dimension] = []
        for dim in DIMENSIONS:
            if dim.context == "seller" and not seller_context:
                continue
            if not _find_phrases(text, dim.phrases):
                continue
            if any(g.name.split("_")[-1] == dim.name.split("_")[-1] and g.name != dim.name for g in groups):
                continue  # seller_state already chosen -> skip customer_state
            if dim.name in ("seller", "product") and not self._is_grouping_target(text, dim):
                continue
            if dim.name == "review_score" and interp.metric == "avg_review_score" and "distribution" not in text:
                continue
            if dim.name == "payment_installments" and interp.metric == "avg_installments":
                continue
            groups.append(dim)
        # A metric word used as a ranking target ("top 10 sellers by revenue") implies grouping.
        if re.search(r"\bcategor(y|ies)\b", text):
            groups = [g for g in groups if g.name != "product"]
        interp.group_by = [g.name for g in groups]

        # --- sort & limit -------------------------------------------------------
        if re.search(rf"\b({DESC_WORDS})\b", text):
            interp.sort = "DESC"
        elif re.search(rf"\b({ASC_WORDS})\b", text):
            interp.sort = "ASC"
        elif intent.primary == "trend_analysis" or any(g.name.startswith("purchase_") for g in groups):
            interp.sort = "ASC"  # chronological
        m = re.search(r"\b(?:top|bottom|first|last|best|worst|limit|only)\s+(\d{1,4})\b", text) or \
            re.search(r"\b(\d{1,4})\s+(?:most|least|highest|lowest|best|worst|largest|biggest|top)\b", text)
        if m:
            interp.limit = int(m.group(1))

        # --- time period ----------------------------------------------------------
        years = sorted({int(y) for y in re.findall(r"\b(20(?:1[6-9]|2\d))\b", text)})
        months = [MONTHS[w] for w in re.findall(r"\b(" + "|".join(MONTHS) + r")\b", text)]
        if years:
            interp.time_period["years"] = years
        if months:
            interp.time_period["months"] = months
        between = re.search(r"\bbetween (20\d\d) and (20\d\d)\b", text)
        if between:
            interp.time_period["range"] = [int(between.group(1)), int(between.group(2))]
        for word, gran in (("monthly", "month"), ("month", "month"), ("weekly", "week"), ("daily", "day"),
                           ("quarter", "quarter"), ("yearly", "year"), ("annual", "year"), ("per year", "year"), ("by year", "year")):
            if re.search(r"\b" + word + r"\b", text):
                interp.time_period.setdefault("granularity", gran)
                break

        # --- filters --------------------------------------------------------------------
        for status in ORDER_STATUSES:
            if re.search(rf"\b{status}\b", text) and not (status == "delivered" and interp.metric in ("late_delivery_rate", "avg_delivery_days")):
                value = "canceled" if status == "cancelled" else status
                if re.search(rf"\b{status} orders?\b|\borders? (that were |were |are )?{status}\b|\bstatus {status}\b", text):
                    interp.filters.append({"column": "orders.order_status", "operator": "=", "value": value})
        for phrase, value in PAYMENT_TYPES.items():
            if re.search(r"\b" + re.escape(phrase) + r"\b", text) and not any(f.get("value") == value for f in interp.filters):
                if "payment_type" not in interp.group_by:
                    interp.filters.append({"column": "order_payments.payment_type", "operator": "=", "value": value})
        for code in re.findall(r"\b([A-Z]{2})\b", question.normalized):
            if code in BRAZILIAN_STATES:
                col = "sellers.seller_state" if seller_context else "customers.customer_state"
                interp.filters.append({"column": col, "operator": "=", "value": code})
        for op_word, op in (("more than", ">"), ("greater than", ">"), ("over", ">"), ("above", ">"), ("at least", ">="),
                            ("less than", "<"), ("fewer than", "<"), ("below", "<"), ("under", "<"), ("at most", "<=")):
            for num in re.findall(rf"\b{op_word} (\d+(?:\.\d+)?)\b", text):
                interp.filters.append({"column": None, "operator": op, "value": float(num), "text": f"{op_word} {num}"})
        for y in years:
            interp.filters.append({"column": "orders.order_purchase_timestamp", "operator": "year =", "value": str(y)})
        score_filter = re.search(r"\b(?:score|rating) (?:of )?([1-5])\b|\b([1-5])[- ]star\b", text)
        if score_filter:
            interp.filters.append({"column": "order_reviews.review_score", "operator": "=", "value": int(score_filter.group(1) or score_filter.group(2))})

        # --- schema hints ---------------------------------------------------------------
        tables: list[str] = []
        columns: list[str] = []
        for name in interp.metrics[:2]:
            m_ = METRIC_BY_NAME[name]
            tables += list(m_.tables)
            columns += list(m_.columns)
        for g in groups:
            tables += list(g.tables)
            if "(" not in g.column:
                columns.append(g.column)
            else:
                columns.append("orders.order_purchase_timestamp")
        for f in interp.filters:
            if f.get("column") and "." in f["column"]:
                tables.append(f["column"].split(".")[0])
                columns.append(f["column"])
        if not tables:
            for e in interp.entities:
                tables += ENTITY_TABLES.get(e, [])
        if interp.time_period and "orders" not in tables:
            tables.append("orders")
        interp.relevant_tables = list(dict.fromkeys(tables))
        interp.relevant_columns = list(dict.fromkeys(columns))
        return interp

    @staticmethod
    def _is_grouping_target(text: str, dim: Dimension) -> bool:
        """'top 10 sellers', 'sellers with the highest...', 'each seller', 'by product' -> grouping."""
        words = "|".join(re.escape(p) for p in dim.phrases)
        return bool(
            re.search(rf"\b(top|bottom|best|worst|each|every|per|by|which)\s+(\d+\s+)?({words})\b", text)
            or re.search(rf"\b({words})\s+(with|that|by|who|generate|handled|have|has|sell)\b", text)
            or re.search(rf"\b(handled|sold) by (each )?({words})\b", text)
        )

    @staticmethod
    def _aggregation_from_words(text: str) -> str | None:
        for pattern, agg in ((r"\b(average|avg|mean)\b", "AVG"), (r"\b(total|sum)\b", "SUM"),
                             (r"\b(how many|number of|count)\b", "COUNT"), (r"\b(maximum|max|highest)\b", "MAX"),
                             (r"\b(minimum|min|lowest)\b", "MIN")):
            if re.search(pattern, text):
                return agg
        return None
