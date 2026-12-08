"""
Static specification of the Olist Brazilian E-Commerce dataset.

This module describes *how* each CSV file maps onto a SQLite table (names, types,
keys, indexes) and documents what each column means. It is used by:

* ``scripts/load_dataset.py`` to build ``olist.db`` from the real CSV files, and
* ``modules/schema_retriever.py`` to attach human-readable descriptions to columns.

It never contains dataset records. The *actual* schema used at query time is always
read dynamically from the database (see ``SchemaInspector``), so a table that was not
loaded is simply absent rather than assumed to exist.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    sql_type: str  # TEXT | INTEGER | REAL
    description: str
    source_name: str | None = None  # original CSV header when it differs
    is_date: bool = False
    nullable: bool = True
    zero_pad: int | None = None  # zip prefixes keep leading zeros


@dataclass(frozen=True)
class TableSpec:
    name: str
    csv_file: str
    description: str
    columns: tuple[ColumnSpec, ...]
    primary_key: tuple[str, ...] = ()
    foreign_keys: tuple[tuple[str, str, str], ...] = ()  # (column, ref_table, ref_column)
    indexes: tuple[tuple[str, ...], ...] = ()
    keywords: tuple[str, ...] = field(default_factory=tuple)  # business vocabulary for schema linking

    def column(self, name: str) -> ColumnSpec | None:
        return next((c for c in self.columns if c.name == name), None)


C = ColumnSpec

TABLE_SPECS: tuple[TableSpec, ...] = (
    TableSpec(
        name="customers",
        csv_file="olist_customers_dataset.csv",
        description="One row per customer_id. customer_id is generated per order; customer_unique_id identifies a real person across orders.",
        columns=(
            C("customer_id", "TEXT", "Customer key used by the orders table (one per order).", nullable=False),
            C("customer_unique_id", "TEXT", "Unique identifier of the real customer; use COUNT(DISTINCT customer_unique_id) to count people."),
            C("customer_zip_code_prefix", "TEXT", "First five digits of the customer zip code.", zero_pad=5),
            C("customer_city", "TEXT", "Customer city name (lower case, Portuguese, e.g. 'sao paulo')."),
            C("customer_state", "TEXT", "Two-letter Brazilian state code of the customer (e.g. 'SP', 'RJ')."),
        ),
        primary_key=("customer_id",),
        indexes=(("customer_unique_id",), ("customer_state",), ("customer_city",), ("customer_zip_code_prefix",)),
        keywords=("customer", "customers", "buyer", "buyers", "client", "clients", "city", "cities", "state", "states", "region", "location", "unique"),
    ),
    TableSpec(
        name="orders",
        csv_file="olist_orders_dataset.csv",
        description="One row per order with status and lifecycle timestamps (purchase, approval, carrier hand-off, delivery, estimate).",
        columns=(
            C("order_id", "TEXT", "Unique order identifier.", nullable=False),
            C("customer_id", "TEXT", "Customer key of the buyer (joins customers.customer_id)."),
            C("order_status", "TEXT", "Order status: delivered, shipped, canceled, unavailable, invoiced, processing, created, approved."),
            C("order_purchase_timestamp", "TEXT", "Purchase timestamp 'YYYY-MM-DD HH:MM:SS'. Main date for time-based analysis.", is_date=True),
            C("order_approved_at", "TEXT", "Payment approval timestamp.", is_date=True),
            C("order_delivered_carrier_date", "TEXT", "Timestamp the order was handed to the logistics partner.", is_date=True),
            C("order_delivered_customer_date", "TEXT", "Actual delivery timestamp to the customer (NULL if not delivered).", is_date=True),
            C("order_estimated_delivery_date", "TEXT", "Estimated delivery date shown to the customer at purchase.", is_date=True),
        ),
        primary_key=("order_id",),
        foreign_keys=(("customer_id", "customers", "customer_id"),),
        indexes=(("customer_id",), ("order_status",), ("order_purchase_timestamp",)),
        keywords=("order", "orders", "purchase", "purchases", "status", "delivery", "deliveries", "delivered", "late", "delay", "delays", "early", "estimated", "shipping", "time", "monthly", "month", "year", "trend", "date", "canceled", "cancelled"),
    ),
    TableSpec(
        name="order_items",
        csv_file="olist_order_items_dataset.csv",
        description="One row per item within an order (an order can contain several items, possibly from different sellers).",
        columns=(
            C("order_id", "TEXT", "Order identifier (joins orders.order_id).", nullable=False),
            C("order_item_id", "INTEGER", "Sequential item number within the order (1, 2, ...).", nullable=False),
            C("product_id", "TEXT", "Product sold (joins products.product_id)."),
            C("seller_id", "TEXT", "Seller who fulfilled the item (joins sellers.seller_id)."),
            C("shipping_limit_date", "TEXT", "Deadline for the seller to hand the item to the carrier.", is_date=True),
            C("price", "REAL", "Item price in BRL (excludes freight). Basis of product/seller revenue."),
            C("freight_value", "REAL", "Freight cost of the item in BRL."),
        ),
        primary_key=("order_id", "order_item_id"),
        foreign_keys=(("order_id", "orders", "order_id"), ("product_id", "products", "product_id"), ("seller_id", "sellers", "seller_id")),
        indexes=(("product_id",), ("seller_id",)),
        keywords=("item", "items", "price", "prices", "revenue", "sales", "sold", "freight", "shipping", "gmv", "quantity", "units", "basket", "product", "products", "seller", "sellers"),
    ),
    TableSpec(
        name="order_payments",
        csv_file="olist_order_payments_dataset.csv",
        description="One row per payment transaction of an order (orders may be paid with several methods/vouchers).",
        columns=(
            C("order_id", "TEXT", "Order identifier (joins orders.order_id).", nullable=False),
            C("payment_sequential", "INTEGER", "Sequence number of the payment within the order.", nullable=False),
            C("payment_type", "TEXT", "Payment method: credit_card, boleto, voucher, debit_card, not_defined."),
            C("payment_installments", "INTEGER", "Number of installments chosen by the customer."),
            C("payment_value", "REAL", "Transaction value in BRL (includes freight)."),
        ),
        primary_key=("order_id", "payment_sequential"),
        foreign_keys=(("order_id", "orders", "order_id"),),
        indexes=(("payment_type",),),
        keywords=("payment", "payments", "paid", "pay", "method", "methods", "installment", "installments", "credit", "card", "boleto", "voucher", "debit", "transaction", "value", "spend", "spending"),
    ),
    TableSpec(
        name="order_reviews",
        csv_file="olist_order_reviews_dataset.csv",
        description="Customer satisfaction reviews (score 1-5). An order normally has one review; a few have several.",
        columns=(
            C("review_id", "TEXT", "Review identifier (not globally unique in the raw data; unique together with order_id).", nullable=False),
            C("order_id", "TEXT", "Reviewed order (joins orders.order_id).", nullable=False),
            C("review_score", "INTEGER", "Satisfaction score from 1 (worst) to 5 (best)."),
            C("review_comment_title", "TEXT", "Optional review title (Portuguese)."),
            C("review_comment_message", "TEXT", "Optional review text (Portuguese)."),
            C("review_creation_date", "TEXT", "Date the satisfaction survey was sent.", is_date=True),
            C("review_answer_timestamp", "TEXT", "Timestamp the customer answered the survey.", is_date=True),
        ),
        primary_key=("review_id", "order_id"),
        foreign_keys=(("order_id", "orders", "order_id"),),
        indexes=(("order_id",), ("review_score",)),
        keywords=("review", "reviews", "score", "scores", "rating", "ratings", "satisfaction", "feedback", "comment", "comments", "stars"),
    ),
    TableSpec(
        name="products",
        csv_file="olist_products_dataset.csv",
        description="Product catalogue. Category names are in Portuguese; join product_category_name_translation for English names.",
        columns=(
            C("product_id", "TEXT", "Unique product identifier.", nullable=False),
            C("product_category_name", "TEXT", "Product category in Portuguese (NULL for a few products)."),
            C("product_name_length", "INTEGER", "Number of characters in the product name.", source_name="product_name_lenght"),
            C("product_description_length", "INTEGER", "Number of characters in the product description.", source_name="product_description_lenght"),
            C("product_photos_qty", "INTEGER", "Number of published product photos."),
            C("product_weight_g", "REAL", "Product weight in grams."),
            C("product_length_cm", "REAL", "Product length in centimetres."),
            C("product_height_cm", "REAL", "Product height in centimetres."),
            C("product_width_cm", "REAL", "Product width in centimetres."),
        ),
        primary_key=("product_id",),
        foreign_keys=(("product_category_name", "product_category_name_translation", "product_category_name"),),
        indexes=(("product_category_name",),),
        keywords=("product", "products", "category", "categories", "catalog", "catalogue", "weight", "photos", "item", "items", "dimension"),
    ),
    TableSpec(
        name="sellers",
        csv_file="olist_sellers_dataset.csv",
        description="Sellers (merchants) that fulfil orders on the marketplace.",
        columns=(
            C("seller_id", "TEXT", "Unique seller identifier.", nullable=False),
            C("seller_zip_code_prefix", "TEXT", "First five digits of the seller zip code.", zero_pad=5),
            C("seller_city", "TEXT", "Seller city name."),
            C("seller_state", "TEXT", "Two-letter Brazilian state code of the seller."),
        ),
        primary_key=("seller_id",),
        indexes=(("seller_state",), ("seller_zip_code_prefix",)),
        keywords=("seller", "sellers", "merchant", "merchants", "vendor", "vendors", "store", "stores", "shop", "shops", "supplier", "suppliers"),
    ),
    TableSpec(
        name="geolocation",
        csv_file="olist_geolocation_dataset.csv",
        description="Zip-code prefix to latitude/longitude lookup. Several rows per prefix, so aggregate before joining (not a key).",
        columns=(
            C("geolocation_zip_code_prefix", "TEXT", "First five digits of a zip code (matches customer/seller zip prefixes, not unique).", zero_pad=5),
            C("geolocation_lat", "REAL", "Latitude."),
            C("geolocation_lng", "REAL", "Longitude."),
            C("geolocation_city", "TEXT", "City name."),
            C("geolocation_state", "TEXT", "Two-letter state code."),
        ),
        indexes=(("geolocation_zip_code_prefix",), ("geolocation_state",)),
        keywords=("geolocation", "latitude", "longitude", "lat", "lng", "coordinates", "map", "geographic", "zip", "zipcode", "postal"),
    ),
    TableSpec(
        name="product_category_name_translation",
        csv_file="product_category_name_translation.csv",
        description="Translation of Portuguese product category names to English.",
        columns=(
            C("product_category_name", "TEXT", "Category name in Portuguese.", nullable=False),
            C("product_category_name_english", "TEXT", "Category name in English. Prefer this for display."),
        ),
        primary_key=("product_category_name",),
        keywords=("category", "categories", "english", "translation", "name"),
    ),
)

TABLE_SPEC_BY_NAME: dict[str, TableSpec] = {t.name: t for t in TABLE_SPECS}
EXPECTED_CSV_FILES: tuple[str, ...] = tuple(t.csv_file for t in TABLE_SPECS)

# Relationships that are useful for analysis but are NOT foreign keys because the
# geolocation table has many rows per zip prefix.
SOFT_RELATIONSHIPS: tuple[tuple[str, str, str, str, str], ...] = (
    ("customers", "customer_zip_code_prefix", "geolocation", "geolocation_zip_code_prefix",
     "many-to-many: aggregate geolocation per prefix before joining"),
    ("sellers", "seller_zip_code_prefix", "geolocation", "geolocation_zip_code_prefix",
     "many-to-many: aggregate geolocation per prefix before joining"),
)


def column_description(table: str, column: str) -> str:
    spec = TABLE_SPEC_BY_NAME.get(table)
    if spec is None:
        return ""
    col = spec.column(column)
    return col.description if col else ""


def table_description(table: str) -> str:
    spec = TABLE_SPEC_BY_NAME.get(table)
    return spec.description if spec else ""


def create_table_sql(spec: TableSpec) -> str:
    """Build a CREATE TABLE statement (with PK and FK constraints) for one spec."""
    parts = []
    for col in spec.columns:
        not_null = " NOT NULL" if not col.nullable else ""
        parts.append(f'    "{col.name}" {col.sql_type}{not_null}')
    if spec.primary_key:
        parts.append("    PRIMARY KEY (" + ", ".join(f'"{c}"' for c in spec.primary_key) + ")")
    for column, ref_table, ref_column in spec.foreign_keys:
        parts.append(f'    FOREIGN KEY ("{column}") REFERENCES "{ref_table}" ("{ref_column}")')
    return f'CREATE TABLE "{spec.name}" (\n' + ",\n".join(parts) + "\n)"


def create_index_sql(spec: TableSpec) -> list[str]:
    statements = []
    for cols in spec.indexes:
        index_name = f"idx_{spec.name}_{'_'.join(cols)}"
        statements.append(
            f'CREATE INDEX IF NOT EXISTS "{index_name}" ON "{spec.name}" (' + ", ".join(f'"{c}"' for c in cols) + ")"
        )
    return statements
