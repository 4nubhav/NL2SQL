"""
Shared pytest fixtures.

IMPORTANT: the CSV rows below are *synthetic test fixtures*, written by hand only to
exercise the code paths (loader, schema inspection, validation, execution, charts).
They are written to a temporary directory, never to data/raw, and are not Olist data.
They use the real Olist CSV headers (including the original 'lenght' typos) so the
real loader is tested end to end.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

FIXTURE_CSVS: dict[str, str] = {
    "olist_customers_dataset.csv": """customer_id,customer_unique_id,customer_zip_code_prefix,customer_city,customer_state
tc1,tu1,1001,sao paulo,SP
tc2,tu2,1002,sao paulo,SP
tc3,tu3,20000,rio de janeiro,RJ
tc4,tu1,1001,sao paulo,SP
tc5,tu5,30100,belo horizonte,MG
tc6,tu6,1003,campinas,SP
""",
    "olist_sellers_dataset.csv": """seller_id,seller_zip_code_prefix,seller_city,seller_state
ts1,1010,sao paulo,SP
ts2,20010,rio de janeiro,RJ
ts3,80000,curitiba,PR
""",
    "product_category_name_translation.csv": "﻿product_category_name,product_category_name_english\n"
    "beleza_saude,health_beauty\ninformatica_acessorios,computers_accessories\ncama_mesa_banho,bed_bath_table\n",
    "olist_products_dataset.csv": """product_id,product_category_name,product_name_lenght,product_description_lenght,product_photos_qty,product_weight_g,product_length_cm,product_height_cm,product_width_cm
tp1,beleza_saude,40,300,2,500,20,10,15
tp2,informatica_acessorios,55,800,4,1200,30,8,25
tp3,cama_mesa_banho,35,,1,2000,40,15,30
tp4,,,,,,,,
""",
    "olist_orders_dataset.csv": """order_id,customer_id,order_status,order_purchase_timestamp,order_approved_at,order_delivered_carrier_date,order_delivered_customer_date,order_estimated_delivery_date
to1,tc1,delivered,2017-01-10 10:00:00,2017-01-10 11:00:00,2017-01-11 09:00:00,2017-01-15 12:00:00,2017-01-20 00:00:00
to2,tc2,delivered,2017-02-05 09:30:00,2017-02-05 10:00:00,2017-02-06 08:00:00,2017-02-20 15:00:00,2017-02-15 00:00:00
to3,tc3,delivered,2017-03-12 14:00:00,2017-03-12 15:00:00,2017-03-13 10:00:00,2017-03-18 10:00:00,2017-03-25 00:00:00
to4,tc4,canceled,2018-01-03 08:00:00,,,,2018-01-20 00:00:00
to5,tc5,delivered,2018-01-15 16:00:00,2018-01-15 16:30:00,2018-01-16 09:00:00,2018-02-10 11:00:00,2018-02-01 00:00:00
to6,tc6,shipped,2018-02-20 12:00:00,2018-02-20 12:10:00,2018-02-21 08:00:00,,2018-03-10 00:00:00
to7,tc1,delivered,2018-03-01 18:00:00,2018-03-01 18:05:00,2018-03-02 09:00:00,2018-03-06 13:00:00,2018-03-15 00:00:00
""",
    "olist_order_items_dataset.csv": """order_id,order_item_id,product_id,seller_id,shipping_limit_date,price,freight_value
to1,1,tp1,ts1,2017-01-12 10:00:00,100.00,10.00
to1,2,tp2,ts2,2017-01-12 10:00:00,200.00,15.00
to2,1,tp2,ts2,2017-02-07 09:30:00,250.00,20.00
to3,1,tp3,ts3,2017-03-14 14:00:00,80.00,12.00
to4,1,tp1,ts1,2018-01-05 08:00:00,90.00,9.00
to5,1,tp3,ts3,2018-01-17 16:00:00,120.00,18.00
to5,2,tp3,ts3,2018-01-17 16:00:00,120.00,18.00
to6,1,tp4,ts1,2018-02-22 12:00:00,60.00,8.00
to7,1,tp1,ts1,2018-03-03 18:00:00,110.00,11.00
""",
    "olist_order_payments_dataset.csv": """order_id,payment_sequential,payment_type,payment_installments,payment_value
to1,1,credit_card,3,300.00
to1,2,voucher,1,25.00
to2,1,boleto,1,270.00
to3,1,credit_card,1,92.00
to4,1,credit_card,2,99.00
to5,1,credit_card,6,276.00
to6,1,debit_card,1,68.00
to7,1,boleto,1,121.00
""",
    "olist_order_reviews_dataset.csv": """review_id,order_id,review_score,review_comment_title,review_comment_message,review_creation_date,review_answer_timestamp
tr1,to1,5,,otimo,2017-01-16 00:00:00,2017-01-17 10:00:00
tr2,to2,2,,atrasou,2017-02-21 00:00:00,2017-02-22 10:00:00
tr3,to3,4,,,2017-03-19 00:00:00,2017-03-20 10:00:00
tr4,to5,1,,,2018-02-11 00:00:00,2018-02-12 10:00:00
tr5,to7,5,,,2018-03-07 00:00:00,2018-03-08 10:00:00
tr5,to7,5,,,2018-03-07 00:00:00,2018-03-08 10:00:00
tr6,to7,4,,,2018-03-08 00:00:00,2018-03-09 10:00:00
""",
    "olist_geolocation_dataset.csv": """geolocation_zip_code_prefix,geolocation_lat,geolocation_lng,geolocation_city,geolocation_state
1001,-23.55,-46.63,sao paulo,SP
1001,-23.56,-46.64,sao paulo,SP
20000,-22.90,-43.20,rio de janeiro,RJ
""",
}


def write_fixture_csvs(raw_dir: Path, skip: tuple[str, ...] = ()) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, content in FIXTURE_CSVS.items():
        if name not in skip:
            (raw_dir / name).write_text(content, encoding="utf-8")
    return raw_dir


@pytest.fixture(scope="session")
def fixture_db(tmp_path_factory) -> Path:
    from scripts.load_dataset import build_database

    base = tmp_path_factory.mktemp("olist_fixture")
    raw = write_fixture_csvs(base / "raw")
    db = base / "olist_test.db"
    build_database(raw, db)
    return db


@pytest.fixture(scope="session")
def schema(fixture_db):
    from modules.schema_retriever import SchemaInspector

    return SchemaInspector(fixture_db).inspect()


@pytest.fixture()
def validator(schema):
    from modules.sql_validator import SQLValidator

    return SQLValidator(schema, max_rows=1000)


@pytest.fixture()
def executor(fixture_db, validator):
    from modules.query_executor import QueryExecutor

    return QueryExecutor(fixture_db, validator, timeout_seconds=5, max_rows=1000)
