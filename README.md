# Intelligent NL2SQL Analytics Assistant

**Natural Language to SQL Query Generation, Safe Execution, and Automated Data Insights**

> **Continuing development?** Read [`HANDOFF.md`](HANDOFF.md) first. It covers the project's current status, design conventions and next steps.

Ask questions about a relational e-commerce database in plain English. The assistant understands the question, links it to the database schema, asks Claude to write SQLite SQL, validates the SQL for safety, runs it read-only, draws a chart and explains the result in business terms. It also handles follow-up questions.

```
USER QUESTION → NLP UNDERSTANDING → SCHEMA RETRIEVAL → CONTEXT ASSEMBLY → SQL GENERATION
→ SQL VALIDATION → DATABASE EXECUTION → RESULT VISUALIZATION → AI-GENERATED INSIGHTS
```

---

## Contents

1. [Problem statement](#1-problem-statement)
2. [Objectives](#2-objectives)
3. [System architecture](#3-system-architecture)
4. [NLP pipeline (module by module)](#4-nlp-pipeline)
5. [Dataset](#5-dataset)
6. [Database schema](#6-database-schema)
7. [Business metric definitions](#7-business-metric-definitions)
8. [SQL safety design](#8-sql-safety-design)
9. [Technology stack](#9-technology-stack)
10. [Installation and setup](#10-installation-and-setup)
11. [Running the application](#11-running-the-application)
12. [Example questions](#12-example-questions)
13. [Screenshots](#13-screenshots)
14. [Testing](#14-testing)
15. [Evaluation methodology](#15-evaluation-methodology)
16. [Project structure](#16-project-structure)
17. [Limitations](#17-limitations)
18. [Future enhancements](#18-future-enhancements)
19. [References](#19-references)

---

## 1. Problem statement

Business users have questions such as *"Which product categories generate the most revenue?"*, but the answers live in relational databases that need SQL. Writing correct SQL means knowing the schema, the join keys and how to avoid pitfalls such as double counting in one-to-many joins. Large language models can write SQL, but on their own they may produce wrong joins, use columns that do not exist, or run destructive statements.

This project builds an assistant that turns natural-language questions into **correct, safe and explained** analytics over a real multi-table database. An explicit NLP layer makes each step visible and explainable.

## 2. Objectives

1. Accept natural-language questions and normalise them without changing their meaning.
2. Classify the analytical intent (retrieval, filtering, counting, aggregation, ranking, comparison, trend, time-based, multi-table).
3. Extract entities, metrics, filters, grouping, sort order, limits and time periods.
4. Retrieve only the relevant tables, columns and join paths from a dynamically inspected schema.
5. Assemble a context-rich prompt (schema subset, metric definitions, few-shot examples, safety rules, conversation).
6. Generate SQLite SQL with Claude as structured JSON output, and validate that structure.
7. Validate every query with SQLGlot and enforce read-only execution at the database level.
8. Execute with a timeout and a row limit, and show the results in an interactive table.
9. Pick a suitable Plotly chart automatically, with a manual override.
10. Write insights grounded in computed facts, without invented numbers or causal claims.
11. Support conversational follow-ups.
12. Correct failing SQL automatically, with at most 2 retries and re-validation each time.

## 3. System architecture

```mermaid
flowchart LR
    U[User question] --> NP[nlp_processor<br/>normalisation]
    NP --> CM{conversation_manager<br/>follow-up?}
    CM -- chart change / explain row --> REUSE[Reuse previous result]
    CM -- new / refinement --> IC[intent_classifier]
    IC --> EE[entity_extractor<br/>metrics · dims · filters]
    EE --> SR[schema_retriever<br/>schema linking + join paths]
    DB[(olist.db<br/>SQLite)] -. PRAGMA inspection .-> SR
    SR --> CB[context_builder<br/>prompt + few-shot + metrics]
    CB --> LLM[llm_provider<br/>Claude API]
    LLM --> SG[sql_generator<br/>Pydantic structure check]
    SG --> SV[sql_validator<br/>SQLGlot policy]
    SV -->|valid| QE[query_executor<br/>read-only + authorizer + timeout]
    SV -->|rejected| QC[query_corrector<br/>≤ 2 retries]
    QE -->|error| QC
    QC --> LLM
    QE --> DB
    QE --> CG[chart_generator<br/>Plotly]
    QE --> IG[insight_generator<br/>facts → narrative]
    CG --> UI[Streamlit dashboard]
    IG --> UI
    REUSE --> UI
    UI --> CM
```

`modules/pipeline.py` (`AnalyticsPipeline`) runs this flow. The UI, the evaluation script and the integration tests all use it.

## 4. NLP pipeline

Each stage is a separate module, so each one can be explained and tested on its own.

| Stage | Module | NLP technique | Output |
|---|---|---|---|
| A. Input processing | `nlp_processor.py` | Unicode/whitespace normalisation, contraction expansion, number-word → digit ("top five" → "top 5"), tokenisation, stop-word removal, suffix stemming | `ProcessedQuestion` (normalised text, tokens, stems, numbers, audit trail of transformations) |
| B1. Intent identification | `intent_classifier.py` | Weighted lexical cue patterns per intent; scores summed, priority tie-break; confidence = top score share | Primary intent, secondary intents, cue scores |
| B2. Entity & metric extraction | `entity_extractor.py` | Gazetteer phrase matching (longest match wins) against a business-metric/dimension catalogue; regex slot filling for limit, sort, years, months, thresholds, order status, payment type and state codes; context rules (e.g. "states" means `seller_state` when the question is about sellers) | Semantic frame: `{intent, entity, metric, aggregation, group_by, filters, sort, limit, time_period, relevant_tables, relevant_columns}` |
| C. Schema retrieval (schema linking) | `schema_retriever.py` | Dynamic catalogue inspection (PRAGMA); lexical scoring of question stems against table names, column-name parts, business keywords and descriptions; optional semantic similarity with sentence-transformers; breadth-first search over the foreign-key graph to add bridge tables | Minimal connected table set, relevant columns, join conditions |
| D. Context assembly | `context_builder.py`, `few_shot_examples.py`, `business_metrics.py` | Prompt engineering: retrieved schema as compact DDL with descriptions and keys, metric definitions, the NLP frame as a hint, top-k similar few-shot examples (Jaccard on stems + intent/table overlap), safety rules, previous turn for follow-ups | System prompt + user prompt (metadata only, no data rows) |
| E. SQL generation | `llm_provider.py`, `sql_generator.py` | Claude Messages API with JSON-schema structured output; Pydantic validation of the reply | `{answerable, interpreted_intent, relevant_tables, relevant_columns, sql, explanation, chart_type, assumptions}` |
| Error correction | `query_corrector.py` | Error-driven re-prompting: the failing SQL and the error message are sent back with the same schema context | Corrected SQL, re-validated (max 2 retries) |
| Conversational resolution | `conversation_manager.py` | Anaphora ("it", "that", "same"), ellipsis ("now only…", "filter…"), chart-change and ordinal-reference ("the second result") detection; slot inheritance from the previous frame | Follow-up type + resolved question + context |
| Insight generation | `insight_generator.py` | Facts are computed from the data first (top/bottom, share, ratio, % change, Pearson r), then turned into a narrative constrained to those facts | Main finding, patterns, comparisons, trends, implications, caveats |

### Worked example

Input: *"Show the top 5 cities with the highest number of customers."*

```json
{
  "intent": "ranking",
  "entity": "customers",
  "metric": "customer_count",
  "aggregation": "COUNT",
  "group_by": ["customer_city"],
  "sort": "DESC",
  "limit": 5,
  "relevant_tables": ["customers"],
  "relevant_columns": ["customers.customer_unique_id", "customers.customer_city"]
}
```

The **NLP Analysis panel** in the UI shows this frame, the intent cue scores, the selected tables and columns, the join path, the chosen few-shot examples, the exact prompt sent to Claude and the generated SQL.

## 5. Dataset

**Brazilian E-Commerce Public Dataset by Olist** (Kaggle): about 100,000 orders placed between 2016 and 2018 at Olist, a Brazilian marketplace. The dataset has 9 related CSV files.

| CSV file | SQLite table | Grain |
|---|---|---|
| olist_customers_dataset.csv | `customers` | one row per `customer_id` (per order); `customer_unique_id` = person |
| olist_orders_dataset.csv | `orders` | one row per order |
| olist_order_items_dataset.csv | `order_items` | one row per item in an order |
| olist_order_payments_dataset.csv | `order_payments` | one row per payment transaction |
| olist_order_reviews_dataset.csv | `order_reviews` | one row per review |
| olist_products_dataset.csv | `products` | one row per product |
| olist_sellers_dataset.csv | `sellers` | one row per seller |
| olist_geolocation_dataset.csv | `geolocation` | many rows per zip prefix |
| product_category_name_translation.csv | `product_category_name_translation` | Portuguese → English category names |

**Data handling in `scripts/load_dataset.py`:**

- Real CSV files only. Nothing is synthesised. If files are missing, the script prints download instructions and loads only the files that exist.
- A Kaggle zip placed in `data/raw/` is extracted automatically. Only the known file names are extracted.
- Proper types: `INTEGER`, `REAL` and `TEXT`. Empty strings become `NULL`.
- Timestamps are normalised to ISO `YYYY-MM-DD HH:MM:SS`, so `strftime`/`julianday`/`DATE` work. Unparseable dates become `NULL` and are counted in the load report.
- Zip prefixes keep their leading zeros (`01001`).
- The misspelled source columns `product_name_lenght` and `product_description_lenght` are renamed to `..._length`.
- Primary and foreign keys and indexes are created. Duplicate primary keys (present in reviews) are dropped and reported. Foreign-key orphans are reported but kept, because they are real data.
- The database is built in a temporary file and moved into place atomically.

## 6. Database schema

```mermaid
erDiagram
    customers ||--o{ orders : "customer_id"
    orders ||--o{ order_items : "order_id"
    orders ||--o{ order_payments : "order_id"
    orders ||--o{ order_reviews : "order_id"
    products ||--o{ order_items : "product_id"
    sellers ||--o{ order_items : "seller_id"
    product_category_name_translation ||--o{ products : "product_category_name"
    customers }o..o{ geolocation : "zip prefix (not a key)"
    sellers }o..o{ geolocation : "zip prefix (not a key)"
```

The application **never assumes** a table exists. `SchemaInspector` reads tables, columns, types, primary keys, foreign keys, indexes and row counts from the live database. To print the schema:

```bash
python scripts/inspect_schema.py            # readable
python scripts/inspect_schema.py --json     # JSON
python scripts/inspect_schema.py --mermaid  # ER diagram generated from the live database
```

## 7. Business metric definitions

These definitions (in `modules/business_metrics.py`) are passed to the LLM, so every query uses the same business logic.

| Metric | Definition | Assumption |
|---|---|---|
| Revenue | `SUM(order_items.price)` | Excludes freight and orders with status `canceled`/`unavailable` |
| GMV | `SUM(price + freight_value)` | Same order filter |
| Total payment value | `SUM(order_payments.payment_value)` | Includes freight and vouchers; never summed after joining items |
| Average order value | Payments summed per order, then averaged | Pre-aggregated in a CTE |
| Customers | `COUNT(DISTINCT customer_unique_id)` | `customer_id` is per order, not per person |
| Average delivery time | `julianday(delivered) - julianday(purchase)` | Delivered orders with a delivery date |
| Late delivery rate | `DATE(delivered) > DATE(estimated)` | Delivered orders only; calendar-day comparison |
| Average review score | `AVG(review_score)` | Averaged per order before joining with items |

**Avoiding double counting.** `order_items`, `order_payments` and `order_reviews` each have many rows per order. Joining them directly multiplies rows. The system prompt, the metric notes and the few-shot examples all show pre-aggregating per order in a CTE. The test `test_multi_table_join_without_double_counting` demonstrates the problem.

## 8. SQL safety design

There are three independent layers. Generated SQL is never trusted.

1. **Static validation (`sql_validator.py`, SQLGlot):**
   - The SQLGlot tokenizer finds forbidden keywords outside string literals: `INSERT UPDATE DELETE DROP ALTER CREATE TRUNCATE ATTACH DETACH PRAGMA VACUUM REINDEX ANALYZE BEGIN COMMIT …`.
   - Exactly one statement is allowed. Any `;` separator is rejected, which stops stacked-query injection.
   - The query must parse with the SQLite dialect.
   - AST policy: the root must be `SELECT` (or `WITH … SELECT`, `UNION`), and no DML/DDL/command node may appear anywhere.
   - Every table must exist in the inspected schema. `sqlite_*` catalog tables and other attached databases are rejected.
   - Every column must exist in its table, or be a query alias or CTE column.
   - Dangerous functions (`load_extension`, `readfile`, …) are rejected.
   - A `LIMIT` is added, or capped at `MAX_RESULT_ROWS` (default 1,000).
2. **Database permissions (`database.py`):**
   - The connection opens in read-only mode (`mode=ro`) with `PRAGMA query_only=ON`.
   - A **SQLite authorizer** callback allows only `SELECT`, `READ`, `FUNCTION` and `RECURSIVE` actions, and denies reads of `sqlite_*` tables and blocked functions.
3. **Resource limits (`query_executor.py`):** a progress-handler **timeout** (`QUERY_TIMEOUT_SECONDS`), plus `fetchmany` that never fetches more than the row limit.

The correction loop sends every corrected query through `QueryExecutor.execute`, which always validates first. Validation cannot be skipped. LLM output is never executed as Python. A rejected query shows a readable message in the UI, for example: *"The query was rejected for safety reasons: Forbidden operation(s): DROP."*

## 9. Technology stack

| Purpose | Technology |
|---|---|
| Language | Python 3.11+ (developed and tested on 3.13) |
| UI | Streamlit (custom dark theme, `assets/style.css`) |
| Database | SQLite (`sqlite3`, read-only URI + authorizer) |
| Data | Pandas |
| LLM | Anthropic Claude API (`anthropic` SDK), model `claude-opus-5-5`, JSON-schema structured output |
| SQL parsing / validation | SQLGlot |
| Charts | Plotly |
| Output validation | Pydantic |
| Configuration | python-dotenv (`.env`) |
| Tests | Pytest |
| Optional | sentence-transformers (semantic schema retrieval) |

**Adding another LLM provider.** Subclass `LLMProvider` in `modules/llm_provider.py`, implement `generate_json`, `generate_text` and `is_available`, then register the class in `PROVIDERS`. Select it with `LLM_PROVIDER` in `.env`. No other module changes.

## 10. Installation and setup

### 10.1 Prerequisites
- Python 3.11 or newer
- A free Kaggle account (to download the dataset)
- An Anthropic API key (for SQL generation and AI insights)

### 10.2 Install
```bash
git clone <your-repo-url> intelligent-nl2sql-assistant
cd intelligent-nl2sql-assistant
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 10.3 Environment
```bash
cp .env.example .env
# edit .env and set ANTHROPIC_API_KEY=...
```

| Variable | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | Your Claude API key (never commit it) |
| `LLM_MODEL` | `claude-opus-5-5` | Claude model |
| `LLM_EFFORT` | `medium` | Reasoning depth: `low`/`medium`/`high`/`xhigh`/`max` |
| `LLM_ENABLE_FALLBACKS` | `true` | Server-side refusal fallback (beta); set `false` if your account rejects it |
| `MAX_RESULT_ROWS` | `1000` | Hard row limit |
| `QUERY_TIMEOUT_SECONDS` | `15` | Query timeout |
| `MAX_CORRECTION_ATTEMPTS` | `2` | SQL correction retries (capped at 2) |
| `USE_SEMANTIC_RETRIEVAL` | `false` | Enable sentence-transformers scoring (`pip install sentence-transformers`) |

### 10.4 Download the dataset
1. Open <https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce> and click **Download**.
2. Put the zip file, or the 9 extracted CSV files, into `data/raw/`.

With the Kaggle CLI instead:
```bash
kaggle datasets download -d olistbr/brazilian-ecommerce -p data/raw --unzip
```

### 10.5 Initialise the database
```bash
python scripts/load_dataset.py
```
This creates `data/database/olist.db` and prints a load report: rows per table, dropped duplicate keys and foreign-key orphans. You can also click **Build olist.db** in the app when the CSV files are present.

## 11. Running the application
```bash
streamlit run app.py
```
Open <http://localhost:8501>.

- **Sidebar:** connection status, dataset information, available tables with columns, clickable example questions, query history, about.
- **Main view:** status cards, question box, six-step processing workflow with live statuses, generated SQL (copy icon, explanation, safety checks, correction attempts), searchable results table with row count, execution time and CSV download, Plotly chart with a chart-type selector, AI insights, NLP analysis panel, follow-up box and conversation history.
- **SQL console:** run your own SQL. It goes through the same validator and read-only connection, which is useful for showing the security layer in a demo.

**Without an API key**, the NLP analysis (intent, entities, schema linking) and the SQL console still work, and the app explains what is missing.

## 12. Example questions

| Area | Questions |
|---|---|
| Customers | Which states have the highest number of customers? · Show the top 10 customer cities. · How many unique customers are there? |
| Sales | What is the total order payment value? · Show monthly revenue trends. · Which product categories generate the highest revenue? · Find the top 10 products by total sales value. |
| Sellers | Which sellers generate the highest revenue? · Show the number of orders handled by each seller. |
| Delivery | Calculate average delivery time. · Find the percentage of orders delivered late. · Which states have the longest average delivery times? |
| Payments | Which payment methods are most popular? · Calculate average payment value by payment type. · Show the distribution of payment installments. |
| Reviews | What is the average review score? · Which product categories have the highest review scores? · Compare review scores for early and late deliveries. |

**Follow-ups:** after *"Show the top 5 product categories by revenue"*, try *"Now show only the top 3"*, *"Show the same data as a pie chart"*, *"Filter it to 2018"*, *"Compare it with 2017"*, *"What is the percentage difference?"* or *"Explain the second result"*.

| Follow-up type | Detected by | Behaviour |
|---|---|---|
| `chart_change` | "as a pie chart", "line graph" + reference/imperative | Reuses the previous result. No new SQL. |
| `explain_row` | "explain the second / 3rd / last result" | Explains that row only |
| `refinement` | anaphora (it, same, those), ellipsis (now only…, filter…), short derived-measure requests | New SQL is generated with the previous question and SQL as context. Slots such as metric and grouping are inherited. |
| `new_question` | anything self-contained | Previous SQL is **not** reused |

## 13. Screenshots

Add screenshots after running the app on the real dataset:

| View | File |
|---|---|
| Dashboard overview | `assets/screenshots/dashboard.png` |
| Workflow + generated SQL | `assets/screenshots/sql.png` |
| Results + chart | `assets/screenshots/chart.png` |
| AI insights | `assets/screenshots/insights.png` |
| NLP analysis panel | `assets/screenshots/nlp_panel.png` |
| Rejected dangerous query | `assets/screenshots/security.png` |

## 14. Testing

```bash
pytest -v
```

The tests run **offline**. They use a scripted mock LLM (`tests/mock_llm.py`) and a small database built by the real loader from hand-written fixture rows in `tests/conftest.py`. These rows are clearly labelled synthetic **test fixtures** and are written only to a temporary directory, never to `data/raw`.

| Test file | Covers |
|---|---|
| `test_nlp.py` | normalisation, stemming, intent classification (8 intents), metric/grouping extraction, filters, time periods, sort/limit, the spec's example frame |
| `test_schema.py` | loader (types, dates, zip padding, BOM, duplicate keys, partial/missing files), dynamic inspection, FK join-path search, minimal table retrieval |
| `test_sql_validator.py` | 20 dangerous/injection queries rejected, keywords inside strings allowed, CTE/subquery/window/CASE/date functions accepted, unknown tables/columns/aliases, LIMIT enforcement |
| `test_query_executor.py` | execution, empty results, runtime errors, row cap, timeout, read-only connection + authorizer, double-counting join, 4-table join, all few-shot and **all 44 gold benchmark queries** run against the schema, chart selection for every chart type, insights |
| `test_integration.py` | full pipeline, structured-output validation, self-correction with re-validation, retry cap, unanswerable questions, LLM missing, follow-up conversation (limit change, pie chart, explain row), follow-up classification, SQL console, evaluation metrics |

The live Claude test is skipped by default. Run it with `RUN_LIVE_LLM_TESTS=1 pytest -k live`. The latest run is saved in `evaluation/test_report.md`.

## 15. Evaluation methodology

`evaluation/benchmark_questions.json` has **44 questions** in 5 difficulty levels. Each question has a hand-written reference (gold) SQL query and the expected result characteristics:

| Level | Focus | # |
|---|---|---|
| 1 | Basic SELECT / WHERE | 8 |
| 2 | Aggregations, GROUP BY | 10 |
| 3 | JOIN operations | 9 |
| 4 | Multiple joins, subqueries, CTEs | 8 |
| 5 | Complex analytical and date-based (window functions, YoY, growth, delay buckets) | 9 |

```bash
python scripts/evaluate_model.py --gold-only   # checks the benchmark itself on your olist.db
python scripts/evaluate_model.py               # full evaluation with Claude
python scripts/evaluate_model.py --levels 3 4 --limit 10
```

| Metric | How it is computed |
|---|---|
| **Execution accuracy / result correctness** (main metric) | Both the generated and the gold SQL are executed. A match means every gold column has a value-equivalent column in the generated result (same multiset of values, numbers rounded to 2 decimals) and the row counts are equal. Column names and extra columns are ignored. `ordered` mode also checks the ranking order. `row_count` mode is for non-deterministic selections. `characteristics` mode is for open-ended analytical questions. |
| Exact SQL match | Both queries are normalised with SQLGlot and compared as strings. This is reported for reference only, because equivalent SQL can be written in many ways. |
| Execution success rate | The generated SQL ran without error (after any corrections) |
| SQL validation success rate | The first generated query passed the safety validator |
| Average generation latency | Time for Claude to generate the SQL |
| Corrections used | Number of correction retries needed |

The results are written to `evaluation/evaluation_results.json` and `evaluation/evaluation_report.md` (overall and per level).

## 16. Project structure

```
intelligent-nl2sql-assistant/
├── app.py                      Streamlit dashboard
├── config.py                   settings from environment / .env
├── requirements.txt  .env.example  .gitignore  README.md
├── .streamlit/config.toml      dark theme
├── assets/style.css            dashboard styling
├── data/
│   ├── raw/                    put the Kaggle CSV files here
│   └── database/olist.db       created by scripts/load_dataset.py
├── modules/
│   ├── olist_schema.py         dataset spec: types, keys, descriptions (no records)
│   ├── database.py             read-only connections, authorizer, timeout, status
│   ├── schema_retriever.py     SchemaInspector + SchemaRetriever (schema linking)
│   ├── nlp_processor.py        normalisation, tokenisation, stemming
│   ├── intent_classifier.py    intent classification
│   ├── entity_extractor.py     entity / metric / slot extraction
│   ├── business_metrics.py     metric & dimension catalogue
│   ├── few_shot_examples.py    NL→SQL examples + similarity selector
│   ├── context_builder.py      prompt assembly + output JSON schema
│   ├── llm_provider.py         provider interface + Anthropic implementation
│   ├── sql_generator.py        structured SQL generation (Pydantic-validated)
│   ├── sql_validator.py        SQLGlot safety validation
│   ├── query_executor.py       safe execution → DataFrame
│   ├── query_corrector.py      error-driven self-correction (≤ 2)
│   ├── chart_generator.py      chart recommendation + Plotly rendering
│   ├── insight_generator.py    grounded insights
│   ├── conversation_manager.py follow-up resolution + memory
│   ├── evaluation_metrics.py   execution accuracy, exact match
│   └── pipeline.py             end-to-end orchestration
├── scripts/
│   ├── load_dataset.py         CSV → SQLite
│   ├── inspect_schema.py       print schema / Mermaid ER
│   └── evaluate_model.py       benchmark evaluation
├── tests/                      pytest suite (offline)
└── evaluation/
    ├── benchmark_questions.json
    ├── evaluation_results.json
    └── test_report.md
```

## 17. Limitations

- SQL generation and AI insights need the Claude API (internet access and an API key). The NLP analysis and the validator work offline.
- The rule-based intent and entity extractors are tuned to e-commerce vocabulary. Unusual phrasing falls back to the LLM, which receives the full retrieved schema.
- Category names are Portuguese in the source data. English names come from the translation table, which does not cover a few categories.
- Customer cities are stored in lower-case Portuguese without accents (for example `sao paulo`). Questions with accents may need the LLM to normalise them.
- Insights describe associations in the returned data. They do not establish causation.
- Exact-match accuracy understates performance. Execution accuracy can be affected by legitimate differences in interpretation (for example whether canceled orders count as revenue). The project fixes these through documented metric conventions.
- The geolocation table has many rows per zip prefix, so it is not a key relationship and must be aggregated before joining.
- Conversation memory lasts for one browser session only.

## 18. Future enhancements

- Enable semantic schema retrieval by default with a local embedding cache, and add value-level linking (for example matching "Rio" to `rio de janeiro`).
- Add a learned intent classifier trained on the benchmark plus paraphrases.
- Add query-plan-based cost checks (`EXPLAIN QUERY PLAN`) before execution.
- Add more providers (local models via Ollama) behind the existing `LLMProvider` interface.
- Add map visualisations from the geolocation table.
- Persist history and let users export a PDF report.
- Add multi-database support (PostgreSQL) using SQLGlot transpilation.

## 19. References

- Olist. *Brazilian E-Commerce Public Dataset by Olist.* Kaggle. <https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce>
- Anthropic. *Claude API documentation.* <https://docs.claude.com>
- T. Yu et al. *Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task.* EMNLP 2018.
- J. Li et al. *Can LLM Already Serve as a Database Interface? A BIg Bench for Large-Scale Database Grounded Text-to-SQLs (BIRD).* NeurIPS 2023.
- D. Gao et al. *Text-to-SQL Empowered by Large Language Models: A Benchmark Evaluation (DAIL-SQL).* VLDB 2024.
- M. Pourreza, D. Rafiei. *DIN-SQL: Decomposed In-Context Learning of Text-to-SQL with Self-Correction.* NeurIPS 2023.
- T. Mao. *SQLGlot.* <https://github.com/tobymao/sqlglot>
- SQLite. *Compile-time authorization callbacks (sqlite3_set_authorizer).* <https://www.sqlite.org/c3ref/set_authorizer.html>
- Streamlit <https://streamlit.io> · Plotly <https://plotly.com/python>
