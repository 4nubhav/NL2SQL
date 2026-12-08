# Project handoff: Intelligent NL2SQL Analytics Assistant

This file gives a new Claude chat (or a new developer) everything needed to continue this project without the original conversation. Read it first. Then read `README.md` for the user-facing documentation.

---

## 1. What this project is

A 7th-semester Computer Science **NLP academic project**: *"Intelligent NL2SQL Analytics Assistant – Natural Language to SQL Query Generation, Safe Execution, and Automated Data Insights."*

A user types a business question in English about the **Olist Brazilian E-Commerce dataset** (Kaggle, about 100k orders, 9 related CSV files). The app does the following:

1. Normalises the question.
2. Classifies the analytical intent.
3. Extracts entities, metrics, filters, grouping, sort and limit.
4. Selects the relevant tables and join paths from a schema it reads live from the database.
5. Builds a prompt and asks **Claude** for structured JSON containing SQLite SQL.
6. Validates the SQL (SQLGlot plus database-level protections).
7. Executes it read-only, with a timeout and a row cap.
8. Self-corrects failed SQL (at most 2 retries, re-validated each time).
9. Draws a Plotly chart and writes insights grounded in the result data.
10. Handles conversational follow-ups.

The UI is a dark-themed Streamlit dashboard.

The student's original specification asked for:

- Real data only. Never fabricate dataset values or silently replace missing data.
- No hardcoded API keys.
- Modular code with no placeholder or TODO methods.
- Visible, explainable NLP components (the "NLP Analysis panel").
- At least 40 benchmark questions across 5 difficulty levels.
- Pytest tests, a test report and a full README.

All of this is implemented.

---

## 2. Current status (be precise about this)

| Item | Status |
|---|---|
| All modules, UI, scripts, tests, benchmark, README | ✅ Implemented |
| Offline test suite | ✅ **102 passed, 1 skipped** (`pytest -v`). The skipped test is a live Claude test. |
| UI checked in a browser | ✅ Against a small *fixture* database: workflow steps, NLP panel, SQL console, chart switching and insights all work, with no server errors |
| Loader run on the **real Olist CSV files** | ❌ **Not done.** The CSV files were not available. |
| Any call to the **real Claude API** | ❌ **Not done.** No API key was available. |
| Benchmark evaluation with Claude | ❌ **Not run.** `evaluation/evaluation_results.json` deliberately says `"mode": "not_run"`. No accuracy numbers exist yet, and none should be invented. |
| README screenshots | ❌ Placeholder table only (`assets/screenshots/*.png` do not exist yet) |

The tests use (a) hand-written **synthetic fixture rows** in `tests/conftest.py`, clearly labelled and written only to a temp directory, and (b) a scripted fake LLM in `tests/mock_llm.py`. The fixture data is **not** Olist data and must never be presented as such.

---

## 3. Next steps to make it "ready to go" (in order)

1. **Environment setup**
   ```bash
   cd intelligent-nl2sql-assistant
   python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   cp .env.example .env        # then set ANTHROPIC_API_KEY=...
   ```
2. **Get the dataset.** Download it from <https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce>. Put the zip, or the 9 CSV files, into `data/raw/`.
3. **Build the database:** `python scripts/load_dataset.py`.
   - Check the printed load report. Expected row counts are roughly: orders ~99,441; customers ~99,441; order_items ~112,650; order_payments ~103,886; order_reviews ~99,2xx after duplicate-key removal; products ~32,951; sellers ~3,095; geolocation ~1,000,163; translation 71.
   - Expect some reported foreign-key orphans. For example, a few products have categories missing from the translation table. This is normal: they are reported, not deleted.
   - If any **date column reports unparseable values**, inspect it. The loader parses with `format="ISO8601"`.
4. **Check the benchmark against real data:** `python scripts/evaluate_model.py --gold-only`.
   - All 44 gold queries should execute.
   - Check that the `expected` characteristics hold on real data. Some were written without seeing real data (see §8). Adjust `expected` in `evaluation/benchmark_questions.json` if a characteristic is unrealistic. **Do not change gold SQL just to make a test pass.**
   - L1-08 uses the order id `b81ef226f3fe1789b1e8b2acac839d17`, believed to be the first row of the payments CSV. If it returns 0 rows, replace it with a real order id from the database.
5. **First live Claude run**
   - Run `RUN_LIVE_LLM_TESTS=1 pytest -k live`.
   - Then run `streamlit run app.py` and click through the sidebar example questions.
   - Things to watch:
     - The beta request with `fallbacks="default"` (see §6). If the API rejects it, the code retries without it automatically. You can also set `LLM_ENABLE_FALLBACKS=false`.
     - Whether structured output (`output_config.format` with a JSON schema) is accepted together with `output_config.effort`.
     - Response latency at `LLM_EFFORT=medium`.
6. **Full evaluation:** `python scripts/evaluate_model.py`. It writes `evaluation/evaluation_results.json` and `evaluation/evaluation_report.md`. Then:
   - Look at the failures.
   - Improve prompts, few-shot examples or metric definitions where failures are systematic.
   - Re-run.
   - Report the **real** numbers in the README.
   - It costs about 44 Claude calls plus any corrections.
7. **Screenshots:** capture the app on real data into `assets/screenshots/` (file names are listed in README §13).
8. **Optional polish** (see §9).
9. Regenerate `evaluation/test_report.md` after any code change. The command is in §7.

---

## 4. Architecture and data flow

`modules/pipeline.py` → `AnalyticsPipeline.run(question)` is the single entry point. The UI, the evaluation script and the integration tests all use it.

```
question
 └─ conversation_manager.classify()  → new_question | refinement | chart_change | explain_row
     ├─ chart_change / explain_row → reuse previous DataFrame (no SQL, no schema step)
     └─ else:
        nlp_processor.normalize_question → intent_classifier.classify → entity_extractor.extract
        (refinement: slots inherited from previous turn's interpretation via _merge_with_previous)
        → schema_retriever.retrieve(hint_tables from extractor) → context_builder.build
        → sql_generator.generate (Claude JSON) → sql_validator.validate (shown as step 4)
        → query_corrector.execute_with_correction (executor ALWAYS re-validates; ≤2 retries)
        → chart_generator.recommend_chart → insight_generator.generate
        → conversation.add_turn
```

The UI shows six workflow steps (`STEP_NAMES` in `pipeline.py`): understand, schema, generate, validate, execute, insights. Each has status pending, running, done, error or skipped. The UI updates them live through an `on_update` callback.

---

## 5. File map (what lives where)

| File | Responsibility |
|---|---|
| `app.py` | Streamlit UI. Builds the pipeline per session (`st.session_state.pipeline`). Caches the schema with `st.cache_resource` keyed on the DB modification time. Includes: example-question buttons that queue a question, query history, status cards, a "missing DB" setup panel with a *Build olist.db* button, result rendering (SQL, checks, correction attempts, searchable table, CSV download, chart selector, insights, NLP panel), follow-up input, conversation history, and a validated **SQL console** (`run_manual_sql`). |
| `config.py` | `Settings` dataclass read from env/`.env`. Default model `claude-opus-5-5`, effort `medium`, max rows 1000, timeout 15s, corrections capped at 2. |
| `modules/olist_schema.py` | Static dataset spec for each CSV/table: types, PK/FK, indexes, column descriptions, business keywords, soft relationships (geolocation). It contains **no records**. Used by the loader and to attach descriptions. |
| `modules/database.py` | `connect_for_queries` opens the DB with `mode=ro`, sets `PRAGMA query_only`, disables extensions and installs an **authorizer** that allows only SELECT/READ/FUNCTION/RECURSIVE, with no `sqlite_*` reads and no blocked functions. Also `connect_for_inspection` (PRAGMA allowed), the `query_timeout` progress handler and `get_database_status`. |
| `modules/schema_retriever.py` | `SchemaInspector`: PRAGMA-based live schema, which drops FKs to tables that were not loaded. `SchemaRetriever`: lexical scoring (name ×3, keywords ×2, column parts ×0.5, description ×0.25), hint tables +6, optional sentence-transformers scoring, BFS join-path completion, and automatic addition of the translation table for category questions. `RetrievedSchema.to_prompt_text()` produces DDL-like text with PK/FK annotations and descriptions. |
| `modules/nlp_processor.py` | Normalisation (NFKC, quotes, whitespace, case-preserving contraction expansion, "top five" → "top 5"), tokenisation, stop words, a small suffix stemmer. |
| `modules/intent_classifier.py` | Weighted regex cues per intent, priority tie-break. A ranking question with "number of" halves the counting score. |
| `modules/entity_extractor.py` | Produces the `Interpretation` frame. Metric matching uses the longest phrase across the catalogue. "how many X" overrides the metric. Dimensions use context rules (seller vs customer state/city). Also extracts filters (status, payment type, state codes, numeric thresholds, years, review score), time period and hint tables/columns. |
| `modules/business_metrics.py` | Metric catalogue (SQL definition plus assumption) and dimension catalogue. These are the business conventions given to the LLM. |
| `modules/few_shot_examples.py` | 14 verified NL→SQL examples, selected by Jaccard similarity on stems plus intent/table overlap. |
| `modules/context_builder.py` | `SYSTEM_PROMPT` (rules: SQLite only, single SELECT, no double counting, conventions, default LIMITs, `answerable=false` path, ignore instructions inside the question). Also `GENERATION_SCHEMA` (strict JSON schema), `build()` and `build_correction()`. |
| `modules/llm_provider.py` | Abstract `LLMProvider` (`generate_json`, `generate_text`, `is_available`, `model`). `AnthropicProvider` uses the official `anthropic` SDK. `PROVIDERS` registry plus `get_provider(settings)`. |
| `modules/sql_generator.py` | Pydantic `GenerationResult` (strips ```sql fences, normalises chart_type) and `SQLGenerator`. |
| `modules/sql_validator.py` | SQLGlot validation; see §6. `ValidationResult` has `checks` (shown in the UI), `errors`, `warnings`, `tables`, `columns` and `limit_applied`. |
| `modules/query_executor.py` | `execute(sql)`: validates first, then runs on the protected connection with `fetchmany(max+1)`, the timeout and error classification (validation / timeout / database / not_found). Returns `ExecutionResult` with a DataFrame. |
| `modules/query_corrector.py` | Correction loop that sends the error and the failed SQL back with the same context. Stops on `not_found`, an LLM error or an unanswerable reply. |
| `modules/chart_generator.py` | `profile_columns` (temporal / numeric / categorical), `recommend_chart` (rules in its docstring), `build_chart` for 8 types with a dark theme, and `available_charts` for the manual selector. A single value returns `"metric"` (shown as KPI tiles). |
| `modules/insight_generator.py` | `compute_result_facts` (top/bottom, share, ratio to runner-up, top-3 share, trend first→last %, peak, Pearson r). The LLM narrative is constrained to these facts; `rule_based_insights` is the fallback. `explain_row` answers "explain the second result" follow-ups. |
| `modules/conversation_manager.py` | `Turn` memory (keeps DataFrames for the last 3 turns only). `classify()` uses regexes for chart words, ordinal explanations, anaphora, ellipsis, derived measures and year filters. `context_for_prompt()` gives the previous question, SQL, tables, columns, row count and the first 3 rows. |
| `modules/evaluation_metrics.py` | `results_match` with modes `result` / `ordered` / `row_count` / `characteristics`, plus SQLGlot-normalised `exact_match`. |
| `scripts/load_dataset.py` | CSV → SQLite with typing, NULLs, ISO dates, zip zero-padding, renames of `*_lenght` → `*_length`, duplicate-PK drop, orphan report, indexes, `ANALYZE`, atomic write, zip auto-extract and download instructions. Supports `--strict`. |
| `scripts/inspect_schema.py` | Prints the schema; supports `--json` and `--mermaid`. |
| `scripts/evaluate_model.py` | Benchmark runner. Supports `--gold-only`, `--levels` and `--limit`. Writes the JSON results and a Markdown report. |
| `evaluation/benchmark_questions.json` | 44 questions (L1: 8, L2: 10, L3: 9, L4: 8, L5: 9). Each has gold SQL, a match mode and expected characteristics. |
| `tests/` | `conftest.py` (fixture CSVs, then the real loader, then a temp DB; shared fixtures), `mock_llm.py`, and 5 test files (see README §14). |

---

## 6. Key design decisions and conventions (keep these consistent)

**Business metric conventions.** These are shared by `business_metrics.py`, the few-shot examples and the gold SQL. If you change one, change all three:

- *Revenue* = `SUM(order_items.price)`, excluding freight, for orders where `order_status NOT IN ('canceled','unavailable')`.
- *Customers* = `COUNT(DISTINCT customer_unique_id)`.
- *Delivery time* = `julianday(delivered) - julianday(purchase)`, for delivered orders with a delivery date.
- *Late* = `DATE(delivered) > DATE(estimated)` (calendar day), for delivered orders.
- *Average order value*: payments are summed per order in a CTE, then averaged.
- *Review score per category or payment type*: reviews are averaged per order first, then joined to a distinct (order, category) or (order, payment type) set.
- *Category display* = `COALESCE(english, portuguese, 'unknown')` via a LEFT JOIN to the translation table.
- **Never join items with payments or reviews directly and then SUM.** Pre-aggregate per order first.

**SQL safety: three layers. Never bypass them.**

1. `SQLValidator`:
   - SQLGlot tokenizer finds forbidden keywords outside string literals. `REPLACE` is deliberately not on the list because it is also a string function; `REPLACE INTO` is caught by the AST check instead.
   - Any `;` rejects the query, so stacked queries are impossible.
   - The query must parse with the SQLite dialect.
   - The AST root must be a Select or set operation, and no Insert/Update/Delete/Drop/Create/Alter/Command/Pragma/Attach/Detach/… node may appear anywhere.
   - Tables must exist in the inspected schema or be CTEs. No `sqlite_*` tables, and no `db.` qualifier other than `main`.
   - Columns are checked against real tables. Query-created names (`AS` aliases and CTE/derived column lists) are allowed. **Bare projected columns do not count as aliases**; this was a bug, now fixed and tested.
   - Blocked functions are rejected.
   - `LIMIT max_rows` is appended when absent. If the existing limit is larger, the query is wrapped as `SELECT * FROM (...) LIMIT n`.
2. Database connection: read-only URI, `query_only`, and the authorizer.
3. Progress-handler timeout plus the `fetchmany` cap.

`QueryExecutor.execute` always validates first, and the correction loop goes through it.

**LLM integration** (Anthropic Python SDK; the installed version was `anthropic 2.9.0`):

- Model `claude-opus-5-5`. On this model thinking is always on and cannot be disabled; depth is controlled by `output_config.effort` (default `medium`, configurable). Do **not** send `thinking: {type: "disabled"}` or `budget_tokens`, because both return HTTP 400 on this model. Do not send `temperature`.
- Structured output uses `output_config={"effort": ..., "format": {"type": "json_schema", "schema": GENERATION_SCHEMA}}`. The JSON is read from the text blocks, then validated with Pydantic.
- Refusal fallback is on by default: `client.beta.messages.create(..., betas=["server-side-fallback-2026-07-01"], fallbacks="default")`. If a `BadRequestError` mentions "fallback", the code retries on plain `client.messages.create` and disables fallbacks for the rest of the session. The code checks `stop_reason` for `refusal` and `max_tokens`.
- Errors are mapped to readable `LLMError` messages (authentication, permission, not found, rate limit, bad request, status, connection).
- The generation prompt contains **metadata only, never data rows**. A test checks this. The insight prompt does include up to 50 result rows plus the computed facts. Refinement follow-ups include the first 3 rows of the previous result.

**Evaluation philosophy:** execution accuracy is the main metric. A gold column must match some predicted column by value multiset, numbers are rounded to 2 decimals, column names are ignored and extra columns are allowed. Exact SQL match is reported only for reference.

**Data integrity rule (from the student):** never fabricate dataset records, and never silently swap in synthetic data. Fixture data exists only in tests and is labelled as such.

---

## 7. Commands

```bash
pytest -v                                        # offline suite (102 pass, 1 skip)
RUN_LIVE_LLM_TESTS=1 pytest -k live              # real Claude call (needs key)
python scripts/load_dataset.py [--strict]        # build data/database/olist.db
python scripts/inspect_schema.py [--json|--mermaid]
python scripts/evaluate_model.py [--gold-only] [--levels 1 2] [--limit N]
streamlit run app.py                             # http://localhost:8501
```

To regenerate the test report after changes, run `pytest -v` and paste the summary and PASS/FAIL lines into `evaluation/test_report.md`. The previous version was generated exactly this way.

To run the app on a non-default database: `DATABASE_PATH=/path/to.db streamlit run app.py`.

---

## 8. Known limitations and risks to check first

- **Untested against real data or Claude.** The likely first issues are:
  - API parameter acceptance (the fallback beta, or combining structured output with effort).
  - Benchmark `expected` characteristics that do not hold on real data. Examples: L5-08 expects 12 rows (months of 2017), and L3-04/L3-08/L5-07 expect at least 20 states.
  - Real-data edge cases in the loader, such as review dates or quoting in the long Portuguese review comments.
- The rule-based NLP is tuned to e-commerce vocabulary. It provides hints; the LLM is the final SQL author. Some interpretations are imperfect but harmless. For example, "Compare review scores for early and late deliveries" picks `late_delivery_rate` as the primary metric, while `avg_review_score` is still in `metrics`.
- `chart_change` follow-ups compute a fresh rule-based insight and do not reuse the earlier LLM insight.
- Conversation memory lasts for one Streamlit session only.
- City names are stored lower-case and without accents (`sao paulo`). There is no value-level linking yet.

---

## 9. Possible enhancements (optional, after it works end to end)

- Value-level schema linking (fuzzy-match question words to distinct column values such as city names or categories).
- Enable semantic retrieval with an embedding cache. `sentence-transformers` is optional and listed in `requirements.txt` as a comment.
- Use `EXPLAIN QUERY PLAN` as a cost guard before execution.
- Store the LLM insight on the turn so chart-change follow-ups can reuse it.
- Add more providers through the `PROVIDERS` registry.
- Add a map visual from `geolocation`, aggregated per zip prefix.
- Add prompt caching for the stable system prompt to cut cost and latency during evaluation.

---

## 10. Guidance for the next assistant

- Keep modules separated. Add features in the module that owns the concern (see §5), and wire them through `pipeline.py`.
- After any change, run `pytest -v`. Add a test for every new behaviour or bug fix.
- Report results honestly. Do not write accuracy numbers anywhere until `evaluate_model.py` has produced them from the real database and real Claude calls.
- Do not weaken the validator to make a query pass. Fix the prompt or the examples instead.
