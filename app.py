"""
INTELLIGENT NL2SQL ANALYTICS ASSISTANT – Streamlit dashboard.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
import streamlit as st

from config import settings
from modules.chart_generator import CHART_LABELS, available_charts, build_chart
from modules.database import get_database_status
from modules.llm_provider import LLMError, get_provider
from modules.olist_schema import EXPECTED_CSV_FILES
from modules.pipeline import AnalyticsPipeline, PipelineResult
from modules.schema_retriever import DatabaseSchema, SchemaInspector

st.set_page_config(page_title="NL2SQL Analytics Assistant", page_icon="📊", layout="wide", initial_sidebar_state="expanded")

EXAMPLE_QUESTIONS: dict[str, list[str]] = {
    "Customer analytics": [
        "Which states have the highest number of customers?",
        "Show the top 10 customer cities.",
        "How many unique customers are there?",
    ],
    "Sales analytics": [
        "What is the total order payment value?",
        "Show monthly revenue trends.",
        "Which product categories generate the highest revenue?",
        "Find the top 10 products by total sales value.",
    ],
    "Seller analytics": [
        "Which sellers generate the highest revenue?",
        "Show the number of orders handled by each seller.",
    ],
    "Delivery analytics": [
        "Calculate average delivery time.",
        "Find the percentage of orders delivered late.",
        "Which states have the longest average delivery times?",
    ],
    "Payment analytics": [
        "Which payment methods are most popular?",
        "Calculate average payment value by payment type.",
        "Show the distribution of payment installments.",
    ],
    "Review analytics": [
        "What is the average review score?",
        "Which product categories have the highest review scores?",
        "Compare review scores for early and late deliveries.",
    ],
}

e = html.escape


# --------------------------------------------------------------------------- resources
def load_css() -> None:
    if settings.style_path.is_file():
        st.markdown(f"<style>{settings.style_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_schema(db_path: str, mtime: float) -> DatabaseSchema:
    return SchemaInspector(Path(db_path)).inspect()


@st.cache_data(show_spinner=False, ttl=60)
def load_status(db_path: str, mtime: float):
    return get_database_status(Path(db_path))


def db_mtime() -> float:
    p = settings.database_path
    return p.stat().st_mtime if p.is_file() else 0.0


def get_pipeline(schema: DatabaseSchema) -> AnalyticsPipeline:
    key = (str(settings.database_path), db_mtime())
    if st.session_state.get("pipeline_key") != key:
        try:
            llm = get_provider(settings)
        except LLMError:
            llm = None
        st.session_state.pipeline = AnalyticsPipeline(settings.database_path, schema, llm, settings)
        st.session_state.pipeline_key = key
    return st.session_state.pipeline


def init_state() -> None:
    defaults = {"results": [], "pending_question": None, "question_input": "", "followup_input": "", "history": []}
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def queue_question(q: str) -> None:
    st.session_state.question_input = q
    st.session_state.pending_question = q


def submit_main() -> None:
    q = st.session_state.question_input.strip()
    if q:
        st.session_state.pending_question = q


def submit_followup() -> None:
    q = st.session_state.followup_input.strip()
    if q:
        st.session_state.pending_question = q
        st.session_state.followup_input = ""


def clear_conversation() -> None:
    st.session_state.results = []
    st.session_state.history = []
    if "pipeline" in st.session_state:
        st.session_state.pipeline.conversation.clear()


# --------------------------------------------------------------------------- render helpers
def kpi(label: str, value: str, sub: str = "", dot: str | None = None) -> str:
    d = f'<span class="dot {dot}"></span>' if dot else ""
    return f'<div class="kpi"><div class="label">{e(label)}</div><div class="value">{d}{e(value)}</div><div class="sub">{e(sub)}</div></div>'


def render_steps(result: PipelineResult) -> str:
    cards = []
    for i, s in enumerate(result.steps, 1):
        cards.append(
            f'<div class="step {s.status}"><div class="num">STEP {i}</div><div class="name">{e(s.label)}</div>'
            f'<div class="detail">{e(s.detail)}{" · " + str(s.seconds) + "s" if s.seconds else ""}</div></div>'
        )
    return '<div class="steps">' + "".join(cards) + "</div>"


def chips(items, cls: str = "") -> str:
    items = [i for i in (items or []) if i not in (None, "")]
    if not items:
        return '<span class="muted">—</span>'
    return "".join(f'<span class="chip {cls}">{e(str(i))}</span>' for i in items)


def render_nlp_panel(r: PipelineResult) -> None:
    interp = r.interpretation
    gen = r.generation
    rows = [
        ("Original question", e(r.question)),
        ("Normalised question", e(r.processed.normalized) if r.processed else "—"),
        ("Pre-processing", chips(r.processed.transformations if r.processed else [], "amber")),
        ("Follow-up handling", chips([f"{r.follow_up.kind}: {r.follow_up.reason}"] if r.follow_up else [], "amber")),
        ("Detected intent", chips([interp.intent] if interp else [], "green") + chips(interp.secondary_intents if interp else [])),
        ("Intent cue scores", chips([f"{k}: {v}" for k, v in (r.intent.scores.items() if r.intent else [])])),
        ("Extracted entities", chips(interp.entities if interp else [])),
        ("Identified metrics", chips(interp.metrics if interp else [], "green")),
        ("Aggregation / sort / limit", chips([interp.aggregation, interp.sort, f"limit {interp.limit}" if interp and interp.limit else None] if interp else [])),
        ("Grouping", chips(interp.group_by if interp else [])),
        ("Filters", chips([f"{f.get('column') or ''} {f['operator']} {f['value']}".strip() for f in (interp.filters if interp else [])], "amber")),
        ("Time period", chips([f"{k}: {v}" for k, v in (interp.time_period.items() if interp else [])])),
        ("Selected tables", chips(r.retrieved.table_names if r.retrieved else (gen.relevant_tables if gen else []), "green")),
        ("Schema-linked columns", chips(r.retrieved.relevant_columns if r.retrieved else [])),
        ("Columns used by SQL", chips(r.validation.columns if r.validation else [])),
        ("Join path", chips([fk.join_condition() for fk in r.retrieved.join_paths] if r.retrieved else [])),
        ("Retrieval method", chips([r.retrieved.method] if r.retrieved else [])),
        ("Few-shot examples", chips([ex.question for ex in r.context.examples] if r.context else [])),
    ]
    st.markdown("".join(f'<div class="nlp-row"><div class="k">{k}</div><div class="v">{v}</div></div>' for k, v in rows), unsafe_allow_html=True)
    if interp:
        with st.expander("Structured interpretation (JSON)"):
            st.json(interp.compact())
    if r.retrieved:
        with st.expander("Table relevance scores (schema linking)"):
            st.dataframe(pd.DataFrame(list(r.retrieved.table_scores.items()), columns=["table", "score"]), hide_index=True, width="stretch")
    if r.context:
        with st.expander("Prompt sent to the LLM (metadata only, no data rows)"):
            st.code(r.context.prompt, language="markdown")
    if gen and gen.sql:
        st.markdown('<div class="section-title">Generated SQL</div>', unsafe_allow_html=True)
        st.code(r.execution.sql if r.execution and r.execution.sql else gen.sql, language="sql")


def render_insights(r: PipelineResult) -> None:
    ins = r.insights
    if r.row_explanation:
        st.markdown(f'<div class="insight-main">{e(r.row_explanation)}</div>', unsafe_allow_html=True)
    if not ins:
        return
    st.markdown(f'<div class="insight-main">{e(ins.main_finding)}</div>', unsafe_allow_html=True)
    groups = [("Patterns", ins.patterns), ("Comparisons", ins.comparisons), ("Trends", ins.trends),
              ("Business implications", ins.business_implications), ("Caveats", ins.caveats)]
    groups = [(t, items) for t, items in groups if items]
    if groups:
        cols = st.columns(min(3, len(groups)))
        for i, (title, items) in enumerate(groups):
            with cols[i % len(cols)]:
                lis = "".join(f"<li>{e(str(x))}</li>" for x in items)
                st.markdown(f'<div class="insight-card"><h4>{e(title)}</h4><ul>{lis}</ul></div>', unsafe_allow_html=True)
    st.caption("Source: " + ("Claude narrative grounded in computed result facts" if ins.source == "llm" else "rule-based summary of computed result facts"))


def render_result(r: PipelineResult, idx: int, latest: bool) -> None:
    gen = r.generation
    if r.error:
        st.error(r.error)
    if r.follow_up and r.follow_up.kind != "new_question":
        st.info(f"Follow-up detected ({r.follow_up.kind}): {r.follow_up.reason}. Resolved as: “{r.resolved_question}”")

    # ---- Generated SQL
    if gen and gen.sql:
        st.markdown('<div class="section-title">Generated SQL</div>', unsafe_allow_html=True)
        with st.expander("SQL query  ·  use the copy icon in the top-right of the code block", expanded=latest):
            executed = r.execution.sql if r.execution and r.execution.success else gen.sql
            st.code(executed, language="sql")
            if gen.explanation:
                st.markdown(f"**Query explanation:** {gen.explanation}")
            if gen.assumptions:
                st.markdown("**Assumptions:** " + "; ".join(gen.assumptions))
            if r.validation:
                checks = "".join(f'<div class="check {"ok" if ok else "bad"}">{e(name)}</div>' for name, ok in r.validation.checks)
                if r.validation.errors:
                    checks += "".join(f'<div class="check bad">{e(err)}</div>' for err in r.validation.errors)
                st.markdown("**Safety validation**" + checks, unsafe_allow_html=True)
                for w in r.validation.warnings:
                    st.caption("⚠ " + w)
            if len(r.attempts) > 1:
                st.markdown("**Self-correction attempts**")
                st.dataframe(pd.DataFrame([{"attempt": a.attempt, "success": a.success, "error": a.error or "", "sql": a.sql} for a in r.attempts]),
                             hide_index=True, width="stretch")

    if not (r.execution and r.execution.success):
        if r.interpretation:
            with st.expander("NLP analysis", expanded=latest):
                render_nlp_panel(r)
        return
    df = r.dataframe

    # ---- Results table
    st.markdown('<div class="section-title">Query results</div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows returned", f"{r.execution.row_count:,}")
    m2.metric("Execution time", f"{r.execution.execution_time_ms:.0f} ms")
    m3.metric("Total pipeline time", f"{r.total_seconds:.1f} s")
    m4.metric("Columns", len(df.columns))
    if r.execution.truncated:
        st.warning(f"Results were limited to {settings.max_result_rows:,} rows.")
    if df.empty:
        st.info("The query ran successfully but returned no rows.")
    else:
        search = st.text_input("Search results", key=f"search_{idx}", placeholder="Filter rows containing…")
        view = df
        if search:
            mask = df.astype(str).apply(lambda col: col.str.contains(search, case=False, regex=False)).any(axis=1)
            view = df[mask]
        st.dataframe(view, hide_index=True, width="stretch", height=min(420, 38 + 35 * max(1, len(view))))
        st.download_button("⬇ Download CSV", df.to_csv(index=False).encode("utf-8"), file_name=f"nl2sql_result_{idx + 1}.csv",
                           mime="text/csv", key=f"dl_{idx}")

        # ---- Visualisation
        st.markdown('<div class="section-title">Visualization</div>', unsafe_allow_html=True)
        if r.chart_type == "metric":
            cols = st.columns(min(4, len(df.columns)))
            for i, c in enumerate(df.columns[:4]):
                v = df.iloc[0][c]
                cols[i].metric(str(c).replace("_", " ").title(), f"{v:,.2f}" if isinstance(v, float) else (f"{v:,}" if isinstance(v, int) else str(v)))
            st.caption("Single-value result shown as a KPI. Ask a follow-up such as “break it down by state” for a chart.")
        else:
            options = available_charts(df)
            if options:
                default = r.chart_type if r.chart_type in options else options[0]
                choice = st.selectbox("Chart type", options, index=options.index(default), format_func=lambda c: CHART_LABELS.get(c, c), key=f"chart_{idx}")
                fig = build_chart(df, choice, title=None)
                if fig is not None:
                    st.plotly_chart(fig, width="stretch", key=f"fig_{idx}_{choice}")
                else:
                    st.info("This chart type does not suit the result; choose another.")
            else:
                st.info("No suitable chart for this result (no numeric measure). The table above shows the data.")

    # ---- Insights
    st.markdown('<div class="section-title">AI insights</div>', unsafe_allow_html=True)
    render_insights(r)

    # ---- NLP analysis
    with st.expander("🧠 NLP analysis — how the question became SQL", expanded=False):
        render_nlp_panel(r)


def render_missing_database(status) -> None:
    raw = settings.raw_data_dir
    present = [f for f in EXPECTED_CSV_FILES if (raw / f).is_file()]
    st.warning(status.message)
    st.markdown(
        f"""
### Set up the Olist dataset
1. Download the **Brazilian E-Commerce Public Dataset by Olist** from
   [Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (free account required).
2. Extract the CSV files (or place the downloaded zip) into `data/raw/`.
3. Build the database: `python scripts/load_dataset.py` — or click the button below.

CSV files found in `data/raw/`: **{len(present)} / {len(EXPECTED_CSV_FILES)}**
"""
    )
    missing = [f for f in EXPECTED_CSV_FILES if f not in present]
    if missing:
        st.code("\n".join(missing), language="text")
    zips = list(raw.glob("*.zip")) if raw.is_dir() else []
    if present or zips:
        if st.button("Build olist.db from data/raw", type="primary"):
            from scripts.load_dataset import build_database

            with st.spinner("Loading CSV files into SQLite…"):
                try:
                    report = build_database(raw, settings.database_path)
                    st.success(f"Loaded {report.total_rows:,} rows into {len(report.tables)} tables.")
                    st.cache_data.clear()
                    st.rerun()
                except (FileNotFoundError, ValueError) as exc:
                    st.error(str(exc))


# --------------------------------------------------------------------------- main
def main() -> None:
    load_css()
    init_state()
    mtime = db_mtime()
    status = load_status(str(settings.database_path), mtime)
    schema = load_schema(str(settings.database_path), mtime) if status.connected else None
    pipeline = get_pipeline(schema) if schema else None
    llm_ok, llm_msg = pipeline.llm_ready if pipeline else get_provider(settings).is_available()

    # ---------------- sidebar
    with st.sidebar:
        st.markdown("## 📊 NL2SQL Assistant")
        st.caption("Natural language → safe SQL → insights")
        st.markdown(
            f'<span class="dot {"ok" if status.connected else "bad"}"></span>**Database:** {"connected (read-only)" if status.connected else "not available"}',
            unsafe_allow_html=True,
        )
        st.markdown(f'<span class="dot {"ok" if llm_ok else "warn"}"></span>**LLM:** {e(llm_msg)}', unsafe_allow_html=True)

        with st.expander("Dataset information", expanded=False):
            st.markdown("**Brazilian E-Commerce Public Dataset by Olist** — ~100k orders (2016–2018) across related tables.")
            if status.connected:
                st.caption(f"{status.table_count} tables · {status.total_rows:,} rows · {status.size_mb} MB")
        if schema:
            with st.expander(f"Available tables ({len(schema.tables)})"):
                for t in schema.table_names:
                    info = schema.tables[t]
                    st.markdown(f"**{t}** · {info.row_count:,} rows")
                    st.caption(", ".join(info.column_names))

        st.markdown("### Example questions")
        for group, qs in EXAMPLE_QUESTIONS.items():
            with st.expander(group):
                for q in qs:
                    st.button(q, key=f"ex_{q}", on_click=queue_question, args=(q,), disabled=pipeline is None)

        st.markdown("### Query history")
        if st.session_state.history:
            for i, q in enumerate(reversed(st.session_state.history[-12:])):
                st.button(f"↻ {q}", key=f"hist_{i}_{q}", on_click=queue_question, args=(q,))
            st.button("Clear conversation", on_click=clear_conversation, key="clear_side")
        else:
            st.caption("No questions yet.")

        with st.expander("About the project"):
            st.markdown(
                "Academic NLP project: **intent classification, entity & metric extraction, schema linking, "
                "context-aware prompting with few-shot examples, LLM SQL generation (Claude), SQLGlot validation, "
                "read-only execution with a SQLite authorizer, self-correction, automatic charts and grounded insights.**"
            )
            st.caption(f"Model: {settings.llm_model} · effort {settings.llm_effort} · row limit {settings.max_result_rows} · timeout {settings.query_timeout_seconds:g}s")

    # ---------------- header
    st.markdown(
        '<div class="hero"><span class="tag">NLP · TEXT-TO-SQL · ANALYTICS</span>'
        "<h1>INTELLIGENT NL2SQL ANALYTICS ASSISTANT</h1>"
        "<p>Ask questions about your data in plain English. Generate SQL, execute queries safely, and discover meaningful insights.</p></div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="kpi-grid">'
        + kpi("Database", "Connected" if status.connected else "Offline", "read-only SQLite" if status.connected else "run load_dataset.py", "ok" if status.connected else "bad")
        + kpi("Tables", str(status.table_count), "discovered dynamically")
        + kpi("Total records", f"{status.total_rows:,}", f"{status.size_mb} MB" if status.connected else "—")
        + kpi("LLM provider", "Ready" if llm_ok else "Not configured", f"{settings.llm_provider} · {settings.llm_model}", "ok" if llm_ok else "warn")
        + "</div>",
        unsafe_allow_html=True,
    )

    if not status.connected:
        render_missing_database(status)
        return
    if not llm_ok:
        st.info(f"Claude API not configured ({llm_msg}). Copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY`. "
                "NLP analysis and the validated SQL console below still work without it.")

    # ---------------- query input
    st.markdown('<div class="section-title">Ask a question</div>', unsafe_allow_html=True)
    st.text_area("Question", key="question_input", placeholder="Ask anything about your e-commerce data...", height=96, label_visibility="collapsed")
    c1, c2, _ = st.columns([1.3, 1.1, 4])
    c1.button("✨ Generate Analysis", type="primary", on_click=submit_main, width="stretch")
    c2.button("New conversation", on_click=clear_conversation, width="stretch")

    # ---------------- processing workflow
    st.markdown('<div class="section-title">Processing workflow</div>', unsafe_allow_html=True)
    steps_placeholder = st.empty()

    pending = st.session_state.pending_question
    if pending:
        st.session_state.pending_question = None
        with st.spinner("Analysing…"):
            result = pipeline.run(pending, on_update=lambda r: steps_placeholder.markdown(render_steps(r), unsafe_allow_html=True))
        st.session_state.results.append(result)
        st.session_state.history.append(pending)

    results: list[PipelineResult] = st.session_state.results
    if results:
        steps_placeholder.markdown(render_steps(results[-1]), unsafe_allow_html=True)
    else:
        steps_placeholder.markdown(render_steps(PipelineResult(question="")), unsafe_allow_html=True)

    # ---------------- latest result
    if results:
        latest = results[-1]
        st.markdown(f"### “{e(latest.question)}”")
        render_result(latest, len(results) - 1, latest=True)

        # ---------------- follow-up
        st.markdown('<div class="section-title">Follow-up question</div>', unsafe_allow_html=True)
        st.markdown('<div class="followup-box">', unsafe_allow_html=True)
        st.text_input("Follow-up", key="followup_input", label_visibility="collapsed",
                      placeholder="e.g. “Now show only the top 3”, “Filter it to 2018”, “Show the same data as a pie chart”, “Explain the second result”",
                      on_change=submit_followup)
        st.button("Ask follow-up", on_click=submit_followup)
        st.markdown("</div>", unsafe_allow_html=True)

        if len(results) > 1:
            st.markdown('<div class="section-title">Conversation history</div>', unsafe_allow_html=True)
            for i in range(len(results) - 2, -1, -1):
                r = results[i]
                label = f"{i + 1}. {r.question}" + ("  ·  ✕ failed" if r.error else f"  ·  {r.execution.row_count} rows" if r.execution else "")
                with st.expander(label):
                    render_result(r, i, latest=False)

    # ---------------- SQL console
    with st.expander("🛡 SQL console — run your own query through the same safety validator"):
        sql = st.text_area("SQL", key="manual_sql", height=120, placeholder="SELECT order_status, COUNT(*) AS orders FROM orders GROUP BY order_status")
        if st.button("Validate & run", key="run_sql"):
            st.session_state.manual_result = pipeline.run_manual_sql(sql)
        mr = st.session_state.get("manual_result")
        if mr is not None:
            render_result(mr, 10_000, latest=True)


if __name__ == "__main__":  # Streamlit executes the script as __main__
    main()
