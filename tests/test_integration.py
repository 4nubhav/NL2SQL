"""
End-to-end pipeline tests with a scripted (mock) LLM: generation structure, validation,
execution, self-correction, conversational follow-ups and evaluation metrics.
"""

import os

import pandas as pd
import pytest

from config import Settings
from modules.context_builder import GENERATION_SCHEMA
from modules.conversation_manager import ConversationManager, Turn
from modules.evaluation_metrics import exact_match, results_match
from modules.llm_provider import AnthropicProvider
from modules.pipeline import AnalyticsPipeline
from modules.sql_generator import GenerationResult, SQLGenerationError, SQLGenerator
from tests.mock_llm import MockLLM, generation

TOP_CITIES = ("SELECT customer_city, COUNT(DISTINCT customer_unique_id) AS customer_count FROM customers "
              "GROUP BY customer_city ORDER BY customer_count DESC LIMIT {n}")


def make_pipeline(fixture_db, schema, responses):
    llm = MockLLM(responses)
    return AnalyticsPipeline(fixture_db, schema, llm, Settings()), llm


def test_full_pipeline_success(fixture_db, schema):
    p, llm = make_pipeline(fixture_db, schema, [generation(TOP_CITIES.format(n=5), chart="bar")])
    r = p.run("Show the top 5 cities with the highest number of customers.")
    assert r.success, r.error
    assert [s.status for s in r.steps] == ["done"] * 6
    assert r.interpretation.metric == "customer_count"
    assert r.retrieved.table_names == ["customers"]
    assert r.dataframe.iloc[0]["customer_city"] == "sao paulo"
    assert r.dataframe.iloc[0]["customer_count"] == 2  # tc1 and tc4 are the same person (tu1)
    assert r.insights.main_finding
    purpose, prompt = llm.prompts[0]
    assert purpose == "sql_generation"
    assert "TABLE customers" in prompt and "SQLite" in prompt and "<question>" in prompt
    assert "tp1" not in prompt  # no data rows in the generation prompt


def test_generation_output_structure_is_validated():
    gen = SQLGenerator(MockLLM([{"sql": 123}]))
    from modules.context_builder import PromptContext

    bad_ctx = PromptContext(question="q", system="s", prompt="p", schema_text="")
    with pytest.raises(SQLGenerationError):
        gen.generate(bad_ctx)
    ok = GenerationResult.model_validate(generation("```sql\nSELECT 1\n```", chart="Horizontal Bar"))
    assert ok.sql == "SELECT 1" and ok.chart_type == "horizontal_bar"
    assert set(GENERATION_SCHEMA["required"]) >= {"sql", "explanation", "chart_type", "relevant_tables", "relevant_columns", "interpreted_intent"}


def test_self_correction_revalidates(fixture_db, schema):
    responses = [
        generation("SELECT customer_city, COUNT(*) AS n FROM customer GROUP BY 1"),      # unknown table
        generation("DROP TABLE customers"),                                                # dangerous
        generation("SELECT customer_city, COUNT(*) AS n FROM customers GROUP BY 1"),     # fixed
    ]
    p, llm = make_pipeline(fixture_db, schema, responses)
    r = p.run("Count customers per city")
    assert r.success
    assert len(r.attempts) == 3
    assert r.attempts[1].error_type == "validation" and "DROP" in r.attempts[1].error
    assert any("Previous attempt failed" in prompt for purpose, prompt in llm.prompts if purpose.startswith("sql_correction"))


def test_correction_stops_after_two_attempts(fixture_db, schema):
    bad = [generation("SELECT nope FROM orders")] * 3  # rejected by the validator each time
    p, _ = make_pipeline(fixture_db, schema, bad)
    r = p.run("Show orders")
    assert not r.success and len(r.attempts) == 3  # original + 2 corrections
    assert r.step("execute").status == "error"
    assert "no such column" in r.error or "Unknown column" in r.error


def test_unanswerable_question(fixture_db, schema):
    p, _ = make_pipeline(fixture_db, schema, [generation("", answerable=False, explanation="No weather data.")])
    r = p.run("What was the weather in Sao Paulo?")
    assert not r.success and "cannot be answered" in r.error


def test_llm_not_configured(fixture_db, schema):
    p = AnalyticsPipeline(fixture_db, schema, MockLLM(available=False), Settings())
    r = p.run("Which payment methods are most popular?")
    assert r.step("understand").status == "done" and r.step("schema").status == "done"
    assert r.step("generate").status == "error" and "Claude API" in r.error


def test_follow_up_conversation(fixture_db, schema):
    responses = [generation(TOP_CITIES.format(n=5)), generation(TOP_CITIES.format(n=3))]
    p, llm = make_pipeline(fixture_db, schema, responses)
    first = p.run("Show the top 5 cities with the highest number of customers.")
    assert first.success

    second = p.run("Now show only the top 3.")
    assert second.follow_up.kind == "refinement"
    assert second.interpretation.limit == 3 and second.interpretation.metric == "customer_count"
    assert second.execution.row_count == 3
    refine_prompt = [pr for pu, pr in llm.prompts if pu == "sql_generation"][-1]
    assert "Previous SQL" in refine_prompt and "LIMIT 5" in refine_prompt

    third = p.run("Show the same data as a pie chart.")
    assert third.follow_up.kind == "chart_change" and third.chart_type == "pie"
    assert third.step("generate").status == "skipped"
    assert third.execution.row_count == 3

    fourth = p.run("Explain the second result.")
    assert fourth.follow_up.kind == "explain_row" and fourth.row_explanation

    new = ConversationManager()
    assert new.classify("Show the same data as a pie chart.").kind == "new_question"  # no history yet


@pytest.mark.parametrize("q,kind", [
    ("Filter it to 2018.", "refinement"),
    ("Compare it with 2017.", "refinement"),
    ("What is the percentage difference?", "refinement"),
    ("Show this as a line chart", "chart_change"),
    ("Explain the 3rd row", "explain_row"),
    ("Which payment methods are most popular among customers in the whole dataset across all years?", "new_question"),
    ("How many sellers are there?", "new_question"),
])
def test_follow_up_classification(q, kind):
    cm = ConversationManager()
    cm.add_turn(Turn("Show monthly revenue", "Show monthly revenue", "SELECT 1", ["orders"], [], ["month", "revenue"], 12, "line", "trend_analysis",
                     dataframe=pd.DataFrame({"month": ["2017-01"], "revenue": [1.0]})))
    assert cm.classify(q).kind == kind


def test_manual_sql_console_uses_validator(fixture_db, schema):
    p, _ = make_pipeline(fixture_db, schema, [])
    bad = p.run_manual_sql("DELETE FROM orders")
    assert bad.error and bad.step("validate").status == "error"
    good = p.run_manual_sql("SELECT payment_type, COUNT(*) AS n FROM order_payments GROUP BY payment_type")
    assert good.success and good.chart_type in ("bar", "donut", "horizontal_bar")


def test_evaluation_metrics():
    gold = pd.DataFrame({"state": ["SP", "RJ"], "n": [10, 5]})
    pred_extra_cols = pd.DataFrame({"customer_state": ["SP", "RJ"], "customers": [10.0, 5.0], "share": [0.66, 0.33]})
    assert results_match(pred_extra_cols, gold, "ordered")[0]
    assert not results_match(pred_extra_cols.iloc[::-1], gold, "ordered")[0]
    assert results_match(pred_extra_cols.iloc[::-1], gold, "result")[0]
    assert not results_match(pd.DataFrame({"state": ["SP"], "n": [10]}), gold, "result")[0]
    assert results_match(pd.DataFrame({"a": [1, 2]}), gold, "row_count")[0]
    assert exact_match("select a from t;", "SELECT a FROM t")
    assert not exact_match("SELECT a FROM t", "SELECT b FROM t")


def test_anthropic_provider_reports_missing_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    ok, msg = AnthropicProvider("claude-opus-5-5").is_available()
    assert not ok and "ANTHROPIC_API_KEY" in msg


@pytest.mark.skipif(not os.getenv("ANTHROPIC_API_KEY") or not os.getenv("RUN_LIVE_LLM_TESTS"),
                    reason="live Claude test: set ANTHROPIC_API_KEY and RUN_LIVE_LLM_TESTS=1")
def test_live_claude_generation(fixture_db, schema):
    from modules.llm_provider import get_provider

    p = AnalyticsPipeline(fixture_db, schema, get_provider(Settings()), Settings())
    r = p.run("How many orders are there for each order status?")
    assert r.success, r.error
    assert r.execution.row_count >= 2
