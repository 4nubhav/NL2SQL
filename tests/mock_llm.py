"""A scripted LLM provider for offline tests (no network, no API key)."""

from __future__ import annotations

from modules.llm_provider import LLMProvider


def generation(sql: str, chart: str = "bar", answerable: bool = True, tables=None, explanation: str = "test") -> dict:
    return {
        "answerable": answerable, "interpreted_intent": "test", "relevant_tables": tables or [],
        "relevant_columns": [], "sql": sql, "explanation": explanation, "chart_type": chart, "assumptions": [],
    }


class MockLLM(LLMProvider):
    """Returns queued responses in order; records every prompt it receives."""

    name = "mock"

    def __init__(self, sql_responses: list[dict] | None = None, insight_response: dict | None = None, available: bool = True):
        super().__init__()
        self.sql_responses = list(sql_responses or [])
        self.insight_response = insight_response
        self.available = available
        self.prompts: list[tuple[str, str]] = []  # (purpose, prompt)

    @property
    def model(self) -> str:
        return "mock-model"

    def is_available(self):
        return (self.available, "mock ready" if self.available else "mock disabled")

    def generate_json(self, system, prompt, schema, purpose="json", max_tokens=None):
        self.prompts.append((purpose, prompt))
        if purpose == "insights":
            return self.insight_response or {
                "main_finding": "Mock finding.", "patterns": [], "comparisons": [], "trends": [],
                "business_implications": [], "caveats": [],
            }
        if not self.sql_responses:
            raise AssertionError(f"MockLLM: no scripted response left for {purpose}")
        return self.sql_responses.pop(0)

    def generate_text(self, system, prompt, purpose="text", max_tokens=None):
        self.prompts.append((purpose, prompt))
        return "Mock explanation of the selected row."
