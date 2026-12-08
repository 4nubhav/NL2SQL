"""
Stage E – SQL generation.

Sends the assembled context to the LLM and validates the *structure* of the reply
with Pydantic before anything else uses it. The SQL itself is never trusted here –
it is handed to ``SQLValidator`` afterwards.
"""

from __future__ import annotations

import re
import time

from pydantic import BaseModel, Field, ValidationError, field_validator

from modules.context_builder import CHART_TYPES, GENERATION_SCHEMA, PromptContext
from modules.llm_provider import LLMError, LLMProvider


class GenerationResult(BaseModel):
    answerable: bool = True
    interpreted_intent: str = ""
    relevant_tables: list[str] = Field(default_factory=list)
    relevant_columns: list[str] = Field(default_factory=list)
    sql: str = ""
    explanation: str = ""
    chart_type: str = "table"
    assumptions: list[str] = Field(default_factory=list)
    latency_s: float = 0.0

    @field_validator("sql")
    @classmethod
    def _clean_sql(cls, v: str) -> str:
        v = (v or "").strip()
        fence = re.match(r"^```(?:sql)?\s*(.*?)\s*```$", v, flags=re.S | re.I)
        return fence.group(1).strip() if fence else v

    @field_validator("chart_type")
    @classmethod
    def _chart(cls, v: str) -> str:
        v = (v or "table").strip().lower().replace(" ", "_").replace("-", "_")
        return v if v in CHART_TYPES else "table"


class SQLGenerationError(LLMError):
    pass


class SQLGenerator:
    def __init__(self, llm: LLMProvider):
        self.llm = llm

    def generate(self, context: PromptContext, purpose: str = "sql_generation") -> GenerationResult:
        start = time.perf_counter()
        raw = self.llm.generate_json(context.system, context.prompt, GENERATION_SCHEMA, purpose=purpose, max_tokens=8000)
        try:
            result = GenerationResult.model_validate(raw)
        except ValidationError as exc:
            raise SQLGenerationError(f"The model's output did not match the expected structure: {exc.errors()[:2]}") from exc
        result.latency_s = round(time.perf_counter() - start, 2)
        if result.answerable and not result.sql:
            raise SQLGenerationError("The model marked the question answerable but returned no SQL.")
        return result
