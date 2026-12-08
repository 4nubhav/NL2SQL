"""
Self-correction loop for failed SQL.

If validation or execution fails, the error message (never data) plus the same schema
context is sent back to the LLM to request a corrected query. Each corrected query is
validated again by ``QueryExecutor`` – validation can never be bypassed. At most
``max_attempts`` (default 2) corrections are made.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from modules.context_builder import ContextBuilder, PromptContext
from modules.llm_provider import LLMError
from modules.query_executor import ExecutionResult, QueryExecutor
from modules.sql_generator import GenerationResult, SQLGenerator


@dataclass
class CorrectionAttempt:
    attempt: int
    sql: str
    error: str | None
    error_type: str | None
    success: bool


@dataclass
class CorrectedRun:
    generation: GenerationResult
    execution: ExecutionResult
    attempts: list[CorrectionAttempt] = field(default_factory=list)

    @property
    def corrections_used(self) -> int:
        return max(0, len(self.attempts) - 1)


class QueryCorrector:
    def __init__(self, generator: SQLGenerator, executor: QueryExecutor, context_builder: ContextBuilder, max_attempts: int = 2):
        self.generator = generator
        self.executor = executor
        self.context_builder = context_builder
        self.max_attempts = min(2, max(0, max_attempts))

    def execute_with_correction(self, generation: GenerationResult, context: PromptContext) -> CorrectedRun:
        execution = self.executor.execute(generation.sql)
        attempts = [CorrectionAttempt(0, generation.sql, execution.error, execution.error_type, execution.success)]
        current = generation
        attempt = 0
        # A missing database cannot be fixed by rewriting SQL; every other failure
        # (validation, syntax, unknown column, timeout) gets a correction attempt.
        while not execution.success and execution.error_type != "not_found" and attempt < self.max_attempts:
            attempt += 1
            correction_ctx = self.context_builder.build_correction(context, current.sql, execution.error or "unknown error", attempt)
            try:
                current = self.generator.generate(correction_ctx, purpose=f"sql_correction_{attempt}")
            except LLMError as exc:
                attempts.append(CorrectionAttempt(attempt, "", str(exc), "llm", False))
                break
            if not current.answerable or not current.sql:
                attempts.append(CorrectionAttempt(attempt, current.sql, current.explanation or "Model could not correct the query.", "unanswerable", False))
                break
            execution = self.executor.execute(current.sql)  # re-validated inside execute()
            attempts.append(CorrectionAttempt(attempt, current.sql, execution.error, execution.error_type, execution.success))
        return CorrectedRun(generation=current, execution=execution, attempts=attempts)
