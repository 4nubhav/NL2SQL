"""
End-to-end orchestration of the NL2SQL workflow:

USER QUESTION -> NLP UNDERSTANDING -> SCHEMA RETRIEVAL -> CONTEXT ASSEMBLY -> SQL GENERATION
-> SQL VALIDATION -> DATABASE EXECUTION -> RESULT VISUALISATION -> AI-GENERATED INSIGHTS

The UI, the evaluation script and the integration tests all use ``AnalyticsPipeline``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd

from modules.chart_generator import recommend_chart
from modules.context_builder import ContextBuilder, PromptContext
from modules.conversation_manager import ConversationManager, FollowUp, Turn
from modules.entity_extractor import EntityExtractor, Interpretation
from modules.insight_generator import InsightGenerator, Insights
from modules.intent_classifier import IntentClassifier, IntentResult
from modules.llm_provider import LLMError, LLMProvider
from modules.nlp_processor import ProcessedQuestion, QuestionProcessingError, normalize_question
from modules.query_corrector import CorrectionAttempt, QueryCorrector
from modules.query_executor import ExecutionResult, QueryExecutor
from modules.schema_retriever import DatabaseSchema, RetrievedSchema, SchemaRetriever
from modules.sql_generator import GenerationResult, SQLGenerator
from modules.sql_validator import SQLValidator, ValidationResult

STEP_NAMES = [
    ("understand", "Understanding the question"),
    ("schema", "Retrieving database schema"),
    ("generate", "Generating SQL"),
    ("validate", "Validating SQL"),
    ("execute", "Executing query"),
    ("insights", "Generating insights"),
]


@dataclass
class Step:
    key: str
    label: str
    status: str = "pending"  # pending | running | done | error | skipped
    detail: str = ""
    seconds: float = 0.0


@dataclass
class PipelineResult:
    question: str
    resolved_question: str = ""
    follow_up: FollowUp | None = None
    processed: ProcessedQuestion | None = None
    intent: IntentResult | None = None
    interpretation: Interpretation | None = None
    retrieved: RetrievedSchema | None = None
    context: PromptContext | None = None
    generation: GenerationResult | None = None
    validation: ValidationResult | None = None
    execution: ExecutionResult | None = None
    attempts: list[CorrectionAttempt] = field(default_factory=list)
    chart_type: str = "table"
    insights: Insights | None = None
    row_explanation: str | None = None
    steps: list[Step] = field(default_factory=lambda: [Step(k, l) for k, l in STEP_NAMES])
    error: str | None = None
    total_seconds: float = 0.0

    @property
    def success(self) -> bool:
        return self.error is None and self.execution is not None and self.execution.success

    @property
    def dataframe(self) -> pd.DataFrame:
        return self.execution.dataframe if self.execution else pd.DataFrame()

    def step(self, key: str) -> Step:
        return next(s for s in self.steps if s.key == key)


class AnalyticsPipeline:
    def __init__(self, db_path: Path, schema: DatabaseSchema, llm: LLMProvider | None, settings):
        self.db_path = Path(db_path)
        self.schema = schema
        self.llm = llm
        self.settings = settings
        self.classifier = IntentClassifier()
        self.extractor = EntityExtractor()
        self.retriever = SchemaRetriever(schema, use_semantic=settings.use_semantic_retrieval, embedding_model=settings.embedding_model)
        self.validator = SQLValidator(schema, max_rows=settings.max_result_rows, max_length=settings.max_sql_length)
        self.executor = QueryExecutor(self.db_path, self.validator, settings.query_timeout_seconds, settings.max_result_rows)
        self.context_builder = ContextBuilder(max_rows=settings.max_result_rows, few_shot_k=settings.few_shot_k)
        self.generator = SQLGenerator(llm) if llm else None
        self.corrector = QueryCorrector(self.generator, self.executor, self.context_builder, settings.max_correction_attempts) if llm else None
        self.insight_generator = InsightGenerator(llm, max_rows=settings.max_insight_rows)
        self.conversation = ConversationManager(max_turns=settings.max_history_turns)

    @property
    def llm_ready(self) -> tuple[bool, str]:
        if self.llm is None:
            return False, "No LLM provider configured"
        return self.llm.is_available()

    # ------------------------------------------------------------------ helpers
    def _run_step(self, result: PipelineResult, key: str, notify, fn):
        step = result.step(key)
        step.status = "running"
        notify(result)
        start = time.perf_counter()
        try:
            value = fn()
            if step.status == "running":
                step.status = "done"
            return value
        except Exception:
            step.status = "error"
            raise
        finally:
            step.seconds = round(time.perf_counter() - start, 2)
            notify(result)

    @staticmethod
    def _merge_with_previous(current: Interpretation, previous: dict) -> Interpretation:
        """Carry slots of the previous analysis into an elliptical follow-up."""
        if not previous:
            return current
        for key in ("metric", "metrics", "entity", "entities", "aggregation", "group_by", "sort", "relevant_columns"):
            if not getattr(current, key):
                setattr(current, key, previous.get(key) or getattr(current, key))
        if current.limit is None:
            current.limit = previous.get("limit")
        current.relevant_tables = list(dict.fromkeys((current.relevant_tables or []) + (previous.get("relevant_tables") or [])))
        if current.intent in ("retrieval", "filtering") and previous.get("intent"):
            current.secondary_intents = list(dict.fromkeys([current.intent] + current.secondary_intents))
            current.intent = previous["intent"]
        return current

    # ------------------------------------------------------------------ NLP only
    def analyze_question(self, question: str, follow_up: FollowUp | None = None):
        processed = normalize_question(question)
        intent = self.classifier.classify(processed)
        interpretation = self.extractor.extract(processed, intent)
        last = self.conversation.last_turn
        if follow_up and follow_up.kind == "refinement" and last:
            interpretation = self._merge_with_previous(interpretation, last.interpretation)
        hint_tables = list(interpretation.relevant_tables)
        retrieval_text = processed.normalized
        stems = processed.stems
        if follow_up and follow_up.kind == "refinement" and last:
            hint_tables = list(dict.fromkeys(hint_tables + last.tables))
            prev = normalize_question(last.resolved_question.split(" -> ")[0])
            retrieval_text = prev.normalized + " " + processed.normalized
            stems = prev.stems + processed.stems
        retrieved = self.retriever.retrieve(retrieval_text, stems, hint_tables, interpretation.relevant_columns)
        if len(retrieved.table_names) > 1 and "multi_table" not in interpretation.secondary_intents:
            interpretation.secondary_intents.append("multi_table")
        interpretation.relevant_tables = retrieved.table_names
        return processed, intent, interpretation, retrieved

    # ------------------------------------------------------------------ main entry
    def run(self, question: str, on_update: Callable[[PipelineResult], None] | None = None, use_conversation: bool = True,
            generate_insights: bool = True) -> PipelineResult:
        notify = on_update or (lambda _r: None)
        t0 = time.perf_counter()
        result = PipelineResult(question=question)
        follow_up = self.conversation.classify(question) if use_conversation else FollowUp("new_question")
        result.follow_up = follow_up
        last = self.conversation.last_turn

        try:
            # ---- reuse previous result: chart change / row explanation
            if follow_up.kind in ("chart_change", "explain_row") and last is not None and last.dataframe is not None:
                return self._reuse_previous(result, follow_up, last, notify, t0)
            if follow_up.kind in ("chart_change", "explain_row"):
                follow_up.kind = "refinement"

            # ---- 1. NLP understanding  +  2. schema retrieval
            def _understand():
                processed, intent, interp, retrieved = self.analyze_question(question, follow_up)
                result.processed, result.intent, result.interpretation, result.retrieved = processed, intent, interp, retrieved
                result.resolved_question = self.conversation.resolved_question(processed.normalized, follow_up)
                result.step("understand").detail = f"intent: {interp.intent}" + (f" · follow-up: {follow_up.kind}" if follow_up.kind != "new_question" else "")

            self._run_step(result, "understand", notify, _understand)

            def _schema():
                result.step("schema").detail = f"{len(result.retrieved.table_names)} table(s): {', '.join(result.retrieved.table_names)}"

            self._run_step(result, "schema", notify, _schema)

            # ---- 3. context assembly + SQL generation
            ok, msg = self.llm_ready
            if not ok:
                result.step("generate").status = "error"
                result.step("generate").detail = msg
                for k in ("validate", "execute", "insights"):
                    result.step(k).status = "skipped"
                result.error = f"SQL generation needs the Claude API: {msg}. The NLP analysis (intent, entities, schema linking) still works offline; you can also run your own SQL in the SQL console."
                notify(result)
                return result

            conversation_text = self.conversation.context_for_prompt() if follow_up.kind == "refinement" else ""

            def _generate():
                result.context = self.context_builder.build(result.resolved_question, result.interpretation, result.retrieved, conversation_text)
                result.generation = self.generator.generate(result.context)
                result.step("generate").detail = f"{result.generation.latency_s:.1f}s · ~{result.context.approx_tokens:,} prompt tokens"

            self._run_step(result, "generate", notify, _generate)
            gen = result.generation
            if not gen.answerable:
                result.step("generate").status = "error"
                result.step("generate").detail = "question not answerable from this database"
                for k in ("validate", "execute", "insights"):
                    result.step(k).status = "skipped"
                result.error = f"This question cannot be answered from the available data: {gen.explanation}"
                notify(result)
                return result

            # ---- 4. validation + 5. execution (with self-correction)
            first_validation = self.validator.validate(gen.sql)
            result.validation = first_validation
            val_step = result.step("validate")
            val_step.status = "done" if first_validation.is_valid else "error"
            val_step.detail = "passed all safety checks" if first_validation.is_valid else first_validation.error_message
            notify(result)

            def _execute():
                run = self.corrector.execute_with_correction(gen, result.context)
                result.generation = run.generation
                result.execution = run.execution
                result.attempts = run.attempts
                result.validation = run.execution.validation or result.validation
                if run.corrections_used:
                    val_step.status = "done" if result.validation and result.validation.is_valid else "error"
                    val_step.detail = (f"corrected after {run.corrections_used} attempt(s)" if run.execution.success
                                       else (result.validation.error_message if result.validation else "failed"))
                ex = run.execution
                if not ex.success:
                    result.step("execute").status = "error"
                    result.step("execute").detail = ex.error or "failed"
                else:
                    result.step("execute").detail = f"{ex.row_count:,} rows · {ex.execution_time_ms:.0f} ms" + (" · truncated" if ex.truncated else "")

            self._run_step(result, "execute", notify, _execute)
            if not result.execution.success:
                result.step("insights").status = "skipped"
                result.error = result.execution.error
                notify(result)
                return result

            # ---- 6. visualisation + insights
            df = result.execution.dataframe
            result.chart_type = recommend_chart(df, question, result.generation.chart_type)

            def _insights():
                generator = self.insight_generator if generate_insights else InsightGenerator(None)
                result.insights = generator.generate(question, result.execution.sql, df, result.execution.truncated)
                result.step("insights").detail = "AI narrative" if result.insights.source == "llm" else "rule-based summary"

            self._run_step(result, "insights", notify, _insights)
            if use_conversation:
                self._remember(result, follow_up)
        except QuestionProcessingError as exc:
            result.error = str(exc)
            result.step("understand").status = "error"
            result.step("understand").detail = str(exc)
        except LLMError as exc:
            result.error = str(exc)
        except Exception as exc:  # never crash the UI; surface a readable message
            result.error = f"Unexpected error: {type(exc).__name__}: {exc}"
        finally:
            result.total_seconds = round(time.perf_counter() - t0, 2)
            notify(result)
        return result

    def _reuse_previous(self, result: PipelineResult, follow_up: FollowUp, last: Turn, notify, t0: float) -> PipelineResult:
        processed = normalize_question(result.question)
        result.processed = processed
        result.intent = self.classifier.classify(processed)
        result.interpretation = Interpretation(**last.interpretation) if last.interpretation else Interpretation(intent=last.intent)
        result.resolved_question = f"{last.resolved_question} -> {processed.normalized}"
        result.step("understand").status = "done"
        result.step("understand").detail = f"follow-up: {follow_up.kind} ({follow_up.reason})"
        for k in ("schema", "generate", "validate", "execute"):
            result.step(k).status = "skipped"
            result.step(k).detail = "reused previous result"
        df = last.dataframe
        result.execution = ExecutionResult(success=True, sql=last.sql, dataframe=df, row_count=len(df))
        result.generation = GenerationResult(sql=last.sql, explanation="Reused the previous query; no new SQL was generated.",
                                             relevant_tables=last.tables, relevant_columns=last.columns, chart_type=last.chart_type)
        if follow_up.kind == "chart_change":
            result.chart_type = follow_up.chart_type or last.chart_type
            # Same data, so no new LLM call: a deterministic summary of the reused result.
            result.insights = InsightGenerator(None).generate(last.resolved_question, last.sql, df)
            result.step("insights").status = "done"
            result.step("insights").detail = f"chart changed to {result.chart_type}"
            last.chart_type = result.chart_type
        else:
            result.chart_type = last.chart_type
            result.row_explanation = self.insight_generator.explain_row(result.question, df, follow_up.row_index or 0, last.resolved_question)
            result.step("insights").status = "done"
            result.step("insights").detail = f"explained result #{(follow_up.row_index or 0) + 1}"
        result.total_seconds = round(time.perf_counter() - t0, 2)
        notify(result)
        return result

    def _remember(self, result: PipelineResult, follow_up: FollowUp) -> None:
        ex = result.execution
        self.conversation.add_turn(Turn(
            question=result.question,
            resolved_question=result.resolved_question or result.question,
            sql=ex.sql,
            tables=(ex.validation.tables if ex.validation else []) or (result.retrieved.table_names if result.retrieved else []),
            columns=ex.validation.columns if ex.validation else [],
            result_columns=ex.columns,
            row_count=ex.row_count,
            chart_type=result.chart_type,
            intent=result.interpretation.intent if result.interpretation else "retrieval",
            dataframe=ex.dataframe,
            follow_up_type=follow_up.kind,
            interpretation=result.interpretation.to_dict() if result.interpretation else {},
        ))

    # ------------------------------------------------------------------ SQL console
    def run_manual_sql(self, sql: str) -> PipelineResult:
        """Run user-written SQL through exactly the same validation + execution path."""
        t0 = time.perf_counter()
        result = PipelineResult(question="[SQL console]", resolved_question="[SQL console]")
        for k in ("understand", "schema", "generate"):
            result.step(k).status = "skipped"
        result.generation = GenerationResult(sql=sql, explanation="SQL entered manually in the SQL console.")
        result.validation = self.validator.validate(sql)
        result.step("validate").status = "done" if result.validation.is_valid else "error"
        result.step("validate").detail = "passed all safety checks" if result.validation.is_valid else result.validation.error_message
        result.execution = self.executor.execute(sql)
        if not result.execution.success:
            result.step("execute").status = "error"
            result.step("execute").detail = result.execution.error or ""
            result.step("insights").status = "skipped"
            result.error = result.execution.error
        else:
            ex = result.execution
            result.step("execute").status = "done"
            result.step("execute").detail = f"{ex.row_count:,} rows · {ex.execution_time_ms:.0f} ms"
            result.chart_type = recommend_chart(ex.dataframe)
            result.insights = self.insight_generator.generate("Manual SQL query", ex.sql, ex.dataframe, ex.truncated)
            result.step("insights").status = "done"
        result.total_seconds = round(time.perf_counter() - t0, 2)
        return result
