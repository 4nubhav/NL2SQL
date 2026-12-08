"""
Evaluate the NL2SQL system on evaluation/benchmark_questions.json.

Usage:
    python scripts/evaluate_model.py                 # full evaluation (needs olist.db + ANTHROPIC_API_KEY)
    python scripts/evaluate_model.py --levels 1 2    # only some difficulty levels
    python scripts/evaluate_model.py --limit 5       # first N questions
    python scripts/evaluate_model.py --gold-only     # check the benchmark itself: validate + run gold SQL (no LLM)

Metrics (overall and per level):
    execution_success_rate   generated SQL ran without error
    validation_success_rate  generated SQL passed the safety validator (first attempt)
    execution_accuracy       generated result matches the gold result (see modules/evaluation_metrics.py)
    exact_match_rate         normalised SQL string equality (reported, not the main metric)
    avg_generation_latency_s LLM SQL generation time
    avg_total_latency_s      whole pipeline time
Results are written to evaluation/evaluation_results.json and evaluation/evaluation_report.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import mean

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import settings  # noqa: E402
from modules.evaluation_metrics import exact_match, results_match  # noqa: E402
from modules.llm_provider import get_provider  # noqa: E402
from modules.pipeline import AnalyticsPipeline  # noqa: E402
from modules.query_executor import QueryExecutor  # noqa: E402
from modules.schema_retriever import SchemaInspector  # noqa: E402
from modules.sql_validator import SQLValidator  # noqa: E402


def load_benchmark(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(records: list[dict]) -> dict:
    def rate(key):
        vals = [r[key] for r in records if r.get(key) is not None]
        return round(100.0 * sum(bool(v) for v in vals) / len(vals), 1) if vals else None

    gen = [r["generation_latency_s"] for r in records if r.get("generation_latency_s")]
    tot = [r["total_latency_s"] for r in records if r.get("total_latency_s")]
    return {
        "questions": len(records),
        "execution_success_rate": rate("execution_success"),
        "validation_success_rate": rate("validation_success"),
        "execution_accuracy": rate("result_correct"),
        "exact_match_rate": rate("exact_match"),
        "avg_generation_latency_s": round(mean(gen), 2) if gen else None,
        "avg_total_latency_s": round(mean(tot), 2) if tot else None,
        "corrections_used": sum(r.get("corrections", 0) for r in records),
    }


def evaluate(questions: list[dict], gold_only: bool) -> list[dict]:
    schema = SchemaInspector(settings.database_path).inspect()
    validator = SQLValidator(schema, max_rows=settings.max_result_rows)
    executor = QueryExecutor(settings.database_path, validator, settings.query_timeout_seconds, settings.max_result_rows)
    pipeline = None if gold_only else AnalyticsPipeline(settings.database_path, schema, get_provider(settings), settings)

    records = []
    for i, item in enumerate(questions, 1):
        gold = executor.execute(item["gold_sql"])
        rec = {"id": item["id"], "level": item["level"], "question": item["question"], "match_mode": item["match"],
               "gold_ok": gold.success, "gold_rows": gold.row_count, "gold_error": gold.error}
        if gold_only:
            ok, why = results_match(gold.dataframe, gold.dataframe, "characteristics", item.get("expected")) if gold.success else (False, gold.error)
            rec.update({"gold_characteristics_ok": ok, "detail": why})
            print(f"[{i:2d}/{len(questions)}] {item['id']} gold {'OK ' if gold.success else 'ERR'} rows={gold.row_count:<5} {why}")
            records.append(rec)
            continue

        start = time.perf_counter()
        result = pipeline.run(item["question"], use_conversation=False, generate_insights=False)
        total = time.perf_counter() - start
        gen_sql = result.generation.sql if result.generation else ""
        first_valid = result.attempts[0].error_type != "validation" if result.attempts else (result.validation.is_valid if result.validation else False)
        executed = result.execution is not None and result.execution.success
        correct, why = (False, result.error or "generation failed")
        if executed and gold.success:
            correct, why = results_match(result.dataframe, gold.dataframe, item["match"], item.get("expected"))
        rec.update({
            "generated_sql": gen_sql,
            "validation_success": bool(first_valid) if gen_sql else False,
            "execution_success": executed,
            "result_correct": correct if gold.success else None,
            "exact_match": exact_match(gen_sql, item["gold_sql"]) if gen_sql else False,
            "generation_latency_s": result.generation.latency_s if result.generation else None,
            "total_latency_s": round(total, 2),
            "corrections": max(0, len(result.attempts) - 1),
            "rows": result.execution.row_count if executed else 0,
            "detail": why,
            "error": result.error,
        })
        print(f"[{i:2d}/{len(questions)}] {item['id']} exec={'✓' if executed else '✕'} correct={'✓' if correct else '✕'} "
              f"{total:5.1f}s  {why}")
        records.append(rec)
    return records


def write_report(results: dict, path: Path) -> None:
    lines = [f"# NL2SQL evaluation report", "", f"Generated: {results['generated_at']}  ", f"Model: {results['model']}  ",
             f"Mode: {results['mode']}", ""]
    if results["mode"] == "full":
        lines += ["## Overall", "", "| Metric | Value |", "|---|---|"]
        for k, v in results["overall"].items():
            lines.append(f"| {k} | {v} |")
        lines += ["", "## By difficulty level", "", "| Level | Questions | Exec success % | Exec accuracy % | Exact match % | Avg gen latency (s) |", "|---|---|---|---|---|---|"]
        for lvl, s in results["by_level"].items():
            lines.append(f"| {lvl} | {s['questions']} | {s['execution_success_rate']} | {s['execution_accuracy']} | {s['exact_match_rate']} | {s['avg_generation_latency_s']} |")
    lines += ["", "## Per question", "", "| ID | Question | Result |", "|---|---|---|"]
    for r in results["records"]:
        status = ("✓" if r.get("result_correct") else "✕") if results["mode"] == "full" else ("✓" if r.get("gold_ok") else "✕")
        lines.append(f"| {r['id']} | {r['question']} | {status} {r.get('detail', '')} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the NL2SQL assistant.")
    parser.add_argument("--levels", type=int, nargs="*", help="difficulty levels to include")
    parser.add_argument("--limit", type=int, help="evaluate only the first N questions")
    parser.add_argument("--gold-only", action="store_true", help="validate and execute gold SQL only (no LLM)")
    parser.add_argument("--output", type=Path, default=settings.evaluation_results_path)
    args = parser.parse_args(argv)

    bench = load_benchmark(settings.benchmark_path)
    questions = bench["questions"]
    if args.levels:
        questions = [q for q in questions if q["level"] in args.levels]
    if args.limit:
        questions = questions[: args.limit]

    if not settings.database_path.is_file():
        print(f"Database not found at {settings.database_path}.\n"
              "Download the Olist CSV files into data/raw and run: python scripts/load_dataset.py")
        return 1
    if not args.gold_only:
        ok, msg = get_provider(settings).is_available()
        if not ok:
            print(f"LLM not available: {msg}. Set ANTHROPIC_API_KEY in .env, or run with --gold-only.")
            return 1

    records = evaluate(questions, args.gold_only)
    results = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "gold_only" if args.gold_only else "full",
        "model": "n/a (gold only)" if args.gold_only else settings.llm_model,
        "records": records,
    }
    if not args.gold_only:
        results["overall"] = summarize(records)
        results["by_level"] = {str(l): summarize([r for r in records if r["level"] == l]) for l in sorted({r["level"] for r in records})}
        print("\nOverall:", json.dumps(results["overall"], indent=2))
    else:
        ok = sum(1 for r in records if r["gold_ok"])
        print(f"\nGold SQL executed successfully: {ok}/{len(records)}")
    args.output.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    write_report(results, args.output.with_name("evaluation_report.md"))
    print(f"Saved {args.output} and {args.output.with_name('evaluation_report.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
