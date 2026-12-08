"""
Stage H – Data insights grounded in the returned results.

Two steps keep the explanation honest:

1. ``compute_result_facts`` derives *verified* statistics from the DataFrame
   (top/bottom item, share of total, ratio to runner-up, first->last change, totals).
2. The LLM writes the narrative from those facts plus a small sample of rows, with
   instructions not to invent numbers or claim causation. If the LLM is unavailable
   a deterministic rule-based summary is produced from the same facts.

When a result is empty or too small, the output says so explicitly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import pandas as pd

from modules.chart_generator import profile_columns
from modules.llm_provider import LLMError, LLMProvider

INSIGHT_SYSTEM = """You are a careful business data analyst. Explain query results to a non-technical manager.
Rules:
- Use ONLY numbers present in the provided facts or sample rows. Never invent statistics.
- Do not claim causation from correlation; use words like "is associated with".
- Say explicitly when the data is insufficient for a conclusion.
- Be concise: each list item one sentence. Respond with JSON matching the schema."""

INSIGHT_SCHEMA = {
    "type": "object",
    "properties": {
        "main_finding": {"type": "string"},
        "patterns": {"type": "array", "items": {"type": "string"}},
        "comparisons": {"type": "array", "items": {"type": "string"}},
        "trends": {"type": "array", "items": {"type": "string"}},
        "business_implications": {"type": "array", "items": {"type": "string"}},
        "caveats": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["main_finding", "patterns", "comparisons", "trends", "business_implications", "caveats"],
    "additionalProperties": False,
}


@dataclass
class Insights:
    main_finding: str
    patterns: list[str] = field(default_factory=list)
    comparisons: list[str] = field(default_factory=list)
    trends: list[str] = field(default_factory=list)
    business_implications: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    source: str = "rules"  # "llm" or "rules"
    facts: dict = field(default_factory=dict)


def _fmt(v) -> str:
    if isinstance(v, (int,)) or (isinstance(v, float) and float(v).is_integer() and abs(v) >= 1000):
        return f"{int(v):,}"
    if isinstance(v, float):
        return f"{v:,.2f}"
    return str(v)


def compute_result_facts(df: pd.DataFrame) -> dict:
    """Deterministic facts computed from the result set."""
    facts: dict = {"row_count": int(len(df)), "columns": [str(c) for c in df.columns]}
    if df.empty:
        return facts
    prof = profile_columns(df)
    facts["temporal_columns"], facts["numeric_columns"], facts["categorical_columns"] = prof.temporal, prof.numeric, prof.categorical
    if not prof.numeric:
        return facts
    measure = prof.numeric[0]
    values = pd.to_numeric(df[measure], errors="coerce")
    facts["measure"] = measure
    facts["measure_stats"] = {
        "sum": round(float(values.sum()), 4), "mean": round(float(values.mean()), 4),
        "min": round(float(values.min()), 4), "max": round(float(values.max()), 4),
    }
    if len(df) == 1:
        facts["single_value"] = {str(c): (df.iloc[0][c].item() if hasattr(df.iloc[0][c], "item") else df.iloc[0][c]) for c in df.columns}
        return facts
    label_col = (prof.temporal + prof.categorical)[0] if (prof.temporal or prof.categorical) else None
    if label_col is not None:
        labelled = pd.DataFrame({"label": df[label_col].astype(str), "value": values}).dropna()
        if prof.temporal and label_col in prof.temporal:
            labelled = labelled.sort_values("label")
            first, last = labelled.iloc[0], labelled.iloc[-1]
            change = None if first["value"] == 0 else round((last["value"] - first["value"]) / abs(first["value"]) * 100, 2)
            peak = labelled.loc[labelled["value"].idxmax()]
            facts["trend"] = {
                "first_period": first["label"], "first_value": round(float(first["value"]), 2),
                "last_period": last["label"], "last_value": round(float(last["value"]), 2),
                "pct_change_first_to_last": change,
                "peak_period": peak["label"], "peak_value": round(float(peak["value"]), 2),
                "periods": int(len(labelled)),
            }
        else:
            ranked = labelled.sort_values("value", ascending=False)
            total = float(ranked["value"].sum())
            top = ranked.iloc[0]
            facts["top"] = {"label": top["label"], "value": round(float(top["value"]), 2),
                            "share_of_displayed_total_pct": round(float(top["value"]) / total * 100, 2) if total else None}
            bottom = ranked.iloc[-1]
            facts["bottom"] = {"label": bottom["label"], "value": round(float(bottom["value"]), 2)}
            if len(ranked) > 1:
                second = ranked.iloc[1]
                facts["runner_up"] = {"label": second["label"], "value": round(float(second["value"]), 2),
                                      "top_to_runner_up_ratio": round(float(top["value"]) / float(second["value"]), 2) if second["value"] else None}
            if len(ranked) >= 3 and total:
                facts["top3_share_of_displayed_total_pct"] = round(float(ranked["value"].head(3).sum()) / total * 100, 2)
    if len(prof.numeric) >= 2 and len(df) >= 5:
        a, b = pd.to_numeric(df[prof.numeric[0]], errors="coerce"), pd.to_numeric(df[prof.numeric[1]], errors="coerce")
        corr = a.corr(b)
        if pd.notna(corr):
            facts["correlation"] = {"x": prof.numeric[0], "y": prof.numeric[1], "pearson_r": round(float(corr), 3)}
    return facts


def rule_based_insights(question: str, df: pd.DataFrame, facts: dict) -> Insights:
    """Template insights built strictly from computed facts (used without an LLM)."""
    if df.empty:
        return Insights("The query returned no rows, so there is insufficient data to draw conclusions.",
                        caveats=["Try broadening filters or checking the time period."], facts=facts)
    if "measure" not in facts:
        return Insights(f"The query returned {facts['row_count']} row(s) without a numeric measure to analyse.", facts=facts)
    m = facts["measure"]
    if "single_value" in facts:
        sv = ", ".join(f"{k} = {_fmt(v)}" for k, v in facts["single_value"].items())
        return Insights(f"The result is a single value: {sv}.",
                        caveats=["A single figure has no breakdown; ask a follow-up to group it (e.g. by state or month)."], facts=facts)
    ins = Insights(main_finding="", facts=facts)
    if "trend" in facts:
        t = facts["trend"]
        change = f"{t['pct_change_first_to_last']:+.1f}%" if t["pct_change_first_to_last"] is not None else "n/a"
        ins.main_finding = f"{m} moved from {_fmt(t['first_value'])} in {t['first_period']} to {_fmt(t['last_value'])} in {t['last_period']} ({change})."
        ins.trends.append(f"The peak was {_fmt(t['peak_value'])} in {t['peak_period']} across {t['periods']} periods.")
        ins.caveats.append("First and last periods may be partial months in the source data; compare complete periods.")
    elif "top" in facts:
        top = facts["top"]
        ins.main_finding = f"'{top['label']}' has the highest {m} ({_fmt(top['value'])}) among the {facts['row_count']} results shown."
        if top.get("share_of_displayed_total_pct") is not None:
            ins.patterns.append(f"It accounts for {top['share_of_displayed_total_pct']:.1f}% of the displayed total.")
        if "runner_up" in facts and facts["runner_up"].get("top_to_runner_up_ratio"):
            r = facts["runner_up"]
            ins.comparisons.append(f"It is {r['top_to_runner_up_ratio']:.2f}x the second-ranked '{r['label']}' ({_fmt(r['value'])}).")
        if "top3_share_of_displayed_total_pct" in facts:
            ins.patterns.append(f"The top three account for {facts['top3_share_of_displayed_total_pct']:.1f}% of the displayed total.")
        b = facts["bottom"]
        ins.comparisons.append(f"The lowest displayed value is '{b['label']}' with {_fmt(b['value'])}.")
    else:
        s = facts["measure_stats"]
        ins.main_finding = f"{m} ranges from {_fmt(s['min'])} to {_fmt(s['max'])} (mean {_fmt(s['mean'])}) over {facts['row_count']} rows."
    if "correlation" in facts:
        c = facts["correlation"]
        ins.patterns.append(f"{c['x']} and {c['y']} have a Pearson correlation of {c['pearson_r']}; this is an association, not proof of cause.")
    if facts["row_count"] < 3:
        ins.caveats.append("Very few rows were returned, so patterns may not be meaningful.")
    return ins


class InsightGenerator:
    def __init__(self, llm: LLMProvider | None, max_rows: int = 50):
        self.llm = llm
        self.max_rows = max_rows

    def generate(self, question: str, sql: str, df: pd.DataFrame, truncated: bool = False) -> Insights:
        facts = compute_result_facts(df)
        if df.empty or self.llm is None or not self.llm.is_available()[0]:
            ins = rule_based_insights(question, df, facts)
            if truncated:
                ins.caveats.append("Results were truncated to the row limit; totals reflect displayed rows only.")
            return ins
        sample = df.head(self.max_rows).to_dict(orient="records")
        prompt = (
            f"Question: {question}\n\nSQL that produced the result:\n{sql}\n\n"
            f"Verified facts (computed from the full result):\n{json.dumps(facts, default=str, indent=2)}\n\n"
            f"Result rows (first {min(len(df), self.max_rows)} of {len(df)}{', truncated at row limit' if truncated else ''}):\n"
            f"{json.dumps(sample, default=str)}\n\n"
            "Write the insights. Leave a list empty when it does not apply (e.g. no time column -> no trends)."
        )
        try:
            data = self.llm.generate_json(INSIGHT_SYSTEM, prompt, INSIGHT_SCHEMA, purpose="insights", max_tokens=4000)
            return Insights(
                main_finding=str(data.get("main_finding", "")).strip() or rule_based_insights(question, df, facts).main_finding,
                patterns=list(data.get("patterns", [])), comparisons=list(data.get("comparisons", [])),
                trends=list(data.get("trends", [])), business_implications=list(data.get("business_implications", [])),
                caveats=list(data.get("caveats", [])), source="llm", facts=facts,
            )
        except LLMError:
            ins = rule_based_insights(question, df, facts)
            ins.caveats.append("AI narrative unavailable; showing rule-based insights.")
            return ins

    def explain_row(self, question: str, df: pd.DataFrame, row_index: int, previous_question: str) -> str:
        """Answer 'explain the second result' using only that row and its context."""
        if df.empty or row_index >= len(df) or row_index < 0:
            return "That row does not exist in the previous result."
        row = df.iloc[row_index].to_dict()
        facts = compute_result_facts(df)
        if self.llm is None or not self.llm.is_available()[0]:
            parts = ", ".join(f"{k} = {_fmt(v)}" for k, v in row.items())
            rank = f"Row {row_index + 1} of {len(df)}"
            return f"{rank} of the previous result ('{previous_question}'): {parts}."
        prompt = (
            f"Previous question: {previous_question}\nUser now asks: {question}\n"
            f"Row {row_index + 1} of {len(df)}: {json.dumps(row, default=str)}\n"
            f"Facts about the whole result: {json.dumps(facts, default=str)}\n"
            "Explain this row in 2-4 sentences using only these numbers."
        )
        try:
            return self.llm.generate_text(INSIGHT_SYSTEM.replace("Respond with JSON matching the schema.", "Respond in plain text."),
                                          prompt, purpose="explain_row", max_tokens=2000)
        except LLMError as exc:
            return f"Could not generate an explanation: {exc}"
