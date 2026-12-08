"""
Conversational memory and follow-up question resolution.

Each completed analysis is stored as a ``Turn`` (question, SQL, tables, columns, result
metadata, chart). For a new question the manager decides what kind of follow-up it is:

* ``chart_change``       – "show the same data as a pie chart": reuse the previous result,
                           only change the visualisation (no new SQL).
* ``explain_row``        – "explain the second result": explain one row of the previous result.
* ``refinement``         – "now show only the top 3", "filter it to 2018", "compare it with
                           2017", "what is the percentage difference?": a new SQL query is
                           generated with the previous question + SQL as context, so the LLM
                           modifies it rather than starting from scratch.
* ``new_question``       – anything self-contained: previous SQL is NOT reused.

The rules are lexical (anaphora such as "it/that/same", ellipsis such as "now only…",
and imperative modifiers such as "filter"/"compare"), which keeps the behaviour explainable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

ORDINALS = {
    "first": 0, "1st": 0, "top": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "fourth": 3, "4th": 3,
    "fifth": 4, "5th": 4, "sixth": 5, "6th": 5, "seventh": 6, "eighth": 7, "ninth": 8, "tenth": 9, "last": -1,
}

CHART_WORDS = {
    "horizontal bar": "horizontal_bar", "bar": "bar", "column": "bar", "line": "line", "area": "area",
    "pie": "pie", "donut": "donut", "doughnut": "donut", "scatter": "scatter", "histogram": "histogram",
}

_CHART_RE = re.compile(
    r"\b(?:as|into|in|to|using|with)\s+(?:a|an)?\s*(horizontal bar|bar|column|line|area|pie|donut|doughnut|scatter|histogram)"
    r"(?:\s+(?:chart|graph|plot))?\b|\b(horizontal bar|bar|column|line|area|pie|donut|doughnut|scatter|histogram)\s+(?:chart|graph|plot)\b"
)
_EXPLAIN_RE = re.compile(
    r"\b(?:explain|tell me (?:more )?about|describe|why is)\s+(?:the\s+)?"
    r"(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|1st|2nd|3rd|4th|5th|6th|last|\d+(?:st|nd|rd|th)?)"
    r"\s*(?:result|row|one|item|entry|record|category|seller|state|city|product|month)?\b"
)
_REFERENCE_RE = re.compile(
    r"\b(it|its|that|those|these|them|same|previous|above|the result|the results|this data|the data|instead)\b"
)
_ELLIPSIS_START = re.compile(
    r"^(now|and|also|but|then|what about|how about|only|just|instead|filter|limit|sort|order|exclude|include|"
    r"break (it|that|this) down|split|group|compare|show only|make it|change|increase|reduce)\b"
)
_NEW_DATA_REQUEST = re.compile(r"\b(how many|which|what is the|what are the|show (the )?(top|monthly|number|distribution))\b")


@dataclass
class Turn:
    question: str
    resolved_question: str
    sql: str
    tables: list[str]
    columns: list[str]
    result_columns: list[str]
    row_count: int
    chart_type: str
    intent: str
    dataframe: pd.DataFrame | None = None
    follow_up_type: str = "new_question"
    interpretation: dict = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%H:%M:%S"))


@dataclass
class FollowUp:
    kind: str  # new_question | refinement | chart_change | explain_row
    chart_type: str | None = None
    row_index: int | None = None
    reason: str = ""


class ConversationManager:
    def __init__(self, max_turns: int = 10):
        self.max_turns = max_turns
        self.turns: list[Turn] = []

    @property
    def last_turn(self) -> Turn | None:
        return self.turns[-1] if self.turns else None

    def add_turn(self, turn: Turn) -> None:
        self.turns.append(turn)
        if len(self.turns) > self.max_turns:
            # keep metadata of old turns but release large DataFrames
            self.turns = self.turns[-self.max_turns:]
        for old in self.turns[:-3]:
            old.dataframe = None

    def clear(self) -> None:
        self.turns.clear()

    def classify(self, question: str) -> FollowUp:
        last = self.last_turn
        if last is None:
            return FollowUp("new_question", reason="no previous analysis")
        q = question.lower().strip()

        chart = _CHART_RE.search(q)
        asks_only_chart = chart and (
            _REFERENCE_RE.search(q) or re.search(r"^(show|display|plot|draw|visuali[sz]e|make|change|switch|use|turn)\b", q)
        ) and not re.search(r"\b(filter|only|top \d+|limit|20\d\d|compare|instead of)\b", q)
        if asks_only_chart:
            word = next(g for g in chart.groups() if g)
            return FollowUp("chart_change", chart_type=CHART_WORDS[word], reason=f"visualisation change requested ('{word}')")

        explain = _EXPLAIN_RE.search(q)
        if explain and last.row_count > 0:
            token = explain.group(1)
            idx = ORDINALS.get(token)
            if idx is None:
                digits = re.match(r"\d+", token)
                idx = int(digits.group(0)) - 1 if digits else 0
            if idx == -1:
                idx = last.row_count - 1
            return FollowUp("explain_row", row_index=idx, reason=f"explanation of result #{idx + 1}")

        has_reference = bool(_REFERENCE_RE.search(q))
        elliptical = bool(_ELLIPSIS_START.search(q))
        short = len(q.split()) <= 6
        if (has_reference or elliptical) and not (len(q.split()) > 12 and _NEW_DATA_REQUEST.search(q) and not has_reference):
            return FollowUp("refinement", reason="refers to the previous analysis (" + ("reference word" if has_reference else "elliptical phrasing") + ")")
        if short and re.search(r"\b(percentage difference|difference|growth|change|ratio|share)\b", q):
            return FollowUp("refinement", reason="asks for a derived measure of the previous result")
        if short and re.search(r"\b(in|for|during)\s+20\d\d\b", q) and not _NEW_DATA_REQUEST.search(q):
            return FollowUp("refinement", reason="adds a time filter to the previous analysis")
        return FollowUp("new_question", reason="self-contained question")

    def context_for_prompt(self, include_rows: int = 3) -> str:
        """Previous-turn metadata for the SQL generation prompt (no full result sets)."""
        last = self.last_turn
        if last is None:
            return ""
        lines = [
            f"Previous question: {last.resolved_question}",
            f"Previous SQL:\n{last.sql}",
            f"Previous tables: {', '.join(last.tables)}",
            f"Previous result columns: {', '.join(last.result_columns)} ({last.row_count} rows)",
        ]
        if last.dataframe is not None and include_rows and not last.dataframe.empty:
            lines.append("First rows of previous result: " + last.dataframe.head(include_rows).to_json(orient="records", default_handler=str))
        if len(self.turns) > 1:
            earlier = "; ".join(t.resolved_question for t in self.turns[-4:-1])
            lines.append(f"Earlier questions in this session: {earlier}")
        return "\n".join(lines)

    def resolved_question(self, question: str, follow_up: FollowUp) -> str:
        """Human-readable resolved form shown in the UI and used for schema retrieval."""
        last = self.last_turn
        if follow_up.kind == "refinement" and last:
            return f"{last.resolved_question} -> {question}"
        return question
