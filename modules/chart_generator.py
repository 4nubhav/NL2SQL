"""
Stage G – Automatic visualisation with Plotly.

``recommend_chart`` profiles the result columns (temporal / numeric / categorical) and
combines that with the question wording and the LLM's suggestion to choose a chart:

* time column + numeric          -> line (area if "cumulative"/"volume")
* category + numeric, share words -> donut/pie (only for <= 8 categories)
* category + numeric, many/long   -> horizontal bar
* category + numeric              -> bar
* two numerics                    -> scatter
* one numeric column, many rows   -> histogram
* single value                    -> KPI metric (no chart)

``build_chart`` renders any supported chart type, so the user can switch manually.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

SUPPORTED_CHARTS = ["bar", "horizontal_bar", "line", "area", "pie", "donut", "scatter", "histogram"]
CHART_LABELS = {
    "bar": "Bar chart", "horizontal_bar": "Horizontal bar chart", "line": "Line chart", "area": "Area chart",
    "pie": "Pie chart", "donut": "Donut chart", "scatter": "Scatter plot", "histogram": "Histogram",
}
PALETTE = ["#6C8CFF", "#38D9A9", "#FFB547", "#FF6B8B", "#A78BFA", "#4CC9F0", "#F9844A", "#90BE6D", "#F94144", "#577590"]

_TIME_NAME = re.compile(r"(month|date|day|year|week|quarter|period|time|timestamp|hour)", re.I)
_TIME_VALUE = re.compile(r"^\d{4}(-\d{2}(-\d{2}( \d{2}:\d{2}(:\d{2})?)?)?)?$")


@dataclass
class ColumnProfile:
    temporal: list[str]
    numeric: list[str]
    categorical: list[str]


def profile_columns(df: pd.DataFrame) -> ColumnProfile:
    temporal, numeric, categorical = [], [], []
    for col in df.columns:
        series = df[col].dropna()
        if series.empty:
            categorical.append(col)
            continue
        sample = series.astype(str).head(20)
        if _TIME_NAME.search(str(col)) and sample.str.match(_TIME_VALUE).all():
            temporal.append(col)
        elif pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            # Small-integer "code" columns named like a dimension (e.g. installments, score) act as categories
            # only when they are the first column and there is another numeric measure.
            numeric.append(col)
        else:
            converted = pd.to_numeric(series, errors="coerce")
            if converted.notna().all():
                numeric.append(col)
            else:
                categorical.append(col)
    # If everything is numeric and the first column looks like a discrete key, treat it as the dimension.
    if not categorical and not temporal and len(numeric) >= 2:
        first = numeric[0]
        s = pd.to_numeric(df[first], errors="coerce")
        if s.dropna().apply(float.is_integer).all() and s.nunique() <= 40 and re.search(r"(installment|score|month|hour|weekday|count_of|bucket|number)", str(first), re.I):
            numeric.remove(first)
            categorical.insert(0, first)
    return ColumnProfile(temporal, numeric, categorical)


def recommend_chart(df: pd.DataFrame, question: str = "", llm_suggestion: str | None = None) -> str:
    """Return a chart type, 'metric' for a single value, or 'table' when no chart fits."""
    if df is None or df.empty:
        return "table"
    prof = profile_columns(df)
    q = (question or "").lower()
    if len(df) == 1 and len(prof.numeric) >= 1 and len(df.columns) <= 3 and not prof.temporal:
        return "metric"
    if not prof.numeric:
        return "table"
    if prof.temporal:
        if re.search(r"\b(cumulative|volume|area)\b", q):
            return "area"
        return "line"
    if prof.categorical:
        n = len(df)
        share_words = re.search(r"\b(distribution|share|proportion|percentage of|breakdown|split|composition|pie|donut)\b", q)
        if llm_suggestion in ("pie", "donut") and n <= 8:
            return llm_suggestion
        if share_words and n <= 8 and (df[prof.numeric[0]].dropna() >= 0).all():
            return "donut"
        if re.search(r"\bdistribution\b", q) and n > 8:
            return "bar"
        max_label = df[prof.categorical[0]].astype(str).str.len().max()
        if n > 12 or max_label > 18 or re.search(r"\b(compare|top \d+|sellers?|products?|categor)", q):
            return "horizontal_bar"
        return "bar"
    if len(prof.numeric) >= 2:
        return "scatter"
    if len(prof.numeric) == 1 and len(df) > 1:
        return "histogram"
    return "table"


def _apply_theme(fig: go.Figure, title: str | None) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title or "", x=0.01, font=dict(size=16)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#E6E9F2"),
        margin=dict(l=10, r=10, t=50 if title else 20, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        colorway=PALETTE,
        hoverlabel=dict(bgcolor="#1B2033"),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.06)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.06)", zeroline=False)
    return fig


def choose_axes(df: pd.DataFrame, chart_type: str) -> tuple[str | None, str | None]:
    prof = profile_columns(df)
    dims = prof.temporal + prof.categorical
    x = dims[0] if dims else None
    y = prof.numeric[0] if prof.numeric else None
    if chart_type == "scatter":
        nums = prof.numeric
        return (nums[0], nums[1]) if len(nums) >= 2 else (x, y)
    if chart_type == "histogram":
        return (prof.numeric[0] if prof.numeric else None), None
    return x, y


def build_chart(df: pd.DataFrame, chart_type: str, title: str | None = None, x: str | None = None, y: str | None = None) -> go.Figure | None:
    """Build a Plotly figure; returns None when the data cannot be drawn as this chart."""
    if df is None or df.empty or chart_type not in SUPPORTED_CHARTS:
        return None
    auto_x, auto_y = choose_axes(df, chart_type)
    x = x or auto_x
    y = y or auto_y
    data = df.copy()
    try:
        if chart_type == "histogram":
            if x is None:
                return None
            fig = px.histogram(data, x=x, nbins=min(50, max(5, data[x].nunique())))
        elif chart_type == "scatter":
            if x is None or y is None:
                return None
            fig = px.scatter(data, x=x, y=y, hover_data=list(data.columns), opacity=0.8)
        else:
            if x is None or y is None:
                return None
            data[x] = data[x].astype(str)
            other_numeric = [c for c in profile_columns(df).numeric if c not in (x, y)]
            if chart_type == "bar":
                fig = px.bar(data, x=x, y=y, text_auto=".3s", hover_data=other_numeric or None)
            elif chart_type == "horizontal_bar":
                ordered = data.iloc[::-1]  # keep the SQL ranking order top-to-bottom
                fig = px.bar(ordered, x=y, y=x, orientation="h", text_auto=".3s", hover_data=other_numeric or None)
                fig.update_layout(height=max(380, 28 * len(data) + 80))
            elif chart_type in ("line", "area"):
                series = [c for c in profile_columns(df).numeric if c != x]
                ys = series if 1 < len(series) <= 4 and all(_same_scale(df, series)) else [y]
                func = px.line if chart_type == "line" else px.area
                fig = func(data, x=x, y=ys, markers=chart_type == "line" and len(data) <= 40)
            elif chart_type in ("pie", "donut"):
                if (pd.to_numeric(data[y], errors="coerce") < 0).any():
                    return None
                fig = px.pie(data, names=x, values=y, hole=0.5 if chart_type == "donut" else 0.0)
                fig.update_traces(textposition="inside", textinfo="percent+label")
            else:
                return None
            if chart_type in ("bar", "horizontal_bar"):
                fig.update_traces(marker_color=PALETTE[0], textposition="outside", cliponaxis=False)
    except (ValueError, TypeError, KeyError):
        return None
    return _apply_theme(fig, title)


def _same_scale(df: pd.DataFrame, cols: list[str]) -> list[bool]:
    """True when series are within one order of magnitude, so they share an axis sensibly."""
    maxima = [abs(pd.to_numeric(df[c], errors="coerce")).max() or 0 for c in cols]
    top = max(maxima) if maxima else 0
    return [top == 0 or (m / top) >= 0.1 for m in maxima]


def available_charts(df: pd.DataFrame) -> list[str]:
    """Chart types that can be drawn for this result (for the manual selector)."""
    if df is None or df.empty:
        return []
    prof = profile_columns(df)
    charts = []
    for c in SUPPORTED_CHARTS:
        if c == "scatter" and len(prof.numeric) < 2:
            continue
        if c in ("line", "area") and not (prof.temporal or prof.categorical):
            continue
        if build_chart(df, c) is not None:
            charts.append(c)
    return charts
