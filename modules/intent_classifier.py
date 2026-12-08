"""
Stage B (part 1) – Analytical intent classification.

A transparent, rule-based classifier: each intent has weighted lexical cue patterns.
Every match contributes its weight; the highest scoring intent becomes the primary
intent, other matched intents are reported as secondary intents. Because the cues
are explicit, the NLP panel can show *why* an intent was chosen – useful for an
academic defence and for debugging.

Supported intents: retrieval, filtering, counting, aggregation, ranking, comparison,
trend_analysis, time_based, multi_table (set later, after schema retrieval).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from modules.nlp_processor import ProcessedQuestion

INTENTS = (
    "retrieval", "filtering", "counting", "aggregation", "ranking",
    "comparison", "trend_analysis", "time_based", "multi_table",
)

# (regex, weight). Patterns run on the lower-cased normalised question.
INTENT_PATTERNS: dict[str, list[tuple[str, float]]] = {
    "trend_analysis": [
        (r"\btrends?\b", 3.0), (r"\bover time\b", 3.0), (r"\bmonthly\b", 2.5), (r"\bweekly\b", 2.5),
        (r"\bdaily\b", 2.0), (r"\byearly\b", 2.0), (r"\b(per|by|each) (month|week|day|quarter|year)\b", 2.5),
        (r"\bgrowth\b", 2.5), (r"\bevolution\b", 2.5), (r"\b(increase|decrease|grow|grew|decline)d?\b", 1.5),
        (r"\bseasonal(ity)?\b", 2.5), (r"\btime series\b", 3.0),
    ],
    "ranking": [
        (r"\btop\b", 3.0), (r"\bbottom\b", 3.0), (r"\bhighest\b", 2.5), (r"\blowest\b", 2.5),
        (r"\bmost\b", 2.0), (r"\bleast\b", 2.0), (r"\bbest\b", 2.0), (r"\bworst\b", 2.0),
        (r"\brank(ing|ed)?\b", 3.0), (r"\blargest\b", 2.0), (r"\bbiggest\b", 2.0), (r"\bsmallest\b", 2.0),
        (r"\blongest\b", 2.0), (r"\bshortest\b", 2.0), (r"\bfastest\b", 2.0), (r"\bslowest\b", 2.0),
        (r"\bleading\b", 1.5), (r"\bfewest\b", 2.0), (r"\bwhich \w+( \w+)? (have|has|had|generate|generates) the\b", 1.5),
    ],
    "comparison": [
        (r"\bcompare[ds]?\b", 3.5), (r"\bcomparison\b", 3.5), (r"\bversus\b", 3.0), (r"\bvs\.?\b", 3.0),
        (r"\bdifference\b", 2.5), (r"\brelationship\b", 3.0), (r"\bcorrelat\w*\b", 3.0),
        (r"\bagainst\b", 1.5), (r"\b(early|on time|on-time) and late\b", 2.5), (r"\bimpact of\b", 2.0),
        (r"\beffect of\b", 2.0), (r"\bhigher or lower\b", 2.0),
    ],
    "counting": [
        (r"\bhow many\b", 3.5), (r"\bnumber of\b", 2.5), (r"\bcount(s|ed)?\b", 3.0), (r"\bhow much\b", 1.0),
    ],
    "aggregation": [
        (r"\btotal\b", 2.5), (r"\bsum\b", 2.5), (r"\baverage\b", 2.5), (r"\bavg\b", 2.5), (r"\bmean\b", 2.5),
        (r"\bmedian\b", 2.5), (r"\bpercent(age)?\b", 2.5), (r"\brate\b", 2.0), (r"\bratio\b", 2.0),
        (r"\bproportion\b", 2.0), (r"\bshare\b", 2.0), (r"\bdistribution\b", 2.5), (r"\bcalculate\b", 2.0),
        (r"\b(revenue|sales)\b", 1.0), (r"\bminimum|maximum\b", 2.0), (r"\b(per|by) \w+", 1.0),
    ],
    "time_based": [
        (r"\b20(1[6-9]|2\d)\b", 2.5), (r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\b", 2.0),
        (r"\b(before|after|since|until|during)\b", 1.5), (r"\bbetween \d{4} and \d{4}\b", 2.5),
        (r"\b(q[1-4]|quarter)\b", 2.0), (r"\blast (month|year|week|quarter)\b", 2.0), (r"\bdate\b", 1.0),
        (r"\b(day of (the )?week|weekday|weekend|hour)\b", 2.0), (r"\b(delivery|delivered|deliver) time\b", 1.0),
    ],
    "filtering": [
        (r"\bwhere\b", 2.0), (r"\bonly\b", 2.0), (r"\bwith(out)? (a |an )?\w+", 0.5), (r"\bfilter(ed)?\b", 3.0),
        (r"\b(more|greater|higher|less|fewer|lower) than\b", 2.5), (r"\b(above|below|over|under|at least|at most)\b", 1.5),
        (r"\b(delivered|canceled|cancelled|shipped|unavailable) orders\b", 2.0), (r"\bin (the )?state of\b", 2.0),
        (r"\bexcluding|excluded|except\b", 2.0), (r"\b(credit card|boleto|voucher|debit card)\b", 1.5),
    ],
    "retrieval": [
        (r"^(show|list|display|give|get|find|what|which|who)\b", 1.0), (r"\bdetails?\b", 1.0), (r"\ball\b", 0.5),
    ],
}

# Tie-break priority (more specific analytical intents first)
PRIORITY = ["comparison", "trend_analysis", "ranking", "counting", "aggregation", "time_based", "filtering", "retrieval"]


@dataclass
class IntentResult:
    primary: str
    secondary: list[str] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)
    cues: dict[str, list[str]] = field(default_factory=dict)
    confidence: float = 0.0

    @property
    def all_intents(self) -> list[str]:
        return [self.primary] + [s for s in self.secondary if s != self.primary]


class IntentClassifier:
    def __init__(self, patterns: dict[str, list[tuple[str, float]]] | None = None):
        self.patterns = {k: [(re.compile(p), w) for p, w in v] for k, v in (patterns or INTENT_PATTERNS).items()}

    def classify(self, question: ProcessedQuestion) -> IntentResult:
        text = question.lower
        scores: dict[str, float] = {}
        cues: dict[str, list[str]] = {}
        for intent, pats in self.patterns.items():
            total = 0.0
            for regex, weight in pats:
                for match in regex.finditer(text):
                    total += weight
                    cues.setdefault(intent, []).append(match.group(0))
            if total:
                scores[intent] = round(total, 2)

        if not scores:
            return IntentResult(primary="retrieval", scores={"retrieval": 1.0}, cues={}, confidence=0.3)

        # "number of X" inside a ranking question ("highest number of customers") is a
        # ranking whose metric is a count, so ranking wins over counting there.
        if "ranking" in scores and "counting" in scores and "how many" not in text:
            scores["counting"] = round(scores["counting"] * 0.5, 2)

        ordered = sorted(scores.items(), key=lambda kv: (-kv[1], PRIORITY.index(kv[0]) if kv[0] in PRIORITY else 99))
        primary = ordered[0][0]
        total = sum(scores.values())
        secondary = [k for k, v in ordered[1:] if v >= 1.0]
        return IntentResult(
            primary=primary,
            secondary=secondary,
            scores=dict(ordered),
            cues=cues,
            confidence=round(ordered[0][1] / total, 2) if total else 0.0,
        )
