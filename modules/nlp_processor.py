"""
Stage A – Natural-language input processing.

Cleans and normalises a user question *without changing its meaning*:
Unicode normalisation, quote/whitespace clean-up, contraction expansion and
number-word conversion ("top five" -> "top 5"). It also produces the token and
stem sequences used by intent classification, entity extraction and schema linking.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "by", "with", "from", "and", "or",
    "is", "are", "was", "were", "be", "been", "do", "does", "did", "what", "which", "who",
    "whom", "how", "me", "my", "i", "we", "our", "us", "you", "your", "it", "its", "this", "that",
    "these", "those", "there", "their", "them", "they", "show", "list", "display", "give", "find",
    "tell", "get", "please", "can", "could", "would", "will", "each", "per", "all", "any", "as",
    "than", "then", "so", "into", "about", "also", "have", "has", "had", "see", "let", "now",
}

CONTRACTIONS = {
    r"\bwhat's\b": "what is", r"\bwho's\b": "who is", r"\bwhere's\b": "where is",
    r"\bhow's\b": "how is", r"\bit's\b": "it is", r"\bthat's\b": "that is",
    r"\bdon't\b": "do not", r"\bdoesn't\b": "does not", r"\bdidn't\b": "did not",
    r"\bisn't\b": "is not", r"\baren't\b": "are not", r"\bweren't\b": "were not",
    r"\bwasn't\b": "was not", r"\bcan't\b": "cannot", r"\bwon't\b": "will not",
    r"\blet's\b": "let us", r"\bi'm\b": "i am", r"\bi'd\b": "i would",
}

NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20,
    "twenty-five": 25, "thirty": 30, "fifty": 50, "hundred": 100,
}

_QUOTE_MAP = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[_'-][a-z0-9]+)*")


def stem(token: str) -> str:
    """Very small suffix stemmer (good enough for schema/keyword matching)."""
    t = token.lower()
    if len(t) <= 3:
        return t
    for suffix, repl in (("ies", "y"), ("sses", "ss"), ("ches", "ch"), ("shes", "sh"), ("xes", "x")):
        if t.endswith(suffix):
            return t[: -len(suffix)] + repl
    if t.endswith("s") and not t.endswith(("ss", "us", "is")):
        return t[:-1]
    return t


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def content_stems(text: str) -> list[str]:
    """Stems of non-stopword tokens, preserving order."""
    return [stem(t) for t in tokenize(text) if t not in STOPWORDS]


@dataclass
class ProcessedQuestion:
    original: str
    normalized: str  # cleaned text, original casing preserved
    lower: str
    tokens: list[str] = field(default_factory=list)
    stems: list[str] = field(default_factory=list)  # content stems (no stopwords)
    numbers: list[float] = field(default_factory=list)
    transformations: list[str] = field(default_factory=list)  # audit trail shown in the NLP panel

    @property
    def stem_set(self) -> set[str]:
        return set(self.stems)

    def has_phrase(self, phrase: str) -> bool:
        return re.search(r"\b" + re.escape(phrase.lower()) + r"\b", self.lower) is not None


class QuestionProcessingError(ValueError):
    pass


def normalize_question(question: str, max_length: int = 1000) -> ProcessedQuestion:
    """Clean a raw question; raises QuestionProcessingError for empty/oversized input."""
    if question is None or not str(question).strip():
        raise QuestionProcessingError("Please enter a question.")
    original = str(question)
    if len(original) > max_length:
        raise QuestionProcessingError(f"The question is too long ({len(original)} characters, max {max_length}).")

    steps: list[str] = []
    text = unicodedata.normalize("NFKC", original).translate(_QUOTE_MAP)
    text = "".join(ch for ch in text if ch.isprintable() or ch in "\n\t")
    collapsed = re.sub(r"\s+", " ", text).strip()
    if collapsed != original:
        steps.append("normalised unicode/whitespace")
    text = collapsed

    def _keep_case(repl: str):
        return lambda m: repl[0].upper() + repl[1:] if m.group(0)[0].isupper() else repl

    for pattern, repl in CONTRACTIONS.items():
        new = re.sub(pattern, _keep_case(repl), text, flags=re.IGNORECASE)
        if new != text:
            steps.append(f"expanded contraction -> '{repl}'")
            text = new

    # Only number words that express a result size are converted ("top five" -> "top 5").
    new = _convert_number_words(text)
    if new != text:
        steps.append("converted number words to digits")
        text = new

    text = re.sub(r"([?!.])\1+", r"\1", text)
    lower = text.lower()
    tokens = tokenize(lower)
    numbers = [float(n) for n in re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", lower)]
    return ProcessedQuestion(
        original=original,
        normalized=text,
        lower=lower,
        tokens=tokens,
        stems=[stem(t) for t in tokens if t not in STOPWORDS],
        numbers=numbers,
        transformations=steps,
    )


_QUANTITY_CONTEXT = re.compile(
    r"\b(top|bottom|first|last|best|worst|highest|lowest|only)\s+(" + "|".join(sorted(NUMBER_WORDS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def _convert_number_words(text: str) -> str:
    """Convert number words that express a result size, e.g. 'top five' -> 'top 5'."""
    return _QUANTITY_CONTEXT.sub(lambda m: f"{m.group(1)} {NUMBER_WORDS[m.group(2).lower()]}", text)
