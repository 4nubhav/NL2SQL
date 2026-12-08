"""
Central configuration for the Intelligent NL2SQL Analytics Assistant.

All values can be overridden through environment variables (or a `.env` file).
No secrets are stored in source code: the API key is read from the environment only.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    try:
        return max(minimum, int(os.getenv(name, default)))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float, minimum: float = 0.1) -> float:
    try:
        return max(minimum, float(os.getenv(name, default)))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    # --- Paths -------------------------------------------------------------
    project_root: Path = PROJECT_ROOT
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    database_path: Path = Path(os.getenv("DATABASE_PATH", str(PROJECT_ROOT / "data" / "database" / "olist.db")))
    benchmark_path: Path = PROJECT_ROOT / "evaluation" / "benchmark_questions.json"
    evaluation_results_path: Path = PROJECT_ROOT / "evaluation" / "evaluation_results.json"
    style_path: Path = PROJECT_ROOT / "assets" / "style.css"

    # --- LLM ---------------------------------------------------------------
    llm_provider: str = os.getenv("LLM_PROVIDER", "anthropic").strip().lower()
    llm_model: str = os.getenv("LLM_MODEL", "claude-opus-5-5").strip()
    # Opus 5.5 thinking is always on; depth is controlled by effort (low|medium|high|xhigh|max).
    llm_effort: str = os.getenv("LLM_EFFORT", "medium").strip().lower()
    llm_max_tokens: int = _env_int("LLM_MAX_TOKENS", 16000, minimum=1024)
    llm_timeout_seconds: float = _env_float("LLM_TIMEOUT_SECONDS", 120.0)
    # Server-side refusal fallback (Anthropic beta). Disable if your account/platform rejects it.
    llm_enable_fallbacks: bool = _env_bool("LLM_ENABLE_FALLBACKS", True)

    # --- Query safety --------------------------------------------------------
    max_result_rows: int = _env_int("MAX_RESULT_ROWS", 1000)
    query_timeout_seconds: float = _env_float("QUERY_TIMEOUT_SECONDS", 15.0)
    max_correction_attempts: int = min(2, _env_int("MAX_CORRECTION_ATTEMPTS", 2, minimum=0))
    max_sql_length: int = _env_int("MAX_SQL_LENGTH", 10000)

    # --- NLP / retrieval -----------------------------------------------------
    use_semantic_retrieval: bool = _env_bool("USE_SEMANTIC_RETRIEVAL", False)
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    few_shot_k: int = _env_int("FEW_SHOT_K", 3)
    max_insight_rows: int = _env_int("MAX_INSIGHT_ROWS", 50)

    # --- Conversation ---------------------------------------------------------
    max_history_turns: int = _env_int("MAX_HISTORY_TURNS", 10)

    allowed_effort_levels: tuple = field(default=("low", "medium", "high", "xhigh", "max"))

    @property
    def api_key_configured(self) -> bool:
        return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))


settings = Settings()
