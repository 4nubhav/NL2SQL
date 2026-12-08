"""
Pluggable LLM provider layer.

The rest of the application depends only on the abstract ``LLMProvider`` interface:

    generate_json(system, prompt, schema) -> dict   # structured output
    generate_text(system, prompt) -> str

``AnthropicProvider`` implements it with the official Anthropic Python SDK and the
Claude Messages API (structured JSON output via ``output_config.format``). Another
vendor can be added by subclassing ``LLMProvider`` and registering it in
``PROVIDERS`` – no other module needs to change.
"""

from __future__ import annotations

import json
import logging
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Any failure while calling the language model (network, auth, refusal, bad output)."""


class LLMNotConfiguredError(LLMError):
    """Raised when no API key / credentials are available."""


@dataclass
class LLMCallStats:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    last_latency_s: float = 0.0
    history: list[dict] = field(default_factory=list)

    def record(self, purpose: str, latency: float, usage) -> None:
        self.calls += 1
        self.last_latency_s = latency
        in_t = getattr(usage, "input_tokens", 0) or 0
        out_t = getattr(usage, "output_tokens", 0) or 0
        self.input_tokens += in_t
        self.output_tokens += out_t
        self.history.append({"purpose": purpose, "latency_s": round(latency, 2), "input_tokens": in_t, "output_tokens": out_t})


class LLMProvider(ABC):
    name: str = "base"

    def __init__(self) -> None:
        self.stats = LLMCallStats()

    @property
    @abstractmethod
    def model(self) -> str: ...

    @abstractmethod
    def is_available(self) -> tuple[bool, str]:
        """(available, human-readable status)."""

    @abstractmethod
    def generate_json(self, system: str, prompt: str, schema: dict, purpose: str = "json", max_tokens: int | None = None) -> dict:
        """Return a dict matching ``schema`` (JSON Schema)."""

    @abstractmethod
    def generate_text(self, system: str, prompt: str, purpose: str = "text", max_tokens: int | None = None) -> str: ...


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, model: str, effort: str = "medium", max_tokens: int = 16000, timeout: float = 120.0,
                 enable_fallbacks: bool = True, api_key: str | None = None):
        super().__init__()
        self._model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.enable_fallbacks = enable_fallbacks
        self._api_key = api_key
        self._client = None
        self._import_error: str | None = None
        try:
            import anthropic  # noqa: F401
        except ImportError as exc:  # pragma: no cover - dependency is in requirements.txt
            self._import_error = str(exc)

    @property
    def model(self) -> str:
        return self._model

    def is_available(self) -> tuple[bool, str]:
        if self._import_error:
            return False, f"anthropic package not installed ({self._import_error})"
        if not (self._api_key or os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")):
            return False, "ANTHROPIC_API_KEY is not set (add it to .env)"
        return True, f"Claude ({self._model}) ready"

    def _get_client(self):
        ok, msg = self.is_available()
        if not ok:
            raise LLMNotConfiguredError(msg)
        if self._client is None:
            import anthropic

            kwargs = {"timeout": self.timeout, "max_retries": 2}
            if self._api_key:
                kwargs["api_key"] = self._api_key
            self._client = anthropic.Anthropic(**kwargs)
        return self._client

    def _create(self, purpose: str, system: str, prompt: str, max_tokens: int | None, output_format: dict | None):
        import anthropic

        client = self._get_client()
        params = {
            "model": self._model,
            "max_tokens": max_tokens or self.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "output_config": {"effort": self.effort},
        }
        if output_format is not None:
            params["output_config"]["format"] = output_format

        start = time.perf_counter()
        try:
            if self.enable_fallbacks:
                try:
                    # Server-side refusal fallback: the API re-runs a declined request on a fallback model.
                    response = client.beta.messages.create(
                        **params, betas=["server-side-fallback-2026-07-01"], fallbacks="default"
                    )
                except anthropic.BadRequestError as exc:
                    if "fallback" not in str(exc).lower():
                        raise
                    logger.warning("Fallbacks rejected by the API; retrying without them.")
                    self.enable_fallbacks = False
                    response = client.messages.create(**params)
            else:
                response = client.messages.create(**params)
        except anthropic.AuthenticationError as exc:
            raise LLMError("Claude API authentication failed. Check ANTHROPIC_API_KEY.") from exc
        except anthropic.PermissionDeniedError as exc:
            raise LLMError("The API key does not have permission to use this model.") from exc
        except anthropic.NotFoundError as exc:
            raise LLMError(f"Model '{self._model}' was not found. Check LLM_MODEL in .env.") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("Claude API rate limit reached. Please wait a moment and try again.") from exc
        except anthropic.BadRequestError as exc:
            raise LLMError(f"Claude API rejected the request: {getattr(exc, 'message', exc)}") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Claude API error ({exc.status_code}). Please retry.") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("Could not reach the Claude API. Check your internet connection.") from exc

        self.stats.record(purpose, time.perf_counter() - start, getattr(response, "usage", None))
        if response.stop_reason == "refusal":
            raise LLMError("The model declined to answer this request.")
        if response.stop_reason == "max_tokens":
            raise LLMError("The model response was cut off (max_tokens reached).")
        text = "".join(b.text for b in response.content if getattr(b, "type", None) == "text")
        if not text.strip():
            raise LLMError("The model returned an empty response.")
        return text

    def generate_json(self, system: str, prompt: str, schema: dict, purpose: str = "json", max_tokens: int | None = None) -> dict:
        text = self._create(purpose, system, prompt, max_tokens, {"type": "json_schema", "schema": schema})
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMError(f"The model returned invalid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise LLMError("The model returned JSON that is not an object.")
        return data

    def generate_text(self, system: str, prompt: str, purpose: str = "text", max_tokens: int | None = None) -> str:
        return self._create(purpose, system, prompt, max_tokens, None).strip()


class OllamaProvider(LLMProvider):
    """Local LLM provider using Ollama's HTTP API."""

    name = "ollama"

    def __init__(
        self,
        model: str = "qwen2.5:7b",
        base_url: str | None = None,
        timeout: float = 180.0,
        max_tokens: int = 4000,
    ):
        super().__init__()
        self._model = model
        self.base_url = (
            base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        ).rstrip("/")
        self.timeout = timeout
        self.max_tokens = max_tokens

    @property
    def model(self) -> str:
        return self._model

    def is_available(self) -> tuple[bool, str]:
        import urllib.request
        import urllib.error

        try:
            req = urllib.request.Request(f"{self.base_url}/api/tags")
            with urllib.request.urlopen(req, timeout=5) as response:
                data = json.loads(response.read().decode("utf-8"))

            models = [
                item.get("name", "")
                for item in data.get("models", [])
            ]

            if self._model not in models:
                return False, (
                    f"Model {self._model} is not downloaded. "
                    f"Run: ollama pull {self._model}"
                )

            return True, f"Ollama ({self._model}) ready"

        except Exception as exc:
            return False, (
                "Ollama is not running. Start Ollama on your PC. "
                f"Details: {exc}"
            )

    def _chat(
        self,
        system: str,
        prompt: str,
        purpose: str,
        schema: dict | None = None,
        max_tokens: int | None = None,
    ) -> str:
        import urllib.request
        import urllib.error

        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {
                "num_predict": max_tokens or self.max_tokens,
                "temperature": 0.1,
            },
        }

        if schema is not None:
            payload["format"] = schema

        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        start = time.perf_counter()

        try:
            with urllib.request.urlopen(
                request, timeout=self.timeout
            ) as response:
                result = json.loads(response.read().decode("utf-8"))

        except urllib.error.URLError as exc:
            raise LLMError(
                f"Could not connect to Ollama: {exc}"
            ) from exc
        except TimeoutError as exc:
            raise LLMError("Ollama request timed out.") from exc
        except Exception as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc

        elapsed = time.perf_counter() - start
        usage = type(
            "Usage",
            (),
            {
                "input_tokens": result.get("prompt_eval_count", 0),
                "output_tokens": result.get("eval_count", 0),
            },
        )()

        self.stats.record(purpose, elapsed, usage)

        text = result.get("message", {}).get("content", "")

        if not text.strip():
            raise LLMError("Ollama returned an empty response.")

        return text.strip()

    def generate_json(
        self,
        system: str,
        prompt: str,
        schema: dict,
        purpose: str = "json",
        max_tokens: int | None = None,
    ) -> dict:
        text = self._chat(
            system, prompt, purpose, schema, max_tokens
        )

        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMError(
                f"Ollama returned invalid JSON: {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise LLMError("Ollama JSON output must be an object.")

        return data

    def generate_text(
        self,
        system: str,
        prompt: str,
        purpose: str = "text",
        max_tokens: int | None = None,
    ) -> str:
        return self._chat(
            system, prompt, purpose, None, max_tokens
        )


PROVIDERS: dict[str, type[LLMProvider]] = {
    "anthropic": AnthropicProvider,
    "ollama": OllamaProvider,
}


def get_provider(settings) -> LLMProvider:
    """Factory: build the configured LLM provider."""

    name = settings.llm_provider.lower()

    if name not in PROVIDERS:
        raise LLMError(
            f"Unknown LLM_PROVIDER '{name}'. "
            f"Available: {', '.join(PROVIDERS)}"
        )

    if name == "ollama":
        return OllamaProvider(
            model=os.getenv("OLLAMA_MODEL") or settings.llm_model,
            base_url=os.getenv("OLLAMA_BASE_URL"),
            timeout=settings.llm_timeout_seconds,
            max_tokens=settings.llm_max_tokens,
        )

    if name == "anthropic":
        effort = (
            settings.llm_effort
            if settings.llm_effort in settings.allowed_effort_levels
            else "medium"
        )
        return AnthropicProvider(
            model=settings.llm_model,
            effort=effort,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout_seconds,
            enable_fallbacks=settings.llm_enable_fallbacks,
        )

    raise LLMError(f"Provider '{name}' is not implemented.")
