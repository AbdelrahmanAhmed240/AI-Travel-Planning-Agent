"""Groq Cloud LLM factory and LangSmith setup."""
import math
import os
import threading
import time
import groq
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_groq import ChatGroq
from pydantic import PrivateAttr
from infra.config import Settings, get_settings

MAX_RETRY_WAIT_SECONDS = 30

def _is_daily_quota_error(exc: groq.RateLimitError) -> bool:
    """Check whether a 429 error is caused by an exhausted daily quota."""
    message = f"{exc.message} {exc.body or ''}".lower()

    if any(marker in message for marker in (
        "tokens per day",
        "requests per day",
        "(tpd)",
        "(rpd)",
        "per day",
    )):
        return True

    headers = exc.response.headers
    remaining = headers.get("x-ratelimit-remaining-requests", "1")
    reset = (headers.get("x-ratelimit-reset-requests") or "").lower()

    return remaining == "0" and ("h" in reset or "m" in reset)

def _get_retry_wait(exc, attempt: int) -> float:
    """Calculate the retry delay using provider headers or exponential backoff."""
    if isinstance(exc, groq.RateLimitError):
        retry_ms = exc.response.headers.get("retry-after-ms")
        if retry_ms:
            try:
                value = float(retry_ms) / 1000.0
                if math.isfinite(value) and value > 0:
                    return value
            except (TypeError, ValueError):
                pass

        retry_seconds = exc.response.headers.get("retry-after")
        if retry_seconds:
            try:
                value = float(retry_seconds)
                if math.isfinite(value) and value > 0:
                    return value
            except (TypeError, ValueError):
                pass

        return min(2 * (2 ** attempt), 8)

    return min(1 * (2 ** attempt), 4)

class _ReliableChatGroq(ChatGroq):
    """ChatGroq with application-level retries for temporary API failures."""

    app_max_retries: int = 3
    _metrics_lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)
    _llm_calls: int = PrivateAttr(default=0)
    _llm_seconds: float = PrivateAttr(default=0.0)
    _retry_count: int = PrivateAttr(default=0)
    _retry_wait_seconds: float = PrivateAttr(default=0.0)

    def reset_metrics(self) -> None:
        """Reset LLM call and retry metrics for a fresh run."""
        with self._metrics_lock:
            self._llm_calls = 0
            self._llm_seconds = 0.0
            self._retry_count = 0
            self._retry_wait_seconds = 0.0

    def get_metrics(self) -> dict[str, int | float]:
        """Return thread-safe LLM call and retry metrics collected by this client."""
        with self._metrics_lock:
            return {
                "llm_calls": self._llm_calls,
                "llm_seconds": round(self._llm_seconds, 2),
                "retry_count": self._retry_count,
                "retry_wait_seconds": round(self._retry_wait_seconds, 2),
            }

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        max_retries = max(0, self.app_max_retries)
        for attempt in range(max_retries + 1):
            t0 = time.perf_counter()
            try:
                return super()._generate(
                    messages,
                    stop=stop,
                    run_manager=run_manager,
                    **kwargs,
                )

            except groq.RateLimitError as exc:
                if _is_daily_quota_error(exc):
                    print("[Groq] Daily quota exhausted. Not retrying.", flush=True)
                    raise

                error_label = f"HTTP {getattr(exc, 'status_code', 429)} (rate limit)"
                wait = _get_retry_wait(exc, attempt)

            except (
                groq.InternalServerError,
                groq.ConflictError,
                groq.APITimeoutError,
                groq.APIConnectionError,
            ) as exc:
                status = getattr(exc, "status_code", None)
                error_label = f"HTTP {status}" if status is not None else type(exc).__name__
                wait = _get_retry_wait(exc, attempt)

            finally:
                elapsed = time.perf_counter() - t0
                with self._metrics_lock:
                    self._llm_calls += 1
                    self._llm_seconds += elapsed

            if attempt >= max_retries:
                raise

            if wait > MAX_RETRY_WAIT_SECONDS:
                print(f"[Groq] {error_label}: retry delay exceeds limit. Not retrying.", flush=True)
                raise

            with self._metrics_lock:
                self._retry_count += 1

            print(
                f"[Groq] {error_label}. "
                f"Retry {attempt + 1}/{max_retries} in {wait:.1f}s...",
                flush=True,
            )
            sleep_start = time.perf_counter()
            try:
                time.sleep(wait)
            finally:
                waited = time.perf_counter() - sleep_start
                with self._metrics_lock:
                    self._retry_wait_seconds += waited

def configure_langsmith(settings: Settings | None = None) -> bool:
    """Configure LangSmith tracing from application settings."""
    cfg = settings or get_settings()

    if not (cfg.langsmith_tracing and cfg.langsmith_api_key):
        os.environ["LANGSMITH_TRACING"] = "false"
        return False

    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_ENDPOINT"] = cfg.langsmith_endpoint
    os.environ["LANGSMITH_API_KEY"] = cfg.langsmith_api_key
    os.environ["LANGSMITH_PROJECT"] = cfg.langsmith_project
    return True

def get_groq_llm(settings: Settings | None = None) -> BaseChatModel:
    """Create the configured Groq chat model."""
    cfg = settings or get_settings()

    if not cfg.groq_api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Set it in .env or as an environment variable."
        )

    configure_langsmith(cfg)

    kwargs = {
        "api_key": cfg.groq_api_key,
        "model": cfg.groq_model,
        "temperature": cfg.groq_temperature,
        "max_retries": 0,
        "app_max_retries": cfg.groq_max_retries,
        "timeout": cfg.groq_timeout,
    }

    if cfg.groq_model.startswith("openai/gpt-oss"):
        kwargs["reasoning_effort"] = "low"

    return _ReliableChatGroq(**kwargs)