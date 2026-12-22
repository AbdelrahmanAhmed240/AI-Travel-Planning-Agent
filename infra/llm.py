"""LLM provider factory (Groq primary, Gemini fallback) and LangSmith setup."""
import inspect
import os
import threading
import time
from typing import Any
import uuid
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_groq import ChatGroq
from pydantic import PrivateAttr
from infra.config import Settings, get_settings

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

def get_gemini_llm(settings: Settings | None = None) -> BaseChatModel:
    """Create the configured Google Gemini chat model (fallback provider)."""
    cfg = settings or get_settings()
    if not cfg.gemini_api_key:
        raise ValueError("GEMINI_API_KEY is missing. Set it in .env or as an environment variable.")

    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as exc:
        raise ImportError(
            "langchain-google-genai is not installed. Run `pip install -r requirements.txt`."
        ) from exc

    configure_langsmith(cfg)
    kwargs: dict[str, Any] = {
        "model": cfg.gemini_model,
        "api_key": cfg.gemini_api_key,
        "timeout": cfg.gemini_timeout,
        "max_retries": 1,
    }
    if cfg.gemini_temperature is not None:
        kwargs["temperature"] = cfg.gemini_temperature
    return ChatGoogleGenerativeAI(**kwargs)

def get_groq_llm(settings: Settings | None = None) -> BaseChatModel:
    """Create the configured Groq chat model (primary provider) using built-in retries."""
    cfg = settings or get_settings()
    if not cfg.groq_api_key:
        raise ValueError("GROQ_API_KEY is missing. Set it in .env or as an environment variable.")

    configure_langsmith(cfg)
    kwargs: dict[str, Any] = {
        "api_key": cfg.groq_api_key,
        "model": cfg.groq_model,
        "temperature": cfg.groq_temperature,
        "max_retries": cfg.groq_max_retries,
        "timeout": cfg.groq_timeout,
    }
    if cfg.groq_model.startswith("openai/gpt-oss"):
        kwargs["reasoning_effort"] = "low"
    return ChatGroq(**kwargs)

def _normalize_ai_message(msg: AIMessage) -> AIMessage:
    """Flatten Gemini text content-block lists into plain strings for final answers."""
    if msg.tool_calls or not isinstance(msg.content, list):
        return msg
    parts = [
        block if isinstance(block, str) else str(block.get("text", ""))
        for block in msg.content
        if isinstance(block, str) or (isinstance(block, dict) and block.get("type") == "text")
    ]
    return msg.model_copy(update={"content": "".join(parts)})

def _agent_label(messages) -> str:
    """Identify the calling graph agent from the leading system prompt."""
    for msg in messages:
        if isinstance(msg, SystemMessage):
            text = str(msg.content)
            for name in ("discovery_supervisor", "places_agent", "food_agent"):
                if f"You are {name}" in text:
                    return name
            break
    return "unknown"

def _empty_metrics() -> dict[str, int | float]:
    return {
        "llm_calls": 0,
        "llm_seconds": 0.0,
        "gemini_calls": 0,
        "gemini_seconds": 0.0,
        "groq_calls": 0,
        "groq_seconds": 0.0,
        "fallback_count": 0,
        "fallback_seconds": 0.0,
        "supervisor_calls": 0,
        "places_agent_calls": 0,
        "food_agent_calls": 0,
    }

class _FallbackChatModel(BaseChatModel):
    """Minimal chat model wrapper that tries Groq first and falls back to Gemini."""

    primary: BaseChatModel
    fallback: BaseChatModel | None = None
    primary_name: str = "Groq"
    fallback_name: str = "Gemini"

    _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)
    _use_fallback: bool = PrivateAttr(default=False)
    _tool_registry: dict[str, tuple[list[Any], Any, dict[str, Any]]] = PrivateAttr(default_factory=dict)
    _metrics: dict[str, int | float] = PrivateAttr(default_factory=_empty_metrics)

    @property
    def _llm_type(self) -> str:
        return "fallback-chat-model"

    def reset_metrics(self) -> None:
        """Reset per-run LLM timing and provider counters."""
        with self._lock:
            self._metrics = _empty_metrics()

    def get_metrics(self) -> dict[str, int | float]:
        """Return a rounded snapshot of per-run LLM timing and provider counters."""
        with self._lock:
            return {
                **self._metrics,
                "llm_seconds": round(float(self._metrics["llm_seconds"]), 2),
                "gemini_seconds": round(float(self._metrics["gemini_seconds"]), 2),
                "groq_seconds": round(float(self._metrics["groq_seconds"]), 2),
                "fallback_seconds": round(float(self._metrics["fallback_seconds"]), 2),
            }

    def _record_call(self, provider: str, elapsed: float, *, is_fallback: bool = False) -> int:
        key = provider.lower()
        with self._lock:
            self._metrics["llm_calls"] += 1
            self._metrics["llm_seconds"] += elapsed
            self._metrics[f"{key}_calls"] += 1
            self._metrics[f"{key}_seconds"] += elapsed
            if is_fallback:
                self._metrics["fallback_count"] += 1
                self._metrics["fallback_seconds"] += elapsed
            return int(self._metrics["llm_calls"])

    def _record_agent_turn(self, label: str) -> None:
        field = {
            "discovery_supervisor": "supervisor_calls",
            "places_agent": "places_agent_calls",
            "food_agent": "food_agent_calls",
        }.get(label)
        if field:
            with self._lock:
                self._metrics[field] += 1

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        """Return a LangGraph-compatible RunnableBinding while preserving raw tools for both providers."""
        raw_tools = list(tools)
        openai_tools = [convert_to_openai_tool(t) for t in raw_tools]
        binding_id = uuid.uuid4().hex
        with self._lock:
            if len(self._tool_registry) >= 64:
                self._tool_registry.pop(next(iter(self._tool_registry)), None)
            self._tool_registry[binding_id] = (raw_tools, tool_choice, dict(kwargs))
        return self.bind(tools=openai_tools, _binding_id=binding_id)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        binding_id = kwargs.pop("_binding_id", None)
        kwargs.pop("tools", None)
        raw_tools, tool_choice, bind_kwargs = None, None, {}
        if binding_id is not None:
            with self._lock:
                entry = self._tool_registry.get(binding_id)
            if entry is not None:
                raw_tools, tool_choice, bind_kwargs = entry

        def _reason(exc: Exception) -> str:
            status = (
                getattr(exc, "status_code", None)
                or getattr(exc, "code", None)
                or getattr(getattr(exc, "response", None), "status_code", None)
            )
            return f"HTTP {status} ({type(exc).__name__})" if status is not None else type(exc).__name__

        label = _agent_label(messages)
        self._record_agent_turn(label)

        def _call(provider: BaseChatModel, provider_name: str) -> ChatResult:
            if raw_tools:
                filtered = dict(bind_kwargs)
                if "parallel_tool_calls" in filtered and "parallel_tool_calls" not in inspect.signature(provider.bind_tools).parameters:
                    filtered.pop("parallel_tool_calls")
                if tool_choice is not None:
                    filtered["tool_choice"] = tool_choice
                runnable = provider.bind_tools(raw_tools, **filtered)
            else:
                runnable = provider
            t0 = time.perf_counter()
            try:
                msg = runnable.invoke(messages, **({"stop": stop} if stop is not None else {}))
            except Exception:
                elapsed = time.perf_counter() - t0
                is_primary_fail = provider_name == self.primary_name and self.fallback is not None
                call_num = self._record_call(provider_name, elapsed, is_fallback=is_primary_fail)
                print(f"[LLM][{provider_name}][{label}] call #{call_num} failed after {elapsed:.2f}s", flush=True)
                raise
            elapsed = time.perf_counter() - t0
            call_num = self._record_call(provider_name, elapsed)
            print(f"[LLM][{provider_name}][{label}] call #{call_num}: {elapsed:.2f}s", flush=True)
            if isinstance(msg, AIMessage):
                msg = _normalize_ai_message(msg)
            return ChatResult(generations=[ChatGeneration(message=msg)])

        with self._lock:
            use_fallback = self._use_fallback
        if use_fallback and self.fallback is not None:
            return _call(self.fallback, self.fallback_name)

        try:
            return _call(self.primary, self.primary_name)
        except Exception as primary_exc:
            primary_reason = _reason(primary_exc)
            if self.fallback is None:
                raise RuntimeError(
                    f"{self.primary_name} failed ({primary_reason}) and no fallback LLM is configured."
                ) from primary_exc

            print(
                f"[LLM] {self.primary_name} failed ({primary_reason}); falling back to {self.fallback_name}...",
                flush=True,
            )
            with self._lock:
                self._use_fallback = True
            try:
                return _call(self.fallback, self.fallback_name)
            except Exception as fallback_exc:
                raise RuntimeError(
                    f"Both LLM providers failed — {self.primary_name}: {primary_reason}; "
                    f"{self.fallback_name}: {_reason(fallback_exc)}"
                ) from fallback_exc

def get_llm(settings: Settings | None = None) -> BaseChatModel:
    """Create the primary LLM (Groq) with automatic fallback to Gemini."""
    cfg = settings or get_settings()
    configure_langsmith(cfg)

    gemini_llm = None
    if cfg.gemini_api_key:
        try:
            gemini_llm = get_gemini_llm(cfg)
        except ImportError:
            if cfg.groq_api_key:
                print(
                    "[LLM][Missing Dependency] `langchain-google-genai` is not installed. "
                    "Run `pip install -r requirements.txt` to enable Gemini fallback. "
                    "Continuing with Groq only.",
                    flush=True,
                )
            else:
                raise

    if cfg.groq_api_key:
        groq_llm = get_groq_llm(cfg)
        return _FallbackChatModel(
            primary=groq_llm,
            fallback=gemini_llm,
            primary_name="Groq",
            fallback_name="Gemini",
        )

    if gemini_llm is not None:
        print("[LLM] GROQ_API_KEY not set; falling back to Gemini.", flush=True)
        return gemini_llm

    raise ValueError(
        "Neither GROQ_API_KEY nor GEMINI_API_KEY is set. "
        "Add GROQ_API_KEY (primary) and optionally GEMINI_API_KEY (fallback) to .env."
    )