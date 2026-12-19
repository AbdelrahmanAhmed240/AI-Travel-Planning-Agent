"""Groq Cloud LLM factory and LangSmith environmnet"""
import os
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_groq import ChatGroq
from infra.config import Settings,get_settings

# observability
def configure_langsmith(settings: Settings | None = None) -> bool:
    """Export LangSmith env vars so LangChain/LangGraph auto-trace every run.

    Returns True when tracing is enabled with an API key, False otherwise.
    """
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
    """Create a configured ChatGroq client for tool calling and supervision."""
    cfg = settings or get_settings()
    if not cfg.groq_api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Set it in .env, Colab Secrets, or HF Space Secrets."
        )

    configure_langsmith(cfg)
    return ChatGroq(
        api_key=cfg.groq_api_key,
        model=cfg.groq_model,
        temperature=cfg.groq_temperature,
        max_retries=cfg.groq_max_retries,
        timeout=cfg.groq_timeout,
    )