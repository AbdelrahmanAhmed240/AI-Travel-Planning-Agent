"""Application settings loaded from .env."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """Central configuration for Groq, search/place APIs, LangSmith, and runtime."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Groq Cloud LLM
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    groq_temperature: float = 0.0
    groq_max_retries: int = 6
    groq_timeout: int = 60

    # External Search & Places APIs (optional; fall back to free providers)
    tavily_api_key: str = ""
    geoapify_api_key: str = ""

    # LangSmith Observability
    langsmith_tracing: bool = False
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    langsmith_api_key: str = ""
    langsmith_project: str = "travel-planner-agent"

    # Runtime
    max_agent_steps: int = 12
    app_env: str = "local"
    policies_path: Path = PROJECT_ROOT / "data" / "policies.json"
    sample_cases_path: Path = PROJECT_ROOT / "data" / "sample_cases.json"


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings loaded from .env."""
    return Settings()