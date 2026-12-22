"""Application settings for the AI Travel Discovery Assistant loaded from .env."""
from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]

class Settings(BaseSettings):
    """Central configuration for Groq (primary), Gemini (fallback), search APIs, LangSmith, and runtime."""
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Groq Cloud LLM (Primary)
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    groq_temperature: float = 0.0
    groq_max_retries: int = 2
    groq_timeout: int = 20

    # Google Gemini Developer API (Automatic Fallback - Google AI Studio free tier)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_temperature: float | None = None
    gemini_timeout: int = 10

    # External Search & Places APIs (optional; fall back to free providers)
    tavily_api_key: str = ""
    geoapify_api_key: str = ""

    # LangSmith Observability
    langsmith_tracing: bool = False
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    langsmith_api_key: str = ""
    langsmith_project: str = "ai-travel-discovery-assistant"

    # Runtime
    max_agent_steps: int = 16
    sample_cases_path: Path = PROJECT_ROOT / "data" / "sample_cases.json"

@lru_cache
def get_settings() -> Settings:
    """Return cached application settings loaded from .env."""
    return Settings()