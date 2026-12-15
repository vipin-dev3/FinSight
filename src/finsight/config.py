"""Application settings loaded from environment variables and an optional .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration. Field names map to upper-case env vars (e.g. GROQ_API_KEY)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- LLM providers (Milestone 0) ---
    groq_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None

    groq_model: str = "groq/llama-3.3-70b-versatile"
    gemini_model: str = "gemini/gemini-2.5-flash"
    ollama_model: str = "ollama/qwen2.5:3b"
    ollama_base_url: str = "http://localhost:11434"

    llm_timeout_s: float = Field(default=30.0, gt=0)
    llm_max_retries: int = Field(default=3, ge=1, le=8)

    # --- Ingestion (Milestone 1) ---
    #: SEC requires a descriptive User-Agent such as "Jane Doe jane@example.com".
    sec_user_agent: str = ""
    data_dir: Path = Path("data")
    embedding_model: str = "BAAI/bge-small-en-v1.5"


@lru_cache
def get_settings() -> Settings:
    """Return the cached application settings."""
    return Settings()
