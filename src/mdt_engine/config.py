"""Configuration management for the MDT Debate Engine."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: Literal["gemini", "ollama"] = "gemini"

    gemini_api_key: SecretStr = SecretStr("")
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    gemini_model: str = "gemini-2.5-flash"

    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "llama3.1:8b"

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    chroma_persist_dir: Path = Path("data/chroma_db")
    chroma_collection_name: str = "medical_knowledge_base"

    default_contentiousness: int = Field(default=90, ge=0, le=100)

    max_concurrent_llm_calls: int = Field(default=3, ge=1)
    llm_max_attempts: int = Field(default=8, ge=1)
    llm_retry_initial_seconds: float = Field(default=1.5, ge=0.0)
    llm_retry_max_seconds: float = Field(default=30.0, ge=0.0)

    langfuse_public_key: str = ""
    langfuse_secret_key: SecretStr = SecretStr("")

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    settings = Settings()
    logger.debug("Loaded settings for provider=%s", settings.llm_provider)
    return settings


def configure_logging(level: str | None = None) -> None:
    """Configure root logging for the application."""
    resolved_level = (level or get_settings().log_level).upper()
    logging.basicConfig(
        level=getattr(logging, resolved_level, logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
