"""Application settings loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SECRET_FIELDS: frozenset[str] = frozenset(
    {
        "google_api_key",
        "groq_api_key",
        "adzuna_app_id",
        "adzuna_app_key",
    }
)
# Secret dicts: print only their keys (country codes), never their values.
SECRET_DICT_FIELDS: frozenset[str] = frozenset({"jooble_keys"})


class Settings(BaseSettings):
    """Typed settings for the scout app."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    llm_provider: Literal["gemini", "groq"] = "gemini"

    google_api_key: str | None = None
    gemini_model: str | None = None

    groq_api_key: str | None = None
    groq_model: str | None = None

    adzuna_app_id: str | None = None
    adzuna_app_key: str | None = None
    adzuna_country: str = "in"
    adzuna_enabled: bool = True

    jooble_keys: dict[str, str] = {}

    min_postings: int = 25
    max_fetch_retries: int = 2
    batch_size: int = 40
    max_clarify_rounds: int = 2
    max_searches_per_attempt: int = 3

    cache_ttl_hours: int = 24


@lru_cache
def get_settings() -> Settings:
    """Return the cached Settings instance."""
    return Settings()


if __name__ == "__main__":
    settings = get_settings()
    for name, value in settings.model_dump().items():
        if name in SECRET_FIELDS:
            shown = "set" if value else "MISSING"
        elif name in SECRET_DICT_FIELDS:
            shown = ", ".join(sorted(value)) if value else "MISSING"
        else:
            shown = value
        print(f"{name.upper()}: {shown}")
