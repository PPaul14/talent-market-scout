"""Chat model factory with structured output and provider fallback."""

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from pydantic import BaseModel

from scout.config import get_settings


def get_chat_model(provider: str) -> BaseChatModel:
    """Return a chat model for "gemini" or "groq"; raise ValueError if not configured."""
    settings = get_settings()
    if provider == "gemini":
        missing = [n for n, v in (("GOOGLE_API_KEY", settings.google_api_key), ("GEMINI_MODEL", settings.gemini_model)) if not v]
        if missing:
            raise ValueError(f"Provider 'gemini' is not configured: set {', '.join(missing)} in .env.")
        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.google_api_key,
            temperature=0,
            max_retries=2,
        )
    if provider == "groq":
        missing = [n for n, v in (("GROQ_API_KEY", settings.groq_api_key), ("GROQ_MODEL", settings.groq_model)) if not v]
        if missing:
            raise ValueError(f"Provider 'groq' is not configured: set {', '.join(missing)} in .env.")
        return ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=0,
            max_retries=2,
        )
    raise ValueError(f"Unknown LLM provider: {provider!r}. Use 'gemini' or 'groq'.")


def structured_llm(schema: type[BaseModel]) -> Runnable:
    """Return a runnable that outputs `schema`, retrying the primary provider and falling back to the other."""
    settings = get_settings()
    primary = get_chat_model(settings.llm_provider).with_structured_output(schema).with_retry(stop_after_attempt=2)
    other = "groq" if settings.llm_provider == "gemini" else "gemini"
    try:
        fallback = get_chat_model(other)
    except ValueError:
        return primary
    return primary.with_fallbacks([fallback.with_structured_output(schema)])
