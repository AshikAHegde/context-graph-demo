"""
Configuration management for the Context Graph application.
"""

import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Neo4jConfig:
    """Neo4j connection configuration."""

    uri: str
    username: str
    password: str
    database: Optional[str] = None

    @classmethod
    def from_env(cls) -> "Neo4jConfig":
        db = os.getenv("NEO4J_DATABASE")
        return cls(
            uri=os.getenv("NEO4J_URI", ""),
            username=os.getenv("NEO4J_USERNAME", "neo4j"),
            password=os.getenv("NEO4J_PASSWORD", ""),
            database=db if db else None,
        )


@dataclass
class GeminiConfig:
    """Google Gemini configuration for LLM agent and text embeddings."""

    api_key: str
    api_keys: list[str] = None  # type: ignore
    chat_model: str = "gemini-2.5-flash"
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768
    timeout_seconds: float = 30.0

    @classmethod
    def from_env(cls) -> "GeminiConfig":
        from .gemini_pool import parse_gemini_api_keys

        keys = parse_gemini_api_keys()
        primary_key = keys[0] if keys else os.getenv("GOOGLE_API_KEY", "")
        return cls(
            api_key=primary_key,
            api_keys=keys,
            chat_model=os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash"),
            embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"),
            embedding_dimensions=int(os.getenv("GEMINI_EMBEDDING_DIMENSIONS", "768")),
            timeout_seconds=float(os.getenv("GEMINI_TIMEOUT", "30.0")),
        )


@dataclass
class GrokConfig:
    """Fallback OpenAI-compatible LLM configuration (xAI Grok or Groq Cloud)."""

    api_key: str
    api_keys: list[str] = None  # type: ignore
    chat_model: str = "grok-3-mini"
    base_url: str = "https://api.x.ai/v1"
    timeout_seconds: float = 30.0
    enabled: bool = True
    provider_name: str = "grok"

    @classmethod
    def from_env(cls) -> "GrokConfig":
        from .gemini_pool import parse_api_keys

        keys = parse_api_keys("GROK", "XAI", "GROQ")
        primary_key = keys[0] if keys else ""
        is_groq = primary_key.startswith("gsk_") or bool(
            os.getenv("GROQ_API_KEY") or os.getenv("GROQ_API_KEYS")
        )
        default_model = "openai/gpt-oss-120b" if is_groq else "grok-3-mini"
        default_base_url = (
            "https://api.groq.com/openai/v1" if is_groq else "https://api.x.ai/v1"
        )
        return cls(
            api_key=primary_key,
            api_keys=keys,
            chat_model=(
                os.getenv("GROQ_CHAT_MODEL")
                or os.getenv("GROQ_MODEL")
                or os.getenv("GROK_CHAT_MODEL")
                or os.getenv("GROK_MODEL")
                or os.getenv("XAI_MODEL")
                or default_model
            ),
            base_url=(
                os.getenv("GROQ_BASE_URL")
                or os.getenv("GROK_BASE_URL")
                or os.getenv("XAI_BASE_URL")
                or default_base_url
            ).rstrip("/"),
            timeout_seconds=float(
                os.getenv("GROQ_TIMEOUT") or os.getenv("GROK_TIMEOUT") or "30.0"
            ),
            enabled=os.getenv("GROK_FALLBACK_ENABLED", "true").lower() == "true",
            provider_name="groq" if is_groq else "grok",
        )


@dataclass
class AppConfig:
    """Main application configuration."""

    neo4j: Neo4jConfig
    gemini: GeminiConfig
    grok: GrokConfig

    # FastRP embedding dimensions (structural)
    fastrp_dimensions: int = 128

    # Server settings
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False

    @classmethod
    def from_env(cls) -> "AppConfig":
        return cls(
            neo4j=Neo4jConfig.from_env(),
            gemini=GeminiConfig.from_env(),
            grok=GrokConfig.from_env(),
            fastrp_dimensions=int(os.getenv("FASTRP_DIMENSIONS", "128")),
            host=os.getenv("HOST", "0.0.0.0"),
            port=int(os.getenv("PORT", "8000")),
            debug=os.getenv("DEBUG", "false").lower() == "true",
        )


# Global config instance
config = AppConfig.from_env()
