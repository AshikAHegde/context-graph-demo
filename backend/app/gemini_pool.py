"""
API Key Pool and Failover Client Managers.
Provides thread-safe key parsing, masking, and round-robin failover across multiple keys.
"""

import logging
import os
import threading
from typing import Any, Callable, Optional, TypeVar
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

logger = logging.getLogger(__name__)

T = TypeVar("T")


def parse_api_keys(*prefixes: str) -> list[str]:
    """
    Extract and deduplicate API keys from environment variables for given prefixes.
    For each prefix (e.g., 'GOOGLE', 'GEMINI', 'GROK', 'XAI'), checks:
      - `<PREFIX>_API_KEYS` and `<PREFIX>_API_KEY` (comma, semicolon, or newline separated)
      - Numbered variables `<PREFIX>_API_KEY_<N>`
    """
    raw_keys: list[str] = []

    for prefix in prefixes:
        for suffix in ("_API_KEYS", "_API_KEY"):
            val = os.getenv(f"{prefix}{suffix}", "").strip()
            if val:
                for part in val.replace(";", ",").replace("\n", ",").split(","):
                    cleaned = part.strip().strip("'\"")
                    if cleaned:
                        raw_keys.append(cleaned)

    numbered_prefixes = tuple(f"{prefix}_API_KEY_" for prefix in prefixes)
    for key, val in sorted(os.environ.items()):
        if key.startswith(numbered_prefixes) and val.strip():
            cleaned = val.strip().strip("'\"")
            if cleaned:
                raw_keys.append(cleaned)

    seen: set[str] = set()
    unique_keys: list[str] = []
    for k in raw_keys:
        if k not in seen:
            seen.add(k)
            unique_keys.append(k)

    return unique_keys


def parse_gemini_api_keys() -> list[str]:
    """Extract and clean all available Google Gemini API keys from environment variables."""
    return parse_api_keys("GOOGLE", "GEMINI")


class RotatingKeyPool:
    """Thread-safe API key pool with round-robin rotation and automatic failover."""

    provider_label: str = "API"

    def __init__(self, keys: Optional[list[str]] = None, provider_label: str = "API"):
        self.provider_label = provider_label
        self._keys = list(keys) if keys is not None else []
        self._current_index = 0
        self._lock = threading.Lock()

        if self._keys:
            masked = [self._mask_key(k) for k in self._keys]
            logger.info(
                f"Initialized {self.__class__.__name__} with {len(self._keys)} key(s): {', '.join(masked)}"
            )
        else:
            logger.warning(f"{self.__class__.__name__} initialized with 0 API keys!")

    @staticmethod
    def _mask_key(key: str) -> str:
        """Mask API key for safe logging (e.g., 'AIzaSy...4xQ')."""
        if len(key) <= 8:
            return "***"
        return f"{key[:6]}...{key[-4:]}"

    @property
    def keys(self) -> list[str]:
        return self._keys

    @property
    def count(self) -> int:
        return len(self._keys)

    def add_key(self, key: str):
        """Add a key dynamically to the pool."""
        cleaned = key.strip().strip("'\"")
        with self._lock:
            if cleaned and cleaned not in self._keys:
                self._keys.append(cleaned)
                logger.info(
                    f"Added {self.provider_label} key {self._mask_key(cleaned)} to pool. Total keys: {len(self._keys)}"
                )

    def _run_with_failover(self, operation: str, fn: Callable[[str], T]) -> T:
        """Execute `fn(api_key)` across pooled keys until one succeeds or all fail."""
        if not self._keys:
            raise ValueError(f"No {self.provider_label} API keys configured in environment.")

        total_keys = len(self._keys)
        errors: list[str] = []

        with self._lock:
            start_index = self._current_index

        for attempt in range(total_keys):
            key_index = (start_index + attempt) % total_keys
            api_key = self._keys[key_index]
            masked_key = self._mask_key(api_key)

            try:
                result = fn(api_key)
                with self._lock:
                    self._current_index = key_index
                return result
            except Exception as e:
                err_msg = f"Key [{key_index + 1}/{total_keys}] {masked_key} failed: {str(e)}"
                logger.warning(
                    f"[{self.__class__.__name__} Failover] {err_msg}. Rotating to next API key..."
                )
                errors.append(err_msg)

        error_summary = "\n".join(f"  - {err}" for err in errors)
        logger.error(
            f"[{self.__class__.__name__}] All {total_keys} {self.provider_label} API keys exhausted during {operation}!\n{error_summary}"
        )
        raise RuntimeError(
            f"All {total_keys} {self.provider_label} API keys in the pool failed to {operation}:\n{error_summary}"
        )


class GeminiKeyPool(RotatingKeyPool):
    """Thread-safe Gemini API Key Pool with automatic rotation, failover, and timeout."""

    def __init__(
        self,
        keys: Optional[list[str]] = None,
        timeout_seconds: Optional[float] = None,
    ):
        resolved_keys = keys if keys is not None else parse_gemini_api_keys()
        super().__init__(keys=resolved_keys, provider_label="Google Gemini")
        self._clients: dict[str, genai.Client] = {}
        self._timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else float(os.getenv("GEMINI_TIMEOUT", "30.0"))
        )

    def _get_client_for_key(self, key: str) -> genai.Client:
        """Get or create cached genai.Client for a specific API key."""
        with self._lock:
            if key not in self._clients:
                timeout_ms = max(1000, int(self._timeout_seconds * 1000))
                self._clients[key] = genai.Client(
                    api_key=key,
                    http_options=types.HttpOptions(timeout=timeout_ms),
                )
            return self._clients[key]

    def generate_content(
        self,
        model: str,
        contents: Any,
        config: Optional[types.GenerateContentConfig] = None,
    ) -> Any:
        """Execute generate_content with automatic key failover."""
        return self._run_with_failover(
            "generate content",
            lambda api_key: self._get_client_for_key(api_key).models.generate_content(
                model=model,
                contents=contents,
                config=config,
            ),
        )

    def embed_content(
        self,
        model: str,
        contents: Any,
        config: Optional[types.EmbedContentConfig] = None,
    ) -> Any:
        """Execute embed_content with automatic key failover."""
        return self._run_with_failover(
            "generate embedding",
            lambda api_key: self._get_client_for_key(api_key).models.embed_content(
                model=model,
                contents=contents,
                config=config,
            ),
        )


# Global singleton instance
gemini_pool = GeminiKeyPool()
