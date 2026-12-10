"""
Unified LLM Client with automatic Gemini -> xAI Grok fallback.
Tries Google Gemini first (with multi-key failover and timeout), and automatically
falls back to xAI Grok's OpenAI-compatible Chat Completions API if Gemini fails or
does not respond.
"""

import json
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

import httpx
from google.genai import types

from .config import config
from .gemini_pool import GeminiKeyPool, RotatingKeyPool, gemini_pool

logger = logging.getLogger(__name__)


@dataclass
class NormalizedToolCall:
    """Provider-agnostic representation of an LLM function/tool call."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class NormalizedLLMResponse:
    """Provider-agnostic LLM response for text and tool-calling loops."""

    text: Optional[str]
    tool_calls: list[NormalizedToolCall]
    provider: str  # "gemini" or "grok"
    model: str
    raw_gemini_content: Any = None


def _enum_or_str(val: Any) -> str:
    if hasattr(val, "value"):
        return str(val.value)
    return str(val)


def schema_to_json_schema(schema: Optional[types.Schema]) -> dict[str, Any]:
    """Convert a Google GenAI Schema object into standard JSON Schema for OpenAI/Grok tools."""
    if schema is None:
        return {"type": "object", "properties": {}}

    schema_type = _enum_or_str(schema.type).lower() if schema.type else "object"
    result: dict[str, Any] = {"type": schema_type}

    if schema.description:
        result["description"] = schema.description
    if getattr(schema, "enum", None):
        result["enum"] = list(schema.enum)
    if getattr(schema, "default", None) is not None:
        result["default"] = schema.default

    if schema_type == "object":
        props = getattr(schema, "properties", None) or {}
        result["properties"] = {
            name: schema_to_json_schema(prop_schema)
            for name, prop_schema in props.items()
        }
        if getattr(schema, "required", None):
            result["required"] = list(schema.required)
    elif schema_type == "array" and getattr(schema, "items", None) is not None:
        result["items"] = schema_to_json_schema(schema.items)

    return result


def gemini_declarations_to_openai_tools(
    declarations: Optional[list[types.FunctionDeclaration]],
) -> list[dict[str, Any]]:
    """Convert Gemini FunctionDeclarations to OpenAI/Grok tool definitions."""
    if not declarations:
        return []
    return [
        {
            "type": "function",
            "function": {
                "name": decl.name,
                "description": decl.description or "",
                "parameters": schema_to_json_schema(decl.parameters),
            },
        }
        for decl in declarations
    ]


def _to_gemini_contents(messages: list[dict[str, Any]]) -> list[types.Content]:
    """Convert normalized conversation messages into Gemini Content objects."""
    contents: list[types.Content] = []
    for msg in messages:
        role = msg["role"]
        if role == "user":
            contents.append(
                types.Content(role="user", parts=[types.Part.from_text(text=msg["content"])])
            )
        elif role == "assistant":
            if msg.get("raw_gemini_content") is not None:
                contents.append(msg["raw_gemini_content"])
            else:
                parts: list[types.Part] = []
                if msg.get("content"):
                    parts.append(types.Part.from_text(text=msg["content"]))
                for tc in msg.get("tool_calls") or []:
                    parts.append(
                        types.Part.from_function_call(name=tc.name, args=tc.arguments)
                    )
                if parts:
                    contents.append(types.Content(role="model", parts=parts))
        elif role == "tool_results":
            parts = [
                types.Part.from_function_response(
                    name=item["name"],
                    response={"result": item["content"]},
                )
                for item in msg["results"]
            ]
            contents.append(types.Content(role="user", parts=parts))
    return contents


def _to_openai_messages(
    messages: list[dict[str, Any]],
    system_prompt: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Convert normalized conversation messages into OpenAI/Grok chat messages."""
    out: list[dict[str, Any]] = []
    if system_prompt:
        out.append({"role": "system", "content": system_prompt})

    for msg in messages:
        role = msg["role"]
        if role == "user":
            out.append({"role": "user", "content": msg["content"]})
        elif role == "assistant":
            entry: dict[str, Any] = {
                "role": "assistant",
                "content": msg.get("content") or None,
            }
            tool_calls = msg.get("tool_calls") or []
            if tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in tool_calls
                ]
            elif entry["content"] is None:
                entry["content"] = ""
            out.append(entry)
        elif role == "tool_results":
            for item in msg["results"]:
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": item["id"],
                        "name": item["name"],
                        "content": item["content"],
                    }
                )
    return out


class GrokKeyPool(RotatingKeyPool):
    """Thread-safe xAI Grok API key pool calling the OpenAI-compatible Chat Completions API."""

    def __init__(
        self,
        keys: Optional[list[str]] = None,
        base_url: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
    ):
        resolved_keys = keys if keys is not None else list(config.grok.api_keys or [])
        self.base_url = (base_url or config.grok.base_url).rstrip("/")
        self.provider_name = "groq" if "groq.com" in self.base_url else "grok"
        label = "Groq" if self.provider_name == "groq" else "xAI Grok"
        super().__init__(keys=resolved_keys, provider_label=label)
        self.timeout_seconds = (
            timeout_seconds if timeout_seconds is not None else config.grok.timeout_seconds
        )
        self._http_client: Optional[httpx.Client] = None

    def _get_http_client(self) -> httpx.Client:
        with self._lock:
            if self._http_client is None or self._http_client.is_closed:
                self._http_client = httpx.Client(timeout=self.timeout_seconds)
            return self._http_client

    def close(self) -> None:
        with self._lock:
            if self._http_client is not None and not self._http_client.is_closed:
                self._http_client.close()
                self._http_client = None

    def chat_completion(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        temperature: float = 0.7,
    ) -> NormalizedLLMResponse:
        """Execute a Grok chat completion request with key rotation."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        def _call(api_key: str) -> NormalizedLLMResponse:
            client = self._get_http_client()
            resp = client.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")

            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError("Grok returned no choices.")

            message = choices[0].get("message") or {}
            content = message.get("content")
            if isinstance(content, list):
                content = "\n".join(
                    part.get("text", "")
                    for part in content
                    if isinstance(part, dict) and part.get("text")
                )

            parsed_tool_calls: list[NormalizedToolCall] = []
            for raw_tc in message.get("tool_calls") or []:
                fn = raw_tc.get("function") or {}
                raw_args = fn.get("arguments") or "{}"
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except json.JSONDecodeError:
                    args = {}
                parsed_tool_calls.append(
                    NormalizedToolCall(
                        id=raw_tc.get("id") or f"grok_tc_{uuid.uuid4().hex[:12]}",
                        name=fn.get("name", ""),
                        arguments=args if isinstance(args, dict) else {},
                    )
                )

            text = content.strip() if isinstance(content, str) and content.strip() else None
            if text is None and not parsed_tool_calls:
                raise RuntimeError("Grok returned an empty message.")

            return NormalizedLLMResponse(
                text=text,
                tool_calls=parsed_tool_calls,
                provider=self.provider_name,
                model=data.get("model") or model,
            )

        return self._run_with_failover("chat completion", _call)


class LLMFallbackClient:
    """Orchestrates primary Gemini calls with automatic fallback to xAI Grok."""

    def __init__(
        self,
        gemini: Optional[GeminiKeyPool] = None,
        grok: Optional[GrokKeyPool] = None,
    ):
        self.gemini = gemini or gemini_pool
        self.grok = grok or grok_pool

    def _call_gemini(
        self,
        messages: list[dict[str, Any]],
        system_prompt: Optional[str],
        tool_declarations: Optional[list[types.FunctionDeclaration]],
        temperature: float,
    ) -> NormalizedLLMResponse:
        contents = _to_gemini_contents(messages)
        gen_config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=[types.Tool(function_declarations=tool_declarations)]
            if tool_declarations
            else None,
            temperature=temperature,
        )
        response = self.gemini.generate_content(
            model=config.gemini.chat_model,
            contents=contents,
            config=gen_config,
        )

        candidates = getattr(response, "candidates", None) or []
        if not candidates or not getattr(candidates[0], "content", None):
            raise RuntimeError("Gemini returned an empty response with no candidates.")

        first_content = candidates[0].content
        parts = getattr(first_content, "parts", None) or []

        tool_calls: list[NormalizedToolCall] = []
        text_parts: list[str] = []
        for part in parts:
            if getattr(part, "function_call", None):
                fc = part.function_call
                tool_calls.append(
                    NormalizedToolCall(
                        id=f"gemini_tc_{uuid.uuid4().hex[:12]}",
                        name=fc.name,
                        arguments=dict(fc.args) if fc.args else {},
                    )
                )
            if getattr(part, "text", None):
                text_parts.append(part.text)

        text = "\n".join(text_parts) if text_parts else None
        if text is None and not tool_calls:
            raise RuntimeError("Gemini returned a candidate with no text or tool calls.")

        return NormalizedLLMResponse(
            text=text,
            tool_calls=tool_calls,
            provider="gemini",
            model=config.gemini.chat_model,
            raw_gemini_content=first_content,
        )

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        system_prompt: Optional[str] = None,
        tool_declarations: Optional[list[types.FunctionDeclaration]] = None,
        temperature: float = 0.7,
    ) -> NormalizedLLMResponse:
        """Call Gemini first; if Gemini fails or is unconfigured, fall back to xAI Grok."""
        gemini_error: Optional[Exception] = None

        if self.gemini.count > 0:
            try:
                return self._call_gemini(
                    messages=messages,
                    system_prompt=system_prompt,
                    tool_declarations=tool_declarations,
                    temperature=temperature,
                )
            except Exception as exc:
                gemini_error = exc
                logger.warning(
                    f"[LLM Fallback] Primary provider Gemini failed: {exc}"
                )
        else:
            gemini_error = ValueError("No Google Gemini API keys configured in environment.")
            logger.warning("[LLM Fallback] No Gemini keys configured; checking Grok fallback.")

        if config.grok.enabled and self.grok.count > 0:
            logger.info(
                f"[LLM Fallback] Falling back to xAI Grok ({config.grok.chat_model})..."
            )
            try:
                openai_messages = _to_openai_messages(messages, system_prompt=system_prompt)
                openai_tools = gemini_declarations_to_openai_tools(tool_declarations)
                return self.grok.chat_completion(
                    model=config.grok.chat_model,
                    messages=openai_messages,
                    tools=openai_tools or None,
                    temperature=temperature,
                )
            except Exception as grok_exc:
                raise RuntimeError(
                    f"Primary Gemini failed ({gemini_error}) and fallback xAI Grok also failed ({grok_exc})."
                ) from grok_exc

        if gemini_error is not None:
            raise gemini_error
        raise RuntimeError("No LLM providers are configured.")

    def generate_text(
        self,
        prompt: str,
        temperature: float = 0.2,
        system_prompt: Optional[str] = None,
    ) -> tuple[str, str]:
        """Generate plain text with Gemini -> Grok fallback. Returns (text, provider)."""
        resp = self.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            system_prompt=system_prompt,
            tool_declarations=None,
            temperature=temperature,
        )
        return (resp.text or "").strip(), resp.provider


grok_pool = GrokKeyPool()
llm_client = LLMFallbackClient(gemini=gemini_pool, grok=grok_pool)
