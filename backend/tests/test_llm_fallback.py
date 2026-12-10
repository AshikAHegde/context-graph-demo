"""Unit tests for Gemini -> xAI Grok fallback across agent, simulator, and vector search."""

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agent import TOOL_DECLARATIONS, ContextGraphAgent
from app.gemini_pool import GeminiKeyPool, parse_api_keys
from app.llm_fallback import (
    GrokKeyPool,
    LLMFallbackClient,
    NormalizedLLMResponse,
    NormalizedToolCall,
    _to_openai_messages,
    gemini_declarations_to_openai_tools,
)


class FakeHttpResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload
        self.text = str(payload)

    def json(self):
        return self._payload


class TestLLMFallback(unittest.TestCase):
    def test_parse_api_keys_grok_and_xai(self):
        with patch.dict(
            os.environ,
            {
                "GROK_API_KEY": "xai-key-1",
                "XAI_API_KEYS": "xai-key-2, xai-key-1",
                "GROK_API_KEY_1": "xai-key-3",
            },
            clear=False,
        ):
            keys = parse_api_keys("GROK", "XAI")
            self.assertEqual(keys, ["xai-key-1", "xai-key-2", "xai-key-3"])

    def test_groq_config_autodetects_from_env(self):
        from app.config import GrokConfig

        with patch.dict(
            os.environ,
            {
                "GROQ_API_KEY": "gsk_test_groq_key",
                "GROQ_CHAT_MODEL": "",
                "GROQ_BASE_URL": "",
                "GROK_API_KEY": "",
                "GROK_CHAT_MODEL": "",
                "GROK_BASE_URL": "",
            },
            clear=False,
        ):
            cfg = GrokConfig.from_env()
            self.assertEqual(cfg.provider_name, "groq")
            self.assertEqual(cfg.base_url, "https://api.groq.com/openai/v1")
            self.assertEqual(cfg.chat_model, "openai/gpt-oss-120b")
            self.assertEqual(cfg.api_keys, ["gsk_test_groq_key"])

    def test_convert_all_tool_declarations_to_openai(self):
        openai_tools = gemini_declarations_to_openai_tools(TOOL_DECLARATIONS)
        self.assertEqual(len(openai_tools), len(TOOL_DECLARATIONS))
        names = {t["function"]["name"] for t in openai_tools}
        self.assertIn("search_customer", names)
        self.assertIn("simulate_what_if", names)
        for tool in openai_tools:
            self.assertEqual(tool["type"], "function")
            params = tool["function"]["parameters"]
            self.assertEqual(params["type"], "object")
            self.assertIn("properties", params)

    def test_fallback_to_grok_when_gemini_fails(self):
        mock_gemini = MagicMock(spec=GeminiKeyPool)
        mock_gemini.count = 1
        mock_gemini.generate_content.side_effect = RuntimeError("Gemini 503 timeout")

        grok_pool = GrokKeyPool(
            keys=["xai-test-1", "xai-test-2"],
            base_url="https://api.x.ai/v1",
        )
        mock_http = MagicMock()
        mock_http.post.side_effect = [
            FakeHttpResponse(429, {"error": "rate_limit"}),
            FakeHttpResponse(
                200,
                {
                    "model": "grok-3-mini",
                    "choices": [{"message": {"content": "Hello from Grok fallback"}}],
                },
            ),
        ]
        grok_pool._get_http_client = MagicMock(return_value=mock_http)

        client = LLMFallbackClient(gemini=mock_gemini, grok=grok_pool)
        with patch("app.llm_fallback.config.grok.enabled", True):
            resp = client.chat_completion(
                messages=[{"role": "user", "content": "Hi"}],
                system_prompt="Be concise.",
            )

        self.assertEqual(resp.provider, "grok")
        self.assertEqual(resp.model, "grok-3-mini")
        self.assertEqual(resp.text, "Hello from Grok fallback")
        self.assertEqual(mock_http.post.call_count, 2)

    def test_fallback_to_grok_when_gemini_returns_empty_candidates(self):
        mock_gemini = MagicMock(spec=GeminiKeyPool)
        mock_gemini.count = 1
        mock_gemini.generate_content.return_value = SimpleNamespace(candidates=[])

        mock_grok = MagicMock(spec=GrokKeyPool)
        mock_grok.count = 1
        mock_grok.chat_completion.return_value = NormalizedLLMResponse(
            text="Recovered via Grok",
            tool_calls=[],
            provider="grok",
            model="grok-3-mini",
        )

        client = LLMFallbackClient(gemini=mock_gemini, grok=mock_grok)
        with patch("app.llm_fallback.config.grok.enabled", True):
            resp = client.chat_completion(messages=[{"role": "user", "content": "Hi"}])

        self.assertEqual(resp.provider, "grok")
        self.assertEqual(resp.text, "Recovered via Grok")

    def test_grok_tool_calling_and_cross_provider_handoff(self):
        async def _run():
            agent = ContextGraphAgent()
            turn_1 = NormalizedLLMResponse(
                text=None,
                tool_calls=[
                    NormalizedToolCall(
                        id="call_1",
                        name="search_customer",
                        arguments={"query": "Jessica"},
                    )
                ],
                provider="gemini",
                model="gemini-2.5-flash",
            )
            turn_2 = NormalizedLLMResponse(
                text="Found Jessica Norris via Grok fallback.",
                tool_calls=[],
                provider="grok",
                model="grok-3-mini",
            )

            seen_openai_messages = []

            def fake_chat_completion(messages, system_prompt=None, tool_declarations=None, temperature=0.7):
                if len(messages) == 1:
                    return turn_1
                seen_openai_messages.extend(_to_openai_messages(messages, system_prompt=system_prompt))
                return turn_2

            with (
                patch("app.agent.llm_client.chat_completion", side_effect=fake_chat_completion),
                patch(
                    "app.agent.execute_tool",
                    return_value={"customers": [{"id": "c1", "first_name": "Jessica"}]},
                ),
            ):
                events = [ev async for ev in agent.query_stream("Find Jessica")]

            event_types = [e["type"] for e in events]
            self.assertIn("tool_use", event_types)
            self.assertIn("tool_result", event_types)
            self.assertIn("provider_fallback", event_types)
            done_event = [e for e in events if e["type"] == "done"][0]
            self.assertEqual(done_event["provider"], "grok")
            # Ensure OpenAI message history includes assistant tool_call + tool result
            roles = [m["role"] for m in seen_openai_messages]
            self.assertEqual(roles, ["system", "user", "assistant", "tool"])

        import asyncio
        asyncio.run(_run())

    def test_simulator_backtest_falls_back_to_grok(self):
        from app import simulator

        with patch.object(
            simulator.llm_client,
            "generate_text",
            return_value=("Grok policy analysis.", "grok"),
        ):
            res = simulator.explain_policy_backtest(
                policy_name="Credit Limit Policy",
                baseline_parameters={"monetary_threshold": 10000},
                modified_parameters={"monetary_threshold": 20000},
                impact_summary={"total_tested": 10},
                tradeoff_metrics={"summary": "Balanced"},
            )
        self.assertEqual(res["source"], "grok")
        self.assertEqual(res["explanation"], "Grok policy analysis.")

    def test_vector_client_precedents_keyword_fallback(self):
        from app.vector_client import VectorClient

        vc = VectorClient.__new__(VectorClient)
        with (
            patch.object(vc, "generate_embedding", side_effect=RuntimeError("Gemini down")),
            patch.object(
                vc,
                "_keyword_fallback_decisions",
                return_value=[{"id": "d1", "reasoning": "Approved limit increase"}],
            ) as mock_kw,
        ):
            res = vc.find_precedents_hybrid("credit limit increase", category="credit", limit=5)

        mock_kw.assert_called_once_with(query="credit limit increase", category="credit", limit=5)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["id"], "d1")


if __name__ == "__main__":
    unittest.main()
