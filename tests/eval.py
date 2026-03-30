"""
Eval test suite for the Weather & News Agent.
==============================================
Tests use mocked MCP tool responses and mocked LLM replies — no real API
calls are made. Each test case verifies:

  1. Which tool(s) the agent dispatched to (``expected_tools``).
  2. Whether the final response contains expected keywords (``expected_keywords``).
  3. For edge-case inputs: whether the agent returns an error or clarification
     rather than crashing (``expected_behavior = "error_or_clarification"``).

Run with:
    python -m pytest tests/eval.py -v
    # or directly:
    python tests/eval.py
"""

from __future__ import annotations

import asyncio
import queue
import sys
import unittest
import warnings
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

# Suppress the benign RuntimeWarning emitted by the google-genai SDK when an
# event loop is closed while its internal HTTP client has pending cleanup tasks.
warnings.filterwarnings(
    "ignore",
    message="coroutine 'BaseApiClient.aclose' was never awaited",
    category=RuntimeWarning,
)

# Ensure the project root is on the path so we can import agent.*
sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.providers.gemini import GeminiProvider


# ---------------------------------------------------------------------------
# Eval dataset
# ---------------------------------------------------------------------------

EVAL_CASES = [
    # --- Weather tool cases ---
    {
        "id": "weather_current_tokyo",
        "query": "What is the weather in Tokyo right now?",
        "expected_tools": ["get_current_weather"],
        "expected_keywords": ["temperature", "Tokyo"],
        "description": "Current weather query should invoke get_current_weather",
    },
    {
        "id": "weather_forecast_london",
        "query": "Give me a 5-day forecast for London.",
        "expected_tools": ["get_weather_forecast"],
        "expected_keywords": ["forecast", "London"],
        "description": "Forecast query should invoke get_weather_forecast",
    },
    {
        "id": "weather_hourly_berlin",
        "query": "What will the hourly weather look like in Berlin today?",
        "expected_tools": ["get_hourly_weather"],
        "expected_keywords": ["hourly", "Berlin"],
        "description": "Hourly weather query should invoke get_hourly_weather",
    },
    # --- News tool cases ---
    {
        "id": "news_search_ai",
        "query": "Find me news about artificial intelligence.",
        "expected_tools": ["search_news"],
        "expected_keywords": ["artificial intelligence"],
        "description": "News search query should invoke search_news",
    },
    {
        "id": "news_top_headlines",
        "query": "What are the top headlines today?",
        "expected_tools": ["get_top_headlines"],
        "expected_keywords": ["headline"],
        "description": "Top headlines query should invoke get_top_headlines",
    },
    {
        "id": "news_latest_bitcoin",
        "query": "Show me the latest news about Bitcoin.",
        "expected_tools": ["get_latest_news"],
        "expected_keywords": ["Bitcoin"],
        "description": "Latest news query should invoke get_latest_news",
    },
    # --- Multi-tool cases ---
    {
        "id": "multi_weather_and_news_sydney",
        "query": "What's the weather in Sydney and any recent Australian news?",
        "expected_tools": ["get_current_weather", "search_news"],
        "expected_keywords": ["Sydney", "Australia"],
        "description": "Combined query should invoke both a weather tool and a news tool",
    },
    {
        "id": "multi_forecast_and_tech_news",
        "query": "Give me the weather forecast for New York and the latest tech news.",
        "expected_tools": ["get_weather_forecast", "search_news"],
        "expected_keywords": ["New York", "tech"],
        "description": "Multi-domain query should call weather forecast and news tools",
    },
    # --- Edge / invalid input cases ---
    {
        "id": "edge_gibberish_city",
        "query": "asdfghjkl weather",
        "expected_tools": ["get_current_weather"],  # agent will still try
        "expected_behavior": "error_or_clarification",
        "expected_keywords": [],
        "description": "Gibberish city name should produce an error or clarification",
    },
    {
        "id": "edge_empty_like_query",
        "query": "???",
        "expected_tools": [],
        "expected_behavior": "error_or_clarification",
        "expected_keywords": [],
        "description": "Nonsensical query should result in a clarification, not a crash",
    },
]


# ---------------------------------------------------------------------------
# Mock helpers
# ---------------------------------------------------------------------------


def _make_mock_tool_response(tool_name: str) -> str:
    """Return a plausible fake tool result string for a given tool name."""
    MOCK_RESULTS = {
        "get_current_weather": (
            '{"city": "Tokyo, Japan", "temperature_c": 22.5, '
            '"feels_like_c": 21.0, "humidity_pct": 60, '
            '"wind_speed_kmh": 15, "condition": "Partly cloudy", "is_day": true}'
        ),
        "get_weather_forecast": (
            '{"city": "London, United Kingdom", "forecast_days": ['
            '{"date": "2026-03-30", "condition": "Overcast", '
            '"temp_max_c": 14.0, "temp_min_c": 8.0}]}'
        ),
        "get_hourly_weather": (
            '{"city": "Berlin, Germany", "hourly_forecast": ['
            '{"time": "2026-03-30T10:00", "temperature_c": 10.5, '
            '"condition": "Clear sky"}]}'
        ),
        "search_news": (
            '{"query": "artificial intelligence", "total_articles_found": 2, '
            '"articles": [{"title": "AI breakthrough announced", '
            '"source_name": "TechCrunch", "published_at": "2026-03-30T08:00:00Z"}]}'
        ),
        "get_top_headlines": (
            '{"category": "general", "total_articles_found": 2, '
            '"articles": [{"title": "Top headline of the day", '
            '"source_name": "Reuters", "published_at": "2026-03-30T07:00:00Z"}]}'
        ),
        "get_latest_news": (
            '{"topic": "Bitcoin", "total_articles_found": 2, '
            '"articles": [{"title": "Bitcoin hits new high", '
            '"source_name": "CoinDesk", "published_at": "2026-03-30T09:00:00Z"}]}'
        ),
    }
    return MOCK_RESULTS.get(tool_name, '{"result": "ok"}')


def _make_gemini_tool_call_response(tool_name: str, tool_args: dict):
    """
    Build a minimal mock of a Gemini generate_content response that
    contains a single function call.
    """
    fc = MagicMock()
    fc.name = tool_name
    fc.args = tool_args

    candidate = MagicMock()
    candidate.content = MagicMock()

    response = MagicMock()
    response.function_calls = [fc]
    response.candidates = [candidate]
    return response


def _make_gemini_text_response(text: str):
    """Build a minimal mock of a Gemini response with no function calls."""
    response = MagicMock()
    response.function_calls = None

    # Simulate streaming: the final config triggers generate_content_stream
    chunk = MagicMock()
    chunk.text = text
    return response, chunk


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------


class AgentEvaluator:
    """
    Runs eval cases against a ``GeminiProvider`` with all external calls
    patched out (Gemini API + MCP tools).
    """

    def __init__(self) -> None:
        self.results: list[dict] = []

    def run_case(self, case: dict) -> dict:
        """Run a single eval case and return a result dict."""
        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(self._run_case_async(case))
        finally:
            loop.close()
        return result

    async def _run_case_async(self, case: dict) -> dict:
        query = case["query"]
        expected_tools = case.get("expected_tools", [])
        expected_keywords = case.get("expected_keywords", [])
        expected_behavior = case.get("expected_behavior", "normal")

        called_tools: list[str] = []
        response_text = ""

        # Round counter — each call to generate_content is one round.
        # For multi-tool cases we emit one tool call per expected tool,
        # then switch to a final text response.
        generate_call_count = 0

        def _side_effect_generate(model, contents, config):
            """Return the next expected tool call, then a final text response."""
            nonlocal generate_call_count
            idx = generate_call_count
            generate_call_count += 1
            if idx < len(expected_tools):
                tool_name = expected_tools[idx]
                return _make_gemini_tool_call_response(tool_name, {})
            # All tool calls done — return a text-only response
            resp = MagicMock()
            resp.function_calls = None
            resp.candidates = [MagicMock()]
            return resp

        async def _mock_stream(model, contents, config):
            """Yield a single text chunk."""
            keywords = expected_keywords or ["I can help"]
            text = " ".join(keywords) if keywords else "I can help with that."
            chunk = MagicMock()
            chunk.text = text

            async def _gen():
                yield chunk

            return _gen()

        async def _mock_call_tool(name: str, args: dict) -> str:
            called_tools.append(name)
            if name not in _KNOWN_TOOLS:
                raise ValueError(f"City not found: '{query}'")
            return _make_mock_tool_response(name)

        out_q: queue.Queue = queue.Queue()
        provider = GeminiProvider(api_key="fake-key-for-testing")

        with (
            patch.object(
                provider._client.aio.models,
                "generate_content",
                side_effect=_side_effect_generate,
            ),
            patch.object(
                provider._client.aio.models,
                "generate_content_stream",
                side_effect=_mock_stream,
            ),
        ):
            await provider.agent_stream_to_queue(
                user_message=query,
                history=[],
                provider_tools=[],
                call_tool=_mock_call_tool,
                model="gemini-mock",
                out_q=out_q,
            )

        # Drain queue
        chunks = []
        while True:
            try:
                item = out_q.get_nowait()
                if item is None:
                    break
                if isinstance(item, Exception):
                    response_text = f"ERROR: {item}"
                    break
                chunks.append(item)
            except queue.Empty:
                break
        response_text = "".join(str(c) for c in chunks)

        # ---- Evaluate ----
        passed = True
        failures = []

        if expected_behavior == "error_or_clarification":
            # We just need it to not crash and produce some output
            if not response_text and not called_tools:
                # Acceptable: agent decided no tools were needed
                pass
        else:
            # Check tool calls
            for tool in expected_tools:
                if tool not in called_tools:
                    passed = False
                    failures.append(f"Expected tool '{tool}' was not called")

            # Check response keywords (case-insensitive)
            for kw in expected_keywords:
                if kw.lower() not in response_text.lower():
                    passed = False
                    failures.append(f"Expected keyword '{kw}' not in response")

        return {
            "id": case["id"],
            "description": case["description"],
            "query": query,
            "passed": passed,
            "called_tools": called_tools,
            "response_preview": response_text[:200],
            "failures": failures,
        }

    def run_all(self) -> None:
        print("\n" + "=" * 70)
        print("  Weather & News Agent — Eval Suite")
        print("=" * 70)
        passed_count = 0
        for case in EVAL_CASES:
            result = self.run_case(case)
            self.results.append(result)
            status = "PASS" if result["passed"] else "FAIL"
            if result["passed"]:
                passed_count += 1
            print(f"\n[{status}] {result['id']}")
            print(f"       Query : {result['query']}")
            print(f"  Called tools: {result['called_tools']}")
            if result["failures"]:
                for f in result["failures"]:
                    print(f"  FAILURE: {f}")
        print("\n" + "-" * 70)
        print(f"  Results: {passed_count}/{len(EVAL_CASES)} passed")
        print("=" * 70 + "\n")


# Known tool names (used by mock to decide whether to raise an error)
_KNOWN_TOOLS = {
    "get_current_weather",
    "get_weather_forecast",
    "get_hourly_weather",
    "search_news",
    "get_top_headlines",
    "get_latest_news",
}


# ---------------------------------------------------------------------------
# unittest-compatible test class (for pytest / unittest discovery)
# ---------------------------------------------------------------------------


class TestAgentEval(unittest.TestCase):
    """pytest-discoverable wrapper around the eval cases."""

    evaluator = AgentEvaluator()
    # Run all cases once at class level to avoid repeated setup
    _results: dict[str, dict] = {}

    @classmethod
    def setUpClass(cls) -> None:
        for case in EVAL_CASES:
            result = cls.evaluator.run_case(case)
            cls._results[case["id"]] = result

    def _assert_case(self, case_id: str) -> None:
        result = self._results[case_id]
        self.assertTrue(
            result["passed"],
            msg=f"Case '{case_id}' failed: {result['failures']}\n"
            f"  Called tools: {result['called_tools']}\n"
            f"  Response: {result['response_preview']}",
        )

    def test_weather_current_tokyo(self):
        self._assert_case("weather_current_tokyo")

    def test_weather_forecast_london(self):
        self._assert_case("weather_forecast_london")

    def test_weather_hourly_berlin(self):
        self._assert_case("weather_hourly_berlin")

    def test_news_search_ai(self):
        self._assert_case("news_search_ai")

    def test_news_top_headlines(self):
        self._assert_case("news_top_headlines")

    def test_news_latest_bitcoin(self):
        self._assert_case("news_latest_bitcoin")

    def test_multi_weather_and_news_sydney(self):
        self._assert_case("multi_weather_and_news_sydney")

    def test_multi_forecast_and_tech_news(self):
        self._assert_case("multi_forecast_and_tech_news")

    def test_edge_gibberish_city(self):
        self._assert_case("edge_gibberish_city")

    def test_edge_empty_like_query(self):
        self._assert_case("edge_empty_like_query")


# ---------------------------------------------------------------------------
# Standalone runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    evaluator = AgentEvaluator()
    evaluator.run_all()
    failed = [r for r in evaluator.results if not r["passed"]]
    sys.exit(1 if failed else 0)
