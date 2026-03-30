"""
Agent Orchestrator — Gemini backend
=====================================
Uses google-genai SDK with manual function-calling to dispatch
tool calls through MCP servers (weather + news).

Threading model
----------------
Streamlit reruns the script on every interaction in its main thread.
anyio (used by MCP SDK) requires async context managers to be entered and
used within the same running loop/task.

Fix: a dedicated daemon thread owns a persistent asyncio event loop.
All async work is dispatched into it via asyncio.run_coroutine_threadsafe;
results/stream chunks flow back via a thread-safe queue.Queue.
"""

from __future__ import annotations

import asyncio
import json
import os
import queue
import sys
import threading
from pathlib import Path
from typing import Iterator

from google import genai
from google.genai import types as gtypes
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# ---------------------------------------------------------------------------
# Paths to MCP server scripts
# ---------------------------------------------------------------------------
_SERVERS_DIR = Path(__file__).parent.parent / "servers"
_WEATHER_SERVER = str(_SERVERS_DIR / "weather_server.py")
_NEWS_SERVER = str(_SERVERS_DIR / "news_server.py")

DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite-preview")
MAX_TOOL_ROUNDS = 6

SYSTEM_INSTRUCTION = (
    "You are a helpful assistant that answers questions about current weather "
    "and the latest news. You have access to real-time weather tools (Open-Meteo) "
    "and news tools (GNews). Always use the available tools to fetch live data "
    "rather than relying on training knowledge. "
    "When presenting weather data, include the key metrics: temperature, feels-like, "
    "condition, humidity, and wind speed. "
    "When presenting news, list article titles with their sources and publication dates. "
    "Be concise and well-structured in your answers."
)


# ---------------------------------------------------------------------------
# Helpers: convert MCP JSON-schema tool defs → Gemini FunctionDeclaration
# ---------------------------------------------------------------------------
def _clean_schema(schema: dict) -> dict:
    """
    Gemini's FunctionDeclaration rejects some JSON-schema keywords.
    Strip keys that cause validation errors and normalise types to uppercase.
    """
    UNSUPPORTED = {"$schema", "$id", "examples", "default", "additionalProperties"}
    TYPE_MAP = {
        "string": "STRING",
        "number": "NUMBER",
        "integer": "INTEGER",
        "boolean": "BOOLEAN",
        "array": "ARRAY",
        "object": "OBJECT",
        "null": "STRING",  # fallback
    }
    if not isinstance(schema, dict):
        return schema

    cleaned: dict = {}
    for k, v in schema.items():
        if k in UNSUPPORTED:
            continue
        if k == "type":
            if isinstance(v, list):
                # e.g. ["string", "null"] → take first non-null
                v = next((t for t in v if t != "null"), "string")
            cleaned[k] = TYPE_MAP.get(str(v).lower(), str(v).upper())
        elif isinstance(v, dict):
            cleaned[k] = _clean_schema(v)
        elif isinstance(v, list):
            cleaned[k] = [_clean_schema(i) if isinstance(i, dict) else i for i in v]
        else:
            cleaned[k] = v
    return cleaned


def _mcp_tools_to_gemini(mcp_tools: list[dict]) -> list[gtypes.Tool]:
    """Convert MCP tool list (OpenAI-style schema) to a single Gemini Tool."""
    declarations: list[gtypes.FunctionDeclaration] = []
    for t in mcp_tools:
        fn = t["function"]
        raw_params = fn.get("parameters", {})
        cleaned = _clean_schema(raw_params)
        declarations.append(
            gtypes.FunctionDeclaration(
                name=fn["name"],
                description=fn.get("description", ""),
                parameters_json_schema=cleaned or None,
            )
        )
    return [gtypes.Tool(function_declarations=declarations)]


# ---------------------------------------------------------------------------
# Background event-loop thread
# ---------------------------------------------------------------------------
class _BackgroundLoop:
    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="mcp-agent-loop"
        )
        self._thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def run(self, coro):
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result()

    def submit(self, coro):
        """Non-blocking submit; returns a concurrent.futures.Future."""
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    def stop(self) -> None:
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)


# ---------------------------------------------------------------------------
# Async MCP core (lives entirely inside the bg loop)
# ---------------------------------------------------------------------------
class _AsyncMCPCore:
    def __init__(self) -> None:
        self._sessions: list[ClientSession] = []
        self._mcp_tools: list[dict] = []  # OpenAI-style, for reference
        self._gemini_tools: list[gtypes.Tool] = []
        self._tool_session_map: dict[str, ClientSession] = {}
        self._client: genai.Client | None = None

    async def start(self) -> None:
        python = sys.executable
        self._weather_cm = stdio_client(
            StdioServerParameters(
                command=python, args=[_WEATHER_SERVER], env={**os.environ}
            )
        )
        self._news_cm = stdio_client(
            StdioServerParameters(
                command=python, args=[_NEWS_SERVER], env={**os.environ}
            )
        )

        w_read, w_write = await self._weather_cm.__aenter__()
        n_read, n_write = await self._news_cm.__aenter__()

        w_sess = ClientSession(w_read, w_write)
        n_sess = ClientSession(n_read, n_write)
        await w_sess.__aenter__()
        await n_sess.__aenter__()
        await w_sess.initialize()
        await n_sess.initialize()

        self._sessions = [w_sess, n_sess]
        await self._load_tools()

        self._client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY", ""))

    async def stop(self) -> None:
        for sess in self._sessions:
            try:
                await sess.__aexit__(None, None, None)
            except Exception:
                pass
        for attr in ("_weather_cm", "_news_cm"):
            cm = getattr(self, attr, None)
            if cm:
                try:
                    await cm.__aexit__(None, None, None)
                except Exception:
                    pass

    async def _load_tools(self) -> None:
        self._mcp_tools = []
        self._tool_session_map = {}
        for sess in self._sessions:
            result = await sess.list_tools()
            for tool in result.tools:
                entry = {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description or "",
                        "parameters": tool.inputSchema,
                    },
                }
                self._mcp_tools.append(entry)
                self._tool_session_map[tool.name] = sess
        self._gemini_tools = _mcp_tools_to_gemini(self._mcp_tools)

    @property
    def mcp_tools(self) -> list[dict]:
        return self._mcp_tools

    async def call_tool(self, name: str, arguments: dict) -> str:
        sess = self._tool_session_map.get(name)
        if sess is None:
            raise ValueError(f"Unknown tool: '{name}'")
        result = await sess.call_tool(name, arguments=arguments)
        parts = [c.text for c in result.content if hasattr(c, "text")]
        return "\n".join(parts) if parts else "(empty result)"

    async def agent_stream_to_queue(
        self,
        user_message: str,
        history: list[dict],  # list of {"role": "user"|"model", "parts": [...]}
        model: str,
        out_q: queue.Queue,
    ) -> None:
        assert self._client is not None

        # Build Gemini contents list from history + new user message.
        # Gemini only accepts role "user" or "model" and requires strictly
        # alternating turns. Normalise "assistant" → "model" and merge any
        # consecutive same-role entries that result from filtering.
        raw: list[tuple[str, str]] = []
        for h in history:
            role = h["role"]
            if role == "assistant":
                role = "model"
            text = h.get("content", "")
            # Strip tool-call status lines (⚙️ …) that were stored in history
            clean = "\n".join(
                ln for ln in text.split("\n") if not ln.startswith("⚙️")
            ).strip()
            if clean:
                raw.append((role, clean))

        # Merge consecutive entries with the same role
        merged: list[tuple[str, str]] = []
        for role, text in raw:
            if merged and merged[-1][0] == role:
                merged[-1] = (role, merged[-1][1] + "\n" + text)
            else:
                merged.append((role, text))

        contents: list[gtypes.Content] = [
            gtypes.Content(role=role, parts=[gtypes.Part.from_text(text=text)])
            for role, text in merged
        ]

        contents.append(
            gtypes.Content(
                role="user",
                parts=[gtypes.Part.from_text(text=user_message)],
            )
        )

        config = gtypes.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=self._gemini_tools,
            tool_config=gtypes.ToolConfig(
                function_calling_config=gtypes.FunctionCallingConfig(mode="AUTO")
            ),
            automatic_function_calling=gtypes.AutomaticFunctionCallingConfig(
                disable=True
            ),
        )

        try:
            for _round in range(MAX_TOOL_ROUNDS):
                response = await self._client.aio.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )

                # Check for function calls
                fn_calls = response.function_calls  # list or None
                if fn_calls:
                    # Append the model's function-call turn
                    contents.append(response.candidates[0].content)

                    # Execute each tool call and collect responses
                    fn_response_parts: list[gtypes.Part] = []
                    for fc in fn_calls:
                        fn_name = fc.name
                        fn_args = dict(fc.args) if fc.args else {}
                        out_q.put(f"⚙️ Calling tool `{fn_name}` …\n")

                        try:
                            raw = await self.call_tool(fn_name, fn_args)
                        except Exception as exc:
                            raw = f"ERROR calling {fn_name}: {exc}"

                        fn_response_parts.append(
                            gtypes.Part.from_function_response(
                                name=fn_name,
                                response={"result": raw},
                            )
                        )

                    contents.append(
                        gtypes.Content(role="user", parts=fn_response_parts)
                    )
                    continue  # next round

                # No function calls — stream the final text answer
                final_config = gtypes.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                )
                stream = await self._client.aio.models.generate_content_stream(
                    model=model,
                    contents=contents,
                    config=final_config,
                )
                async for chunk in stream:
                    if chunk.text:
                        out_q.put(chunk.text)
                out_q.put(None)
                return

            out_q.put("\n\n*(Reached maximum tool-call rounds.)*")
            out_q.put(None)

        except Exception as exc:
            out_q.put(exc)
            out_q.put(None)


# ---------------------------------------------------------------------------
# Public thread-safe facade
# ---------------------------------------------------------------------------
class MCPSessionManager:
    """Thread-safe wrapper — safe to call from the Streamlit main thread."""

    def __init__(self) -> None:
        self._bg = _BackgroundLoop()
        self._core = _AsyncMCPCore()

    def start(self) -> None:
        self._bg.run(self._core.start())

    def stop(self) -> None:
        self._bg.run(self._core.stop())
        self._bg.stop()

    @property
    def tools(self) -> list[dict]:
        return self._core.mcp_tools

    def stream_response(
        self,
        user_message: str,
        history: list[dict],
        model: str = DEFAULT_MODEL,
    ) -> Iterator[str]:
        """
        Sync generator that yields response chunks (str).
        Runs the Gemini agent loop in the background event loop and
        relays results via a thread-safe queue.
        """
        out_q: queue.Queue = queue.Queue()
        self._bg.submit(
            self._core.agent_stream_to_queue(user_message, history, model, out_q)
        )
        while True:
            item = out_q.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            yield item
