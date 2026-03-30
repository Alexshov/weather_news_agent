"""
Agent Orchestrator — provider-agnostic
=======================================
Coordinates MCP server sessions and delegates LLM interaction to an
injectable ``LLMProvider`` implementation (default: GeminiProvider).

Threading model
----------------
Streamlit reruns the script on every interaction in its main thread.
anyio (used by the MCP SDK) requires async context managers to be entered
and used within the same running loop/task.

Fix: a dedicated daemon thread owns a persistent asyncio event loop.
All async work is dispatched into it via asyncio.run_coroutine_threadsafe;
results/stream chunks flow back via a thread-safe queue.Queue.
"""

from __future__ import annotations

import asyncio
import os
import queue
import sys
import threading
from pathlib import Path
from typing import Iterator

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent.providers.base import LLMProvider
from agent.providers.gemini import GeminiProvider

# ---------------------------------------------------------------------------
# Paths to MCP server scripts
# ---------------------------------------------------------------------------
_SERVERS_DIR = Path(__file__).parent.parent / "servers"
_WEATHER_SERVER = str(_SERVERS_DIR / "weather_server.py")
_NEWS_SERVER = str(_SERVERS_DIR / "news_server.py")

DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite-preview")


# ---------------------------------------------------------------------------
# Background event-loop thread
# ---------------------------------------------------------------------------
class _BackgroundLoop:
    """
    Owns a persistent ``asyncio`` event loop running in a daemon thread.

    The Streamlit main thread never touches async code directly — it
    dispatches coroutines via :meth:`run` (blocking) or :meth:`submit`
    (non-blocking) and reads results from a ``queue.Queue``.
    """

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
        """Block until *coro* completes and return its result."""
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result()

    def submit(self, coro):
        """Non-blocking submit; returns a ``concurrent.futures.Future``."""
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    def stop(self) -> None:
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)


# ---------------------------------------------------------------------------
# Async MCP core (lives entirely inside the background loop)
# ---------------------------------------------------------------------------
class _AsyncMCPCore:
    """
    Manages MCP server subprocesses and delegates agentic work to the
    injected ``LLMProvider``.

    All methods must be called from within the background event loop.
    """

    def __init__(self, provider: LLMProvider) -> None:
        self._provider = provider
        self._sessions: list[ClientSession] = []
        self._mcp_tools: list[dict] = []  # OpenAI-style, for reference
        self._provider_tools = None  # provider-native tool spec
        self._tool_session_map: dict[str, ClientSession] = {}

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
        # Build provider-native tool spec once and reuse for all requests
        self._provider_tools = self._provider.build_tools(self._mcp_tools)

    @property
    def mcp_tools(self) -> list[dict]:
        return self._mcp_tools

    async def call_tool(self, name: str, arguments: dict) -> str:
        """Invoke a named MCP tool and return its result as a string."""
        sess = self._tool_session_map.get(name)
        if sess is None:
            raise ValueError(f"Unknown tool: '{name}'")
        result = await sess.call_tool(name, arguments=arguments)
        parts = [c.text for c in result.content if hasattr(c, "text")]
        return "\n".join(parts) if parts else "(empty result)"

    async def agent_stream_to_queue(
        self,
        user_message: str,
        history: list[dict],
        model: str,
        out_q: queue.Queue,
    ) -> None:
        """Delegate to the provider's agentic loop."""
        await self._provider.agent_stream_to_queue(
            user_message=user_message,
            history=history,
            provider_tools=self._provider_tools,
            call_tool=self.call_tool,
            model=model,
            out_q=out_q,
        )


# ---------------------------------------------------------------------------
# Public thread-safe facade
# ---------------------------------------------------------------------------
class MCPSessionManager:
    """
    Thread-safe wrapper — safe to call from the Streamlit main thread.

    Args:
        provider: An :class:`~agent.providers.base.LLMProvider` instance.
                  Defaults to :class:`~agent.providers.gemini.GeminiProvider`.
    """

    def __init__(self, provider: LLMProvider | None = None) -> None:
        self._bg = _BackgroundLoop()
        self._core = _AsyncMCPCore(provider or GeminiProvider())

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

        Runs the provider's agentic loop in the background event loop and
        relays results via a thread-safe queue.  Chunk types:

        - ``str`` starting with ``"⚙️"`` — tool-call status line
        - other ``str``                   — answer text chunk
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
