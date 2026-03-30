"""
Abstract base class for LLM providers.

Any provider must implement:
  - build_tools(mcp_tools)  → provider-specific tool spec object
  - agent_stream_to_queue(user_message, history, tools, tool_caller, model, out_q)

This decouples the orchestrator from any specific LLM SDK.
"""

from __future__ import annotations

import queue
from abc import ABC, abstractmethod
from typing import Any, Awaitable, Callable


class LLMProvider(ABC):
    """
    Abstract interface for an LLM backend.

    Implementations are responsible for:
    - Converting MCP tool definitions to the provider's native format.
    - Running the agentic loop (tool-call rounds + final streaming answer).
    - Communicating results back via an async-safe queue.Queue.
    """

    @abstractmethod
    def build_tools(self, mcp_tools: list[dict]) -> Any:
        """
        Convert a list of MCP tool definitions (OpenAI-style schema) into
        whatever format this provider requires to pass tools to the model.

        Args:
            mcp_tools: List of dicts with keys ``type`` and ``function``
                       (name, description, parameters JSON-schema).

        Returns:
            Provider-specific tools object (opaque to the orchestrator).
        """

    @abstractmethod
    async def agent_stream_to_queue(
        self,
        user_message: str,
        history: list[dict],
        provider_tools: Any,
        call_tool: Callable[[str, dict], Awaitable[str]],
        model: str,
        out_q: queue.Queue,
    ) -> None:
        """
        Run the full agentic loop for a single user turn and stream results
        into *out_q*.

        Chunks placed on the queue:
        - ``str`` starting with ``"⚙️"``  — tool-call status line
        - ``str`` (other)                 — answer text chunk
        - ``None``                        — sentinel (stream finished)
        - ``Exception``                   — error; consumer should re-raise

        Args:
            user_message:   The latest user input.
            history:        Previous turns as ``[{"role": ..., "content": ...}]``.
            provider_tools: Output of :meth:`build_tools` for the current session.
            call_tool:      Async callable ``(tool_name, args) -> result_str``
                            that invokes an MCP tool.
            model:          Model identifier string (e.g. ``"gemini-2.0-flash"``).
            out_q:          Thread-safe queue to stream output into.
        """
