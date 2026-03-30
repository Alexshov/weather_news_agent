"""
Gemini LLM provider (google-genai SDK).

Encapsulates all Gemini-specific logic:
- Schema conversion (MCP JSON-schema → Gemini FunctionDeclaration)
- History normalisation (role names, alternating-turn enforcement)
- Agentic loop with manual function-calling
- Streaming the final answer
"""

from __future__ import annotations

import os
import queue
from typing import Any, Awaitable, Callable

from google import genai
from google.genai import types as gtypes

from agent.providers.base import LLMProvider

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
# Schema helpers
# ---------------------------------------------------------------------------


def _clean_schema(schema: dict) -> dict:
    """
    Strip JSON-schema keywords unsupported by Gemini's FunctionDeclaration
    and normalise type strings to uppercase (e.g. "string" → "STRING").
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


def _build_contents(user_message: str, history: list[dict]) -> list[gtypes.Content]:
    """
    Normalise conversation history and append the new user message.

    Gemini requires:
    - Roles are only "user" or "model"
    - Strictly alternating turns
    """
    raw: list[tuple[str, str]] = []
    for h in history:
        role = "model" if h["role"] == "assistant" else h["role"]
        text = h.get("content", "")
        # Strip tool-call status lines (⚙️ …) stored in history
        clean = "\n".join(
            ln for ln in text.split("\n") if not ln.startswith("⚙️")
        ).strip()
        if clean:
            raw.append((role, clean))

    # Merge consecutive same-role entries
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
        gtypes.Content(role="user", parts=[gtypes.Part.from_text(text=user_message)])
    )
    return contents


# ---------------------------------------------------------------------------
# GeminiProvider
# ---------------------------------------------------------------------------


class GeminiProvider(LLMProvider):
    """
    LLM provider backed by Google Gemini (google-genai SDK).

    Manual function-calling mode: ``automatic_function_calling`` is disabled
    so the orchestrator has full control over tool dispatch and can relay
    status messages to the UI in real time.
    """

    def __init__(self, api_key: str | None = None) -> None:
        key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self._client = genai.Client(api_key=key)

    # ------------------------------------------------------------------
    # LLMProvider interface
    # ------------------------------------------------------------------

    def build_tools(self, mcp_tools: list[dict]) -> list[gtypes.Tool]:
        """Convert MCP tool definitions to Gemini Tool objects."""
        return _mcp_tools_to_gemini(mcp_tools)

    async def agent_stream_to_queue(
        self,
        user_message: str,
        history: list[dict],
        provider_tools: Any,
        call_tool: Callable[[str, dict], Awaitable[str]],
        model: str,
        out_q: queue.Queue,
    ) -> None:
        """Run the Gemini agentic loop and stream results into *out_q*."""
        contents = _build_contents(user_message, history)

        config = gtypes.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=provider_tools,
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

                fn_calls = response.function_calls
                if fn_calls:
                    # Append the model's function-call turn
                    contents.append(response.candidates[0].content)

                    fn_response_parts: list[gtypes.Part] = []
                    for fc in fn_calls:
                        fn_name = fc.name
                        fn_args = dict(fc.args) if fc.args else {}
                        out_q.put(f"⚙️ Calling tool `{fn_name}` …\n")

                        try:
                            result = await call_tool(fn_name, fn_args)
                        except Exception as exc:
                            result = f"ERROR calling {fn_name}: {exc}"

                        fn_response_parts.append(
                            gtypes.Part.from_function_response(
                                name=fn_name,
                                response={"result": result},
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
