# Weather & News Agent

A conversational AI agent that answers questions about **current weather** and **latest news** using real-time data. Built with Google Gemini, the [Model Context Protocol (MCP)](https://modelcontextprotocol.io), and Streamlit.

---

## Features

- Real-time weather data via [Open-Meteo](https://open-meteo.com) (no API key required)
- Latest news via [GNews](https://gnews.io) (free API key, no credit card)
- Multi-step queries — e.g. *"Weather in Sydney and latest Australian news"*
- Streaming responses with live tool-call visibility
- Provider-agnostic agent architecture (swap the LLM backend without touching orchestration logic)

---

## Architecture

```
User (browser)
    │  types question
    ▼
app.py  ── Streamlit UI (main thread)
    │
    │  stream_response()  [sync generator]
    ▼
MCPSessionManager          ← thread-safe facade
    │
    │  asyncio.run_coroutine_threadsafe()
    ▼
_BackgroundLoop            ← persistent asyncio loop in a daemon thread
    │
    ▼
_AsyncMCPCore              ← manages MCP sessions, delegates to provider
    │
    ├──► LLMProvider.agent_stream_to_queue()
    │        │
    │        ├──► Gemini API  (google-genai SDK)
    │        │       returns function_calls or final text
    │        │
    │        └──► call_tool(name, args)
    │                 │
    │                 ├──► weather_server.py  subprocess (stdio)
    │                 │       → Open-Meteo REST API
    │                 │
    │                 └──► news_server.py     subprocess (stdio)
    │                         → GNews REST API
    │
    └── results streamed via queue.Queue back to Streamlit
```

### MCP Tools (6 total)

| Server | Tool | Description |
|---|---|---|
| `weather_server.py` | `get_current_weather` | Current conditions for a city |
| `weather_server.py` | `get_weather_forecast` | Daily forecast up to 16 days |
| `weather_server.py` | `get_hourly_weather` | Hourly data up to 48 hours |
| `news_server.py` | `search_news` | Keyword search via GNews |
| `news_server.py` | `get_top_headlines` | Top headlines by category/country |
| `news_server.py` | `get_latest_news` | Latest articles on a topic |

### Provider abstraction

The agent is decoupled from any specific LLM SDK via `agent/providers/base.py`:

```
agent/
  providers/
    base.py      # Abstract LLMProvider interface
    gemini.py    # GeminiProvider — all Gemini-specific logic lives here
  orchestrator.py  # Provider-agnostic orchestration (MCP sessions, threading)
```

To add a new LLM backend, implement `LLMProvider` and pass it to `MCPSessionManager(provider=MyProvider())`.

---

## Prerequisites

- Python 3.10+
- [Gemini API key](https://aistudio.google.com) — free tier available
- [GNews API key](https://gnews.io) — free tier, no credit card required

---

## Setup

```bash
# 1. Clone the repository
git clone git@github.com:Alexshov/weather_news_agent.git
cd weather_news_agent

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
# Edit .env and fill in your API keys
```

`.env` file:
```
GEMINI_API_KEY=your_gemini_api_key_here
GNEWS_API_KEY=your_gnews_api_key_here
# GEMINI_MODEL=gemini-2.5-flash   # optional — overrides the default model
```

---

## Running the app

```bash
python -m streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

API keys can also be entered directly in the sidebar at runtime.

---

## Running the tests

The test suite uses mocked responses — no real API calls are made.

```bash
# With pytest (recommended)
python -m pytest tests/ -v

# Or run directly
python tests/eval.py
```

The eval suite covers 10 cases:
- Weather tool routing (current / forecast / hourly)
- News tool routing (search / top headlines / latest)
- Multi-tool queries (weather + news in one question)
- Edge cases (gibberish city name, nonsensical query)

---

## Project structure

```
weather_news_agent/
├── app.py                    # Streamlit UI
├── requirements.txt
├── .env.example
│
├── agent/
│   ├── orchestrator.py       # Threading, MCP session management
│   └── providers/
│       ├── base.py           # Abstract LLMProvider interface
│       └── gemini.py         # Gemini implementation
│
├── servers/
│   ├── weather_server.py     # MCP server: Open-Meteo (3 tools)
│   └── news_server.py        # MCP server: GNews (3 tools)
│
└── tests/
    └── eval.py               # Eval suite (10 mocked test cases)
```

---

## Design decisions

### Why a dedicated background thread for async?

Streamlit reruns the entire script on every user interaction in its main thread. The MCP `ClientSession` objects are async context managers that must be entered and used within the same running event loop — they cannot be safely called across threads naively.

**Solution:** A single daemon thread (`_BackgroundLoop`) owns a long-lived `asyncio` event loop. The Streamlit main thread dispatches coroutines via `asyncio.run_coroutine_threadsafe()` and reads results back through a `queue.Queue`. This keeps the sync Streamlit world fully decoupled from the async MCP/Gemini world.

### Why manual function-calling instead of automatic?

`automatic_function_calling` is disabled in the Gemini config. Manual control lets the agent:
- Relay live `⚙️ Calling tool …` status lines to the UI during execution
- Handle tool errors gracefully and continue the loop
- Have full visibility into every tool dispatch for debugging

### Why MCP stdio transport?

Each server (`weather_server.py`, `news_server.py`) runs as a standalone subprocess over stdin/stdout. This means:
- Servers are completely isolated — a crash in one does not affect the other
- Adding a new data source is as simple as writing a new `FastMCP` server and registering it in `_AsyncMCPCore.start()`
- The MCP protocol handles schema discovery automatically via `list_tools()`
