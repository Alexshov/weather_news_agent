"""
Streamlit UI — Weather & News Agent
====================================
Run with:  python -m streamlit run app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import cast

# Load .env file if present (must happen before any os.environ reads)
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).parent / ".env", override=False)
except ImportError:
    pass  # python-dotenv not installed; keys must come from the environment

import streamlit as st

# ---------------------------------------------------------------------------
# Path setup — allow importing from sibling packages
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from agent.orchestrator import MCPSessionManager  # noqa: E402

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Weather & News Agent",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
.stChatMessage { border-radius: 12px; }
[data-testid="stSidebar"] .stTextInput input {
    font-family: monospace;
    font-size: 0.85em;
}
.agent-header {
    background: linear-gradient(135deg, #1a73e8 0%, #0d47a1 100%);
    padding: 1.2rem 1.5rem;
    border-radius: 12px;
    margin-bottom: 1.2rem;
    color: white;
}
.agent-header h1 { margin: 0; font-size: 1.6rem; }
.agent-header p  { margin: 0.3rem 0 0; opacity: 0.85; font-size: 0.95rem; }
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar — configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Configuration")
    st.divider()

    gemini_key = st.text_input(
        "Gemini API Key",
        value=os.environ.get("GEMINI_API_KEY", ""),
        type="password",
        help="Your Google Gemini key (free tier at https://aistudio.google.com). Also GEMINI_API_KEY env var.",
    )
    if gemini_key:
        os.environ["GEMINI_API_KEY"] = gemini_key

    gnews_key = st.text_input(
        "GNews API Key",
        value=os.environ.get("GNEWS_API_KEY", ""),
        type="password",
        help="Free key from https://gnews.io (no credit card). Also GNEWS_API_KEY env var.",
    )
    if gnews_key:
        os.environ["GNEWS_API_KEY"] = gnews_key

    model = st.selectbox(
        "Gemini Model",
        options=[
            "gemini-3.1-flash-lite-preview",
            "gemini-2.5-flash",
            "gemini-2.5-pro",
            "gemini-2.0-flash",
            "gemini-1.5-flash",
            "gemini-1.5-pro",
        ],
        index=0,
        help="gemini-3.1-flash-lite-preview is the latest lightweight model.",
    )

    st.divider()
    st.caption("**MCP Servers**")
    st.caption("🌦️ Open-Meteo (weather) — no key")
    st.caption("📰 GNews (news) — free key")
    st.divider()

    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        # Shut down existing MCP manager so a new one is created fresh
        mgr = st.session_state.get("mcp_manager")
        if mgr is not None:
            try:
                mgr.stop()
            except Exception:
                pass
        st.session_state.mcp_manager = None
        st.rerun()

    st.markdown(
        """
**Example questions**
- What is the weather in Tokyo right now?
- Give me a 5-day forecast for London.
- What are the latest tech news headlines?
- Search news about climate change.
- What's the weather in Sydney and recent news from Australia?
"""
    )

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
<div class="agent-header">
  <h1>🌤️ Weather &amp; News Agent</h1>
  <p>Powered by Google Gemini + MCP servers (Open-Meteo &amp; GNews)</p>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "mcp_manager" not in st.session_state:
    st.session_state.mcp_manager = None


# ---------------------------------------------------------------------------
# Lazy MCP manager startup
# ---------------------------------------------------------------------------
def _ensure_mcp_manager() -> MCPSessionManager | None:
    if not os.environ.get("GEMINI_API_KEY"):
        st.error(
            "Please enter your **Gemini API Key** in the sidebar (free at https://aistudio.google.com)."
        )
        return None
    if not os.environ.get("GNEWS_API_KEY"):
        st.error(
            "Please enter your **GNews API Key** in the sidebar "
            "(free at https://gnews.io — no credit card required)."
        )
        return None

    manager: MCPSessionManager | None = st.session_state.mcp_manager
    if manager is None:
        with st.spinner("Starting MCP servers…"):
            manager = MCPSessionManager()
            manager.start()
        st.session_state.mcp_manager = manager
        tool_names = [t["function"]["name"] for t in manager.tools]
        st.success(
            f"Connected — {len(tool_names)} tools available: {', '.join(tool_names)}"
        )
    return manager


# ---------------------------------------------------------------------------
# Render existing conversation history
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    role = msg["role"]
    content = msg["content"]
    with st.chat_message(role):
        if role == "assistant":
            lines = content.split("\n")
            tool_lines = [ln for ln in lines if ln.startswith("⚙️")]
            answer_lines = [ln for ln in lines if not ln.startswith("⚙️")]
            if tool_lines:
                with st.expander("🔧 Tool calls", expanded=False):
                    for tl in tool_lines:
                        st.caption(tl.replace("⚙️ ", ""))
            st.markdown("\n".join(answer_lines))
        else:
            st.markdown(content)

# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------
if prompt := st.chat_input("Ask about weather or news…"):
    manager = _ensure_mcp_manager()
    if manager is None:
        st.stop()

    # Append + render user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Build history (exclude the just-added user message)
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[:-1]
        if m["role"] in ("user", "assistant")
    ]

    # Stream the assistant reply
    with st.chat_message("assistant"):
        tool_status_placeholder = st.empty()
        answer_placeholder = st.empty()

        tool_lines_acc: list[str] = []
        answer_acc: list[str] = []

        assert manager is not None
        for chunk in manager.stream_response(
            user_message=prompt,
            history=history,  # type: ignore[arg-type]
            model=model,
        ):
            if chunk.startswith("⚙️"):
                tool_lines_acc.append(chunk)
                with tool_status_placeholder.container():
                    with st.expander("🔧 Tool calls", expanded=True):
                        for tl in tool_lines_acc:
                            st.caption(tl.replace("⚙️ ", "").strip())
            else:
                answer_acc.append(chunk)
                answer_placeholder.markdown("".join(answer_acc) + "▌")

        # Final render — remove streaming cursor
        answer_placeholder.markdown("".join(answer_acc))

    full_response = ("\n".join(tool_lines_acc) + "\n" + "".join(answer_acc)).strip()
    st.session_state.messages.append({"role": "assistant", "content": full_response})
