"""
Streamlit Chat UI — Multi-Agent Orchestrator
Run locally: streamlit run app.py
Deploy: push to GitHub -> Streamlit Community Cloud -> set secrets (GROQ_API_KEY, TAVILY_API_KEY)
"""

import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
from orchestrator import build_graph

st.set_page_config(page_title="Multi-Agent Orchestrator", page_icon="🤖", layout="wide")

# ----------------------------------------------------------------------
# SECRETS -> ENV (Streamlit Cloud injects via st.secrets)
# ----------------------------------------------------------------------
import os
for key in ["GROQ_API_KEY", "TAVILY_API_KEY"]:
    if key in st.secrets:
        os.environ[key] = st.secrets[key]

# ----------------------------------------------------------------------
# INIT GRAPH (cached so it's built once per session)
# ----------------------------------------------------------------------
@st.cache_resource
def get_app():
    return build_graph()

app = get_app()

# ----------------------------------------------------------------------
# SESSION STATE
# ----------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []

st.title("🤖 Multi-Agent Orchestrator")
st.caption("Routes queries to: Research · Code · RAG · General agents (LangGraph + Groq)")

# render past messages
for msg in st.session_state.history:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    avatar = "🧑" if role == "user" else f"🤖 [{getattr(msg, 'name', 'agent')}]"
    with st.chat_message(role):
        if role == "assistant":
            st.caption(avatar)
        st.markdown(msg.content)

# ----------------------------------------------------------------------
# CHAT INPUT
# ----------------------------------------------------------------------
user_input = st.chat_input("Ask anything — research, code, or knowledge-base questions...")

if user_input:
    st.session_state.history.append(HumanMessage(content=user_input))
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Routing to the right agent..."):
            state = {"messages": st.session_state.history, "next_agent": "", "task_complete": False}

            for _ in range(6):
                state = app.invoke(state)
                if state.get("task_complete"):
                    break

            last_ai = next((m for m in reversed(state["messages"]) if isinstance(m, AIMessage)), None)

            if last_ai:
                st.caption(f"🤖 [{getattr(last_ai, 'name', 'agent')}]")
                st.markdown(last_ai.content)
                st.session_state.history.append(last_ai)
            else:
                st.error("No response generated. Check your API keys.")

# sidebar controls
with st.sidebar:
    st.header("Controls")
    if st.button("Clear conversation"):
        st.session_state.history = []
        st.rerun()
    st.markdown("---")
    st.markdown("**Agents**\n- 🔍 research_agent (Tavily)\n- 💻 code_agent\n- 📚 rag_agent\n- 💬 general_agent")
