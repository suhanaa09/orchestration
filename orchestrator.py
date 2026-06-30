"""
Multi-Agent Orchestration System (LangGraph + Groq)
=====================================================
Supervisor-routed architecture with specialized task agents:
  - Research Agent  -> Tavily web search
  - Code Agent      -> code generation / debugging
  - RAG Agent       -> FAISS + BM25 hybrid retrieval (plug in your index)
  - General Agent   -> fallback / conversational

Install:
    pip install langgraph langchain-groq langchain-core tavily-python \
                sentence-transformers faiss-cpu rank-bm25 python-dotenv

Set env vars: GROQ_API_KEY, TAVILY_API_KEY
"""

import os
from typing import TypedDict, Annotated, Sequence, Literal
import operator

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from tavily import TavilyClient

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
GROQ_MODEL = "llama-3.1-70b-versatile"
llm = ChatGroq(model=GROQ_MODEL, api_key=os.environ.get("GROQ_API_KEY"), temperature=0)
tavily = TavilyClient(api_key=os.environ.get("TAVILY_API_KEY", ""))

AGENT_NAMES = ["research_agent", "code_agent", "rag_agent", "general_agent"]


# ----------------------------------------------------------------------
# STATE
# ----------------------------------------------------------------------
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    next_agent: str
    task_complete: bool


# ----------------------------------------------------------------------
# SUPERVISOR NODE — decides which agent handles the query
# ----------------------------------------------------------------------
SUPERVISOR_PROMPT = """You are a supervisor routing user queries to the correct specialized agent.

Agents available:
- research_agent: real-time info, news, web facts, current events
- code_agent: writing, debugging, explaining code
- rag_agent: questions answerable from internal knowledge base / documents
- general_agent: greetings, casual chat, anything else

Reply with ONLY one word: the agent name to call next, or FINISH if the task is fully answered.
"""

def supervisor_node(state: AgentState) -> AgentState:
    messages = [SystemMessage(content=SUPERVISOR_PROMPT)] + list(state["messages"])
    response = llm.invoke(messages)
    decision = response.content.strip().lower().replace(" ", "_")

    if "finish" in decision:
        return {"next_agent": "FINISH", "task_complete": True, "messages": []}

    matched = next((a for a in AGENT_NAMES if a in decision), "general_agent")
    return {"next_agent": matched, "task_complete": False, "messages": []}


# ----------------------------------------------------------------------
# AGENT NODES
# ----------------------------------------------------------------------
def research_agent(state: AgentState) -> AgentState:
    query = state["messages"][-1].content
    try:
        results = tavily.search(query=query, max_results=5)
        context = "\n".join(f"- {r['title']}: {r['content'][:300]}" for r in results.get("results", []))
    except Exception as e:
        context = f"[Tavily search failed: {e}]"

    prompt = f"Using this web search context, answer the user's question concisely.\n\nContext:\n{context}\n\nQuestion: {query}"
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"messages": [AIMessage(content=response.content, name="research_agent")], "next_agent": "", "task_complete": False}


def code_agent(state: AgentState) -> AgentState:
    query = state["messages"][-1].content
    prompt = f"You are an expert software engineer. Provide complete, working, copy-paste-ready code for:\n\n{query}"
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"messages": [AIMessage(content=response.content, name="code_agent")], "next_agent": "", "task_complete": False}


def rag_agent(state: AgentState) -> AgentState:
    """
    Plug in your existing hybrid retriever here (FAISS + BM25 + RRF).
    This stub shows the integration point — replace `retrieve()` with
    your real index lookup.
    """
    query = state["messages"][-1].content

    def retrieve(q: str, k: int = 5):
        # TODO: replace with your FAISS + BM25 + RRF hybrid retriever
        return ["[Document chunk placeholder — wire up your retriever here]"]

    docs = retrieve(query)
    context = "\n".join(docs)
    prompt = f"Answer using only this retrieved context. If insufficient, say so.\n\nContext:\n{context}\n\nQuestion: {query}"
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"messages": [AIMessage(content=response.content, name="rag_agent")], "next_agent": "", "task_complete": False}


def general_agent(state: AgentState) -> AgentState:
    response = llm.invoke(list(state["messages"]))
    return {"messages": [AIMessage(content=response.content, name="general_agent")], "next_agent": "", "task_complete": False}


# ----------------------------------------------------------------------
# ROUTING LOGIC
# ----------------------------------------------------------------------
def route_after_supervisor(state: AgentState) -> Literal["research_agent", "code_agent", "rag_agent", "general_agent", "__end__"]:
    if state["next_agent"] == "FINISH":
        return END
    return state["next_agent"]


# ----------------------------------------------------------------------
# BUILD GRAPH
# ----------------------------------------------------------------------
def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("supervisor", supervisor_node)
    graph.add_node("research_agent", research_agent)
    graph.add_node("code_agent", code_agent)
    graph.add_node("rag_agent", rag_agent)
    graph.add_node("general_agent", general_agent)

    graph.set_entry_point("supervisor")

    graph.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "research_agent": "research_agent",
            "code_agent": "code_agent",
            "rag_agent": "rag_agent",
            "general_agent": "general_agent",
            END: END,
        },
    )

    # each agent reports back to supervisor to decide if more work is needed
    for agent in AGENT_NAMES:
        graph.add_edge(agent, "supervisor")

    return graph.compile()


# ----------------------------------------------------------------------
# RUN
# ----------------------------------------------------------------------
if __name__ == "__main__":
    app = build_graph()

    print("Multi-Agent Orchestrator ready. Type 'exit' to quit.\n")
    history = []

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("exit", "quit"):
            break

        history.append(HumanMessage(content=user_input))
        state = {"messages": history, "next_agent": "", "task_complete": False}

        # safety cap to avoid infinite supervisor loops
        for _ in range(6):
            state = app.invoke(state)
            if state.get("task_complete"):
                break

        last_ai = next((m for m in reversed(state["messages"]) if isinstance(m, AIMessage)), None)
        if last_ai:
            print(f"\n[{last_ai.name}]: {last_ai.content}\n")
            history.append(last_ai)
