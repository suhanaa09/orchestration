"""
FastAPI backend — Multi-Agent Orchestrator
Run locally: uvicorn api:app --reload --port 8000
Test: curl -X POST localhost:8000/chat -H "Content-Type: application/json" -d '{"message":"latest AI news"}'
"""

import os
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage

from orchestrator import build_graph

app = FastAPI(title="Multi-Agent Orchestrator API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production
    allow_methods=["*"],
    allow_headers=["*"],
)

graph_app = build_graph()

# in-memory session store: {session_id: [messages]}
SESSIONS: dict[str, List[BaseMessage]] = {}


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = "default"


class ChatResponse(BaseModel):
    response: str
    agent: str
    session_id: str


@app.get("/health")
def health():
    return {"status": "ok", "groq_key_set": bool(os.environ.get("GROQ_API_KEY"))}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="message cannot be empty")

    history = SESSIONS.setdefault(req.session_id, [])
    history.append(HumanMessage(content=req.message))

    state = {"messages": history, "next_agent": "", "task_complete": False}
    for _ in range(6):
        state = graph_app.invoke(state)
        if state.get("task_complete"):
            break

    last_ai = next((m for m in reversed(state["messages"]) if isinstance(m, AIMessage)), None)
    if not last_ai:
        raise HTTPException(status_code=500, detail="No response generated")

    history.append(last_ai)
    SESSIONS[req.session_id] = history

    return ChatResponse(
        response=last_ai.content,
        agent=getattr(last_ai, "name", "unknown"),
        session_id=req.session_id,
    )


@app.post("/reset/{session_id}")
def reset(session_id: str):
    SESSIONS.pop(session_id, None)
    return {"status": "cleared", "session_id": session_id}
