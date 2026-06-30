# Multi-Agent Orchestrator — Deployment

## Files
- `orchestrator.py` — LangGraph supervisor + agents (core logic, no CLI dependency needed)
- `app.py` — Streamlit chat UI
- `api.py` — FastAPI REST backend
- `requirements.txt`
- `.streamlit/secrets.toml` — local secrets template (DO NOT commit real keys)

## 1. Streamlit Community Cloud (Chat UI)
1. Push this folder to a GitHub repo (root must contain `app.py`, `orchestrator.py`, `requirements.txt`).
2. Go to https://share.streamlit.io -> New app -> select repo/branch -> main file: `app.py`.
3. In app settings -> **Secrets**, paste:
   ```
   GROQ_API_KEY = "sk-..."
   TAVILY_API_KEY = "tvly-..."
   ```
4. Deploy. Cloud installs `requirements.txt` automatically.

## 2. API (FastAPI) — for programmatic / OmniAssist integration
Streamlit Cloud only serves the Streamlit app, not FastAPI. Options for the API:
- **Render / Railway / Fly.io** (free tiers available): connect repo, set start command:
  ```
  uvicorn api:app --host 0.0.0.0 --port $PORT
  ```
  Add `GROQ_API_KEY` / `TAVILY_API_KEY` as environment variables in the platform dashboard.
- **Local/VM with Docker** — see `Dockerfile` below if you want containerized deployment.

## 3. Local test before deploying
```bash
pip install -r requirements.txt
export GROQ_API_KEY=sk-...
export TAVILY_API_KEY=tvly-...

# UI
streamlit run app.py

# API (separate terminal)
uvicorn api:app --reload --port 8000
curl -X POST localhost:8000/chat -H "Content-Type: application/json" -d '{"message":"hi"}'
```

## Notes
- Both `app.py` and `api.py` import the same `orchestrator.py` — one source of truth for agent logic.
- `rag_agent` in `orchestrator.py` still has the retriever stub — wire up your FAISS+BM25+RRF index before deploying if RAG queries are expected.
- Session memory in `api.py` is in-memory (resets on server restart). Swap in Redis/DB for persistence if needed.
