# research-assistant
Multi-source research agent: FastAPI + LangGraph backend (hybrid dense/BM25 RAG over user PDFs in ChromaDB, arXiv, Semantic Scholar, Tavily) streaming over SSE to a React 19/Vite frontend. LLM is NVIDIA-hosted `nvidia/nemotron-3.5-lightning-30b-a3b` via langchain_openai, set in `backend/llm.py`.

## Map
- `backend/main.py` starts uvicorn; `backend/api/app.py` = app factory (CORS, rate limits, routers).
- `backend/api/routers/` research, literature, citations; `backend/api/agent/` (`agent.py` graph: Router node -> Agent node; `router.py` SSE `/agent/`).
- `backend/services/`, `backend/data_loaders/pdf_ingestion.py`, `backend/output_schemas/`, `backend/evals/` (`run_eval.py`, `eval_set.json`).
- `frontend/src/App.tsx` holds nearly all UI + SSE reader. `backend.md` / `frontend.md` = prose architecture notes (can lag the code).

## Run (from README / package.json)
- Backend: `cd backend; python -m venv .venv; pip install -r requirements.txt; python main.py` (port 8000).
- Frontend: `cd frontend; npm run dev` (also `build`, `lint`).
- Docker: `docker-compose.yml` (chromadb 8001, backend 8000, frontend 80).
- Tests: `backend/tests/test_endpoints.py` (runner not stated; presumably pytest). Eval: `BASE_URL=http://localhost:8000 python backend/evals/run_eval.py`.

## Env
- `backend/.env` (copy `.env.example`): NVIDIA_API_KEY (required), TAVILY_API_KEY, SEMANTIC_SCHOLAR_API_KEY, LANGCHAIN_* tracing, optional CHROMA_DB_DIR. Never print/commit it.

## Gotchas
- Backend uses local `chromadb.PersistentClient`, not the compose chromadb service (TODO in docker-compose.yml).
- Skip `frontend/node_modules`, `backend/chroma_db`, `backend/pdf-from-user` (user data).
