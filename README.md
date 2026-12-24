# AI Knowledge Hub — Intelligent Document & Research Agent

An intelligent knowledge management and AI research assistant built with **React + Vite + Tailwind CSS**, **FastAPI + Pydantic**, **SQLAlchemy + PostgreSQL (Supabase + pgvector)**, **Sentence Transformers**, **LangGraph**, **Groq** (primary LLM provider), and **OpenRouter** (configurable fallback).

## Current Status: Phases 1–6 Complete + Groq Primary LLM Provider

- **Phase 1**: Modular repository structure, FastAPI configuration/health/system endpoints, React + Vite + Tailwind workspace layout.
- **Phase 2**: Supabase PostgreSQL database integration via SQLAlchemy, Supabase Auth Bearer token verification, user-scoped Collections & Document Metadata CRUD APIs, Dashboard summary endpoint, and live frontend integration.
- **Phase 3**: Document extraction (PDF, DOCX, PPTX, TXT), overlapping chunking, and local embeddings (`sentence-transformers/all-MiniLM-L6-v2`).
- **Phase 4**: Hybrid semantic + keyword retrieval (RRF), Smart Search, and cited RAG chat.
- **Phase 5**: Summarization, document comparison, Study Mode (MCQs, flashcards, short answers, grading), and Research Intelligence.
- **Phase 6**: Multi-step LangGraph Research Agent with tool budgets, persistence, and citation validation.
- **LLM Provider Routing**: Centralized `llm_service.py` with Groq as primary provider, configurable OpenRouter fallback, bounded retries with backoff, secret redaction, and isolated provider-specific parameters.

## Local Development (Windows)

### 1. Environment Setup

Copy the template and add your credentials (never commit `.env` files):

```powershell
Copy-Item .env.example .env
```

- **Backend (`.env` or `backend/.env`)**: set `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `DATABASE_URL`, and LLM provider credentials:

```env
LLM_PROVIDER=groq
LLM_FALLBACK_PROVIDER=openrouter
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=your_enabled_groq_model
OPENROUTER_API_KEY=your_openrouter_api_key
OPENROUTER_MODEL=meta-llama/llama-3.1-8b-instruct
LLM_TIMEOUT=120
LLM_MAX_RETRIES=2
```

  - Set `GROQ_MODEL` to a model currently enabled on your Groq account.
  - To switch primary provider back to OpenRouter, set `LLM_PROVIDER=openrouter` (and optionally `LLM_FALLBACK_PROVIDER=groq`).
  - To disable fallback, leave `LLM_FALLBACK_PROVIDER=` empty or set it to `none`.
  - `.env`, `backend/.env`, and `frontend/.env` are excluded from Git via `.gitignore`.
- **Frontend (`frontend/.env`)**: set only public client values `VITE_SUPABASE_URL` and `VITE_SUPABASE_ANON_KEY`. Never put `SUPABASE_SERVICE_ROLE_KEY`, `DATABASE_URL`, `GROQ_API_KEY`, or `OPENROUTER_API_KEY` in `frontend/.env`.

### 2. Run the FastAPI Backend

```powershell
cd backend
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Run backend tests:

```powershell
cd backend
python -m pytest -v
```

### 3. Run the React + Vite Frontend

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser. Vite proxies `/api` and `/health` requests to `http://127.0.0.1:8000`.
