# AI Knowledge Hub — Intelligent Document & Research Agent

An intelligent knowledge management and AI research assistant built with **React + Vite + Tailwind CSS**, **FastAPI + Pydantic**, **SQLAlchemy + PostgreSQL (Supabase + pgvector)**, **Sentence Transformers**, **LangGraph**, and centralized **multi-provider LLM routing** (**Groq → Gemini → OpenRouter**, with optional local **Ollama** offline fallback) plus **per-user daily AI quotas**.

## Features & Status

- **Phase 1 — Platform Core**: Modular repository structure, FastAPI configuration, health/system status endpoints, and React + Vite + Tailwind workspace layout.
- **Phase 2 — Data & Auth**: Supabase PostgreSQL via SQLAlchemy, Supabase Auth Bearer token verification, user-scoped Collections & Document CRUD APIs, Dashboard summary, and live frontend integration.
- **Phase 3 — Document Pipeline**: Text extraction (PDF, DOCX, PPTX, TXT), overlapping chunking, and local embeddings (`sentence-transformers/all-MiniLM-L6-v2`).
- **Phase 4 — Hybrid Search & RAG**: Semantic + keyword retrieval (RRF), Smart Search, and cited RAG chat.
- **Phase 5 — Document Intelligence**: Summarization, two-document comparison, Study Mode (MCQs, flashcards, short answers, grading), and Research Intelligence.
- **Phase 6 — LangGraph Research Agent**: Multi-step stateful agent with tool budgets, session persistence, SSE streaming with disconnect cancellation, and citation validation.
- **Multi-Provider Free-Tier Fallback**: Centralized `llm_service.py` routing across **Groq** (primary) → **Google Gemini** (OpenAI-compatible free tier) → **OpenRouter** → optional local **Ollama**, with automatic skipping of unconfigured providers, bounded retries/backoff, circuit-breaker cooldowns, and secret redaction.
- **Per-User Daily Quotas**: Supabase-backed `user_daily_usage` tracking with per-user daily limits, UTC midnight reset, automatic refund on server/LLM failures, concurrent research-agent slot limiting, graceful in-memory fallback if migration `006` hasn't been applied yet, and `GET /api/v1/system/quota`.
- **Docker Support**: Production-ready `Dockerfile` definitions for backend/frontend and `docker-compose.yml`.

## Multi-Provider LLM Routing

Configure an ordered fallback chain in `backend/.env` (or root `.env`):

```env
LLM_PROVIDER=groq
LLM_FALLBACK_PROVIDERS=gemini,openrouter
LLM_TIMEOUT=120
LLM_MAX_RETRIES=2
LLM_COOLDOWN_SECONDS=60

# Groq (Primary)
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=your_enabled_groq_model
GROQ_FALLBACK_MODEL=

# Google Gemini (OpenAI-compatible free-tier fallback)
GEMINI_API_KEY=your_gemini_api_key
GEMINI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
GEMINI_MODEL=gemini-2.5-flash

# OpenRouter (Secondary fallback)
OPENROUTER_API_KEY=your_openrouter_api_key
OPENROUTER_MODEL=meta-llama/llama-3.1-8b-instruct

# Ollama (Optional local offline last-resort fallback — leave OLLAMA_MODEL empty to disable)
OLLAMA_BASE_URL=http://127.0.0.1:11434/v1
OLLAMA_MODEL=
OLLAMA_TIMEOUT_SECONDS=90
OLLAMA_CONNECT_TIMEOUT_SECONDS=2
OLLAMA_NUM_CTX=8192
```

- Unconfigured providers in `LLM_FALLBACK_PROVIDERS` are skipped automatically.
- To include local Ollama as the last resort, set `LLM_FALLBACK_PROVIDERS=gemini,openrouter,ollama` and `OLLAMA_MODEL=qwen2.5:3b` (recommended for 16GB DDR4 CPU-only machines).
- Legacy single-provider `LLM_FALLBACK_PROVIDER` remains supported when `LLM_FALLBACK_PROVIDERS` is left blank.
- To disable all fallbacks, set `LLM_FALLBACK_PROVIDERS=none`.
- Verify your active chain at `GET /api/v1/system/status` (`integrations.llm_provider_chain`).

## Per-User Daily Quotas

Default limits are tuned for **~10 active users** sharing free-tier API pools and reset daily at `00:00 UTC` (set any value to `0` for unlimited):

| Feature | Environment Variable | Default / User / Day |
|---|---|---|
| RAG Chat | `USER_DAILY_CHAT_LIMIT` | `30` |
| Summarizer | `USER_DAILY_SUMMARY_LIMIT` | `10` |
| Document Comparison | `USER_DAILY_COMPARE_LIMIT` | `5` |
| Study Mode | `USER_DAILY_STUDY_LIMIT` | `8` |
| Research Intelligence | `USER_DAILY_RESEARCH_LIMIT` | `5` |
| Research Agent | `USER_DAILY_AGENT_LIMIT` | `3` |
| Concurrent Agent Runs | `USER_MAX_CONCURRENT_AGENT_RUNS` | `1` active per user |

- Toggle globally with `USER_QUOTA_ENABLED=true|false`.
- Apply [`backend/app/database/migrations/006_user_daily_quotas.sql`](backend/app/database/migrations/006_user_daily_quotas.sql) once in the **Supabase SQL Editor** to create the RLS-protected `user_daily_usage` table for persistent tracking across restarts.
- Authenticated users can inspect their usage and remaining limits at `GET /api/v1/system/quota`.

## Local Development (Windows)

### 1. Environment Setup

Copy the template and fill in your credentials (never commit `.env` files):

```powershell
Copy-Item .env.example .env
```

- **Backend (`.env` or `backend/.env`)**: set `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `DATABASE_URL`, and your LLM provider keys shown above.
- **Frontend (`frontend/.env`)**: set only public client values `VITE_SUPABASE_URL` and `VITE_SUPABASE_ANON_KEY`. Never put `SUPABASE_SERVICE_ROLE_KEY`, `DATABASE_URL`, `GROQ_API_KEY`, `GEMINI_API_KEY`, or `OPENROUTER_API_KEY` in `frontend/.env`.
- `.env`, `backend/.env`, and `frontend/.env` are excluded from Git via `.gitignore`.

### 2. Run the FastAPI Backend

```powershell
cd backend
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Run backend tests (from the repo root or `backend/`):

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

### 4. Run with Docker Compose

`docker-compose.yml` loads `./backend/.env` automatically. After pulling or updating backend code, rebuild and start the containers:

```powershell
docker compose up --build -d
```

## Database Migrations

Run the idempotent SQL scripts in `backend/app/database/migrations/` inside your Supabase SQL Editor when initializing or upgrading a project:

- `003_phase3_ingestion.sql`
- `004_phase5_material_types.sql`
- `005_phase6_agent_sessions.sql`
- `006_user_daily_quotas.sql`

## Key System Endpoints

- `GET /health` — Service liveness probe.
- `GET /api/v1/system/status` — Non-sensitive DB connectivity, embedding model, active LLM provider chain, and quota enabled status.
- `GET /api/v1/system/quota` — Authenticated user's per-feature daily quota usage, remaining count, and UTC reset time.
