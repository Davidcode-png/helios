# Helios

**Live demo:** [https://helios-nu-one.vercel.app/](https://helios-nu-one.vercel.app/)

This is my playground for experimenting with grounded video question answering and agentic tooling, using Gemini as the controller. I wanted to see whether letting a model decide what to inspect next leads to better, more auditable answers than simply sending a single storyboard to a vision model.

So Helios takes a short video, samples frames, and either sends a labelled storyboard to a hosted VLM (`one_shot`) or lets a Gemini controller call vision tools (`look`, `storyboard`, `scan`) over several steps before answering (`agent`). Every run keeps the receipts: sampled frames, tool observations, controller trace, token usage and imputed cost.

## What I'm experimenting with

- Whether an agentic loop actually improves video QA accuracy over a one-shot baseline.
- How to make answers grounded in visible evidence instead of model guesswork.
- Running the whole loop on free or cheap hosted models without a local GPU.
- Keeping costs visible per run so experiments stay within a tiny budget.
- Turning the investigation trace into something you can actually inspect in a web UI.

The current demo supports short video uploads (up to 90 seconds and 40 MB) and bundled sample clips. Anonymous visitors get 3 free prompts; after that you can sign in with a magic link and bring your own Roboflow API key.

## Tools, technologies and models

| Area | What I used |
| --- | --- |
| Frontend | React 19, TypeScript, Vite 8, Oxygen, lucide-react |
| Backend | Python 3.11, FastAPI, Uvicorn, Pydantic v2, httpx, PyAV, Pillow |
| Vision model | Roboflow Serverless hosted VLM `qwen3vl-2b-instruct` |
| Agent controller | Google Gemini API `gemini-3.5-flash-lite` (`thinkingLevel: minimal`) |
| Auth | Brevo magic-link email, hashed Bearer sessions, Neon Postgres via `psycopg` (SQLite locally) |
| Hosting | Vercel for the frontend, Render for the backend, Neon for auth data |
| Costs | JSONL ledger and `helios-cost`, valued at provider list prices |
| Tests and lint | pytest, ruff |

There is also an optional self-hosted path in `modal_app/` pinning `cyankiwi/Qwen3-VL-8B-Instruct-AWQ-4bit` on a Modal L4 with vLLM 0.21.0, currently paused while Modal billing is unavailable.

## Running it locally

```bash
uv sync
# Add ROBOFLOW_API_KEY, GEMINI_API_KEY, BREVO_API_KEY and BREVO_SENDER_EMAIL to .env
# Optional: DATABASE_URL=postgresql://... for Neon/Postgres auth; otherwise SQLite is used
uv run helios-web --host 127.0.0.1 --port 8000
```

```bash
cd frontend
npm install
npm run dev
```

Handy commands:

```bash
uv run pytest                 # tests (no network or GPU needed)
uv run ruff check src tests   # lint
uv run helios-bench           # one-shot baseline on synthetic cases
uv run helios-bench --strategy agent
uv run helios-cost            # printed cost ledger summary
```

## Deployment notes

- **Frontend (Vercel):** root directory `frontend`, build `npm run build`, output `dist`, and `VITE_API_BASE_URL=https://<render-service>.onrender.com/api/v1`.
- **Backend (Render):** uses `render.yaml`. Set `ROBOFLOW_API_KEY`, `GEMINI_API_KEY`, `BREVO_API_KEY`, `BREVO_SENDER_EMAIL`, `HELIOS_FRONTEND_URL`, `BACKEND_CORS_ORIGINS`, and the pooled Neon `DATABASE_URL`.
- Auth data persists in Neon; run files, media and the cost ledger stay on Render's ephemeral filesystem.
