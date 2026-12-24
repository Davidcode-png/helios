# Helios - Evidence-Grounded VideoQA Agent

**Live demo:** [https://helios-nu-one.vercel.app/](https://helios-nu-one.vercel.app/)

Helios answers questions about short videos by investigating sampled frames with vision tools, then
returns an evidence-grounded answer. Every run shows the sampled timeline, tool observations,
controller trace and imputed cost breakdown.

## How it works

1. Upload a short video (≤ 90 s, ≤ 40 MB) or pick a bundled sample.
2. The backend samples up to 16 frames with PyAV and runs one of two strategies:
   - **`one_shot`** - sends a labelled storyboard to the vision model for an answer.
   - **`agent`** - a Gemini controller selects tools (`look`, `storyboard`, `scan`) over frames and
     stops with a grounded final answer.
3. Watch live progress, then inspect frames, source video, evidence, trace and cost.

Anonymous visitors get **3 free prompts**. Sign in with a username and email via a Brevo magic
link, then bring your own Roboflow API key for more runs. Runs and media are isolated per user or
visitor.

## Tools & technologies

| Area | Stack |
| --- | --- |
| Frontend | React 19, TypeScript, Vite 8, Oxygen, lucide-react |
| Backend | Python 3.11, FastAPI, Uvicorn, Pydantic v2, httpx, PyAV, Pillow |
| Vision model | Roboflow Serverless hosted VLM `qwen3vl-2b-instruct` |
| Agent controller | Google Gemini API `gemini-3.5-flash-lite` (`thinkingLevel: minimal`) |
| Auth | Brevo magic-link email, hashed Bearer sessions, Neon Postgres via `psycopg` (SQLite fallback locally) |
| Hosting | Vercel (frontend), Render (backend), Neon (auth database) |
| Cost tracking | JSONL ledger with `helios-cost`, imputed USD at provider list prices |
| Testing & lint | pytest, ruff |

Optional self-hosted VLM path: `modal_app/` pins `cyankiwi/Qwen3-VL-8B-Instruct-AWQ-4bit` on a
Modal L4 with vLLM 0.21.0 (currently paused while Modal billing is unavailable).

## Run locally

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

Useful commands:

```bash
uv run pytest                 # tests (no network/GPU needed)
uv run ruff check src tests   # lint
uv run helios-bench           # one-shot baseline on synthetic cases
uv run helios-bench --strategy agent
uv run helios-cost            # printed cost ledger summary
```

## Deployment

- **Frontend (Vercel):** root directory `frontend`, build `npm run build`, output `dist`, and
  `VITE_API_BASE_URL=https://<render-service>.onrender.com/api/v1`.
- **Backend (Render):** uses `render.yaml`. Set `ROBOFLOW_API_KEY`, `GEMINI_API_KEY`,
  `BREVO_API_KEY`, `BREVO_SENDER_EMAIL`, `HELIOS_FRONTEND_URL`, `BACKEND_CORS_ORIGINS`, and the
  pooled Neon `DATABASE_URL`.
- Auth data (users, sessions, magic links, trial counts) persists in Neon; run files, media and the
  ledger remain on Render's ephemeral filesystem.
