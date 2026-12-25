# TRAMSAI — FastAPI AI Engine for TRAMS

`TRAMSAI` is the isolated Python microservice for LLM orchestration, multilingual/Tanglish normalization (`en`, `ta`, `hi`, `tanglish`), approved TRAMS documentation retrieval (RAG), and meter/gauge/receipt vision extraction.

`TRAMSAI` has **no database credentials** and **no business permissions authority**: `TRAMSAPI` (.NET 10) authenticates users, enforces tenant isolation & RBAC, fetches live records via existing services, and executes writes only after explicit preview & confirmation.

## Setup (PowerShell)

```powershell
cd d:\workspace\NavShift\TRAMSAI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY and TRAMSAI_INTERNAL_KEY
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

## Run Tests

```powershell
pytest -v
```

## Prevent Idle Sleep on Render Free Tier

Render Free Web Services spin down after 15 minutes of inactivity. Use any of these automatic triggers (kept below 15 minutes, e.g., every 14 minutes):

1. **GitHub Actions Cron** ([.github/workflows/keep-ai-awake.yml](.github/workflows/keep-ai-awake.yml)): Automatically runs every 14 minutes (`7,21,35,49 * * * *`) to call `/health` (and `/api/v1/warmup` if `TRAMSAI_INTERNAL_KEY` secret is set) plus `TRAMSAPI /api/health?wakeAi=true`.
2. **TRAMSAPI Background Worker** (`AiKeepAliveHostedService`): Pings `/health` & `/api/v1/warmup` every `AiSettings:KeepAlive:IntervalMinutes` (default `14` minutes).
3. **Free External Uptime Monitor** (e.g., cron-job.org / UptimeRobot every 10–14 min): Point a `GET` monitor to `https://tramsai.onrender.com/health` or `HEAD` to `https://tramsai.onrender.com/ping` (zero LLM token cost).
