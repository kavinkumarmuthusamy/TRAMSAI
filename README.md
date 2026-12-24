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
