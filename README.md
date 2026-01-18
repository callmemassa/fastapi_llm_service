```md
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-ready-green)

# FastAPI LLM Service (OpenAI API)

Production-minded FastAPI service that sends a question to an OpenAI model and returns a strict, structured JSON response.
Includes: response contract, retries, timeouts, error mapping, and readable logs with request_id.

## Features
- POST /ask → asks LLM and returns stable JSON contract
- Retries + backoff for temporary provider errors
- Timeout protection
- Fail-fast validation for bad input
- Proper HTTP status codes (400 / 422 / 429 / 5xx)
- Logging: request_id, model, latency, tokens_total, attempts, status

---

## Project structure

.
├── main.py
├── llm_client.py
├── requirements.txt
├── .env.example
├── .gitignore
└── .env               # local only (NOT committed)

---

## Quickstart (local)

### 1) Create & activate venv
```bash
python3 -m venv .venv
source .venv/bin/activate

2) Install dependencies

pip install -r requirements.txt

3) Configure environment variables

Create .env from example:

cp .env.example .env

Open .env and set your values.

Example:

OPENAI_API_KEY=sk-...
MODEL_NAME=gpt-4.1-mini
TIMEOUT_S=10
RETRIES=2
MAX_OUTPUT_TOKENS=300

#### Example request (cURL)
```bash
curl -X POST http://127.0.0.1:8001/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What is an LLM?"}'

.env is private. Never commit it.

4) Run server

python -m uvicorn main:app --reload --port 8001

Open Swagger UI:
 • http://127.0.0.1:8001/docs

⸻

API

POST /ask

Request

{
  "question": "Tell me a short story"
}

Success response (200)

{
  "ok": true,
  "request_id": "uuid",
  "answer": "…",
  "model": "gpt-4.1-mini",
  "usage": {
    "input_tokens": 20,
    "output_tokens": 88,
    "total_tokens": 108
  },
  "latency_ms": 1875,
  "error": null
}

Error response (shape is always the same)

{
  "ok": false,
  "request_id": "uuid",
  "answer": null,
  "model": "gpt-4.1-mini",
  "usage": null,
  "latency_ms": 0,
  "error": {
    "code": "INVALID_INPUT",
    "message": "question is empty"
  }
}


⸻

Environment variables

Variable                Meaning                     Example
OPENAI_API_KEY          OpenAI API key              sk-...
MODEL_NAME              Model id                    gpt-4.1-mini
TIMEOUT_S               Provider timeout (sec)      10
RETRIES                 Retry attempts              2
MAX_OUTPUT_TOKENS       Max model output tokens     300


⸻

Notes
 • If you change .env, restart the server.
 • Retries/backoff happen inside llm_client.py.
 • Logs are server-side (terminal) and include request_id for tracing.