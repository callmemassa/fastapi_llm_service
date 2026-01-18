import time
import uuid
import logging
from typing import Optional
from pathlib import Path

from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

import os
MODEL_NAME = os.getenv("MODEL_NAME")
if not MODEL_NAME:
    raise RuntimeError("MODEL_NAME is not set in environment")
TIMEOUT_S = float(os.getenv("TIMEOUT_S", "10"))
RETRIES = int(os.getenv("RETRIES", "2"))
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "300"))

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.status import (
    HTTP_200_OK,
    HTTP_400_BAD_REQUEST,
    HTTP_422_UNPROCESSABLE_CONTENT,
    HTTP_429_TOO_MANY_REQUESTS,
    HTTP_500_INTERNAL_SERVER_ERROR,
    HTTP_504_GATEWAY_TIMEOUT,
    HTTP_503_SERVICE_UNAVAILABLE,
    HTTP_502_BAD_GATEWAY,
)

from pydantic import BaseModel
from openai import OpenAI

from llm_client import ask_llm, LLMOk, LLMErr


# ---------- logging ----------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger("api")

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)

# ---------- app ----------
app = FastAPI()

# API key is expected in OPENAI_API_KEY environment variable
client = OpenAI()



# ---------- schemas ----------
class AskRequest(BaseModel):
    question: str


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int
    total_tokens: int


class ApiError(BaseModel):
    code: str
    message: str


class AskResponse(BaseModel):
    ok: bool
    request_id: str
    answer: Optional[str]
    model: str
    usage: Optional[Usage]
    latency_ms: int
    error: Optional[ApiError]


def _status_from_error_code(code: str) -> int:
    c = (code or "").upper()

    if c in ("INVALID_INPUT", "EMPTY_QUESTION", "BAD_REQUEST"):
        return HTTP_400_BAD_REQUEST

    if c in ("VALIDATION_ERROR",):
        return HTTP_422_UNPROCESSABLE_CONTENT

    if c in ("RATE_LIMIT", "TOO_MANY_REQUESTS"):
        return HTTP_429_TOO_MANY_REQUESTS

    if c in ("TIMEOUT", "REQUEST_TIMEOUT"):
        return HTTP_504_GATEWAY_TIMEOUT

    if c in ("UPSTREAM_5XX", "OPENAI_5XX"):
        return HTTP_502_BAD_GATEWAY

    if c in ("UPSTREAM_UNAVAILABLE", "SERVICE_UNAVAILABLE"):
        return HTTP_503_SERVICE_UNAVAILABLE

    return HTTP_500_INTERNAL_SERVER_ERROR


# ---------- routes ----------
@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    request_id = str(uuid.uuid4())
    question = (req.question or "").strip()

    # Fail-fast: empty input
    if not question:
        err = ApiError(code="INVALID_INPUT", message="question is empty")
        return JSONResponse(
            status_code=HTTP_400_BAD_REQUEST,
            content=AskResponse(
                ok=False,
                request_id=request_id,
                answer=None,
                model=MODEL_NAME,
                usage=None,
                latency_ms=0,
                error=err,
            ).model_dump()
        )

    t0 = time.perf_counter()
    log.info(
        "REQ /ask | request_id=%s | model=%s | q_len=%s",
        request_id, MODEL_NAME, len(question)
    )

    # timeout/retries are configured here and applied by llm_client.py
    result = ask_llm(
        client=client,
        model=MODEL_NAME,
        question=question,
        timeout_s=TIMEOUT_S,
        retries=RETRIES,
        max_output_tokens=MAX_OUTPUT_TOKENS,
    )

    latency_ms = int((time.perf_counter() - t0) * 1000)

    if isinstance(result, LLMOk):
        # Extract answer text (supports different result shapes across implementations)
        answer = (
            getattr(result, "answer", None)
            or getattr(result, "text", None)
            or getattr(result, "output_text", None)
            or ""
        ).strip()

        usage_dict = getattr(result, "usage", None) or {}
        usage_model = Usage(**usage_dict) if isinstance(usage_dict, dict) else None
        model_used = getattr(result, "model", MODEL_NAME)

        tokens_total = usage_dict.get("total_tokens")

        log.info(
            "RES /ask | request_id=%s | model=%s | status=success | latency_ms=%s | tokens_total=%s | attempts=%s",
            request_id,
            model_used,
            latency_ms,
            tokens_total,
            getattr(result, "attempts", None),
        )

        return JSONResponse(
            status_code=HTTP_200_OK,
            content=AskResponse(
                ok=True,
                request_id=request_id,
                answer=answer,
                model=model_used,
                usage=usage_model,
                latency_ms=latency_ms,
                error=None,
            ).model_dump()
        )

        # LLMErr: return the same response contract with an appropriate HTTP status code
    if isinstance(result, LLMErr):
        err = ApiError(code=result.code, message=result.message)
        code = getattr(result, "code", None) or "OPENAI_ERROR"
        message = getattr(result, "message", None) or "LLM request failed"

        log.info(
            "RES /ask | request_id=%s | model=%s | status=error | latency_ms=%s | tokens_total=%s | attempts=%s | code=%s",
            request_id,
            MODEL_NAME,
            latency_ms,
            None,
            getattr(result, "attempts", None),
            code,
        )
        return JSONResponse(
            status_code=result.http_status,
            content=AskResponse(
                ok=False,
                request_id=request_id,
                answer=None,
                model=MODEL_NAME,
                usage=None,
                latency_ms=latency_ms,
                error=err,
            ).model_dump()
        )

    if c in ("AUTH", "AUTH_PROVIDER"):
        return HTTP_502_BAD_GATEWAY  # or 401

        # Defensive fallback: unexpected result type
    err = ApiError(code="INTERNAL_ERROR", message="Unexpected result type from ask_llm")
    return JSONResponse(
        status_code=HTTP_500_INTERNAL_SERVER_ERROR,
        content=AskResponse(
            ok=False,
            request_id=request_id,
            answer=None,
            model=MODEL_NAME,
            usage=None,
            latency_ms=latency_ms,
            error=err,
        ).model_dump()
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc: RequestValidationError):
    request_id = str(uuid.uuid4())
    err = ApiError(code="VALIDATION_ERROR", message="Invalid request body")
    return JSONResponse(
        status_code=HTTP_422_UNPROCESSABLE_CONTENT,
        content=AskResponse(
            ok=False,
            request_id=request_id,
            answer=None,
            model=MODEL_NAME,
            usage=None,
            latency_ms=0,
            error=err,
        ).model_dump()
    )


@app.get("/")
def root():
    return {"ok": True}