# llm_client.py
import time
import os
from dataclasses import dataclass
from typing import Optional, Dict, Any
from openai import OpenAI

@dataclass
class LLMOk:
    answer: str
    usage: Optional[Dict[str, int]]
    attempts: int
    model: str

@dataclass
class LLMErr:
    code: str
    message: str
    http_status: int
    attempts: int

def _usage_to_dict(usage_obj: Any) -> Optional[Dict[str, int]]:
    if usage_obj is None:
        return None
    out: Dict[str, int] = {}
    for k in ("input_tokens", "output_tokens", "total_tokens"):
        v = getattr(usage_obj, k, None)
        if isinstance(v, int):
            out[k] = v
    if not out and isinstance(usage_obj, dict):
        for k in ("input_tokens", "output_tokens", "total_tokens"):
            v = usage_obj.get(k)
            if isinstance(v, int):
                out[k] = v
    return out or None

def _classify_exception(e: Exception) -> LLMErr:
    msg = str(e)
    low = msg.lower()

    if "api_key" in low or "must be set" in low:
        return LLMErr(code="AUTH", message="Missing or invalid API key", http_status=500, attempts=0)

    if "rate limit" in low or "429" in low or "too many requests" in low:
        return LLMErr(code="RATE_LIMIT", message="Rate limit from provider", http_status=429, attempts=0)

    if "timed out" in low or "timeout" in low:
        return LLMErr(code="TIMEOUT", message="Provider request timed out", http_status=504, attempts=0)

    if "500" in low or "502" in low or "503" in low or "504" in low or "server error" in low:
        return LLMErr(code="PROVIDER_5XX", message="Provider temporary error", http_status=503, attempts=0)

    if "bad request" in low or "400" in low:
        return LLMErr(code="BAD_REQUEST", message="Provider rejected request", http_status=502, attempts=0)

    if "unauthorized" in low or "401" in low or "forbidden" in low or "403" in low:
        return LLMErr(code="AUTH_PROVIDER", message="Provider auth/permission error", http_status=502, attempts=0)

    return LLMErr(code="UPSTREAM_UNAVAILABLE", message="Cannot reach provider (network or regional restriction)", http_status=502, attempts=0)

def ask_llm(
    client: OpenAI,
    model: str,
    question: str,
    *,
    system_prompt: str = "Answer briefly and clearly.",
    max_output_tokens: int = 300,
    timeout_s: float = 10.0,
    retries: int = 2,
    backoff_base_s: float = 0.5,
    backoff_max_s: float = 4.0,
) -> LLMOk | LLMErr:
    """
    timeout_s — таймаут одного запроса к провайдеру
    retries — сколько раз ПОВТОРЯЕМ при временных ошибках (не считая первую попытку)
    """

    # --- симуляция ошибок провайдера (для теста сервиса, без реального запроса) ---
    # Вариант A: по env
    sim = os.getenv("SIMULATE_PROVIDER_ERROR", "").upper().strip()
    # Вариант B: по магическому префиксу вопроса (удобно из Swagger)
    if question.startswith("__SIM__"):
        sim = question.replace("__SIM__", "").strip().upper()

    if sim in ("TIMEOUT", "RATE_LIMIT", "PROVIDER_5XX", "AUTH_PROVIDER", "UPSTREAM_UNAVAILABLE"):
        mapping = {
            "TIMEOUT": ("TIMEOUT", "Provider request timed out (simulated)", 504),
            "RATE_LIMIT": ("RATE_LIMIT", "Rate limit from provider (simulated)", 429),
            "PROVIDER_5XX": ("PROVIDER_5XX", "Provider temporary error (simulated)", 503),
            "AUTH_PROVIDER": ("AUTH_PROVIDER", "Provider auth/permission error (simulated)", 502),
            "UPSTREAM_UNAVAILABLE": ("UPSTREAM_UNAVAILABLE", "Cannot reach provider (simulated)", 502),
        }
        code, msg, hs = mapping[sim]
        return LLMErr(code=code, message=msg, http_status=hs, attempts=1)

    retryable_codes = {"RATE_LIMIT", "TIMEOUT", "PROVIDER_5XX", "UPSTREAM_UNAVAILABLE"}

    attempts = 0
    while True:
        attempts += 1
        try:
            resp = client.responses.create(
                model=model,
                input=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": question},
                ],
                max_output_tokens=max_output_tokens,
                timeout=timeout_s,
            )
            answer = (resp.output_text or "").strip()
            usage = _usage_to_dict(getattr(resp, "usage", None))
            return LLMOk(answer=answer, usage=usage, attempts=attempts, model=model)

        except Exception as e:
            err = _classify_exception(e)
            err.attempts = attempts

            # если это временная ошибка и есть ещё попытки — делаем backoff и повторяем
            if err.code in retryable_codes and attempts <= (retries + 1):
                sleep_s = min(backoff_base_s * (2 ** (attempts - 1)), backoff_max_s)
                time.sleep(sleep_s)
                continue

            # иначе — отдаем ошибку наружу (main превратит в твой JSON-контракт)
            return err