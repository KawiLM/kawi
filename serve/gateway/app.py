"""Gateway Lauca di VPS: proxy ke llama.cpp server, catat percakapan + feedback.

Jalankan: uvicorn app:app --host 0.0.0.0 --port 8000
Env: LLAMA_URL, MODEL_NAME, DB_PATH, API_KEYS (dipisah koma, kosong = publik),
     RATE_LIMIT_PER_MIN, MAX_TOKENS
"""

from __future__ import annotations

import os
import time
from collections import defaultdict, deque
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from lauca.feedback import FeedbackStore

LLAMA_URL = os.getenv("LLAMA_URL", "http://llama:8080")
MODEL_NAME = os.getenv("MODEL_NAME", "lauca")
DB_PATH = os.getenv("DB_PATH", "/data/lauca.sqlite")
API_KEYS = {k.strip() for k in os.getenv("API_KEYS", "").split(",") if k.strip()}
RATE = int(os.getenv("RATE_LIMIT_PER_MIN", "20"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "512"))
SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    "Kamu adalah Lauca, asisten AI berbahasa Indonesia yang ramah, santai tapi sopan, "
    "ringkas, dan jujur soal keterbatasan.",
)

Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
store = FeedbackStore(DB_PATH)
app = FastAPI(title="Lauca Gateway")
_hits: dict[str, deque] = defaultdict(deque)


class Msg(BaseModel):
    role: str
    content: str = Field(max_length=8000)


class ChatReq(BaseModel):
    messages: list[Msg] = Field(min_length=1, max_length=20)
    temperature: float = 0.7
    max_tokens: int | None = None
    consent: bool = False  # boleh dipakai untuk melatih Lauca?


class FeedbackReq(BaseModel):
    turn_id: str
    rating: int  # 1 = bagus, -1 = buruk
    correction: str | None = Field(default=None, max_length=8000)


def _guard(request: Request) -> None:
    if API_KEYS:
        auth = request.headers.get("authorization", "")
        if auth.removeprefix("Bearer ").strip() not in API_KEYS:
            raise HTTPException(401, "API key tidak valid")
    ip = request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "?")
    q, now = _hits[ip], time.time()
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= RATE:
        raise HTTPException(429, "Terlalu banyak permintaan, coba lagi sebentar")
    q.append(now)


@app.get("/health")
async def health():
    async with httpx.AsyncClient(timeout=5) as c:
        try:
            r = await c.get(f"{LLAMA_URL}/health")
            llama = r.status_code == 200
        except httpx.HTTPError:
            llama = False
    return {"ok": True, "llama": llama, "model": MODEL_NAME}


@app.post("/v1/chat/completions")
async def chat(req: ChatReq, request: Request):
    _guard(request)
    msgs = [m.model_dump() for m in req.messages if m.role in ("user", "assistant")]
    if not msgs or msgs[-1]["role"] != "user":
        raise HTTPException(400, "pesan terakhir harus dari user")
    full = [{"role": "system", "content": SYSTEM_PROMPT}] + msgs
    body = {"model": MODEL_NAME, "messages": full, "temperature": req.temperature,
            "max_tokens": min(req.max_tokens or MAX_TOKENS, MAX_TOKENS)}
    async with httpx.AsyncClient(timeout=300) as c:
        try:
            r = await c.post(f"{LLAMA_URL}/v1/chat/completions", json=body)
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise HTTPException(502, f"model tidak merespons: {e}") from e
    data = r.json()
    answer = data["choices"][0]["message"]["content"]
    data["lauca_turn_id"] = store.log_turn(MODEL_NAME, full, answer, consent=req.consent)
    return data


@app.post("/feedback")
async def feedback(req: FeedbackReq, request: Request):
    _guard(request)
    try:
        store.add_feedback(req.turn_id, req.rating, req.correction)
    except KeyError:
        raise HTTPException(404, "turn_id tidak ditemukan") from None
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True}


@app.get("/", response_class=HTMLResponse)
async def index():
    return (Path(__file__).parent / "index.html").read_text(encoding="utf-8")
