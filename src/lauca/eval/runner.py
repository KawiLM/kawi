"""Jalankan golden set terhadap endpoint OpenAI-compatible (llama.cpp server, Ollama, dsb)."""

from __future__ import annotations

import json
import time
import urllib.request
from collections.abc import Callable

from .metrics import aggregate, score_item, strip_reasoning

Generate = Callable[[list[dict]], str]


def openai_generate(base_url: str, model: str = "lauca", api_key: str | None = None,
                    temperature: float = 0.2, max_tokens: int = 512, timeout: float = 300) -> Generate:
    url = base_url.rstrip("/") + "/v1/chat/completions"

    def _gen(messages: list[dict]) -> str:
        body = json.dumps({"model": model, "messages": messages, "temperature": temperature,
                           "max_tokens": max_tokens}).encode()
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(url, data=body, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.load(resp)
        return data["choices"][0]["message"]["content"]

    return _gen


def run_golden(items: list[dict], generate: Generate, system: str | None = None) -> dict:
    rows = []
    for item in items:
        msgs = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": item["prompt"]}]
        t0 = time.perf_counter()
        answer = generate(msgs)
        dt = time.perf_counter() - t0
        row = score_item(item, answer)
        row["answer"] = strip_reasoning(answer)
        row["latency_s"] = round(dt, 3)
        rows.append(row)
    summary = aggregate(rows)
    lat = [r["latency_s"] for r in rows]
    summary["mean_latency_s"] = round(sum(lat) / len(lat), 3) if lat else None
    return {"summary": summary, "items": rows}
