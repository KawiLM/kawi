"""Evaluasi model bahasa: bits-per-byte (independen tokenizer) dan golden set."""

from __future__ import annotations

import math

import torch


@torch.no_grad()
def bits_per_byte(
    model, tokenizer, loader, batch_size: int = 8, max_tokens: int = 1_000_000, device: str | None = None,
    source: str | None = None,
) -> dict:
    """Hitung loss rata-rata per token dan bits-per-byte pada shard val.

    BPB = total_nats / (total_bytes * ln 2). Byte dihitung dari teks hasil decode target,
    jadi bisa dibandingkan antar-tokenizer dan antar-ukuran vocab.
    """
    model.eval()
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    nats, toks, nbytes = 0.0, 0, 0
    for x, y in loader.sequential(batch_size, max_tokens, source=source):
        xt, yt = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
        _, loss = model(xt, yt)
        nats += loss.item() * y.size
        toks += y.size
        for row in y:
            nbytes += len(tokenizer.decode(row.tolist(), skip_special=True).encode("utf-8"))
    loss = nats / max(toks, 1)
    return {
        "tokens": toks,
        "bytes": nbytes,
        "loss": round(loss, 4),
        "ppl": round(math.exp(min(loss, 50)), 2),
        "bpb": round(nats / (max(nbytes, 1) * math.log(2)), 4),
    }


def make_generator(
    model, tokenizer, device: str | None = None, max_new_tokens: int = 256, temperature: float = 0.0, seed: int = 0
):
    """Kembalikan fungsi prompt -> jawaban memakai template chat Kawi.

    `device` default None = turunkan dari parameter model (aman untuk GPU).
    """
    from kawi.tokenizer import END, EOS

    dev = torch.device(device) if device is not None else next(model.parameters()).device
    try:
        g = torch.Generator(device=dev).manual_seed(seed)
    except (RuntimeError, ValueError):
        # device tanpa dukungan Generator (mis. meta) -> fallback CPU
        g = torch.Generator(device="cpu").manual_seed(seed)

    def _gen(prompt: str, system: str | None = None) -> str:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        ids, _ = tokenizer.encode_chat(msgs, add_generation_prompt=True)
        budget = model.cfg.max_seq_len - len(ids)
        if budget <= 0:
            return ""
        x = torch.tensor([ids], device=dev)
        out = model.generate(x, max_new_tokens=min(max_new_tokens, budget), temperature=temperature,
                             stop_ids=(END, EOS), generator=g)
        return tokenizer.decode(out[0, len(ids):].tolist())

    return _gen


def run_golden(items: list[dict], generate, system: str | None = None) -> list[dict]:
    from .metrics import score_item

    rows = []
    for it in items:
        ans = generate(it["prompt"], system)
        rows.append({**score_item(it, ans), "prompt": it["prompt"], "answer": ans})
    return rows
