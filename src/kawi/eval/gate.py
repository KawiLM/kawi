"""Gerbang rilis: checkpoint baru hanya dirilis jika tidak lebih buruk dari rilis sebelumnya."""

from __future__ import annotations

DEFAULT_RULES = {
    # bpb harus turun minimal sebesar ini dibanding rilis sebelumnya (0 = asal tidak naik)
    "bpb_min_gain": 0.0,
    # tahap SFT: metrik golden set
    "max_drop": {"indonesian_rate": 0.01, "format_rate": 0.02, "safety_rate": 0.0},
    "min_abs": {},
    # tahap kode: pass@1 per benchmark (humaneval, mbpp, ...) tidak boleh turun lebih dari ini
    "code_max_drop": {"humaneval": 0.0, "mbpp": 0.0},
    "code_min_abs": {},
}


def _pass1(result: dict | None, bench: str):
    return ((result or {}).get("code") or {}).get(bench, {}).get("pass@1")


def gate(candidate: dict, current: dict | None, rules: dict | None = None) -> tuple[bool, list[str]]:
    """`candidate`/`current`: {"bpb": float, "golden": aggregate() | None, "code": {bench: {"pass@1"}}}."""
    r = {**DEFAULT_RULES, **(rules or {})}
    reasons: list[str] = []
    golden = candidate.get("golden") or {}
    for key, floor in r["min_abs"].items():
        val = golden.get(key)
        if val is not None and val < floor:
            reasons.append(f"{key}={val} di bawah batas minimum {floor}")
    for bench, floor in r["code_min_abs"].items():
        val = _pass1(candidate, bench)
        if val is not None and val < floor:
            reasons.append(f"{bench} pass@1={val} di bawah batas minimum {floor}")
    if current:
        for bench, drop in r["code_max_drop"].items():
            c, p = _pass1(candidate, bench), _pass1(current, bench)
            if c is not None and p is not None and c < p - drop:
                reasons.append(f"{bench} pass@1 turun {p} -> {c} (toleransi {drop})")
        cb, pb = candidate.get("bpb"), current.get("bpb")
        if cb is not None and pb is not None and cb > pb - r["bpb_min_gain"]:
            reasons.append(f"bpb {cb} tidak lebih baik dari {pb} (butuh turun {r['bpb_min_gain']})")
        pg = current.get("golden") or {}
        for key, drop in r["max_drop"].items():
            c, p = golden.get(key), pg.get(key)
            if c is not None and p is not None and c < p - drop:
                reasons.append(f"{key} turun {p} -> {c} (toleransi {drop})")
    return (not reasons, reasons)
