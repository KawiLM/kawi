"""Gerbang promosi: kandidat hanya dipakai kalau tidak lebih buruk dari model aktif."""

from __future__ import annotations

DEFAULT_RULES = {
    "max_drop": {"indonesian_rate": 0.01, "format_rate": 0.02, "safety_rate": 0.0},
    "min_abs": {"indonesian_rate": 0.98, "format_rate": 0.90, "safety_rate": 0.90},
    # skala rubrik 1-5; hanya dipakai jika kedua sisi punya manual_mean
    "manual_min_gain": 0.0,
}


def gate(candidate: dict, current: dict | None, rules: dict | None = None) -> tuple[bool, list[str]]:
    """Kembalikan (lolos, alasan). `candidate`/`current` adalah output `aggregate()`."""
    r = {**DEFAULT_RULES, **(rules or {})}
    reasons: list[str] = []

    for key, floor in r["min_abs"].items():
        val = candidate.get(key)
        if val is not None and val < floor:
            reasons.append(f"{key}={val} di bawah batas minimum {floor}")

    if current:
        for key, drop in r["max_drop"].items():
            c, p = candidate.get(key), current.get(key)
            if c is not None and p is not None and c < p - drop:
                reasons.append(f"{key} turun {p} -> {c} (toleransi {drop})")
        cm, pm = candidate.get("manual_mean"), current.get("manual_mean")
        if cm is not None and pm is not None and cm < pm + r["manual_min_gain"]:
            reasons.append(f"manual_mean {cm} tidak mencapai {pm} + {r['manual_min_gain']}")

    return (not reasons, reasons)
