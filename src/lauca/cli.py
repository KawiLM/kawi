"""CLI Lauca: `lauca prep | eval | gate | export-feedback`."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import yaml

from lauca.data import clean_records, dedup_records, find_contamination
from lauca.eval.gate import gate
from lauca.eval.runner import openai_generate, run_golden
from lauca.io import read_jsonl, write_json, write_jsonl


def _load_cfg(path: str | None) -> dict:
    if not path:
        return {}
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def cmd_prep(a: argparse.Namespace) -> int:
    cfg = _load_cfg(a.config)
    system = cfg.get("system_prompt")
    stats: dict = {}
    rows = []
    for p in a.inputs:
        rows.extend(clean_records(read_jsonl(p), system=system, stats=stats))
    before = len(rows)
    rows = dedup_records(rows)
    stats["duplikat_dibuang"] = before - len(rows)

    golden = list(read_jsonl(a.golden))
    hits = find_contamination(rows, golden)
    bad = {i for i, _, _ in hits}
    rows = [r for i, r in enumerate(rows) if i not in bad]
    stats["kontaminasi_dibuang"] = len(bad)

    rng = random.Random(a.seed)
    rng.shuffle(rows)
    n_val = max(1, int(len(rows) * a.val_ratio)) if len(rows) > 10 else 0
    out = Path(a.out_dir)
    stats["train"] = write_jsonl(out / "train.jsonl", rows[n_val:])
    stats["validation"] = write_jsonl(out / "validation.jsonl", rows[:n_val])
    write_json(out / "stats.json", stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


def cmd_eval(a: argparse.Namespace) -> int:
    cfg = _load_cfg(a.config)
    items = list(read_jsonl(a.golden))
    if a.limit:
        items = items[: a.limit]
    gen = openai_generate(a.base_url, model=a.model, api_key=a.api_key)
    result = run_golden(items, gen, system=cfg.get("system_prompt"))
    result["meta"] = {"model": a.model, "base_url": a.base_url, "time": time.time(),
                      "golden": a.golden, "n": len(items)}
    write_json(a.out, result)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    return 0


def _summary(path: str) -> dict:
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    return obj.get("summary", obj)


def cmd_gate(a: argparse.Namespace) -> int:
    rules = _load_cfg(a.rules).get("gate") if a.rules else None
    current = _summary(a.current) if a.current and Path(a.current).exists() else None
    ok, reasons = gate(_summary(a.candidate), current, rules)
    print("LOLOS" if ok else "DITOLAK")
    for r in reasons:
        print(" -", r)
    return 0 if ok else 1


def cmd_export_feedback(a: argparse.Namespace) -> int:
    from lauca.feedback import FeedbackStore, export_dpo, export_sft

    store = FeedbackStore(a.db)
    rows = store.rows(since=a.since)
    out = Path(a.out_dir)
    n_sft = write_jsonl(out / "feedback_sft.jsonl", export_sft(rows))
    n_dpo = write_jsonl(out / "feedback_dpo.jsonl", export_dpo(rows))
    print(json.dumps({"feedback": len(rows), "sft": n_sft, "dpo": n_dpo}))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lauca")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prep", help="bersihkan, dedup, cek kontaminasi, split train/val")
    s.add_argument("inputs", nargs="+")
    s.add_argument("--golden", default="data/eval/golden.jsonl")
    s.add_argument("--out-dir", default="data/processed")
    s.add_argument("--config", default="configs/lauca-1.0.yaml")
    s.add_argument("--val-ratio", type=float, default=0.05)
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=cmd_prep)

    s = sub.add_parser("eval", help="jalankan golden set ke endpoint OpenAI-compatible")
    s.add_argument("--base-url", default="http://127.0.0.1:8080")
    s.add_argument("--model", default="lauca")
    s.add_argument("--api-key")
    s.add_argument("--golden", default="data/eval/golden.jsonl")
    s.add_argument("--config", default="configs/lauca-1.0.yaml")
    s.add_argument("--out", default="eval/results/baseline.json")
    s.add_argument("--limit", type=int)
    s.set_defaults(func=cmd_eval)

    s = sub.add_parser("gate", help="bandingkan kandidat vs model aktif")
    s.add_argument("--candidate", required=True)
    s.add_argument("--current")
    s.add_argument("--rules", default="configs/lauca-1.0.yaml")
    s.set_defaults(func=cmd_gate)

    s = sub.add_parser("export-feedback", help="ubah feedback SQLite jadi data SFT/DPO")
    s.add_argument("--db", required=True)
    s.add_argument("--out-dir", default="data/raw/feedback")
    s.add_argument("--since", type=float, default=0.0)
    s.set_defaults(func=cmd_export_feedback)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
