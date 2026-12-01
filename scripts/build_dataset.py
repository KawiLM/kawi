"""Gabungkan seed + dataset publik + feedback, jalankan `lauca prep`, upload ke HF Dataset.

Dipakai oleh workflow train.yml. Keluar dengan kode 78 (skip) kalau data baru belum cukup,
supaya kuota GPU Kaggle tidak terbuang.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import yaml

from lauca.cli import main as lauca_main

SKIP = 78


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lauca-1.0.yaml")
    ap.add_argument("--min-new", type=int, default=int(os.getenv("MIN_NEW_EXAMPLES", "20")))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    from huggingface_hub import HfApi, snapshot_download

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    hub = cfg["hub"]
    api = HfApi()
    inputs = sorted(str(p) for p in Path("data/seed").glob("*.jsonl"))

    fb_repo = os.getenv("LAUCA_FEEDBACK_REPO")
    if fb_repo:
        try:
            local = snapshot_download(fb_repo, repo_type="dataset", allow_patterns=["weekly/*/feedback_sft.jsonl"])
            inputs += sorted(str(p) for p in Path(local).glob("weekly/*/feedback_sft.jsonl"))
        except Exception as e:  # repo belum ada di minggu pertama
            print("feedback belum tersedia:", e)

    for extra in Path("data/raw").glob("public/*.jsonl"):
        inputs.append(str(extra))

    if lauca_main(["prep", *inputs, "--config", a.config]) != 0:
        return 1
    stats = json.loads(Path("data/processed/stats.json").read_text())

    api.create_repo(hub["dataset_repo"], repo_type="dataset", private=True, exist_ok=True)
    prev = None
    try:
        p = api.hf_hub_download(hub["dataset_repo"], "stats.json", repo_type="dataset")
        prev = json.loads(Path(p).read_text())
    except Exception:
        pass
    new = stats["train"] - (prev or {}).get("train", 0)
    print(f"contoh train: {stats['train']} (baru: {new})")
    if not a.force and prev is not None and new < a.min_new:
        print(f"data baru {new} < {a.min_new}, training dilewati")
        return SKIP

    api.upload_folder(folder_path="data/processed", repo_id=hub["dataset_repo"], repo_type="dataset",
                      allow_patterns=["*.jsonl", "stats.json"],
                      commit_message=f"dataset train={stats['train']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
