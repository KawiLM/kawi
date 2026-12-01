"""Siapkan penilaian buta A/B dari dua hasil eval, lalu hitung pemenangnya.

  python scripts/blind_ab.py make eval/results/baseline.json eval/results/run1.json > ab.md
  (isi kolom pilihan A/B/= di ab.jsonl)
  python scripts/blind_ab.py score ab.jsonl
"""

import json
import random
import sys


def make(a_path, b_path, seed=0):
    a = {r["id"]: r for r in json.load(open(a_path))["items"]}
    b = {r["id"]: r for r in json.load(open(b_path))["items"]}
    rng = random.Random(seed)
    with open("ab.jsonl", "w", encoding="utf-8") as f:
        for i in sorted(a.keys() & b.keys()):
            flip = rng.random() < 0.5
            x, y = (b[i], a[i]) if flip else (a[i], b[i])
            f.write(json.dumps({"id": i, "A": x["answer"], "B": y["answer"],
                                "_flip": flip, "pilihan": ""}, ensure_ascii=False) + "\n")
            print(f"## {i}\n\n**A**\n\n{x['answer']}\n\n**B**\n\n{y['answer']}\n\n---\n")


def score(path):
    win = {"pertama": 0, "kedua": 0, "seri": 0}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        p = r["pilihan"].strip().upper()
        if p == "=":
            win["seri"] += 1
        elif p in ("A", "B"):
            second = (p == "B") != r["_flip"]
            win["kedua" if second else "pertama"] += 1
    print(json.dumps(win))


if __name__ == "__main__":
    {"make": lambda: make(sys.argv[2], sys.argv[3]), "score": lambda: score(sys.argv[2])}[sys.argv[1]]()
