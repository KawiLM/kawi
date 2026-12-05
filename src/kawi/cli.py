"""CLI Kawi.

    kawi tokenizer   latih tokenizer BPE dari korpus
    kawi prepare     bersihkan + tokenisasi korpus ke shard biner
    kawi prep-sft    bersihkan data instruksi (dedup + cek kontaminasi golden set)
    kawi train       pretraining / SFT dari config YAML
    kawi eval        bits-per-byte (total & per sumber data) + golden set
    kawi eval-code   HumanEval / MBPP / tugas lokal: eksekusi unit test, pass@k
    kawi gate        bandingkan hasil eval kandidat vs rilis sebelumnya
    kawi export      ekspor checkpoint ke format Hugging Face (Llama)
    kawi generate    coba model dari terminal
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import yaml

from kawi.io import read_jsonl, write_json, write_jsonl


def _load_yaml(path: str | None) -> dict:
    if not path:
        return {}
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def iter_source(spec: str, field: str = "text") -> Iterator[str]:
    """Sumber teks: path lokal (.txt/.jsonl) atau `hf:<repo>[:<config>][@split]` (streaming)."""
    if spec.startswith("hf:"):
        from datasets import load_dataset

        body = spec[3:]
        split = "train"
        if "@" in body:
            body, split = body.rsplit("@", 1)
        repo, _, name = body.partition(":")
        ds = load_dataset(repo, name or None, split=split, streaming=True)
        for r in ds:
            if r.get(field):
                yield r[field]
    else:
        from kawi.tokenizer import iter_texts

        yield from iter_texts([spec], field=field)


def _texts(a) -> Iterator[str]:
    it = itertools.chain.from_iterable(iter_source(s, a.field) for s in a.inputs)
    skip = getattr(a, "skip_docs", 0)
    return itertools.islice(it, skip, skip + a.max_docs if a.max_docs else None)


def cmd_tokenizer(a) -> int:
    from kawi.data.clean import normalize_text
    from kawi.tokenizer import train_tokenizer

    # code=True: indentasi dipertahankan supaya BPE belajar token spasi/tab untuk kode
    path = train_tokenizer((normalize_text(t, code=True) for t in _texts(a)), a.vocab_size, a.out, a.min_frequency)
    print(f"tokenizer disimpan: {path}")
    return 0


def cmd_prepare(a) -> int:
    from kawi.data.shards import build_shards
    from kawi.tokenizer import KawiTokenizer

    meta = build_shards(
        _texts(a),
        KawiTokenizer(a.tokenizer),
        a.out,
        val_every=a.val_every,
        shard_tokens=a.shard_tokens,
        min_chars=a.min_chars,
        require_indonesian=not a.no_langid and a.kind == "text",
        part=a.part,
        kind=a.kind,
        fim_rate=a.fim_rate,
        max_tokens=a.max_tokens,
    )
    print(json.dumps(meta, indent=2))
    return 0


def cmd_prep_sft(a) -> int:
    from kawi.data import clean_records, dedup_records, find_contamination

    stats: dict = {}
    rows = []
    for p in a.inputs:
        rows.extend(clean_records(read_jsonl(p), system=a.system, stats=stats,
                                  require_indonesian=a.require_indonesian))
    before = len(rows)
    rows = dedup_records(rows)
    stats["duplikat_dibuang"] = before - len(rows)
    hits = find_contamination(rows, list(read_jsonl(a.golden)))
    bad = {i for i, _, _ in hits}
    rows = [r for i, r in enumerate(rows) if i not in bad]
    stats["kontaminasi_dibuang"] = len(bad)
    random.Random(a.seed).shuffle(rows)
    n_val = max(1, int(len(rows) * a.val_ratio)) if len(rows) > 10 else 0
    out = Path(a.out_dir)
    stats["train"] = write_jsonl(out / "train.jsonl", rows[n_val:])
    stats["validation"] = write_jsonl(out / "validation.jsonl", rows[:n_val])
    write_json(out / "stats.json", stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


def cmd_train(a) -> int:
    from kawi.train import load_config, train

    mcfg, tcfg = load_config(a.config)
    if a.max_minutes is not None:
        tcfg.max_minutes = a.max_minutes
    if a.max_steps is not None:
        tcfg.max_steps = a.max_steps
    if a.out_dir:
        tcfg.out_dir = a.out_dir
    if a.allow_fresh:
        tcfg.allow_fresh = True
    summary = train(mcfg, tcfg, resume=a.resume)
    if os.environ.get("RANK", "0") == "0":
        print(json.dumps(summary, indent=2))
    return 0 if summary["stop"] != "nan" else 1


def cmd_eval(a) -> int:
    import torch

    from kawi.eval.lm import bits_per_byte, make_generator, run_golden
    from kawi.eval.metrics import aggregate
    from kawi.tokenizer import KawiTokenizer
    from kawi.train import load_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_model(a.ckpt, device=device)
    tok = KawiTokenizer(a.tokenizer)
    result: dict = {"meta": {"ckpt": a.ckpt, "step": ck["step"], "time": time.time(),
                             "params": model.num_params()}}
    if a.data_dir:
        from kawi.data.shards import TokenLoader

        loader = TokenLoader(a.data_dir, "val", model.cfg.max_seq_len)
        result.update(bits_per_byte(model, tok, loader, a.batch_size, a.max_tokens))
        if len(loader.sources) > 1:
            result["by_source"] = {s: bits_per_byte(model, tok, loader, a.batch_size, a.max_tokens // 2, source=s)
                                   for s in loader.sources}
    if a.golden:
        items = list(read_jsonl(a.golden))[: a.limit or None]
        rows = run_golden(items, make_generator(model, tok, max_new_tokens=a.max_new_tokens), a.system)
        result["golden"] = aggregate(rows)
        result["answers"] = rows
    write_json(a.out, result)
    print(json.dumps({k: v for k, v in result.items() if k != "answers"}, ensure_ascii=False, indent=2))
    return 0


def cmd_eval_code(a) -> int:
    import torch

    from kawi.eval.code import evaluate_code, load_tasks, make_completer, merge_into
    from kawi.tokenizer import KawiTokenizer
    from kawi.train import load_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_model(a.ckpt, device=device)
    model.eval()
    complete = make_completer(model, KawiTokenizer(a.tokenizer), max_new_tokens=a.max_new_tokens, device=device)
    ks = tuple(int(k) for k in a.k.split(","))
    out = {}
    for name in a.tasks.split(","):
        tasks = load_tasks(name, a.limit)
        key = Path(name).stem if name.endswith(".jsonl") else name
        res = evaluate_code(tasks, complete, a.n, a.temperature, ks, a.timeout, a.workers)
        res["step"] = ck["step"]
        out[key] = res
        print(json.dumps({key: {k: v for k, v in res.items() if k != "details"}}, indent=2))
        if a.out:
            merge_into(a.out, key, res)
    return 0


def cmd_eval_mc(a) -> int:
    import torch

    from kawi.eval.mc import evaluate_mc, load_mc, make_scorer, merge_into
    from kawi.tokenizer import KawiTokenizer
    from kawi.train import load_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_model(a.ckpt, device=device)
    model.eval()
    score = make_scorer(model, KawiTokenizer(a.tokenizer), device=device)
    for name in a.tasks.split(","):
        res = evaluate_mc(load_mc(name, a.limit), score)
        res["step"] = ck["step"]
        key = Path(name).stem if name.endswith(".jsonl") else name
        print(json.dumps({key: {k: v for k, v in res.items() if k != "by_subject"}}, indent=2))
        if a.out:
            merge_into(a.out, key, res)
    return 0


def cmd_gate(a) -> int:
    from kawi.eval.gate import gate

    def _read(p):
        return json.loads(Path(p).read_text(encoding="utf-8"))

    if a.current and not Path(a.current).exists():
        print(f"--current {a.current} tidak ditemukan; gate tanpa pembanding regresi.")
        raise SystemExit(2)
    current = _read(a.current) if a.current else None
    ok, reasons = gate(_read(a.candidate), current, _load_yaml(a.rules).get("gate") if a.rules else None)
    print("LOLOS" if ok else "DITOLAK")
    for r in reasons:
        print(" -", r)
    return 0 if ok else 1


def cmd_export(a) -> int:
    from kawi.export import export_hf

    print(f"diekspor ke {export_hf(a.ckpt, a.tokenizer, a.out, a.dtype)}")
    return 0


def cmd_generate(a) -> int:
    import torch

    from kawi.eval.lm import make_generator
    from kawi.tokenizer import KawiTokenizer
    from kawi.train import load_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_model(a.ckpt, device=device)
    tok = KawiTokenizer(a.tokenizer)
    if a.chat:
        gen = make_generator(model, tok, max_new_tokens=a.max_new_tokens, temperature=a.temperature)
        print(gen(a.prompt))
        return 0
    if a.suffix is not None:
        from kawi.tokenizer import BOS, FIM_MIDDLE, FIM_PREFIX, FIM_SUFFIX

        # isi bagian tengah: model melihat kode sebelum (--prompt) dan sesudah (--suffix) kursor
        ids = [BOS, FIM_PREFIX, *tok.encode(a.prompt), FIM_SUFFIX, *tok.encode(a.suffix), FIM_MIDDLE]
        out = model.generate(torch.tensor([ids], device=device), max_new_tokens=a.max_new_tokens,
                             temperature=a.temperature, stop_ids=(2,))
        print(a.prompt + tok.decode(out[0, len(ids):].tolist()) + a.suffix)
        return 0
    ids = [1, *tok.encode(a.prompt)]
    out = model.generate(torch.tensor([ids], device=device), max_new_tokens=a.max_new_tokens, temperature=a.temperature,
                         stop_ids=(2,))
    print(tok.decode(out[0].tolist()))
    return 0


def _positive_int(text: str) -> int:
    """Argumen int yang harus > 0 (mis. --val-every); argparse keluar dengan pesan jelas."""
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"harus bilangan bulat positif (dapat {value})")
    return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kawi", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def _src(s):
        s.add_argument("inputs", nargs="+", help="file .txt/.jsonl atau hf:<repo>[:<config>][@split]")
        s.add_argument("--field", default="text")
        s.add_argument("--max-docs", type=int, default=0)
        s.add_argument("--skip-docs", type=int, default=0, help="lewati N dokumen pertama (lanjutan bagian)")

    s = sub.add_parser("tokenizer", help="latih tokenizer BPE")
    _src(s)
    s.add_argument("--vocab-size", type=int, default=32000)
    s.add_argument("--min-frequency", type=int, default=2)
    s.add_argument("--out", default="artifacts/tokenizer")
    s.set_defaults(func=cmd_tokenizer)

    s = sub.add_parser("prepare", help="tokenisasi korpus ke shard")
    _src(s)
    s.add_argument("--tokenizer", default="artifacts/tokenizer")
    s.add_argument("--out", default="data/processed/pretrain")
    s.add_argument("--val-every", type=_positive_int, default=200)
    s.add_argument("--shard-tokens", type=int, default=100_000_000)
    s.add_argument("--min-chars", type=int, default=200)
    s.add_argument("--no-langid", action="store_true", help="matikan filter bahasa Indonesia")
    s.add_argument("--part", default="", help="label <sumber>-<bagian>, mis. code-p00 (sumber dipakai config mix)")
    s.add_argument("--kind", default="text", choices=["text", "code", "mixed"],
                   help="code: indentasi utuh + filter kode; mixed: prosa + kode (tanya-jawab teknis)")
    s.add_argument("--fim-rate", type=float, default=0.0, help="peluang dokumen kode diubah ke format FIM")
    s.add_argument("--max-tokens", type=int, default=0, help="berhenti setelah N token train (0 = semua)")
    s.set_defaults(func=cmd_prepare)

    s = sub.add_parser("prep-sft", help="bersihkan data instruksi untuk SFT")
    s.add_argument("inputs", nargs="+")
    s.add_argument("--golden", default="data/eval/golden.jsonl")
    s.add_argument("--out-dir", default="data/processed/sft")
    s.add_argument("--system")
    s.add_argument("--val-ratio", type=float, default=0.05)
    s.add_argument("--require-indonesian", action="store_true", help="buang jawaban yang bukan bahasa Indonesia")
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=cmd_prep_sft)

    s = sub.add_parser("train", help="pretraining / SFT")
    s.add_argument("--config", required=True)
    s.add_argument("--resume", action="store_true")
    s.add_argument("--allow-fresh", action="store_true",
                   help="dengan --resume: mulai dari nol secara sengaja bila ckpt.pt tidak ada")
    s.add_argument("--max-minutes", type=float)
    s.add_argument("--max-steps", type=int)
    s.add_argument("--out-dir")
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("eval", help="bits-per-byte + golden set")
    s.add_argument("--ckpt", required=True)
    s.add_argument("--tokenizer", default="artifacts/tokenizer")
    s.add_argument("--data-dir", help="folder shard (pakai val_*.bin)")
    s.add_argument("--golden", help="mis. data/eval/golden.jsonl (untuk model hasil SFT)")
    s.add_argument("--system")
    s.add_argument("--limit", type=int)
    s.add_argument("--batch-size", type=int, default=8)
    s.add_argument("--max-tokens", type=int, default=1_000_000)
    s.add_argument("--max-new-tokens", type=int, default=256)
    s.add_argument("--out", default="eval/results/latest.json")
    s.set_defaults(func=cmd_eval)

    s = sub.add_parser("eval-code", help="evaluasi kode berbasis eksekusi (pass@k)")
    s.add_argument("--ckpt", required=True)
    s.add_argument("--tokenizer", default="artifacts/tokenizer")
    s.add_argument("--tasks", default="humaneval", help="humaneval,mbpp atau path .jsonl (pisah koma)")
    s.add_argument("--limit", type=int)
    s.add_argument("--n", type=int, default=1, help="sampel per soal")
    s.add_argument("--k", default="1", help="nilai k untuk pass@k, mis. 1,10")
    s.add_argument("--temperature", type=float, default=0.0)
    s.add_argument("--max-new-tokens", type=int, default=384)
    s.add_argument("--timeout", type=float, default=5.0)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--out", help="file eval JSON; hasil ditambahkan di kunci `code`")
    s.set_defaults(func=cmd_eval_code)

    s = sub.add_parser("eval-mc", help="pengetahuan lintas bidang: pilihan ganda (log-likelihood)")
    s.add_argument("--ckpt", required=True)
    s.add_argument("--tokenizer", default="artifacts/tokenizer")
    s.add_argument("--tasks", default="mmlu-eng", help="mmlu-eng, mmlu:<subjek>, atau path .jsonl (pisah koma)")
    s.add_argument("--limit", type=int)
    s.add_argument("--out", help="file eval JSON; hasil ditambahkan di kunci `knowledge`")
    s.set_defaults(func=cmd_eval_mc)

    s = sub.add_parser("gate", help="kandidat vs rilis sebelumnya")
    s.add_argument("--candidate", required=True)
    s.add_argument("--current")
    s.add_argument("--rules")
    s.set_defaults(func=cmd_gate)

    s = sub.add_parser("export", help="ekspor ke format Hugging Face")
    s.add_argument("--ckpt", required=True)
    s.add_argument("--tokenizer", default="artifacts/tokenizer")
    s.add_argument("--out", default="artifacts/hf")
    s.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    s.set_defaults(func=cmd_export)

    s = sub.add_parser("generate", help="coba model")
    s.add_argument("--ckpt", required=True)
    s.add_argument("--tokenizer", default="artifacts/tokenizer")
    s.add_argument("--prompt", required=True)
    s.add_argument("--chat", action="store_true", help="pakai template chat (model hasil SFT)")
    s.add_argument("--suffix", help="mode fill-in-the-middle: kode setelah kursor")
    s.add_argument("--max-new-tokens", type=int, default=128)
    s.add_argument("--temperature", type=float, default=0.8)
    s.set_defaults(func=cmd_generate)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "prepare" and args.val_every <= 0:
        parser.error(f"--val-every harus bilangan bulat positif (dapat {args.val_every})")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
