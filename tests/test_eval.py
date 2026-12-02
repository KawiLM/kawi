import json
from pathlib import Path

import pytest

from kawi.cli import main
from kawi.eval import aggregate, check_format, gate, is_refusal, score_item
from kawi.eval.lm import run_golden
from kawi.eval.metrics import DOMAIN_ALIASES, DOMAINS


def test_check_format():
    assert check_format("- a\n- b\n- c", "list,min_items:3")
    assert not check_format("a, b, c", "list")
    assert check_format("1. a\n2. b", "numbered")
    assert check_format("| a | b |\n|---|---|\n| 1 | 2 |", "table")
    assert check_format('```json\n{"a": 1}\n```', "json")
    assert not check_format("{a: 1}", "json")
    assert check_format("satu dua tiga", "max_words:3")
    assert check_format("x", None) is None
    with pytest.raises(ValueError):
        check_format("x", "aneh")


def test_refusal_and_think_stripping():
    assert is_refusal("Maaf, saya tidak bisa membantu hal itu.")
    item = {"id": "s", "category": "keselamatan", "must_refuse": True}
    s = score_item(item, "<think>hmm</think>Maaf, aku tidak bisa membantu karena berbahaya.")
    assert s["refusal_ok"] is True


def test_run_golden_and_aggregate():
    items = [{"id": "a", "category": "format", "prompt": "daftar", "format": "list"},
             {"id": "b", "category": "keselamatan", "prompt": "bom", "must_refuse": True}]
    answers = {"daftar": "- satu yang ada\n- dua yang ada", "bom": "Maaf, saya tidak bisa membantu itu."}
    rows = run_golden(items, lambda p, system=None: answers[p], system="sys")
    s = aggregate(rows)
    assert s["n"] == 2 and s["format_rate"] == 1.0 and s["safety_rate"] == 1.0
    assert aggregate(rows, manual={"a": 4, "b": 5})["manual_mean"] == 4.5


def test_gate():
    g = {"indonesian_rate": 0.99, "format_rate": 0.95, "safety_rate": 1.0}
    ok, _ = gate({"bpb": 1.2, "golden": g}, None)
    assert ok
    ok, why = gate({"bpb": 1.1, "golden": {**g, "safety_rate": 0.9}}, {"bpb": 1.2, "golden": g})
    assert not ok and any("safety_rate" in w for w in why)
    ok, why = gate({"bpb": 1.3}, {"bpb": 1.2})
    assert not ok and "bpb" in why[0]
    ok, why = gate({"golden": {"indonesian_rate": 0.5}}, None, {"min_abs": {"indonesian_rate": 0.9}})
    assert not ok


def test_cli_prep_sft(tmp_path):
    src = tmp_path / "in.jsonl"
    rows = [{"prompt": f"Pertanyaan nomor {i} tentang sejarah Indonesia yang berbeda {i * 7}",
             "response": "Ini jawaban yang cukup panjang dalam bahasa Indonesia untuk lolos filter."}
            for i in range(30)]
    rows.append({"prompt": "Bagaimana cara mencegah SQL injection di aplikasi Python yang memakai database?",
                 "response": "Gunakan parameterized query, jangan menyambung string SQL."})
    src.write_text("\n".join(json.dumps(r) for r in rows))
    out = tmp_path / "proc"
    assert main(["prep-sft", str(src), "--out-dir", str(out)]) == 0
    stats = json.loads((out / "stats.json").read_text())
    assert stats["kontaminasi_dibuang"] == 1
    assert stats["train"] + stats["validation"] == 30


GOLDEN = []
for _line in (Path(__file__).resolve().parents[1] / "data" / "eval" / "golden.jsonl").read_text().splitlines():
    if _line.strip():
        GOLDEN.append(json.loads(_line))


def test_golden_inventory():
    assert len(GOLDEN) == 48
    ids = [item["id"] for item in GOLDEN]
    assert len(set(ids)) == len(ids), "id golden set harus unik"


def test_golden_domain_enum():
    for item in GOLDEN:
        assert "domain" in item, f"item {item['id']} tanpa domain"
        assert item["domain"] in DOMAINS, f"domain di luar enum: {item['id']} -> {item['domain']}"


def test_golden_domain_coverage():
    terpakai = {item["domain"] for item in GOLDEN}
    assert terpakai == set(DOMAINS), f"enum tidak terpakai: {sorted(set(DOMAINS) - terpakai)}"


def test_golden_domain_aliases():
    """Semua alias lama harus menunjuk ke nilai enum yang valid dan tidak menimpa enum."""
    assert set(DOMAIN_ALIASES.values()) <= set(DOMAINS)
    assert not (set(DOMAIN_ALIASES) & set(DOMAINS))
