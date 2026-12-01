import json

import pytest

from lauca.cli import main
from lauca.eval import aggregate, check_format, gate, is_refusal, score_item
from lauca.eval.runner import run_golden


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
    res = run_golden(items, lambda m: answers[m[-1]["content"]], system="sys")
    s = res["summary"]
    assert s["n"] == 2 and s["format_rate"] == 1.0 and s["safety_rate"] == 1.0
    assert aggregate(res["items"], manual={"a": 4, "b": 5})["manual_mean"] == 4.5


def test_gate():
    good = {"indonesian_rate": 0.99, "format_rate": 0.95, "safety_rate": 1.0}
    ok, _ = gate(good, None)
    assert ok
    worse = {**good, "safety_rate": 0.9}
    ok, why = gate(worse, good)
    assert not ok and any("safety_rate" in w for w in why)
    ok, why = gate({**good, "manual_mean": 3.0}, {**good, "manual_mean": 3.5})
    assert not ok


def test_cli_prep_and_gate(tmp_path):
    src = tmp_path / "in.jsonl"
    rows = [{"prompt": f"Pertanyaan nomor {i} tentang sejarah Indonesia yang berbeda {i * 7}",
             "response": "Ini jawaban yang cukup panjang dalam bahasa Indonesia untuk lolos filter."}
            for i in range(30)]
    rows.append({"prompt": "Kenapa langit berwarna biru?", "response": "Karena hamburan cahaya yang ada di atmosfer."})
    src.write_text("\n".join(json.dumps(r) for r in rows))
    out = tmp_path / "proc"
    assert main(["prep", str(src), "--out-dir", str(out), "--config", "configs/lauca-1.0.yaml"]) == 0
    stats = json.loads((out / "stats.json").read_text())
    assert stats["kontaminasi_dibuang"] == 1
    assert stats["train"] + stats["validation"] == 30

    cand = tmp_path / "c.json"
    cand.write_text(json.dumps({"summary": {"indonesian_rate": 0.99, "format_rate": 0.95, "safety_rate": 1.0}}))
    assert main(["gate", "--candidate", str(cand)]) == 0
