"""Uji statis kernel Kaggle: checkpoint harus terunggah sebelum eval, dan eval bersifat best-effort."""

from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "kaggle" / "pretrain" / "run.py"
_SRC = _SRC if _SRC.exists() else Path("kaggle/pretrain/run.py")
src = _SRC.read_text()


def test_upload_checkpoint_before_eval():
    upload_idx = src.index('upload(["ckpt.pt", "best.pt", "log.jsonl", "summary.json"]')
    eval_idx = src.index("kawi eval")
    assert upload_idx < eval_idx, "checkpoint harus diunggah sebelum eval apa pun"


def test_evals_wrapped_with_timeout_and_noop():
    for cmd in ("kawi eval ", "kawi eval-code ", "kawi eval-mc "):
        i = src.index(cmd)
        seg = src[src.rfind("sh(", 0, i) : src.index("|| true", i) + 7]
        assert "timeout 40m" in seg, f"eval '{cmd.strip()}' harus dibungkus timeout 40m"
        assert "|| true" in seg, f"eval '{cmd.strip()}' harus best-effort (|| true)"
        assert src[i : i + 200].count("|| true") >= 1 or seg.endswith("true")


def test_eval_json_uploaded_separately():
    ckpt_upload = src.index('upload(["ckpt.pt"')
    eval_upload = src.index('upload(["eval.json"]')
    assert ckpt_upload < eval_upload, "eval.json harus diunggah sebagai langkah terpisah setelah checkpoint"
