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


def _extract_func(name):
    """Ekstrak satu fungsi dari run.py (script Kaggle) tanpa mengeksekusi seluruh modul."""
    import ast

    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            ns = {"json": __import__("json"), "Path": Path, "print": print,
                  "subprocess": __import__("subprocess")}
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<run.py>", "exec"), ns)
            return ns[name]
    raise AssertionError(f"fungsi {name} harus ada di kaggle/pretrain/run.py")


def test_load_summary_safe_against_corrupt_file(tmp_path):
    """T-16: pembacaan summary.json tidak boleh KeyError saat berkas hilang/rusak."""
    load_summary = _extract_func("load_summary")

    assert load_summary(tmp_path / "tidak-ada.json") is None
    bad = tmp_path / "summary.json"
    bad.write_text("{bukan json")
    assert load_summary(bad) is None
    bad.write_text('{"bukan_step": 3}')
    assert load_summary(bad) is None  # field 'step' hilang
    bad.write_text('{"step": "banyak"}')
    assert load_summary(bad) is None  # step bukan angka
    good = tmp_path / "ok.json"
    good.write_text('{"step": 120}')
    assert load_summary(good) == {"step": 120}


def test_torchrun_failure_still_uploads_checkpoint():
    """T: torchrun keluar non-zero tidak boleh mencegah unggah checkpoint."""
    torch_idx = src.index("sh_rc(f\"torchrun")
    upload_idx = src.index('upload(["ckpt.pt", "best.pt", "log.jsonl", "summary.json"]')
    exit_idx = src.index("sys.exit(rc)")
    assert torch_idx < upload_idx < exit_idx, "unggah checkpoint harus terjadi sebelum sys.exit(rc)"
    # torchrun tidak boleh pakai sh() yang check=True
    seg = src[src.rfind("sh(", 0, torch_idx) : torch_idx]
    assert "sh_rc" in seg or "sh_rc(f\"torchrun" in src[torch_idx : torch_idx + 20]


def test_sh_rc_returns_code_without_raising():
    """T: sh_rc mengembalikan return code, bukan melempar CalledProcessError."""
    sh_rc = _extract_func("sh_rc")
    assert sh_rc("true") == 0
    assert sh_rc("exit 3") == 3  # sebelum fix: CalledProcessError
