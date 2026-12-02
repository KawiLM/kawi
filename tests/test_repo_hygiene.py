"""Penjaga kebersihan repo: artefak smoke test tidak boleh ikut ter-commit."""

import subprocess
from pathlib import Path

_FORBIDDEN = ["corpus.jsonl", "code.jsonl", "eval.json"]
_ROOT = Path(__file__).resolve().parents[1]


def _tracked() -> set[str]:
    try:
        out = subprocess.run(["git", "ls-files"], cwd=_ROOT, capture_output=True, text=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        import pytest
        pytest.skip("bukan repo git")
    return set(out.stdout.split())


def test_artefak_smoke_tidak_tertrack():
    tracked = _tracked()
    for name in _FORBIDDEN:
        assert name not in tracked, f"{name} ter-commit di git (harusnya hanya artefak lokal)"


def test_gitignore_menutup_artefak_smoke():
    gi = (_ROOT / ".gitignore").read_text()
    for name in _FORBIDDEN:
        assert name in gi, f".gitignore harus memuat {name}"
