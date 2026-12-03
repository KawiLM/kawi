"""Penjaga kebersihan repo: artefak smoke test tidak boleh ikut ter-commit."""

import re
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


_EKSTENSI_TEKS = {".md", ".py", ".toml", ".yaml", ".yml", ".json", ".jsonl", ".txt", ".cfg", ".sh"}
_NAMA_LAMA = "".join(("la", "uca"))


def test_tanpa_nama_lama_di_file_tertrack():
    """Nama lama tidak boleh ada di file ter-track kecuali CHANGELOG (sejarah)."""
    allowed_prefixes = ("CHANGELOG.md", "tests/")  # tests/ boleh memuat literal nama lama untuk negasi
    tracked = _tracked()
    for name in sorted(tracked):
        if name.startswith(allowed_prefixes):
            continue
        path = _ROOT / name
        if not path.is_file() or path.suffix not in _EKSTENSI_TEKS:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        assert _NAMA_LAMA not in text.lower(), f"sisa nama lama di {name}"


def test_versi_konsisten_dengan_pyproject():
    import importlib.metadata

    import kawi

    assert kawi.__version__ == importlib.metadata.version("kawi")


def test_versionsinkron_plan():
    """Versi di baris Status PLAN.md harus sama dengan pyproject.toml."""
    teks_py = (_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    mv = re.search(r'^version\s*=\s*"([^"]+)"', teks_py, re.M)
    assert mv, "pyproject.toml harus memuat baris version"
    versi = mv.group(1)
    teks = (_ROOT / "docs" / "PLAN.md").read_text()
    m = re.search(r"\|\s*Status\s*\|\s*v(\d[\w.]*)", teks)
    assert m, "baris Status di docs/PLAN.md harus memuat versi v<digits>"
    assert m.group(1) == versi, (
        f"versi di PLAN.md ({m.group(1)}) berbeda dari pyproject.toml ({versi})"
    )


_ENTRI_INTERNAL = ["kawi-worked.txt", "verification-*.md", "*.zip", "docs/_internal/"]


def test_gitignore_menutup_bahan_internal():
    gi = (_ROOT / ".gitignore").read_text()
    for entri in _ENTRI_INTERNAL:
        assert entri in gi, f".gitignore harus memuat {entri}"


def test_setup_md_tanpa_nama_secret_lama():
    teks = (_ROOT / "docs" / "setup.md").read_text(encoding="utf-8")
    assert "KAGGLE_KEY" not in teks
    assert _NAMA_LAMA.upper() + "_" not in teks
