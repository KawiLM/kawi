"""Penjaga kebersihan repo: artefak smoke test tidak boleh ikut ter-commit."""

import re
import subprocess
from pathlib import Path

import pytest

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
    """Nama lama tidak boleh ada di file ter-track kecuali CHANGELOG (sejarah) dan docs/brand (A5)."""
    allowed_prefixes = ("CHANGELOG.md", "docs/brand/", "tests/")  # tests/ boleh memuat literal nama lama untuk negasi
    tracked = _tracked()
    for name in sorted(tracked):
        if name.startswith(allowed_prefixes):
            continue
        path = _ROOT / name
        if not path.is_file() or path.suffix not in _EKSTENSI_TEKS:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        assert _NAMA_LAMA not in text.lower(), f"sisa nama lama di {name}"


@pytest.mark.xfail(strict=False, reason="menunggu A5: aset brand sedang di-rename")
def test_aset_brand_yang_dirujuk_brand_md_ada():
    """Setiap path aset yang dirujuk docs/brand/BRAND.md harus ada di docs/brand/assets/."""
    brand = (_ROOT / "docs" / "brand" / "BRAND.md").read_text(encoding="utf-8")
    refs = set(re.findall(r"assets/([\w./-]+\.(?:png|svg|jpg))", brand))
    assert refs, "BRAND.md tidak merujuk aset apa pun"
    assets = {p.name for p in (_ROOT / "docs" / "brand" / "assets").iterdir() if p.is_file()}
    hilang = refs - assets
    assert not hilang, f"aset dirujuk tapi tidak ada: {sorted(hilang)}"


def test_versi_konsisten_dengan_pyproject():
    import importlib.metadata

    import kawi

    assert kawi.__version__ == importlib.metadata.version("kawi")


def test_setup_md_tanpa_nama_secret_lama():
    teks = (_ROOT / "docs" / "setup.md").read_text(encoding="utf-8")
    assert "KAGGLE_KEY" not in teks
    assert _NAMA_LAMA.upper() + "_" not in teks
