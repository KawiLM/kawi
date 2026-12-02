"""Test brand: konsistensi aset dan bebas nama lama di docs/brand."""

import re
from pathlib import Path

BRAND_DIR = Path(__file__).resolve().parent.parent / "docs" / "brand"


def test_semua_tautan_aset_brand_md_ada():
    md = (BRAND_DIR / "BRAND.md").read_text(encoding="utf-8")
    paths = set(re.findall(r"assets/[\w.\-]+", md))
    assert paths, "BRAND.md tidak merujuk aset apa pun"
    for p in sorted(paths):
        assert (BRAND_DIR / p).is_file(), f"aset tidak ada: {p}"


def test_skrip_brand_tanpa_nama_lama():
    for name in ("build.py", "sheet.py"):
        text = (BRAND_DIR / name).read_text(encoding="utf-8")
        assert "lauca" not in text.lower(), f"{name} masih memuat 'lauca'"


def test_tidak_ada_file_lauca_di_assets():
    sisa = list((BRAND_DIR / "assets").glob("lauca-*"))
    assert sisa == [], f"file lama masih ada: {[p.name for p in sisa]}"
