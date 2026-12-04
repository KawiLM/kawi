"""Sumber data: config dipakai via kwarg `name`, data_files SELALU dikirim.

Regression: ketika data_files diabaikan saat config_name terisi, part
id-p01/id-p02 me-stream SELURUH split config ind_Latn (32 file / 152 GB).
Terverifikasi langsung ke HF (6 Des 2026): load_dataset_builder resolve
tepat src.files dengan maupun tanpa config_name — tidak ada konflik builder.
"""
import sys
import types
from unittest.mock import patch

from kawi.data.sources import FW2, FW_EDU, PARTS, Source, _scd, stream_source


def _fake_load_dataset(captured):
    def fake_load_dataset(repo, data_files=None, split=None, streaming=None, name=None):
        captured.update(repo=repo, data_files=data_files, name=name)
        return iter([{"text": "halo"}])
    return fake_load_dataset


def _stream(src):
    captured = {}
    fake = types.SimpleNamespace(load_dataset=_fake_load_dataset(captured))
    with patch.dict(sys.modules, {"datasets": fake}):
        rows = list(stream_source(src))
    assert rows
    return captured


def test_config_dan_data_files_dikirim_bersama():
    c = _stream(Source(FW2, ["data/ind_Latn/train/000_00000.parquet"], config_name="ind_Latn"))
    assert c["name"] == "ind_Latn"
    assert c["data_files"] == ["data/ind_Latn/train/000_00000.parquet"]


def test_config_tanpa_files_tetap_kirim_data_files():
    # glob pattern (kasus id-p00): data_files tetap menentukan file yang di-stream
    c = _stream(Source(FW2, ["data/ind_Latn/test/*.parquet"], config_name="ind_Latn"))
    assert c["name"] == "ind_Latn"
    assert c["data_files"] == ["data/ind_Latn/test/*.parquet"]


def test_data_files_tanpa_config():
    c = _stream(_scd("php", 0))
    assert c["name"] is None
    assert c["data_files"] == ["php/train-00000-of-*.parquet"]


def test_id_p00_pakai_config():
    assert [s.config_name for s in PARTS["id-p00"].sources] == ["20231101.id", "ind_Latn"]


def test_id_p01_p02_satu_file_per_part():
    for part, fname in (("id-p01", "000_00000.parquet"), ("id-p02", "000_00001.parquet")):
        src = PARTS[part].sources[0]
        assert src.config_name == "ind_Latn"
        assert src.files == [f"data/ind_Latn/train/{fname}"]


def test_en_p00_p01_file_beda():
    f0 = PARTS["en-p00"].sources[0].files
    f1 = PARTS["en-p01"].sources[0].files
    assert f0 == [f"fineweb-edu-dedup/train-{i:05d}-of-00234.parquet" for i in (0, 1)]
    assert f1 == [f"fineweb-edu-dedup/train-{i:05d}-of-00234.parquet" for i in (2, 3)]
    assert not set(f0) & set(f1), "en-p00 dan en-p01 tidak boleh memproses file sama"


def test_semua_part_hf_files_nonempty():
    for name, part in PARTS.items():
        for s in part.sources:
            if s.repo == FW_EDU or s.repo == FW2 or s.repo.startswith("wikimedia/"):
                assert s.files, f"{name}: part HF tanpa data_files berbahaya (stream seluruh split)"
