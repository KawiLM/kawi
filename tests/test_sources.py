"""Sumber data: config_name & data_files tidak boleh dikirim sekaligus ke load_dataset."""
import sys
import types

from kawi.data.sources import FW2, Source, _scd, stream_source


def _fake_load_dataset(captured):
    def fake_load_dataset(repo, data_files=None, split=None, streaming=None, config_name=None):
        captured.update(repo=repo, data_files=data_files, config_name=config_name)
        return iter([{"text": "halo"}])
    return fake_load_dataset


def _stream(src):
    captured = {}
    fake = types.SimpleNamespace(load_dataset=_fake_load_dataset(captured))
    with __import__("unittest.mock", fromlist=["patch"]).patch.dict(sys.modules, {"datasets": fake}):
        rows = list(stream_source(src))
    assert rows
    return captured


def test_config_name_tanpa_data_files():
    c = _stream(Source(FW2, ["data/ind_Latn/test/*.parquet"], config_name="ind_Latn"))
    assert c["config_name"] == "ind_Latn"
    assert c["data_files"] is None, "config_name + data_files bersamaan memicu konflik builder"


def test_data_files_tanpa_config_name():
    c = _stream(_scd("php", 0))
    assert c["config_name"] is None
    assert c["data_files"] == ["php/train-00000-of-*.parquet"]


def test_id_p00_pakai_config():
    from kawi.data.sources import PARTS
    assert [s.config_name for s in PARTS["id-p00"].sources] == ["20231101.id", "ind_Latn"]
