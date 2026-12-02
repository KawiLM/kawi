"""Config_name dari Source harus diteruskan ke load_dataset."""
import sys
import types

from kawi.data.sources import FW2, WIKI, Source, stream_source


def test_stream_source_meneruskan_config_name(monkeypatch):
    captured = {}

    def fake_load_dataset(repo, data_files=None, split=None, streaming=None, config_name=None):
        captured["repo"] = repo
        captured["config_name"] = config_name

        def gen():
            yield {"text": "halo"}

        return iter(gen())

    fake = types.SimpleNamespace(load_dataset=fake_load_dataset)
    monkeypatch.setitem(sys.modules, "datasets", fake)
    src = Source(FW2, ["data/ind_Latn/test/*.parquet"], config_name="ind_Latn")
    rows = list(stream_source(src))
    assert rows, "dokumen harus di-yield"
    assert captured["repo"] == FW2
    assert captured["config_name"] == "ind_Latn"


def test_sumber_wiki_memiliki_config():
    part = __import__("kawi.data.sources", fromlist=["PARTS"]).PARTS["id-p00"]
    cfgs = [s.config_name for s in part.sources]
    assert cfgs == ["20231101.id", "ind_Latn"]
    assert WIKI in part.sources[0].repo
