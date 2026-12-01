import importlib
import sys
from pathlib import Path

import httpx
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "g.sqlite"))
    monkeypatch.setenv("API_KEYS", "")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "serve" / "gateway"))
    app_mod = importlib.import_module("app")
    importlib.reload(app_mod)

    class FakeResp:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"role": "assistant", "content": "Halo, aku Lauca."}}]}

    async def fake_post(self, url, json=None):
        assert json["messages"][0]["role"] == "system"
        return FakeResp()

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    yield TestClient(app_mod.app), app_mod
    sys.path.pop(0)


def test_chat_and_feedback(client):
    c, mod = client
    r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "halo"}], "consent": True})
    assert r.status_code == 200
    tid = r.json()["lauca_turn_id"]
    assert c.post("/feedback", json={"turn_id": tid, "rating": 1}).status_code == 200
    assert c.post("/feedback", json={"turn_id": "x", "rating": 1}).status_code == 404
    assert len(mod.store.rows()) == 1


def test_last_message_must_be_user(client):
    c, _ = client
    r = c.post("/v1/chat/completions", json={"messages": [{"role": "assistant", "content": "hai"}]})
    assert r.status_code == 400
