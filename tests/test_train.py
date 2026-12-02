

def test_tokenizer_hash_and_resume_guard(tmp_path_factory, tokenizer_dir):
    import pytest

    from kawi.model import KawiConfig
    from kawi.train import check_resume_compatible, config_hash, tokenizer_hash

    tok = tokenizer_hash(tokenizer_dir)
    assert tok and len(tok) == 16
    mcfg = KawiConfig(vocab_size=400, dim=32, n_layers=1, n_heads=2, n_kv_heads=1, max_seq_len=64)
    h = config_hash(mcfg)
    ck = {"extra": {"tokenizer_hash": tok, "model_config_hash": h}}
    check_resume_compatible(ck, mcfg, tokenizer_dir)  # cocok: lolos
    ck_lama = {"extra": {}}  # checkpoint lama tanpa fingerprint: lolos
    check_resume_compatible(ck_lama, mcfg, tokenizer_dir)
    with pytest.raises(ValueError, match="tokenizer"):
        check_resume_compatible({**ck, "extra": {**ck["extra"], "tokenizer_hash": "beda123"}}, mcfg, tokenizer_dir)
    with pytest.raises(ValueError, match="config"):
        check_resume_compatible({**ck, "extra": {**ck["extra"], "model_config_hash": "beda456"}},
                                KawiConfig(vocab_size=400, dim=64, n_layers=1, n_heads=2, n_kv_heads=1,
                                           max_seq_len=64), tokenizer_dir)


def test_load_model_fp16_best_becomes_fp32(tmp_path_factory, tokenizer_dir):
    import torch

    from kawi.model import Kawi, KawiConfig
    from kawi.train import TrainConfig, config_hash, load_model, save_checkpoint, tokenizer_hash

    out = tmp_path_factory.mktemp("ckpt_fp16")
    mcfg = KawiConfig(vocab_size=400, dim=32, n_layers=1, n_heads=2, n_kv_heads=1, max_seq_len=64)
    model = Kawi(mcfg)
    tcfg = TrainConfig(tokenizer=str(tokenizer_dir))
    save_checkpoint(out / "best.pt", model, None, None, 1, mcfg, tcfg, half_weights=True)
    assert (out / "best.pt").stat().st_size > 0
    loaded, ck = load_model(out / "best.pt")
    assert all(p.dtype == torch.float32 for p in loaded.parameters()), "fp16 harus dikonversi fp32 saat load"
    assert ck["extra"]["model_config_hash"] == config_hash(mcfg)
    assert ck["extra"]["tokenizer_hash"] == tokenizer_hash(tokenizer_dir)


def test_resume_missing_checkpoint_hard_error(tmp_path):
    """--resume tanpa checkpoint harus error keras, bukan mulai dari nol diam-diam."""
    import pytest

    from kawi.model import KawiConfig
    from kawi.train import TrainConfig, train

    m = KawiConfig(vocab_size=400, dim=32, n_layers=1, n_heads=2, n_kv_heads=1, max_seq_len=64)
    t = TrainConfig(data_dir=str(tmp_path / "tidakada"), out_dir=str(tmp_path / "run"))
    with pytest.raises(SystemExit, match="ckpt.pt"):
        train(m, t, resume=True)


def test_resume_missing_checkpoint_allow_fresh(tmp_path, shard_dir, tokenizer_dir):
    """--allow-fresh mengizinkan mulai dari nol secara sengaja (tercatat di log)."""

    from kawi.model import KawiConfig
    from kawi.train import TrainConfig, train

    m = KawiConfig(vocab_size=400, dim=32, n_layers=1, n_heads=2, n_kv_heads=1, max_seq_len=64)
    t = TrainConfig(data_dir=str(shard_dir), tokenizer=str(tokenizer_dir), out_dir=str(tmp_path / "run"),
                    micro_batch=4, grad_accum=1, max_steps=1, eval_every=5, eval_tokens=2000,
                    save_every=5, log_every=1, allow_fresh=True)
    s = train(m, t, resume=True)
    assert s["step"] == 1
    log = (tmp_path / "run" / "log.jsonl").read_text()
    assert "allow-fresh" in log.lower(), "keputusan mulai dari nol harus tercatat di log"


def test_load_config_vocab_auto_meta_missing(tmp_path):
    """vocab_size: auto tanpa meta.json/tokenizer_meta.json harus error keras."""
    import pytest
    import yaml

    from kawi.train import load_config

    cfg = {"model": {"vocab_size": "auto", "dim": 32, "n_layers": 1, "n_heads": 2, "n_kv_heads": 1,
                     "max_seq_len": 64},
           "train": {"data_dir": str(tmp_path / "data"), "tokenizer": str(tmp_path / "tok")}}
    (tmp_path / "data").mkdir()  # folder data sudah ada tapi meta hilang
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(SystemExit) as e:
        load_config(p)
    msg = str(e.value)
    assert str(tmp_path / "data" / "meta.json") in msg and str(tmp_path / "tok" / "tokenizer_meta.json") in msg
    assert "vocab_size" in msg


def test_load_config_vocab_auto_checkout_baru_fallback(tmp_path, capsys):
    """Checkout benar-benar baru (tanpa folder data/tokenizer): fallback default + peringatan."""
    import yaml

    from kawi.model import KawiConfig
    from kawi.train import load_config

    cfg = {"model": {"vocab_size": "auto", "dim": 32, "n_layers": 1, "n_heads": 2, "n_kv_heads": 1,
                     "max_seq_len": 64},
           "train": {"data_dir": "artifacts/tidak/ada", "tokenizer": "artifacts/tidak/ada/tok"}}
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    mcfg, _ = load_config(p)
    assert mcfg.vocab_size == KawiConfig().vocab_size
    assert "PERINGATAN" in capsys.readouterr().err


def test_load_config_vocab_auto_conflict(tmp_path):
    """meta.json dan tokenizer_meta.json ada tapi vocab_size beda -> error."""
    import pytest
    import yaml

    from kawi.train import load_config

    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "meta.json").write_text('{"vocab_size": 400}')
    (tmp_path / "tok").mkdir()
    (tmp_path / "tok" / "tokenizer_meta.json").write_text('{"vocab_size": 512}')
    cfg = {"model": {"vocab_size": "auto", "dim": 32, "n_layers": 1, "n_heads": 2, "n_kv_heads": 1,
                     "max_seq_len": 64},
           "train": {"data_dir": str(tmp_path / "data"), "tokenizer": str(tmp_path / "tok")}}
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(SystemExit, match="berbeda"):
        load_config(p)


def test_load_config_vocab_auto_from_meta(tmp_path):
    """Satu sumber meta saja tetap dipakai."""
    import yaml

    from kawi.train import load_config

    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "meta.json").write_text('{"vocab_size": 400}')
    cfg = {"model": {"vocab_size": "auto", "dim": 32, "n_layers": 1, "n_heads": 2, "n_kv_heads": 1,
                     "max_seq_len": 64},
           "train": {"data_dir": str(tmp_path / "data"), "tokenizer": str(tmp_path / "tok")}}
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    mcfg, _ = load_config(p)
    assert mcfg.vocab_size == 400


def test_eval_sebelum_save_pada_step_sama(tmp_path, shard_dir, tokenizer_dir):
    """eval_every=100, save_every=250: best_val di ckpt harus = min val yang terlihat."""
    import json

    import torch

    from kawi.model import KawiConfig
    from kawi.train import TrainConfig, train

    m = KawiConfig(vocab_size=400, dim=48, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=128, max_seq_len=64)
    t = TrainConfig(data_dir=str(shard_dir), tokenizer=str(tokenizer_dir), out_dir=str(tmp_path / "run"),
                    micro_batch=4, grad_accum=1, max_steps=250, eval_every=100, eval_tokens=2000,
                    save_every=250, log_every=50)
    s = train(m, t)
    ck = torch.load(tmp_path / "run" / "ckpt.pt", map_location="cpu", weights_only=False)
    vals = [r["val_loss"] for r in map(json.loads, (tmp_path / "run" / "log.jsonl").read_text().splitlines())
            if "val_loss" in r]
    assert vals and round(ck["extra"]["best_val"], 4) == min(vals) == round(s["best_val"], 4)


def test_eval_sebelum_save_final_ketika_dihentikan_waktu(tmp_path, shard_dir, tokenizer_dir):
    """Berhenti karena max_minutes: eval final harus sebelum _save() agar best_val ckpt tak basi."""
    import math

    from kawi.model import KawiConfig
    from kawi.train import TrainConfig, train

    m = KawiConfig(vocab_size=400, dim=48, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=128, max_seq_len=64)
    t = TrainConfig(data_dir=str(shard_dir), tokenizer=str(tokenizer_dir), out_dir=str(tmp_path / "run"),
                    micro_batch=4, grad_accum=1, max_steps=50, eval_every=100, eval_tokens=2000,
                    save_every=250, log_every=1, max_minutes=1e-5)
    s = train(m, t)
    assert s["stop"] == "time_budget"
    import torch

    ck = torch.load(tmp_path / "run" / "ckpt.pt", map_location="cpu", weights_only=False)
    assert math.isfinite(ck["extra"]["best_val"]), "best_val di ckpt.pt basi: save terjadi sebelum eval final"
    assert ck["extra"]["best_val"] == s["best_val"]


def test_cmd_eval_dan_generate_pilih_device(monkeypatch):
    """cmd_eval & cmd_generate harus memuat model ke cuda bila tersedia (sama seperti eval-code)."""
    import pytest

    import kawi.train as kt
    from kawi import cli

    seen = {}

    def fake_load_model(path, device="cpu"):
        seen.setdefault(path, []).append(device)
        raise SystemExit("berhenti-disini")

    monkeypatch.setattr(kt, "load_model", fake_load_model)
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    def _argv(cmd):
        return [cmd, "--ckpt", "dummy.pt", *(["--prompt", "x"] if cmd == "generate" else [])]

    for cmd in ("eval", "generate"):
        with pytest.raises(SystemExit, match="berhenti-disini"):
            cli.main(_argv(cmd))
    assert seen["dummy.pt"] == ["cuda", "cuda"], "device harus cuda bila tersedia"

    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    for cmd in ("eval", "generate"):
        with pytest.raises(SystemExit, match="berhenti-disini"):
            cli.main(_argv(cmd))
    assert seen["dummy.pt"][-2:] == ["cpu", "cpu"]


def test_bf16_dan_scaler_api_baru(monkeypatch):
    """Bentuk API torch baru harus terpakai; kwarg lama ditolak monkeypatch."""
    import torch

    from kawi.train import _bf16_supported, _make_scaler

    def bf16_baru(*, including_emulation=True):  # menolak pemanggilan tanpa kwarg
        return not including_emulation

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", bf16_baru)
    assert _bf16_supported() is True, "harus memanggil dengan including_emulation eksplisit"

    calls = {}

    def scaler_baru(device_type, *, enabled=True):  # bentuk torch.amp.GradScaler(dev_type, ...)
        calls["dev"] = device_type
        calls["enabled"] = enabled
        return "baru"

    monkeypatch.setattr(torch.amp, "GradScaler", scaler_baru)
    assert _make_scaler("cuda", enabled=True) == "baru"
    assert calls == {"dev": "cuda", "enabled": True}

    def scaler_lama(*, enabled=True):  # bentuk torch.cuda.amp.GradScaler(enabled=...)
        calls["lama"] = enabled
        return "lama"

    monkeypatch.delattr(torch.amp, "GradScaler")  # torch < 2.3: tidak ada torch.amp.GradScaler
    monkeypatch.setattr(torch.cuda.amp, "GradScaler", scaler_lama)
    monkeypatch.setattr(torch.cpu.amp, "GradScaler", scaler_lama)
    assert _make_scaler("cpu", enabled=False) == "lama"
    assert calls["lama"] is False
