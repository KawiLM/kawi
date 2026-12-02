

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
    import json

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
