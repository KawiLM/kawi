"""Config tiny pretrain & SFT harus valid dan saling nyambung (dipakai job CI smoke-ddp)."""

from pathlib import Path

from kawi.train import TrainConfig, load_config

_ROOT = Path(__file__).resolve().parents[1]


def test_config_tiny_dan_tiny_sft_valid():
    m1, t1 = load_config(_ROOT / "configs/kawi-tiny.yaml")
    assert m1.vocab_size > 0 and t1.mode == "pretrain"
    m2, t2 = load_config(_ROOT / "configs/kawi-tiny-sft.yaml")
    assert t2.mode == "sft" and t2.sft_path
    # SFT lanjut checkpoint pretrain (fp32), bukan best.pt (fp16)
    assert t2.init_from.endswith("ckpt.pt"), "SFT harus init dari ckpt.pt (fp32)"
    assert Path(_ROOT / "configs/kawi-tiny-sft.yaml").exists()


def test_sft_dan_pretrain_pakai_tokenizer_dan_dim_sama():
    m1, _ = load_config(_ROOT / "configs/kawi-tiny.yaml")
    m2, _ = load_config(_ROOT / "configs/kawi-tiny-sft.yaml")
    assert (m1.dim, m1.n_layers) == (m2.dim, m2.n_layers)
    assert TrainConfig().mode in ("pretrain", "sft")
