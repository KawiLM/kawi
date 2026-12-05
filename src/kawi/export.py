"""Ekspor checkpoint Kawi ke format Hugging Face `LlamaForCausalLM`.

Hasilnya bisa dimuat `transformers` dan dikonversi ke GGUF dengan
`convert_hf_to_gguf.py` dari llama.cpp tanpa kode tambahan.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from kawi.tokenizer import CHAT_TEMPLATE, END, SPECIAL_TOKENS

# Guard: id EOS akhir (<|end|>) harus selalu cocok dengan urutan SPECIAL_TOKENS.
# Sebelumnya dipakai SPECIAL_TOKENS.index("<|end|>") yang diam-diam salah bila urutan berubah.
assert SPECIAL_TOKENS.index("<|end|>") == END, (
    f"id <|end|> berubah: SPECIAL_TOKENS.index={SPECIAL_TOKENS.index('<|end|>')} vs END={END}"
)


def hf_config(cfg) -> dict:
    return {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.dim,
        "intermediate_size": cfg.ffn_dim,
        "num_hidden_layers": cfg.n_layers,
        "num_attention_heads": cfg.n_heads,
        "num_key_value_heads": cfg.n_kv_heads,
        "head_dim": cfg.head_dim,
        "max_position_embeddings": cfg.max_seq_len,
        "rms_norm_eps": cfg.norm_eps,
        "rope_theta": cfg.rope_theta,
        "hidden_act": "silu",
        "attention_bias": False,
        "mlp_bias": False,
        "tie_word_embeddings": cfg.tie_embeddings,
        "bos_token_id": cfg.bos_id,
        "eos_token_id": [cfg.eos_id, END],
        "pad_token_id": cfg.pad_id,
        "torch_dtype": "float32",
    }


def hf_state_dict(model) -> dict:
    sd = {}
    for k, v in model.state_dict().items():
        if k.startswith("rope_"):
            continue
        if k == "lm_head.weight":
            if model.cfg.tie_embeddings:
                continue
            sd[k] = v
        else:
            sd[f"model.{k}"] = v
    return {k: v.detach().cpu().contiguous() for k, v in sd.items()}


def export_hf(ckpt: str | Path, tokenizer_dir: str | Path, out_dir: str | Path, dtype: str = "float16") -> Path:
    import torch
    from safetensors.torch import save_file

    from kawi.train import load_model

    model, _ = load_model(ckpt)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tdtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
    sd = {k: v.to(tdtype) for k, v in hf_state_dict(model).items()}
    save_file(sd, str(out / "model.safetensors"), metadata={"format": "pt"})
    cfg = hf_config(model.cfg)
    cfg["torch_dtype"] = dtype
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (out / "generation_config.json").write_text(
        json.dumps(
            {
                "bos_token_id": model.cfg.bos_id,
                "eos_token_id": cfg["eos_token_id"],
                "pad_token_id": model.cfg.pad_id,
                "do_sample": True,
                "temperature": 0.7,
                "top_p": 0.95,
                "repetition_penalty": 1.1,
            },
            indent=2,
        )
        + "\n"
    )
    tok_src = Path(tokenizer_dir)
    tok_src = tok_src / "tokenizer.json" if tok_src.is_dir() else tok_src
    shutil.copy(tok_src, out / "tokenizer.json")
    (out / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "bos_token": "<|bos|>",
                "eos_token": "<|end|>",
                "pad_token": "<|pad|>",
                "add_bos_token": False,
                "add_eos_token": False,
                "clean_up_tokenization_spaces": False,
                "model_max_length": model.cfg.max_seq_len,
                "chat_template": CHAT_TEMPLATE,
            },
            indent=2,
        )
        + "\n"
    )
    (out / "special_tokens_map.json").write_text(
        json.dumps({"bos_token": "<|bos|>", "eos_token": "<|end|>", "pad_token": "<|pad|>"}, indent=2) + "\n"
    )
    return out
