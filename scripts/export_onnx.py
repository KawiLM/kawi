"""Export a Kawi checkpoint to ONNX for browser inference (Kawi Live).

Pipeline: ``ckpt.pt`` -> safetensors (HF layout, via :mod:`kawi.export`) ->
ONNX opset 17 with KV-cache ``past_key_values``/``present`` I/O -> int8
dynamic quantization via onnxruntime. The exported graph follows the HF ONNX
naming convention that transformers.js/onnxruntime-web consumes:
``past_key_values`` inputs (0-size at prefill), ``present`` outputs, and a
``cache_position`` tensor input so RoPE indexing stays dynamic after export.

The module also exposes a tiny model config used by the unit tests so the
exporter runs end-to-end in CI without a real checkpoint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

from kawi.model import Kawi, KawiConfig


# Tiny config (2 layers, dim 64) used by tests/CI to exercise the whole
# pipeline without any real checkpoint.
def tiny_config() -> KawiConfig:
    return KawiConfig(
        vocab_size=256,
        dim=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=128,
        max_seq_len=64,
        tie_embeddings=True,
    )


class KawiOnnxWrapper(nn.Module):
    """Export-friendly wrapper around :class:`kawi.model.Kawi`.

    Differences from the raw model:
    - RoPE tables are indexed with a ``cache_position`` tensor (dynamic
      indexing exports to ONNX; slicing by a Python int derived from a shape
      would be baked in as a constant).
    - ``past_key_values`` is a flat tuple of ``2 * n_layers`` tensors shaped
      ``(B, n_kv_heads, S_past, head_dim)`` — pass zero-size tensors for
      prefill (S_past = 0).
    - Returns full logits ``(B, T, V)`` plus ``present`` tensors.
    - Attention is computed with plain matmuls (not SDPA) so the graph stays
      portable across onnxruntime-web execution providers.
    """

    def __init__(self, model: Kawi) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, cache_position: torch.Tensor, past_key_values):
        m = self.model
        x = m.embed_tokens(input_ids)
        cos = m.rope_cos.index_select(0, cache_position)
        sin = m.rope_sin.index_select(0, cache_position)

        # k positions are 0..cache_position[-1]; all-true mask when T == 1.
        k_pos = torch.arange(cache_position[-1] + 1, dtype=torch.int64, device=cache_position.device)
        attn_mask = (k_pos.unsqueeze(0) <= cache_position.unsqueeze(1)).to(x.dtype)  # (T, S)

        present = []
        for i, layer in enumerate(m.layers):
            h = layer.input_layernorm(x)
            attn = layer.self_attn
            B, T, _ = h.shape
            q = attn.q_proj(h).view(B, T, attn.n_heads, attn.hd).transpose(1, 2)
            k = attn.k_proj(h).view(B, T, attn.n_kv, attn.hd).transpose(1, 2)
            v = attn.v_proj(h).view(B, T, attn.n_kv, attn.hd).transpose(1, 2)
            k_new = self._apply_rope(k, cos, sin)
            q = self._apply_rope(q, cos, sin)

            past_k, past_v = past_key_values[2 * i], past_key_values[2 * i + 1]
            k_full = torch.cat([past_k, k_new], dim=2)
            v_full = torch.cat([past_v, v], dim=2)
            present.extend([k_full, v_full])

            rep = attn.n_heads // attn.n_kv
            if rep > 1:
                k_att = k_full.repeat_interleave(rep, dim=1)
                v_att = v_full.repeat_interleave(rep, dim=1)
            else:
                k_att, v_att = k_full, v_full

            scores = torch.matmul(q, k_att.transpose(-2, -1)) / (attn.hd**0.5)
            # (B, H, T, S): mask broadcast over heads/batch.
            scores = scores + (1.0 - attn_mask.unsqueeze(0).unsqueeze(0)) * torch.finfo(scores.dtype).min
            probs = torch.softmax(scores, dim=-1)
            y = torch.matmul(probs, v_att)
            x = x + attn.o_proj(y.transpose(1, 2).reshape(B, T, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))

        logits = m.lm_head(m.norm(x))
        return logits, tuple(present)

    @staticmethod
    def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        rotated = torch.cat([-x2, x1], dim=-1)
        return (x * cos + rotated * sin).to(x.dtype)


def make_past(model: Kawi, batch: int = 1, seq_len: int = 0, device=None):
    """Zero-size (or filled) past tensors, one (K, V) pair per layer."""
    cfg = model.cfg
    shape = (batch, cfg.n_kv_heads, seq_len, cfg.head_dim)
    return tuple(torch.zeros(shape, device=device) for _ in range(2 * cfg.n_layers))


def export_onnx(model: Kawi, out_path: str | Path, opset: int = 17) -> Path:
    """Export ``model`` to ONNX with dynamic shapes and KV-cache I/O."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    wrapper = KawiOnnxWrapper(model).eval()
    cfg = model.cfg
    # sample a mid-sequence step (past_len > 0) so the KV-cat ops are real in
    # the traced graph; zero-size pasts at trace time get folded to static shapes.
    T, S = 4, 2
    inputs = (
        torch.randint(0, cfg.vocab_size, (1, T)),
        torch.arange(S, S + T),
        make_past(model, seq_len=S),
    )
    dyn = {
        "input_ids": {0: "batch", 1: "seq"},
        "cache_position": {0: "seq"},
    }
    for i in range(cfg.n_layers * 2):
        dyn[f"past_{i}"] = {0: "batch", 2: "past_len"}
        dyn[f"present_{i}"] = {0: "batch", 2: "total_len"}
    dyn["logits"] = {0: "batch", 1: "seq"}
    torch.onnx.export(
        wrapper,
        inputs,
        str(out_path),
        input_names=["input_ids", "cache_position", *[f"past_{i}" for i in range(cfg.n_layers * 2)]],
        output_names=["logits", *[f"present_{i}" for i in range(cfg.n_layers * 2)]],
        dynamic_axes=dyn,
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,  # legacy TorchScript exporter: robust for tensor-driven dynamic shapes (KV cache)
    )
    return out_path


def quantize_int8(onnx_path: str | Path, out_path: str | Path) -> Path:
    """Dynamic int8 weight quantization (onnxruntime)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_path = Path(out_path)
    quantize_dynamic(str(onnx_path), str(out_path), weight_type=QuantType.QInt8)
    return out_path


def export_checkpoint(
    ckpt: str | Path, out_dir: str | Path, opset: int = 17, quantize: bool = True,
    tokenizer_dir: str | Path | None = None,
) -> dict:
    """Full pipeline: ckpt.pt -> safetensors -> ONNX (-> int8).

    Returns a dict of artifact paths and sizes for packaging/reporting.
    """
    from kawi.train import load_model

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, ck = load_model(ckpt)

    # 1. safetensors in HF layout (kawi.export handles RoPE/GQA layout).
    from safetensors.torch import save_file

    from kawi.export import hf_config, hf_state_dict

    sd = {k: v.detach().cpu().contiguous() for k, v in hf_state_dict(model).items()}
    st_path = out_dir / "model.safetensors"
    save_file(sd, str(st_path), metadata={"format": "pt"})
    (out_dir / "config.json").write_text(json.dumps(hf_config(model.cfg), indent=2) + "\n")
    if tokenizer_dir is not None:
        import shutil

        src = Path(tokenizer_dir)
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json"):
            p = src / name
            if p.exists():
                shutil.copy(p, out_dir / name)

    # 2. ONNX fp32.
    onnx_path = export_onnx(model, out_dir / "model.onnx", opset=opset)

    result = {"safetensors": str(st_path), "onnx": str(onnx_path)}
    if quantize:
        q_path = quantize_int8(onnx_path, out_dir / "model_int8.onnx")
        result["onnx_int8"] = str(q_path)

    result["checkpoint"] = {
        k: v for k, v in ck.items() if k not in ("model", "model_config") and isinstance(v, (int, float, str))
    }
    result["config"] = model.cfg.to_dict()
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Export a Kawi checkpoint to ONNX (opset 17) + int8 quantization")
    ap.add_argument("--ckpt", required=True, help="path to ckpt .pt file")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--no-quantize", action="store_true", help="skip int8 dynamic quantization")
    ap.add_argument("--tokenizer", default=None, help="optional tokenizer dir to copy into the output")
    args = ap.parse_args()
    result = export_checkpoint(args.ckpt, args.out, opset=args.opset,
                               quantize=not args.no_quantize, tokenizer_dir=args.tokenizer)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
