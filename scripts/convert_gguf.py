"""Konversi model Lauca (format HF Llama) ke GGUF memakai convert_hf_to_gguf.py dari llama.cpp.

Tokenizer Lauca dilatih sendiri, jadi hash pre-tokenizer-nya tidak terdaftar di llama.cpp.
Pre-tokenizer Lauca adalah ByteLevel standar GPT-2, jadi kita beri tahu konverter untuk
memakai tipe "gpt-2".

    python scripts/convert_gguf.py --llama-cpp /path/llama.cpp artifacts/hf --outtype q8_0 --outfile x.gguf
"""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    args = sys.argv[1:]
    if "--llama-cpp" not in args:
        raise SystemExit("butuh --llama-cpp <path ke repo llama.cpp>")
    i = args.index("--llama-cpp")
    root = Path(args[i + 1]).resolve()
    del args[i : i + 2]
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "gguf-py"))

    import convert_hf_to_gguf as conv

    try:  # llama.cpp baru: kelas dipindah ke paket conversion/
        from conversion.base import TextModel as base
    except ImportError:
        base = getattr(conv, "TextModel", None) or conv.Model  # versi lama
    orig = base.get_vocab_base_pre

    def get_vocab_base_pre(self, tokenizer) -> str:
        try:
            return orig(self, tokenizer)
        except NotImplementedError:
            return "gpt-2"

    base.get_vocab_base_pre = get_vocab_base_pre
    sys.argv = ["convert_hf_to_gguf.py", *args]
    conv.main()


if __name__ == "__main__":
    main()
