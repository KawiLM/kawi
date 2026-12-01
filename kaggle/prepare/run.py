# Kernel Kaggle (CPU): siapkan tokenizer + shard pretraining Lauca, lalu unggah ke HF Datasets.
# Dijalankan per bagian (PART) karena satu file FineWeb-2 ~4,8 GB parquet.
#   p00: Wikipedia id + FineWeb-2 ind_Latn test  (juga melatih tokenizer bila belum ada)
#   p01: FineWeb-2 ind_Latn train/000_00000.parquet
#   p02: FineWeb-2 ind_Latn train/000_00001.parquet
# Konstanta di bawah ditimpa oleh workflow `prepare-data.yml` lewat sed.
PART = "p00"  # LAUCA_PART
DATA_REPO = "aryasep-a/lauca-pretrain"  # LAUCA_DATA_REPO
VOCAB_SIZE = 32000
TOKENIZER_DOCS = 400_000

REF = "main"  # LAUCA_REF

import os
import subprocess
import sys

TMP = "/kaggle/tmp" if os.path.isdir("/kaggle/tmp") else "/tmp"


def sh(cmd: str) -> None:
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


# --- setup: clone repo Lauca, install, ambil HF_TOKEN dari Kaggle Secrets ---
sh(f"git clone --depth 1 --branch {REF} https://github.com/aryasep-a/Lauca.git {TMP}/Lauca")
sh(f"{sys.executable} -m pip install -q -e '{TMP}/Lauca[hub]'")
sys.path.insert(0, f"{TMP}/Lauca/src")
os.chdir(f"{TMP}/Lauca")
if not os.environ.get("HF_TOKEN"):
    from kaggle_secrets import UserSecretsClient

    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")

import itertools  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402

from datasets import load_dataset  # noqa: E402
from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

from lauca.data.clean import normalize_text  # noqa: E402
from lauca.data.shards import build_shards  # noqa: E402
from lauca.tokenizer import LaucaTokenizer, train_tokenizer  # noqa: E402

FW = "HuggingFaceFW/fineweb-2"
SOURCES = {
    "p00": [("wikimedia/wikipedia", ["20231101.id/*.parquet"]), (FW, ["data/ind_Latn/test/*.parquet"])],
    "p01": [(FW, ["data/ind_Latn/train/000_00000.parquet"])],
    "p02": [(FW, ["data/ind_Latn/train/000_00001.parquet"])],
}


def stream(repo, files):
    ds = load_dataset(repo, data_files=files, split="train", streaming=True)
    for r in ds:
        if r.get("text"):
            yield r["text"]


def texts(part):
    return itertools.chain.from_iterable(stream(r, f) for r, f in SOURCES[part])


def interleave(*iters):
    """Selang-seling sumber supaya tokenizer melihat gaya ensiklopedia dan web secara seimbang."""
    for group in itertools.zip_longest(*iters):
        yield from (x for x in group if x is not None)


api = HfApi()
api.create_repo(DATA_REPO, repo_type="dataset", private=True, exist_ok=True)
tok_dir = f"{TMP}/tokenizer"
try:
    for f in ("tokenizer.json", "tokenizer_meta.json"):
        hf_hub_download(DATA_REPO, f"tokenizer/{f}", repo_type="dataset", local_dir=TMP)
    print("tokenizer sudah ada di HF, dipakai ulang")
except Exception:
    if PART != "p00":
        raise SystemExit("tokenizer belum ada: jalankan PART=p00 dulu") from None
    print("melatih tokenizer ...")
    mixed = interleave(*(stream(r, f) for r, f in SOURCES["p00"]))
    sample = (normalize_text(t) for t in itertools.islice(mixed, TOKENIZER_DOCS))
    train_tokenizer(sample, VOCAB_SIZE, tok_dir)
    api.upload_folder(folder_path=tok_dir, path_in_repo="tokenizer", repo_id=DATA_REPO, repo_type="dataset")

out = f"{TMP}/shards"
shutil.rmtree(out, ignore_errors=True)
# FineWeb-2 sudah difilter bahasa & dedup oleh penyusunnya; filter langid kita tetap dipakai untuk Wikipedia.
meta = build_shards(texts(PART), LaucaTokenizer(tok_dir), out, part=PART, shard_tokens=250_000_000,
                    batch_docs=1024, min_chars=200, require_indonesian=(PART == "p00"))
print(json.dumps(meta, indent=2))
api.upload_folder(folder_path=out, path_in_repo="shards", repo_id=DATA_REPO, repo_type="dataset",
                  commit_message=f"shard {PART}: {meta['train']['tokens']:,} token train")
os.makedirs("/kaggle/working", exist_ok=True)
json.dump(meta, open(f"/kaggle/working/meta_{PART}.json", "w"), indent=2)
sh("du -sh " + out)
