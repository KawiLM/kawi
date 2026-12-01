# Kernel Kaggle (GPU 2x T4): lanjutkan pretraining Lauca dari checkpoint terakhir.
# Alur: unduh tokenizer + shard (HF Datasets) -> unduh checkpoint (HF model privat) ->
#       torchrun train --resume (berhenti rapi sebelum 12 jam) -> eval bpb per sumber +
#       HumanEval/MBPP (eksekusi unit test) -> unggah checkpoint.
# Checkpoint juga diunggah tiap jam di latar belakang supaya tidak hilang kalau sesi putus.
# Konstanta ditimpa workflow `pretrain.yml` lewat sed.
REF = "main"  # LAUCA_REF
CONFIG = "configs/lauca-100m.yaml"  # LAUCA_CONFIG
DATA_REPO = "aryasep-a/lauca-corpus"  # LAUCA_DATA_REPO
CKPT_REPO = "aryasep-a/lauca-100m-v2-ckpt"  # LAUCA_CKPT_REPO
UPLOAD_EVERY_MIN = 60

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

import json  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import yaml  # noqa: E402
from huggingface_hub import HfApi, snapshot_download  # noqa: E402

api = HfApi()
api.create_repo(CKPT_REPO, private=True, exist_ok=True)
data = Path(TMP) / "data"
snapshot_download(DATA_REPO, repo_type="dataset", local_dir=data, allow_patterns=["tokenizer/*", "shards/*"])

cfg = yaml.safe_load(open(CONFIG))
out = Path(cfg["train"]["out_dir"])
out.mkdir(parents=True, exist_ok=True)
files = {f for f in api.list_repo_files(CKPT_REPO)}
for f in ("ckpt.pt", "best.pt", "log.jsonl", "summary.json"):
    if f in files:
        api.hf_hub_download(CKPT_REPO, f, local_dir=out)
if (out / "summary.json").exists():
    prev = json.loads((out / "summary.json").read_text())
    if prev["step"] >= cfg["train"]["max_steps"]:
        print(f"pretraining sudah selesai di step {prev['step']}; tidak ada yang dijalankan")
        sys.exit(0)

from lauca.data.shards import source_of  # noqa: E402

have = {source_of(f, "train") for f in (data / "shards").glob("train_*.bin")}
missing = [k for k, w in (cfg["train"].get("mix") or {}).items() if w > 0 and k not in have]
if missing:
    raise SystemExit(f"shard untuk sumber {missing} belum ada di {DATA_REPO}: jalankan workflow prepare-data dulu")
cfg["train"]["data_dir"] = str(data / "shards")
cfg["train"]["tokenizer"] = str(data / "tokenizer")
run_cfg = Path(TMP) / "run.yaml"
run_cfg.write_text(yaml.safe_dump(cfg))


def upload(paths, msg):
    ops = [p for p in paths if (out / p).exists()]
    if ops:
        api.upload_folder(folder_path=out, repo_id=CKPT_REPO, allow_patterns=ops, commit_message=msg)


stop = threading.Event()


def uploader():
    last = 0.0
    while not stop.wait(UPLOAD_EVERY_MIN * 60):
        ck = out / "ckpt.pt"
        if ck.exists() and ck.stat().st_mtime > last:
            last = ck.stat().st_mtime
            try:
                upload(["ckpt.pt", "best.pt", "log.jsonl"], "checkpoint berkala")
                print("checkpoint berkala terunggah", flush=True)
            except Exception as e:  # jangan hentikan training karena jaringan
                print("gagal unggah berkala:", e, flush=True)


threading.Thread(target=uploader, daemon=True).start()
n_gpu = max(torch.cuda.device_count(), 1)
sh("nvidia-smi || true")
t0 = time.time()
sh(f"torchrun --standalone --nproc_per_node={n_gpu} -m lauca.cli train --config {run_cfg} --resume")
stop.set()
summary = json.loads((out / "summary.json").read_text())
print(json.dumps(summary, indent=2))
if (out / "best.pt").exists():
    sh(f"lauca eval --ckpt {out}/best.pt --tokenizer {data}/tokenizer --data-dir {data}/shards "
       f"--max-tokens 2000000 --out {out}/eval.json")
    # pass@1 greedy; model base dievaluasi sebagai autocomplete (prompt = signature + docstring)
    sh(f"lauca eval-code --ckpt {out}/best.pt --tokenizer {data}/tokenizer --tasks humaneval,mbpp "
       f"--out {out}/eval.json || true")
    sh(f"lauca eval-mc --ckpt {out}/best.pt --tokenizer {data}/tokenizer --tasks mmlu-eng "
       f"--out {out}/eval.json || true")
upload(["ckpt.pt", "best.pt", "log.jsonl", "summary.json", "eval.json"],
       f"sesi selesai: step {summary['step']} ({summary['stop']}), val {summary['val_loss']}")
Path("/kaggle/working").mkdir(exist_ok=True)
for f in ("summary.json", "eval.json", "log.jsonl"):
    if (out / f).exists():
        (Path("/kaggle/working") / f).write_text((out / f).read_text())
print(f"selesai dalam {(time.time() - t0) / 60:.1f} menit")
