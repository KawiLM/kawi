"""Kernel Kaggle: SFT QLoRA Lauca -> eval golden set -> GGUF -> upload kandidat ke HF.

Dipush otomatis oleh .github/workflows/train.yml. Butuh Kaggle Secret: HF_TOKEN.
RUN_ID disisipkan oleh workflow (baris PLACEHOLDER_RUN_ID).

Status: belum divalidasi di GPU. Jalankan sekali secara manual di Fase 0 dengan
base_model unsloth/Qwen3-0.6B sebelum mengandalkan jadwal otomatis.
"""

import json
import os
import subprocess
import sys

LAUCA_REF = "main"
RUN_ID = "manual"  # PLACEHOLDER_RUN_ID
CONFIG = "configs/lauca-1.0.yaml"

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "unsloth", "pyyaml"], check=True)
subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", LAUCA_REF,
                "https://github.com/aryasep-a/Lauca.git", "/kaggle/working/Lauca"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "/kaggle/working/Lauca"],
               check=True)
os.chdir("/kaggle/working/Lauca")

from kaggle_secrets import UserSecretsClient

os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")

from unsloth import FastLanguageModel  # harus diimpor sebelum trl/transformers

import yaml
from datasets import load_dataset
from huggingface_hub import HfApi
from trl import SFTConfig, SFTTrainer

from lauca.eval.runner import run_golden
from lauca.io import read_jsonl

cfg = yaml.safe_load(open(CONFIG, encoding="utf-8"))
bm, lc, tc, hub = cfg["base_model"], cfg["lora"], cfg["train"], cfg["hub"]
OUT = "/kaggle/working/out"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=bm["name"], max_seq_length=bm["max_seq_length"], load_in_4bit=bm["load_in_4bit"])
model = FastLanguageModel.get_peft_model(
    model, r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
    target_modules=lc["target_modules"], bias="none",
    use_gradient_checkpointing="unsloth", random_state=tc["seed"])

ds = load_dataset("json", data_files={
    "train": f"hf://datasets/{hub['dataset_repo']}/train.jsonl",
    "validation": f"hf://datasets/{hub['dataset_repo']}/validation.jsonl",
})


def fmt(ex):
    text = tokenizer.apply_chat_template(ex["messages"], tokenize=False, enable_thinking=False)
    return {"text": text}


ds = ds.map(fmt, remove_columns=ds["train"].column_names)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=ds["train"],
    eval_dataset=ds["validation"],
    args=SFTConfig(
        output_dir=OUT, dataset_text_field="text", max_seq_length=bm["max_seq_length"],
        num_train_epochs=tc["epochs"], learning_rate=tc["learning_rate"],
        lr_scheduler_type=tc["lr_scheduler"], warmup_ratio=tc["warmup_ratio"],
        per_device_train_batch_size=tc["per_device_batch_size"],
        gradient_accumulation_steps=tc["gradient_accumulation_steps"],
        fp16=tc["fp16"], bf16=False, seed=tc["seed"], logging_steps=10,
        eval_strategy="steps", eval_steps=tc["eval_steps"],
        save_steps=tc["save_steps"], save_total_limit=2, report_to="none",
    ),
)
train_result = trainer.train()

# ---- Evaluasi golden set dengan model yang baru dilatih ----
FastLanguageModel.for_inference(model)


def generate(messages):
    ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                        enable_thinking=False, return_tensors="pt").to("cuda")
    out = model.generate(input_ids=ids, max_new_tokens=512, temperature=0.2, do_sample=True)
    return tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True)


golden = list(read_jsonl("data/eval/golden.jsonl"))
result = run_golden(golden, generate, system=cfg.get("system_prompt"))
result["meta"] = {"run_id": RUN_ID, "ref": LAUCA_REF, "config": cfg,
                  "train_loss": train_result.training_loss}
json.dump(result, open("/kaggle/working/eval.json", "w"), ensure_ascii=False, indent=2)
print(json.dumps(result["summary"], indent=2))

# ---- Simpan adapter + GGUF, upload kandidat ----
model.save_pretrained(f"{OUT}/adapter")
tokenizer.save_pretrained(f"{OUT}/adapter")
model.save_pretrained_gguf(f"{OUT}/gguf", tokenizer, quantization_method=hub["gguf_quant"])
ggufs = [f for f in os.listdir(f"{OUT}/gguf") if f.endswith(".gguf")]
quant = [f for f in ggufs if hub["gguf_quant"].lower() in f.lower()] or ggufs

api = HfApi()
api.create_repo(hub["candidate_repo"], private=True, exist_ok=True)
base = f"runs/{RUN_ID}"
api.upload_folder(folder_path=f"{OUT}/adapter", repo_id=hub["candidate_repo"],
                  path_in_repo=f"{base}/adapter")
api.upload_file(path_or_fileobj=f"{OUT}/gguf/{quant[0]}", repo_id=hub["candidate_repo"],
                path_in_repo=f"{base}/lauca-{hub['gguf_quant']}.gguf")
api.upload_file(path_or_fileobj="/kaggle/working/eval.json", repo_id=hub["candidate_repo"],
                path_in_repo=f"{base}/eval.json")
print("SELESAI", RUN_ID)
