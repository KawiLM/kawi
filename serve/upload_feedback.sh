#!/usr/bin/env bash
# Ekspor feedback (hanya yang consent) dan unggah ke HF Dataset privat. Cron mingguan.
#   0 1 * * 0  cd /opt/lauca/serve && ./upload_feedback.sh >> feedback.log 2>&1
set -euo pipefail
cd "$(dirname "$0")"
set -a; source .env; set +a
STAMP=$(date +%Y%m%d)
OUT=state/export-$STAMP
docker compose exec -T gateway lauca export-feedback --db /data/lauca.sqlite --out-dir /data/export-$STAMP
python3 -m pip install -q --user huggingface_hub
python3 - <<PY
from huggingface_hub import HfApi
api = HfApi(token="$HF_TOKEN")
api.create_repo("$LAUCA_FEEDBACK_REPO", repo_type="dataset", private=True, exist_ok=True)
api.upload_folder(folder_path="$OUT", path_in_repo="weekly/$STAMP", repo_id="$LAUCA_FEEDBACK_REPO", repo_type="dataset")
print("diunggah ke $LAUCA_FEEDBACK_REPO/weekly/$STAMP")
PY
