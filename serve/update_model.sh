#!/usr/bin/env bash
# Tarik GGUF yang sudah "dipromosikan" dari Hugging Face, ganti model jika berubah.
# Jalankan via cron, mis. tiap jam:  0 * * * * cd /opt/lauca/serve && ./update_model.sh >> update.log 2>&1
set -euo pipefail
cd "$(dirname "$0")"
set -a; source .env; set +a
REPO="${LAUCA_RELEASE_REPO:?isi LAUCA_RELEASE_REPO di .env}"
FILE="${LAUCA_RELEASE_FILE:-lauca-q4_k_m.gguf}"
mkdir -p models
AUTH=(); [ -n "${HF_TOKEN:-}" ] && AUTH=(-H "Authorization: Bearer $HF_TOKEN")

REMOTE_SHA=$(curl -fsSL "${AUTH[@]}" "https://huggingface.co/api/models/$REPO/revision/main" \
  | python3 -c 'import json,sys;print(json.load(sys.stdin)["sha"])')
LOCAL_SHA=$(cat models/current.sha 2>/dev/null || echo none)
if [ "$REMOTE_SHA" = "$LOCAL_SHA" ]; then echo "$(date -Is) model sudah terbaru ($REMOTE_SHA)"; exit 0; fi

echo "$(date -Is) mengunduh $REPO@$REMOTE_SHA/$FILE"
curl -fL "${AUTH[@]}" -o models/next.gguf "https://huggingface.co/$REPO/resolve/$REMOTE_SHA/$FILE"
[ -f models/current.gguf ] && mv models/current.gguf models/previous.gguf
mv models/next.gguf models/current.gguf
echo "$REMOTE_SHA" > models/current.sha
docker compose restart llama
echo "$(date -Is) model diganti. Rollback: mv models/previous.gguf models/current.gguf && docker compose restart llama"
