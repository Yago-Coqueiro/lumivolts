#!/usr/bin/env bash
# Perguntas novas para fatos que já estão no treino, na VM (src/data/reescrever.py).
#   LIMIT=20 bash scripts/qa/reescrever_vm.sh        # teste pequeno, em pasta própria
#   TIMEOUT=21600 bash scripts/qa/reescrever_vm.sh   # todos; retoma de onde parou
# Mesmas proteções de fatos_vm.sh: nenhum token, servidor só em 127.0.0.1 e o vigia mata o job acima de 85% da RAM.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN
export HF_HOME=/home/jovyan/.cache/huggingface TMPDIR=/home/jovyan/.tmp PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
PY="$HOME/venvs/lumi/bin/python"
echo "== reescrever limit=${LIMIT:-todos} $(date +%T)"
[ -s data/interim/reescrever/fatos.jsonl ] || "$PY" -m src.data.reescrever escolher
"$PY" scripts/vm/vmlib.py watch --timeout "${TIMEOUT:-1200}" -- "$PY" -m src.data.reescrever rodar ${LIMIT:+--limit "$LIMIT"}
echo "FIM_reescrever $(date +%T)"
