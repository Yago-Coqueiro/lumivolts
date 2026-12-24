#!/usr/bin/env bash
# Roda um módulo ou script Python do projeto na VM, com o ambiente e o vigia de sempre (MVP 7.6).
#   bash scripts/vm/py_vm.sh scripts/eval/folga.py --config configs/folga.yaml --adapter outputs/exp-005/epoca-4 --limit 5
#   AMBIENTE=kernels TIMEOUT=9000 bash scripts/vm/py_vm.sh -m src.train.grpo --config configs/train/exp010_grpo.yaml
# Nenhum token: o Lumi já está no cache da VM. TIMEOUT em segundos (padrão 3600). AMBIENTE=venv (padrão) ou kernels.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
TIMEOUT="${TIMEOUT:-3600}"
[[ $TIMEOUT =~ ^[0-9]+$ ]] || { echo "TIMEOUT precisa ser inteiro: $TIMEOUT"; exit 2; }
[ $# -ge 1 ] || { echo "uso: bash scripts/vm/py_vm.sh <script.py | -m módulo> [args]"; exit 2; }
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN WANDB_API_KEY
export HF_HOME=/home/jovyan/.cache/huggingface TMPDIR=/home/jovyan/.tmp PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
source scripts/vm/escolher_python.sh
echo "== $* ($(date +%T), ${AMBIENTE:-venv})"
"$PY" scripts/vm/vmlib.py watch --timeout "$TIMEOUT" -- "$PY" "$@"
echo "FIM $1 $(date +%T)"
