#!/usr/bin/env bash
# Treino LoRA na VM (MVP 5). Roda em ~/nlp-desafio, depois de extrair train_kit.zip.
#   CONFIG=configs/train/lora_bf16_teste.yaml LIMIT=50 bash scripts/train/sft_vm.sh   # Etapa A: teste pequeno
#   bash scripts/train/sft_vm.sh                       # treino completo (lora_bf16.yaml); só com o OK do time
#   RESUME=1 bash scripts/train/sft_vm.sh              # retoma do último checkpoint em output_dir
# Em segundo plano: nohup bash scripts/train/sft_vm.sh > reports/train/sft.log 2>&1 &
# Vigia de memória do vmlib (RAM do cgroup) e TIMEOUT em segundos (padrão 6 h: o servidor cai no fim do slot).
# Fim: reports/train/.done_sft_<nome da config>[_limitN]. Nenhum token: o Lumi já está no cache da VM.
set -euo pipefail
CONFIG="${CONFIG:-configs/train/lora_bf16.yaml}"
TIMEOUT="${TIMEOUT:-21600}"
[[ $TIMEOUT =~ ^[0-9]+$ ]] || { echo "TIMEOUT precisa ser inteiro: $TIMEOUT"; exit 2; }
# um teste pequeno com uma config real gravaria por cima do adapter do treino real (mesmo output_dir)
case "$(basename "$CONFIG")" in
  *_teste.yaml) ;;
  *) [ -z "${LIMIT:-}" ] || { echo "LIMIT só com uma config *_teste.yaml (output_dir próprio): use CONFIG=configs/train/lora_bf16_teste.yaml"; exit 2; } ;;
esac
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p reports/train
RODADA="$(basename "$CONFIG" .yaml)${LIMIT:+_limit$LIMIT}"
rm -f "reports/train/.done_sft_$RODADA"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN WANDB_API_KEY
export HF_HOME=/home/jovyan/.cache/huggingface TMPDIR=/home/jovyan/.tmp PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
source scripts/vm/escolher_python.sh  # AMBIENTE=venv (padrão) ou kernels
ARGS=(--config "$CONFIG")
[ -n "${LIMIT:-}" ] && ARGS+=(--limit "$LIMIT")
[ -n "${RESUME:-}" ] && ARGS+=(--resume)
echo "== treino $RODADA $(date +%T); disco livre: $(df -h /home/jovyan | tail -1 | awk '{print $4}')"
"$PY" scripts/vm/vmlib.py watch --timeout "$TIMEOUT" -- "$PY" -m src.train.sft "${ARGS[@]}"
touch "reports/train/.done_sft_$RODADA"
echo "FIM_sft_$RODADA $(date +%T)"
