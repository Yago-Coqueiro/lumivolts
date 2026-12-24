#!/usr/bin/env bash
# Validação local na VM (Etapa E do MVP 4; depois, cada adapter do MVP 5). Roda em ~/nlp-desafio, depois de
# extrair eval_kit.zip.
#   LIMIT=10 bash scripts/eval/val_vm.sh          # teste pequeno
#   bash scripts/eval/val_vm.sh                   # qa_val inteira com o Lumi base e o prompt da config
#   ADAPTER=outputs/exp-001 bash scripts/eval/val_vm.sh
#   ADAPTER=outputs/exp-002/epoca-1 VAL=data/processed/qa_val_vistos.jsonl bash scripts/eval/val_vm.sh
#   CONFIG=configs/eval_oficial.yaml ADAPTER=outputs/exp-002/epoca-3 bash scripts/eval/val_vm.sh   # perfil da prova
# Em segundo plano: nohup bash scripts/eval/val_vm.sh > reports/eval/val.log 2>&1 &
# Retoma pelo preds.parcial.jsonl. Fim: reports/eval/.done_val_<rodada> (base ou adapter, + _<val> fora da config, + _limitN).
# Nenhum token: o Lumi já está no cache da VM. TIMEOUT (s, padrão 3600): se estourar, rode de novo (retoma).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p reports/eval
NOME="$(basename "${ADAPTER:-base}")"
case "$NOME" in epoca-*|checkpoint-*) NOME="$(basename "$(dirname "$ADAPTER")")-$NOME" ;; esac
CONFIG="${CONFIG:-configs/eval.yaml}"
PERFIL="$(basename "$CONFIG" .yaml)"
[ "$PERFIL" = eval ] && PERFIL=""
RODADA="$NOME${PERFIL:+_$PERFIL}${VAL:+_$(basename "$VAL" .jsonl)}${LIMIT:+_limit$LIMIT}"
rm -f "reports/eval/.done_val_$RODADA"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN
export HF_HOME=/home/jovyan/.cache/huggingface TMPDIR=/home/jovyan/.tmp PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
source scripts/vm/escolher_python.sh  # AMBIENTE=venv (padrão) ou kernels
ARGS=(--config "$CONFIG")
[ -n "${LIMIT:-}" ] && ARGS+=(--limit "$LIMIT")
[ -n "${ADAPTER:-}" ] && ARGS+=(--adapter "$ADAPTER")
[ -n "${VAL:-}" ] && ARGS+=(--val "$VAL")
echo "== validação $CONFIG ${ADAPTER:-base} val=${VAL:-config} limit=${LIMIT:-todas} $(date +%T)"
"$PY" scripts/vm/vmlib.py watch --timeout "${TIMEOUT:-3600}" -- "$PY" -m src.eval.run "${ARGS[@]}"
touch "reports/eval/.done_val_$RODADA"
echo "FIM_val_$RODADA $(date +%T)"
