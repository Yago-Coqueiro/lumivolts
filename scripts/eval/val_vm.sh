#!/usr/bin/env bash
# Validação local na VM (Etapa E do MVP 4; depois, cada adapter do MVP 5). Roda em ~/nlp-desafio, depois de
# extrair eval_kit.zip.
#   LIMIT=10 bash scripts/eval/val_vm.sh          # teste pequeno
#   bash scripts/eval/val_vm.sh                   # qa_val inteira com o Lumi base e o prompt da config
#   ADAPTER=outputs/exp-001 bash scripts/eval/val_vm.sh
# Em segundo plano: nohup bash scripts/eval/val_vm.sh > reports/eval/val.log 2>&1 &
# Retoma pelo preds.parcial.jsonl. Fim: reports/eval/.done_val_<rodada> (base ou nome do adapter, + _limitN).
# Nenhum token: o Lumi já está no cache da VM. TIMEOUT (s, padrão 3600): se estourar, rode de novo (retoma).
set -euo pipefail
cd "$HOME/nlp-desafio"
mkdir -p reports/eval
RODADA="$(basename "${ADAPTER:-base}")${LIMIT:+_limit$LIMIT}"
rm -f "reports/eval/.done_val_$RODADA"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN
export HF_HOME=/home/jovyan/.cache/huggingface TMPDIR=/home/jovyan/.tmp PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
PY="$HOME/venvs/lumi/bin/python"
ARGS=(--config configs/eval.yaml)
[ -n "${LIMIT:-}" ] && ARGS+=(--limit "$LIMIT")
[ -n "${ADAPTER:-}" ] && ARGS+=(--adapter "$ADAPTER")
echo "== validação ${ADAPTER:-base} limit=${LIMIT:-todas} $(date +%T)"
"$PY" scripts/vm/vmlib.py watch --timeout "${TIMEOUT:-3600}" -- "$PY" -m src.eval.run "${ARGS[@]}"
touch "reports/eval/.done_val_$RODADA"
echo "FIM_val_$RODADA $(date +%T)"
