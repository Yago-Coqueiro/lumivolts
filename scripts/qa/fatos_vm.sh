#!/usr/bin/env bash
# Fatos no estilo da prova na VM (MVP 6.5): gera, filtra e confere com um só carregamento do modelo.
#   CONJUNTO=piloto GERADOR=gemma bash scripts/qa/fatos_vm.sh          # LIMIT=5 para um teste pequeno
#   CONJUNTO=p1 GERADOR=gemma TIMEOUT=39600 bash scripts/qa/fatos_vm.sh
# Retoma: cada etapa pula o que já está em data/interim/fatos/<conjunto>/. Nenhum token: os pesos já estão no cache e o
# llama-server escuta só em 127.0.0.1. O vigia mata o job se a RAM do contêiner passar de 85%.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
: "${CONJUNTO:?CONJUNTO=piloto|p1|p2|p3}" "${GERADOR:?GERADOR=gemma|qwen}"
mkdir -p reports/qa
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN
export HF_HOME=/home/jovyan/.cache/huggingface TMPDIR=/home/jovyan/.tmp PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
PY="$HOME/venvs/lumi/bin/python"
echo "== fatos $CONJUNTO com $GERADOR limit=${LIMIT:-todos} $(date +%T)"
"$PY" scripts/vm/vmlib.py watch --timeout "${TIMEOUT:-3600}" -- \
  "$PY" -m src.data.fatos "${ETAPA:-rodar}" --conjunto "$CONJUNTO" --gerador "$GERADOR" ${LIMIT:+--limit "$LIMIT"}
echo "FIM_fatos_${CONJUNTO}_$GERADOR $(date +%T)"
