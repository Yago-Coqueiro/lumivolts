#!/usr/bin/env bash
# Piloto de geração de pares na VM (MVP 4, Etapa C; ADR-0004). Roda em ~/nlp-desafio, depois de extrair qa_kit.zip.
# Rodada 3 (18/12): prompt v3 + cabeçalho de tabela fundido (a rodada 2 usou o mesmo script com o prompt v2).
#   bash scripts/qa/piloto_vm.sh limit    # 2 chunks (~2 min de GPU)
#   bash scripts/qa/piloto_vm.sh full     # os 50 chunks: gerar ~21 min (50 × ~25 s) + ida e volta ~10 min
#                                         # (~120 pares × ~5 s) + 2 cargas de ~1,5 min ≈ 35 min. Retoma o que já foi feito.
# Em segundo plano: nohup bash scripts/qa/piloto_vm.sh full > reports/qa/full_r3.log 2>&1 &
# Saídas em data/interim/piloto_r3/ (saida_dir de configs/qa.yaml). Fim: reports/qa/.done_<modo>.
# Nenhum token: o Qwen3-8B é público e já está no cache da VM desde 17/12 (revisão fixada no YAML).
set -euo pipefail
MODO="${1:?uso: piloto_vm.sh limit|full}"
GERADORES="${GERADORES:-qwen3-8b}"
cd "$HOME/nlp-desafio"
mkdir -p reports/qa
rm -f "reports/qa/.done_$MODO"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN
export HF_HOME=/home/jovyan/.cache/huggingface TMPDIR=/home/jovyan/.tmp PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
PY="$HOME/venvs/lumi/bin/python"
WATCH=("$PY" scripts/vm/vmlib.py watch --timeout 3600 --)
LIMIT=(); [ "$MODO" = limit ] && LIMIT=(--limit 2)
QA=("$PY" -m src.data.make_qa --config configs/qa.yaml)

echo "== disco livre: $(df -h /home/jovyan | tail -1)"
for G in $GERADORES; do
  echo "== $G gerar ($MODO) $(date +%T)"
  "${WATCH[@]}" "${QA[@]}" gerar --gerador "$G" "${LIMIT[@]}"
  echo "== $G filtrar $(date +%T)"
  "${QA[@]}" filtrar --gerador "$G" "${LIMIT[@]}"
  echo "== $G ida e volta $(date +%T)"
  "${WATCH[@]}" "${QA[@]}" conferir --gerador "$G" "${LIMIT[@]}"
done
touch "reports/qa/.done_$MODO"
echo "FIM_$MODO $(date +%T)"
