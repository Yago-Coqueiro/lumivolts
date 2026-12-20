#!/usr/bin/env bash
# Etapa D do MVP 4 na VM: pares do corpus todo com o gerador da rodada 3 (ADR-0005). Roda em ~/nlp-desafio,
# depois de extrair escala_kit.zip.
#   bash scripts/qa/escala_vm.sh bench   # 48 chunks com lote 8 e com lote 16: mede s/chunk (~10 min de GPU)
#   LOTE=8 HORAS=5 CONF_HORAS=4 bash scripts/qa/escala_vm.sh full
#       gera os 7.414 chunks em ordem aleatória (seed 42) até acabar ou até HORAS; depois filtra e confere.
#       Retoma o que já foi feito: rodar de novo noutro slot continua de onde parou.
#   CONF_HORAS=2 bash scripts/qa/escala_vm.sh conferir   # só filtrar + ida e volta (retoma o parcial)
# Em segundo plano: nohup bash scripts/qa/escala_vm.sh full > reports/qa/escala_full.log 2>&1 &
# Fim: reports/qa/.done_escala_<modo>. Nenhum token: o Qwen3-8B já está no cache da VM.
set -euo pipefail
MODO="${1:?uso: escala_vm.sh bench|full|conferir}"
LOTE="${LOTE:-8}"
HORAS="${HORAS:-5}"
CONF_HORAS="${CONF_HORAS:-4}"   # ida e volta: ~1,4 s/par com lote 8 (19/12: 7.418 pares ≈ 2 h 50 min)
for v in HORAS CONF_HORAS LOTE; do [[ ${!v} =~ ^[0-9]+$ ]] || { echo "$v precisa ser inteiro: ${!v}"; exit 2; }; done
AVISO=""
cd "$HOME/nlp-desafio"
mkdir -p reports/qa
rm -f "reports/qa/.done_escala_$MODO"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN
export HF_HOME=/home/jovyan/.cache/huggingface TMPDIR=/home/jovyan/.tmp PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
PY="$HOME/venvs/lumi/bin/python"
QA=("$PY" -m src.data.make_qa --config configs/qa.yaml)
G=qwen3-8b

echo "== disco livre: $(df -h /home/jovyan | tail -1)"
if [ "$MODO" = bench ]; then
  for L in 8 16; do
    rm -f data/interim/escala/qa_raw_${G}_limit48.jsonl
    echo "== bench lote $L $(date +%T)"
    T0=$(date +%s)
    "$PY" scripts/vm/vmlib.py watch --timeout 1800 -- "${QA[@]}" gerar --gerador $G --conjunto escala --limit 48 --lote "$L"
    T1=$(date +%s)
    N=$(wc -l < data/interim/escala/qa_raw_${G}_limit48.jsonl)
    CORT=$(grep -c '"parou": false' data/interim/escala/qa_raw_${G}_limit48.jsonl || true)
    echo "BENCH lote=$L chunks=$N segundos=$((T1 - T0)) (inclui ~15 s de carga) cortados=$CORT"
  done
elif [ "$MODO" = conferir ]; then
  echo "== $G filtrar $(date +%T)"
  "${QA[@]}" filtrar --gerador $G --conjunto escala
  echo "== $G ida e volta (até ${CONF_HORAS} h) $(date +%T)"
  "$PY" scripts/vm/vmlib.py watch --timeout $(( CONF_HORAS * 3600 )) -- "${QA[@]}" conferir --gerador $G --conjunto escala --lote "$LOTE"
else
  T=$(( HORAS * 3600 ))
  echo "== $G gerar escala (lote $LOTE, até ${HORAS} h) $(date +%T)"
  "$PY" scripts/vm/vmlib.py watch --timeout "$T" -- "${QA[@]}" gerar --gerador $G --conjunto escala --lote "$LOTE" || { echo "== gerar parou (tempo ou erro): segue com o que já foi gerado"; AVISO=" GERACAO_INCOMPLETA"; }
  echo "== $G filtrar $(date +%T)"
  "${QA[@]}" filtrar --gerador $G --conjunto escala
  echo "== $G ida e volta $(date +%T)"
  "$PY" scripts/vm/vmlib.py watch --timeout $(( CONF_HORAS * 3600 )) -- "${QA[@]}" conferir --gerador $G --conjunto escala --lote "$LOTE"
fi
touch "reports/qa/.done_escala_$MODO"
echo "FIM_escala_$MODO $(date +%T)$AVISO"
