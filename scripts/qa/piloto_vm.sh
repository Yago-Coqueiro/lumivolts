#!/usr/bin/env bash
# Piloto de geração de pares na VM (MVP 4, Etapa C; ADR-0004). Roda em ~/nlp-desafio, depois de extrair qa_kit.zip.
#   bash scripts/qa/piloto_vm.sh limit    # 2 chunks por gerador (~3 min de GPU)
#   bash scripts/qa/piloto_vm.sh full     # os 50 chunks (~40 min de GPU), retoma o que já foi feito
# Em segundo plano: nohup bash scripts/qa/piloto_vm.sh full > reports/qa/full.log 2>&1 &
# Fim: reports/qa/.done_<modo>. Nenhum token: o Qwen3-8B e o Lumi são públicos.
set -euo pipefail
MODO="${1:?uso: piloto_vm.sh limit|full}"
cd "$HOME/nlp-desafio"
mkdir -p reports/qa
rm -f "reports/qa/.done_$MODO"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN
export HF_HOME=/home/jovyan/.cache/huggingface TMPDIR=/home/jovyan/.tmp PYTHONDONTWRITEBYTECODE=1
PY="$HOME/venvs/lumi/bin/python"
WATCH=("$PY" scripts/vm/vmlib.py watch --timeout 3600 --)
LIMIT=(); [ "$MODO" = limit ] && LIMIT=(--limit 2)

echo "== disco livre: $(df -h /home/jovyan | tail -1)"
# download do Qwen3-8B (online, sem token); o Lumi já está no cache desde o MVP 1.5
HF_HUB_OFFLINE=0 "${WATCH[@]}" "$PY" -c "
from huggingface_hub import snapshot_download
p = snapshot_download('Qwen/Qwen3-8B', revision='main', token=False,
                      allow_patterns=['*.json', '*.safetensors', '*.jinja', 'tokenizer*', '*.txt'])
print('QWEN_SNAPSHOT', p)"
for G in lumi qwen3-8b; do
  echo "== $G ($MODO) $(date +%T)"
  HF_HUB_OFFLINE=1 "${WATCH[@]}" "$PY" -m src.data.make_qa --config configs/qa.yaml gerar --gerador "$G" "${LIMIT[@]}"
  HF_HUB_OFFLINE=1 "$PY" -m src.data.make_qa --config configs/qa.yaml filtrar --gerador "$G" "${LIMIT[@]}"
done
touch "reports/qa/.done_$MODO"
echo "FIM_$MODO $(date +%T)"
