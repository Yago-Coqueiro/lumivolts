#!/usr/bin/env bash
# Ambientes conda-forge da VM, recriados pacote a pacote a partir das listas exatas em scripts/vm/ambientes/ (URL + md5).
#   bash scripts/vm/ambientes.sh                 # os três
#   bash scripts/vm/ambientes.sh llama           # só um
#   DRY_RUN=1 bash scripts/vm/ambientes.sh       # mostra o que faria
# llama  : llama.cpp com CUDA para ARM, que roda o gerador de dados em 4 bits (src/data/servidor.py)
# lumi-k : PyTorch, transformers, peft e os kernels da Mamba (mamba-ssm e causal-conv1d) prontos
# cc     : gcc, que o Triton chama para compilar o kernel da Mamba na primeira vez
# Nada disso é preciso para usar o modelo entregue: só para gerar dados e treinar mais rápido.
# Roda no máximo um ambiente por vez, com poucas threads: a VM tem 9,3 GB de RAM e a máquina é dividida.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/envs/mamba}" MAMBA_DOWNLOAD_THREADS=2 MAMBA_EXTRACT_THREADS=1
MM="$HOME/envs/bin/micromamba"
MM_VERSAO=2.10.0-0
if [ ! -x "$MM" ]; then
  echo "micromamba $MM_VERSAO em $MM"
  [ -n "${DRY_RUN:-}" ] || { mkdir -p "$(dirname "$MM")"
    # a imagem da VM não tem curl nem wget
    python3 -c 'import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' \
      "https://github.com/mamba-org/micromamba-releases/releases/download/$MM_VERSAO/micromamba-linux-aarch64" "$MM"
    chmod +x "$MM"; }
fi
for nome in "${@:-cc llama lumi-k}"; do for amb in $nome; do
  lista="scripts/vm/ambientes/$amb.txt"
  [ -f "$lista" ] || { echo "não existe $lista"; exit 2; }
  if [ -d "$MAMBA_ROOT_PREFIX/envs/$amb/conda-meta" ]; then echo "$amb: já existe"; continue; fi
  echo "$amb: $(grep -c '^https' "$lista") pacotes"
  [ -n "${DRY_RUN:-}" ] || "$MM" create -y -q -n "$amb" --file "$lista"
done; done
echo "FIM_ambientes"
