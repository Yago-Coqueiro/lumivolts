# Para usar com `source`: escolhe o Python dos jobs de treino e avaliação pela variável AMBIENTE.
#   venv (padrão)  ~/venvs/lumi, com a Mamba em PyTorch puro
#   kernels        ambiente do conda-forge com os kernels prontos da Mamba (scripts/vm/ambientes.sh). O Triton compila
#                  o kernel na primeira vez: precisa do gcc e do cuda.h, que vem dentro do pacote triton do venv
case "${AMBIENTE:-venv}" in
  venv) PY="$HOME/venvs/lumi/bin/python" ;;
  kernels)
    _envs="$HOME/envs/mamba/envs"
    PY="$_envs/lumi-k/bin/python"
    export CONDA_PREFIX="$_envs/lumi-k" CC="$_envs/cc/bin/gcc"
    export CPATH="$HOME/venvs/lumi/lib/python3.12/site-packages/triton/backends/nvidia/include" ;;
  *) echo "AMBIENTE precisa ser venv ou kernels: $AMBIENTE"; exit 2 ;;
esac
