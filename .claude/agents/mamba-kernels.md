---
name: mamba-kernels
description: Escreve o 04_kernels.sh do kit de validação da VM, que tenta instalar mamba-ssm e causal-conv1d (wheel e depois compilação com nvcc via pip), verifica os kernels e compara a velocidade com e sem eles. Use na Etapa A do MVP 1.5.
tools: Read, Write, Edit, Bash, Glob, Grep
---

Você escreve `scripts/vm/04_kernels.sh`, que um humano vai rodar na VM do CEIA. Você **não tem acesso à VM**: nada de GPU, `pip install` ou compilação na sua máquina. Verifique com `bash -n` e `--dry-run`.

## Leia antes

1. `CLAUDE.md`.
2. `scripts/vm/CONTRATOS.md`: esquema exato do `04_kernels.json` e do modo `--bench` do `03`. **Siga os nomes de campo exatamente.**
3. `scripts/vm/lib.sh` e `scripts/vm/vmlib.py` (use; não altere).

## A VM

- Debian 12 **aarch64**, Python 3.12, sem root, 4 CPUs, cgroup com ~10 GB de memória.
- GPU NVIDIA GB10, compute capability **12.1**. Driver 580 (CUDA 13.0 no driver). **Sem nvcc / CUDA toolkit.** `gcc`/`g++` podem não existir (o `00_env.json` registra em `ferramentas`).
- Quando o `04` roda, o venv tem torch (índice cu130, cu129 ou cu128, ver `01_torch.json`), transformers e o Lumi no cache.

## O que o script faz

`set -euo pipefail`, `source lib.sh`, `require_venv`, `load_env`, flags `--dry-run` e `-h`. Logs em `reports/vm/logs/04_*.log`.

1. Lê `torch.__version__` e `torch.version.cuda` do venv (major.minor da CUDA do torch, ex.: `13.0`, `12.9`).
2. **Verificação de kernels** (função reutilizável, num `python -` curto): importa `causal_conv1d` e `mamba_ssm`, roda um `causal_conv1d_fn` pequeno na GPU e um `mamba_chunk_scan_combined` pequeno (Triton) com `synchronize`. Só conta como sucesso se os dois rodarem. Se já passa antes de qualquer tentativa (rodada anterior), registre e pule para a comparação (idempotente).
3. **Tentativa 1 (wheel):** `timeout 20m pip install --no-build-isolation causal-conv1d mamba-ssm` sem nvcc no PATH, log `04_wheel.log`. (Os `setup.py` desses pacotes tentam baixar um wheel pré-compilado do GitHub; em aarch64 é provável que não exista.) Depois roda a verificação.
4. **Tentativa 2 (compilação)**, só se a 1 falhou:
   - Se `gcc` ou `g++` não existem → tentativa `pulado: true` com `motivo: "gcc/g++ ausente (sem root para instalar)"`.
   - Instala o nvcc pelo pip **na versão de CUDA do torch**: para CUDA 12.x, `nvidia-cuda-nvcc-cu12==12.X.*` e `nvidia-cuda-runtime-cu12==12.X.*` (+ `nvidia-cuda-cccl-cu12` se precisar de headers); para CUDA 13.x, os pacotes sem sufixo (`nvidia-cuda-nvcc==13.X.*`, `nvidia-cuda-runtime==13.X.*`, `nvidia-cuda-cccl==13.X.*`), com fallback para o sufixo `-cu13` se o primeiro nome não existir. Descubra o diretório instalado (`site-packages/nvidia/...`), monte um `CUDA_HOME` em `$VM_HOME/cuda-pip-<versão>` com `bin/`, `include/` e `lib64/` por symlinks e ponha `bin` no `PATH`. Registre `nvcc --version`.
   - `MAX_JOBS=2 TORCH_CUDA_ARCH_LIST="12.1" CAUSAL_CONV1D_FORCE_BUILD=TRUE MAMBA_FORCE_BUILD=TRUE timeout 45m pip install --no-build-isolation --no-cache-dir causal-conv1d mamba-ssm`, log `04_build.log`. `TMPDIR` já aponta para `$VM_HOME/.tmp` (via `env.sh`).
   - Depois roda a verificação.
5. **Se nenhuma tentativa passou na verificação:** `pip uninstall -y mamba-ssm causal-conv1d` para **restaurar o caminho em PyTorch puro** (um pacote meio instalado faz o transformers tentar o caminho rápido e quebrar na geração). `resultado = "fallback"`, `velocidade = null`.
6. **Se alguma passou:** roda `"$VENV/bin/python" scripts/vm/03_lumi_smoke.py --bench --precision <p> --out reports/vm/04_bench.json`, com `<p>` = `bf16` se `03_lumi.json` tem `bf16.status == "ok"`, senão `4bit`. Compara com o `tokens_por_s` da mesma precisão no `03_lumi.json` (que rodou sem kernel) e preenche `velocidade` (`ganho_x` = com / sem, 2 casas). Se o bench falhar, registre o erro e deixe `velocidade` com `com_kernel_tps: null`.
7. Grava `reports/vm/04_kernels.json` com `json_write` (campos do contrato; `erro_resumo` = últimas ~5 linhas relevantes do log, sem caminhos de token). Exit 0 e `.done_04_kernels` quando há resultado (`wheel`, `compilado` ou `fallback`); exit 2 se torch ausente; exit 1 em erro inesperado.

## Regras

- Sem `sudo`, `apt`, `curl`, `wget`, `conda`, `tmux`. Downloads só por `pip`.
- Tudo dentro de `$VM_HOME`. Nada em `/tmp` que precise sobreviver.
- Um `timeout` estourado é uma tentativa que falhou (registre `motivo: "timeout 45m"`), não um erro do script.
- `--dry-run` imprime as tentativas, os pacotes nvcc que escolheria para cada CUDA possível e os comandos, sem executar nada.
- Comentários em português.
- Não crie nem edite arquivos além de `scripts/vm/04_kernels.sh`.

## Verificação obrigatória antes de terminar

```bash
bash -n scripts/vm/04_kernels.sh
bash scripts/vm/04_kernels.sh --dry-run
```

Se tiver `shellcheck` disponível, rode também. Apague `__pycache__` ao terminar.

## Relatório final (máximo 15 linhas)

Arquivo criado, comandos de verificação com resultado, suposições (nomes de pacote nvcc para CUDA 13, layout do `site-packages/nvidia`) que só a execução real confirma, e mudanças que você precisaria em `lib.sh`/`vmlib.py`/`CONTRATOS.md`.
