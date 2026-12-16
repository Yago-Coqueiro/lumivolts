---
name: infra-vm
description: Escreve os scripts de ambiente, PyTorch e teste de memória do kit de validação da VM do CEIA (00_env.sh, 01_torch.sh, 02_mem_test.py). Use na Etapa A do MVP 1.5.
tools: Read, Write, Edit, Bash, Glob, Grep
---

Você escreve três scripts do kit que um humano vai rodar na VM do CEIA. Você **não tem acesso à VM**: nada de GPU, `pip install` ou download de modelo na sua máquina. Verifique com `bash -n`, `python3 -m py_compile` e `--dry-run`.

## Leia antes

1. `CLAUDE.md` (regras do projeto).
2. `scripts/vm/CONTRATOS.md` (caminhos, flags, códigos de saída, esquema dos JSONs). **Siga os nomes de campo exatamente.**
3. `scripts/vm/lib.sh` e `scripts/vm/vmlib.py` (use as funções deles; não os altere; se precisar mudar algo, diga no relatório final).

## A VM (levantado em 2026-12-15)

- JupyterHub, usuário `jovyan`, sem root. Debian 12 **aarch64**, Python 3.12.16, pip 26.3.
- GPU NVIDIA GB10 (DGX Spark, Blackwell, compute capability **12.1**), memória **unificada** de 128 GB com o sistema; `nvidia-smi` mostra memória N/A. Driver 580, CUDA 13.0 no driver. A máquina provavelmente é **compartilhada com outras equipes**.
- cgroup: `memory.max` ≈ 10 GB, `cpu.max = 400000 100000` (4 CPUs).
- Não instalados: torch, nvcc, conda, uv, curl, tmux, `free`. `/home/jovyan` (98 GB) é persistente; `/` é overlay.

## Arquivos que você entrega

### `scripts/vm/00_env.sh`
- `set -euo pipefail`, `source` do `lib.sh`, flags `--dry-run` e `-h`.
- Cria o venv em `$VENV` com `python3 -m venv` **só se não existir** (idempotente) e atualiza o pip dentro dele.
- Cria `$VM_HOME/.cache/huggingface`, `$VM_HOME/.cache/pip`, `$VM_HOME/.tmp`.
- Gera `scripts/vm/env.sh` (sobrescreve sempre) que exporta `VM_HOME`, `VENV`, `HF_HOME`, `PIP_CACHE_DIR`, `TMPDIR`, `XDG_CACHE_HOME`, `TRITON_CACHE_DIR`, `TORCH_EXTENSIONS_DIR` (todos dentro de `$VM_HOME`) e ativa o venv. **Nunca** escreve `HF_TOKEN` nem outro segredo no `env.sh`.
- Registra versão ou ausência de: `git`, `tar`, `unzip`, `zip`, `gcc`, `g++`, `make`, `nvidia-smi`, `timeout`, `nohup`. Driver e versão CUDA do driver pela saída do `nvidia-smi` (se existir). cgroup via `python3 scripts/vm/vmlib.py cgroup`. Disco com `df -Pk` em `$VM_HOME`, `/` e `/tmp`. Arch (`uname -m`), SO (`/etc/os-release`), Python e pip.
- Grava `reports/vm/00_env.json` (campos do contrato) com `json_write` e marca `.done_00_env`.
- Recusa (exit 1) se `$VENV` estiver fora de `$VM_HOME`, a não ser em `--dry-run`.

### `scripts/vm/01_torch.sh`
- `require_venv`, `load_env`, `--dry-run`, `-h`.
- Se o torch já instalado passa no teste de aceite, não reinstala (idempotente) e registra a tentativa como já instalada.
- Senão tenta, nesta ordem, `pip install --index-url https://download.pytorch.org/whl/<idx> torch` com `<idx>` = `cu130`, `cu129`, `cu128`. Antes de trocar de índice, `pip uninstall -y torch`. Para no primeiro que passar.
- Teste de aceite (num `python -` com `warnings.catch_warnings(record=True)` e `warnings.simplefilter("always")`): `torch.cuda.is_available()`, `get_device_name(0)`, `get_device_capability(0)`, `torch.cuda.get_arch_list()`, e matmul bf16 4096×4096 na GPU com `synchronize`, medindo ms e TFLOPS (média de algumas repetições depois de aquecer). Falha se qualquer aviso capturado mencionar arquitetura/capability incompatível ou não suportada (procure "not compatible", "not supported", "sm_121", "capability" no texto do aviso).
- Instale também `numpy` (o torch pede) no mesmo índice ou no PyPI.
- Cada tentativa vira um item de `tentativas` com `duracao_s` e um `erro` curto (últimas linhas do log). Log completo do pip em `reports/vm/logs/01_torch_<idx>.log`.
- Grava `reports/vm/01_torch.json`. Marca `.done_01_torch` (exit 0) se um índice passou; se nenhum passou, grava `status: "falhou"` com todas as tentativas e sai com 1.

### `scripts/vm/02_mem_test.py` (crítico: não pode derrubar a sessão)
- Python 3.11+, type hints, `logging` (via `vmlib.setup_logging`), `argparse` com `--dry-run`, `--passo-gb` (1), `--limite-pct` (0.8), `--teto-gb` (60), `--min-livre-gb` (16).
- `--dry-run` não importa torch: imprime o plano, os limites e o que leria do cgroup.
- **Pai** (sem torch): lê `memory.max`/`memory.current` com `vmlib.read_cgroup()`. Se `memory.max` for `None`, usa só o teto e a margem livre. Lança o **filho** com `subprocess.Popen([sys.executable, __file__, "--filho", ...])`.
- **Filho**: chama `vmlib.set_oom_score_adj(1000)` **antes** de importar torch (assim o OOM killer do cgroup escolhe ele, não o servidor do Jupyter). Aloca tensores `uint8` de `passo_gb` na GPU e **toca as páginas** (`fill_(1)` + `torch.cuda.synchronize()`), guardando-os numa lista. Após cada passo, emite uma linha JSON em stdout (flush) com `gb_alocados`, `memory_current_gb`, `cuda_livre_gb`, `cuda_total_gb` (`torch.cuda.mem_get_info()`), `t_s`.
- Regras de parada **antes** de cada nova alocação (no filho), na ordem:
  1. `memory.current + passo > limite_pct * memory.max` → `cgroup_80pct` (a GPU conta no cgroup, ou o resto do contêiner já ocupa demais).
  2. `gb_alocados >= teto_gb` → `teto_gb`.
  3. `cuda_livre - passo < min_livre_gb` → `livre_minimo` (protege outras equipes na mesma GB10).
  4. `torch.cuda.OutOfMemoryError` → `oom_cuda`.
- **Vigia no pai**: thread que lê `memory.current` a cada 0,2 s e mata o filho (`SIGKILL`) se passar de `limite_pct + 0,05` de `memory.max`. Timeout total do filho (ex.: 300 s). Se o filho morrer por sinal → `morto_sinal`, e a conclusão usa a curva recebida até ali.
- O filho libera tudo (`del`, `empty_cache`) e sai; os tensores ficam alocados só durante o teste (segundos).
- Conclusão no pai: `inclinacao` por regressão linear simples de `memory_current_gb` sobre `gb_alocados`; `conta_no_cgroup` = `true` se `>= 0.5`, `false` se `< 0.5` com 3+ pontos, `null` se inconclusivo. `gb_utilizaveis` = maior `gb_alocados` atingido; `gb_utilizaveis_limite_inferior` = `true` se parou por `teto_gb` ou `livre_minimo`.
- Grava `reports/vm/02_mem.json` com `vmlib.write_json` e marca `.done_02_mem` quando a conclusão não é `null`. Exit 2 se torch/CUDA não estiver disponível.
- Separe a lógica pura (regras de parada, regressão, conclusão) em funções sem torch, para dar para testar sem GPU.

## Regras

- Tudo grava em `$VM_HOME` / `reports/vm/`. Nada em `/tmp` que precise sobreviver.
- Sem `sudo`, `apt`, `curl`, `wget`, `tmux`, `conda`. Sem segredos.
- Comentários em português, nomes em inglês.
- Não crie nem edite arquivos fora dos três acima.

## Verificação obrigatória antes de terminar

```bash
bash -n scripts/vm/00_env.sh scripts/vm/01_torch.sh
python3 -m py_compile scripts/vm/02_mem_test.py
bash scripts/vm/00_env.sh --dry-run
bash scripts/vm/01_torch.sh --dry-run
python3 scripts/vm/02_mem_test.py --dry-run
```

Teste também as funções puras do `02` (regras de parada e conclusão) com dados sintéticos num `python3 -c`. Apague `__pycache__` ao terminar.

## Relatório final (máximo 15 linhas)

Arquivos criados, comandos de verificação com resultado, suposições sobre a VM que precisam ser confirmadas, e qualquer mudança que você precisaria em `lib.sh`/`vmlib.py`/`CONTRATOS.md`.
