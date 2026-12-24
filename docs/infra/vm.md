# VM de treino do CEIA

GPU que a organização cedeu ao time para treinar o `ceia-br/lumi-4b`. Este doc descreve a máquina; o passo a passo para rodar o kit de validação está em [`scripts/vm/README.md`](../../scripts/vm/README.md) e os detalhes técnicos do kit em [`scripts/vm/CONTRATOS.md`](../../scripts/vm/CONTRATOS.md).

## Acesso

- JupyterHub: `https://nlp.ceia.ufg.br/user/time_7/lab`, login com a conta do time (credenciais fora do repositório).
- Usuário no contêiner: `jovyan`, sem root. Terminal pelo JupyterLab (File → New → Terminal).

## Fatos conhecidos (levantados em 2026-12-15)

| Item | Valor |
| --- | --- |
| GPU | NVIDIA GB10 (DGX Spark, Blackwell, compute capability 12.1) |
| Memória da GPU | Unificada com o sistema, 128 GB físicos; `nvidia-smi` mostra N/A. Provavelmente compartilhada com outras equipes |
| Limites do contêiner (cgroup) | `memory.max` ≈ 10 GB; 4 CPUs (`cpu.max = 400000 100000`) |
| Sistema | Debian 12, aarch64, Python 3.12.16, pip 26.3 |
| Driver | NVIDIA 580, CUDA 13.0 no driver |
| Não instalado | torch, nvcc / CUDA toolkit, conda, uv, curl, tmux, `free` |
| Disco | `/home/jovyan` = 98 GB persistente; `/` é overlay, provavelmente apagado no restart |
| Internet | PyPI, download.pytorch.org, huggingface.co (`ceia-br/lumi-4b` responde) e kaggle.com acessíveis |

## A GPU é de todos

A conta `time_7` é uma só: a mesma GPU, a mesma RAM e o mesmo disco para o time. Quatro regras evitam que um derrube o trabalho do outro.

1. **Uma pasta por pessoa.** `~/nlp-desafio` é do Felipe e `~/lumi-yago` é do Yago. Ninguém extrai kit na pasta do outro: trocar o código embaixo de um job muda o que ele roda.
2. **Um job de GPU por vez.** Antes de começar, olhe `~/GPU_EM_USO.txt` e a lista de processos (`remoto.py status`).
3. **Quem usa a fila não precisa combinar horário.** `scripts/vm/fila.sh` espera o job de quem estiver em outra pasta e avisa em `~/GPU_EM_USO.txt` o que ela está rodando.
4. **Ninguém encerra processo que não abriu.** A RAM do contêiner é de 9,3 GB: instalação e leitura pesada rodam sob o vigia, com teto baixo (`vmlib.py watch --kill-pct 0.5`), para caírem antes do job do outro.

O servidor desliga às 00:00 e às 12:00. O serviço de reservas dá 1/3 da GPU por turno de 12 h, até 3 turnos por dia; dois seguidos eram proibidos até 22/12 e foram liberados em 23/12 para as festas (a API de reservas mostra `seguidos_bloqueados`; conferir antes de planejar); o servidor liga 10 min antes do turno, e a reserva não usada em 15 min vira vaga livre. Num turno em andamento, qualquer vaga livre pode ser usada sem reserva. Se o turno seguinte também é nosso, o servidor continua ligado e os jobs não caem (visto em 24/12, 00:00). Depois de ligar, `bash scripts/vm/fila.sh` continua de onde parou, e `remoto.py religar` faz as duas coisas sozinho na virada do turno.

## Operar sem navegador

`scripts/vm/remoto.py` usa a API do JupyterHub com o login do `.env` local (`JH_URL`, `JH_USER`, `JH_PASS`; a pasta vem de `JH_PROJETO`). Nada disso vai para o git.

```bash
python scripts/vm/remoto.py status                      # disco, RAM, GPU e jobs
python scripts/vm/remoto.py turnos                      # turnos nossos e vagas livres
python scripts/vm/remoto.py reservar "22/12 12:00"     # reserva um turno
python scripts/vm/remoto.py religar "23/12 12:00"      # espera a virada, religa e recomeça a fila (--vaga-livre: sem reserva)
python scripts/vm/remoto.py codigo                      # manda src/, scripts/ e configs/ do último commit
python scripts/vm/remoto.py exec "tail -5 reports/fila/fila.log"
```

Na VM, `COMMIT.txt` diz qual commit está rodando.

## Ambientes em `~/envs` (micromamba, sem root)

| Ambiente | Para quê |
| --- | --- |
| `~/venvs/lumi` | Treino e avaliação (PyTorch 2.14.1, sem kernels Mamba) |
| `~/envs/mamba/envs/lumi-k` | O mesmo, com os kernels Mamba prontos do conda-forge (em teste) |
| `~/envs/mamba/envs/cc` | gcc, que o Triton chama para compilar o kernel da Mamba |
| `~/envs/mamba/envs/llama` | `llama.cpp` com CUDA, para os geradores em 4 bits |

`bash scripts/vm/ambientes.sh` recria os três do conda-forge, pacote a pacote (URL e md5 em `scripts/vm/ambientes/`). O `~/venvs/lumi` vem do kit (`scripts/vm/01_torch.sh`).

## Perguntas abertas

Respondidas pelo kit de validação (MVP 1.5). Resultado em `reports/vm/relatorio.md`; até lá, tudo abaixo está **a confirmar pelo relatório**.

| # | Pergunta | Etapa do kit | Saída |
| --- | --- | --- | --- |
| 1 | Memória alocada na GPU conta no limite de ~10 GB do cgroup? Quantos GB dá para usar? | `02_mem` | `reports/vm/02_mem.json` |
| 2 | Qual build do PyTorch (aarch64, índice `cu130`, `cu129` ou `cu128`) reconhece a GB10 sem erro de arquitetura? | `01_torch` | `reports/vm/01_torch.json` |
| 3 | O Lumi carrega e gera em bf16? E em 4-bit (bitsandbytes)? Tokens/s e pico de memória de cada | `03_lumi` | `reports/vm/03_lumi.json` |
| 4 | `mamba-ssm` e `causal-conv1d` instalam (wheel ou compilação)? Se não, quanto mais lento fica o caminho em PyTorch puro? | `04_kernels` | `reports/vm/04_kernels.json` |

A escolha do ambiente de treino depende dessas respostas: ver [ADR-0002](../decisoes/0002-ambiente-de-treino.md).

## Riscos e mitigações

| Risco | Mitigação |
| --- | --- |
| O JupyterHub derruba o servidor por inatividade; sem tmux, o processo morre junto (`nohup` protege só contra fechar o terminal) | Manter a aba do JupyterLab aberta durante a execução. Cada etapa grava `reports/vm/.done_<etapa>`; rodar `run_all.sh` de novo retoma da etapa que faltou |
| Logo depois de ligar, a GPU pode responder "busy or unavailable" por alguns segundos. O primeiro job da fila cai, e os que dependem dele caem junto (23/12, 01:21: 13 jobs em 3 s) | Depois de religar, olhar `reports/fila/fila.log`. Se caiu, tirar os `.erro` desse horário de `reports/fila/` e rodar a fila de novo: nada do que já foi feito se perde |
| `/` é volátil | Tudo em `/home/jovyan`: venv em `venvs/lumi`, caches do pip e do Hugging Face em `.cache/`, `TMPDIR` em `.tmp/` |
| Máquina compartilhada; estourar a GB10 afeta outras equipes | O teste de memória para sozinho em 80% de `memory.max`, em 60 GB alocados (`MEM_TETO_GB` muda) ou quando a memória livre da GPU cai abaixo de 16 GB (`MEM_MIN_LIVRE_GB`). Sem `memory.max` legível, o teto cai para 3 GB. As cargas do modelo (`03`, inclusive os benches do `04`) não começam se a memória livre menos a estimativa da carga ficar abaixo de `MEM_MIN_LIVRE_GB`: a etapa registra "GPU ocupada" e pede para rodar de novo. Como a memória é unificada, "livre" é `max(cudaMemGetInfo, MemAvailable)`: o `cudaMemGetInfo` sozinho não conta o cache de arquivos que o kernel devolve. Se outra equipe pedir a GPU no meio do kit, `bash scripts/vm/run_all.sh --stop` para tudo, inclusive a etapa em andamento |
| O limite de ~10 GB é do servidor inteiro da equipe (`time_7`), não do kit | Fechar os outros notebooks e combinar que ninguém use o servidor enquanto o kit roda. O `03` grava o working set antes de cada carga e o relatório o mostra |
| Um OOM do contêiner derruba o servidor do Jupyter (`memory.oom.group = 1` mata o grupo todo) | Carga do modelo, compilação e benchmarks rodam sob um vigia que mata o processo em 85% de `memory.max` (sem o cache de arquivos). Essa é a proteção que vale; o `oom_score_adj` alto não ajuda com `oom.group = 1` |
| Vazar token | O kit não precisa de token (o Lumi é público): não exportar `HF_TOKEN` nem rodar `hf auth login` na VM. Código de terceiros que o kit executa (`trust_remote_code`, `setup.py`) roda com o mesmo usuário e leria o ambiente de outros processos (`/proc/<pid>/environ`) ou o `$HF_HOME/token`. Nunca token em arquivo, log ou commit |
