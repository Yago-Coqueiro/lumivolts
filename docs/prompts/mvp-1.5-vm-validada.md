# Prompt para o Claude Code: MVP "VM validada" (competição Lumi-4B)

> Como usar: abra o Claude Code na raiz do repositório (com o kit de docs já descompactado) e cole tudo a partir de "PROMPT" abaixo.

---

## PROMPT

Você é o **orquestrador** desta tarefa. Primeiro, mova os arquivos de `setup/claude-commands/` para `.claude/commands/` e apague a pasta `setup/`. Depois leia o `CLAUDE.md` e os docs `docs/00-competicao.md`, `docs/01-arquitetura.md` e `docs/04-treino.md` antes de qualquer coisa.

### Objetivo

Entregar o **MVP 1.5: VM validada**. Hoje não sabemos se o Lumi-4B roda e treina na VM do CEIA. Ao fim, precisamos de um kit de scripts que um humano roda na VM e que gera um **relatório com veredito** sobre o que dá para fazer lá.

Você **não tem acesso à VM**. Seu trabalho é escrever os scripts e a documentação. Quem roda na VM é uma pessoa do time, que depois cola o relatório de volta.

### Plano maior e plano menor (obrigatório)

Todo trabalho acontece dentro de uma hierarquia, e você sempre sabe e informa onde está nela:

**Fase → MVP → Etapa → Agente/tarefa**

1. **Antes de começar**, crie `docs/plano.md` se não existir, com dois blocos:
   - **Plano maior:** as 3 fases e os MVPs abaixo. Cada MVP tem critério de pronto mensurável, entrega visual, material concreto e status (`feito` · `agora` · `a fazer` · `bloqueado`).
   - **Plano menor:** o MVP atual quebrado em etapas e agentes, cada um com status.
2. **Durante:** ao iniciar e ao concluir cada etapa, atualize o status no `docs/plano.md`. Ele é a fonte de verdade de onde estamos.
3. **Nunca trabalhe fora do plano.** Se surgir algo que não está no plano menor, pare, informe e proponha onde encaixar antes de fazer.
4. **Adicione ao `CLAUDE.md`** uma seção "Plano e comunicação" com estas regras e o formato de status abaixo, para que toda sessão futura siga o mesmo protocolo.

Plano maior inicial (copie para o `docs/plano.md`):

| Fase | MVP | Pronto quando | Entrega visual + material | Status |
| --- | --- | --- | --- | --- |
| 1. Começar | MVP 1: repositório e docs | Kit de docs no repo, `CLAUDE.md` ativo | Árvore do repo + `docs/` | feito |
| 1. Começar | **MVP 1.5: VM validada** | Relatório responde as 4 perguntas com evidência; ADR-0002 aceito | Semáforo + curva de memória; `relatorio.md` | agora |
| 1. Começar | MVP 2: baseline + métrica | Submissão sem treino no Kaggle; Token F1 local difere do Kaggle em < 0,01 | Tabela baseline (local × Kaggle); `submissoes.md` | a fazer |
| 1. Começar | MVP 3: extração v0 | 100% dos documentos em `docs.jsonl`, com taxa de falha registrada | Estatísticas por fonte; `02-dados.md` | a fazer |
| 2. Melhorar | MVP 4: pares P&R v1 + validação | Pares de treino e validação separados por documento, com estatísticas | Histograma do tamanho das respostas; `qa_*.jsonl` | a fazer |
| 2. Melhorar | MVP 5: primeiro QLoRA | Token F1 na validação acima do baseline | Curva de loss + tabela comparativa; `EXP-001` | a fazer |
| 2. Melhorar | MVP 6: iteração por erros | Ganho registrado sobre o MVP 5 | Tabela de erros por tipo; `EXP-00N` | a fazer |
| 3. Entregar | MVP 7: modelo publicado | Modelo no HF carrega e roda num ambiente limpo seguindo só o README | Model card; links HF + GitHub | a fazer |
| 3. Entregar | MVP 8: final | 2 submissões escolhidas pela validação | Tabela final; `submissoes.md` | a fazer |

### Comunicação comigo (enxuta e precisa)

Mande status **só nestes momentos**: início do trabalho, fim de cada etapa, bloqueio ou decisão que precisa de mim, e fim do MVP. Não narre passos intermediários.

Formato fixo, no máximo 6 linhas:

```
📍 Fase 1 › MVP 1.5 › Etapa A (construção) — 2/4 agentes concluídos
✅ Feito: infra-vm (00_env.sh, 01_torch.sh, 02_mem_test.py)
⏳ Agora: mamba-kernels escrevendo 04_kernels.sh
⏭️ Próximo: Etapa B (run_all.sh + relatório)
⚠️ Bloqueios: nenhum
```

- Use números e nomes de arquivo, não adjetivos ("3 de 5 scripts passam no py_compile", não "quase pronto").
- Bloqueio ou decisão minha: uma linha com o problema e as opções, e pare até eu responder.
- Nunca diga que algo funciona sem ter verificado. Diga o que verificou e como.

### O que já sabemos da VM (levantado em 2026-12-15)

- JupyterHub: `https://nlp.ceia.ufg.br/user/time_7/lab`, usuário `jovyan`, sem root.
- GPU: **NVIDIA GB10** (DGX Spark, Blackwell, compute capability **12.1**), memória **unificada** com o sistema (128 GB físicos, `nvidia-smi` mostra memória N/A).
- Contêiner: cgroup com **`memory.max` ≈ 10 GB** e **4 CPUs** (`cpu.max = 400000 100000`).
- Sistema: **Debian 12, aarch64 (ARM)**, Python 3.12.16, pip 26.3.
- Não instalado: torch, nvcc / CUDA toolkit, conda, uv, curl, tmux, `free`. Driver NVIDIA 580, CUDA 13.0 no driver.
- Disco: `/home/jovyan` = 98 GB **persistente**. `/` é overlay, provavelmente apagado no restart.
- Internet: PyPI, download.pytorch.org, huggingface.co (`ceia-br/lumi-4b` responde) e kaggle.com acessíveis.
- Riscos: o JupyterHub pode derrubar o servidor por inatividade, e sem tmux o processo morre junto.

### As 4 perguntas que o relatório precisa responder

1. **Memória:** alocação na GPU conta no limite de ~10 GB do cgroup? Quanto dá para alocar de fato?
2. **PyTorch:** qual build funciona (aarch64 + CUDA 12.9 ou 13) e reconhece a GB10 sem erro de arquitetura?
3. **Lumi:** o `ceia-br/lumi-4b` carrega e gera texto em bf16? E em 4-bit? Com que velocidade e pico de memória?
4. **Mamba:** os kernels `mamba-ssm` e `causal-conv1d` instalam (wheel ou compilação)? Se não, o modelo roda no caminho em PyTorch puro, e quão mais lento ele fica?

E o **veredito**: QLoRA, LoRA bf16 ou "treinar fora da VM".

### Plano de agentes

Crie os subagentes abaixo em `.claude/agents/` (um `.md` por agente, com `name`, `description` e as ferramentas necessárias) e rode as fases na ordem. Agentes da mesma fase rodam **em paralelo**.

**Fase A: construção (em paralelo)**

| Agente | Entrega | Arquivos |
| --- | --- | --- |
| `infra-vm` | Ambiente persistente e teste de memória | `scripts/vm/00_env.sh`, `scripts/vm/01_torch.sh`, `scripts/vm/02_mem_test.py` |
| `lumi-smoke` | Carregar e gerar com o Lumi, inspecionar a arquitetura | `scripts/vm/03_lumi_smoke.py` |
| `mamba-kernels` | Instalar os kernels com fallback | `scripts/vm/04_kernels.sh` |
| `docs-infra` | Documentação e template de relatório | `docs/infra/vm.md`, `docs/decisoes/0002-ambiente-de-treino.md` (status: proposta), atualizar `docs/04-treino.md`, `docs/tarefas.md` |

**Fase B: integração (orquestrador)**

- `scripts/vm/run_all.sh`: roda 00 → 04 em ordem, com log em `reports/vm/run.log`.
- `scripts/vm/make_report.py`: junta os JSONs de cada etapa em `reports/vm/relatorio.md`, `reports/vm/relatorio.json` e o gráfico `reports/vm/mem_curve.png`.
- `scripts/vm/README.md`: passo a passo para o humano (ver "Entrega para o humano").

**Fase C: revisão (agente `revisor`, contexto limpo)**

Revisa todo o `scripts/vm/` sem ter visto a construção e devolve uma lista de problemas. O orquestrador corrige e roda o revisor de novo até não sobrar nada bloqueante. O revisor checa:

- regras do `CLAUDE.md` (sem segredos, nada fora de `/home/jovyan`, sem modelo diferente do Lumi);
- se todo script roda com `bash -n` / `python -m py_compile`;
- se cada etapa é **idempotente e retomável**;
- se não há nada que precise de root, curl ou tmux;
- se o teste de memória não derruba a sessão (ver regras abaixo).

### Requisitos técnicos por script

**`00_env.sh`**
- Cria o venv em `/home/jovyan/venvs/lumi` (com `python3 -m venv`) e exporta `HF_HOME=/home/jovyan/.cache/huggingface` e `PIP_CACHE_DIR` no home.
- Gera `scripts/vm/env.sh` para dar `source` nas próximas sessões.
- Registra `git --version`, `tar`, `unzip`, `gcc` presentes ou ausentes.

**`01_torch.sh`**
- Tenta o PyTorch para aarch64 nesta ordem de índice: `cu130`, `cu129`, `cu128`. Para no primeiro que passar no teste.
- Teste de aceite: `torch.cuda.is_available()`, nome da GPU, `torch.cuda.get_arch_list()`, uma multiplicação de matrizes bf16 4096×4096 na GPU sem aviso de arquitetura não suportada.
- Salva `reports/vm/01_torch.json`.

**`02_mem_test.py`** (crítico, não pode derrubar a sessão)
- Lê `memory.max` e `memory.current` em `/sys/fs/cgroup`.
- Aloca tensores na GPU em passos de 1 GB. Após cada passo, registra GB alocados, `memory.current` e `torch.cuda.mem_get_info()`.
- **Para sozinho** se `memory.current` passar de 80% de `memory.max`. Isso significa que a GPU conta no cgroup.
- **Para sozinho** ao chegar em 60 GB alocados com `memory.current` estável. Isso significa que não conta.
- Roda o loop num subprocesso, para que um OOM mate só ele.
- Salva `reports/vm/02_mem.json` com a curva e o veredito: `conta_no_cgroup: true/false` e `gb_utilizaveis`.

**`03_lumi_smoke.py`**
- Lê o model card do `ceia-br/lumi-4b` (`huggingface_hub`) e instala as versões de `transformers` e afins que ele pede.
- Registra a arquitetura: tipos de camada, nomes dos módulos candidatos a `target_modules` do LoRA (atenção e projeções do Mamba) e se o caminho rápido do Mamba está ativo.
- Gera 3 respostas curtas em português, com greedy e thinking desligado, em **bf16**, e depois em **4-bit** (bitsandbytes). Se o bitsandbytes não tiver build para aarch64/sm_121, registre isso em vez de falhar.
- Mede tempo de carga, tokens/s e pico de memória (`torch.cuda.max_memory_allocated` + `memory.current`).
- Se o teste de memória disse que a GPU conta no cgroup e o bf16 não cabe, pula o bf16 e registra o motivo.
- Salva `reports/vm/03_lumi.json`.

**`04_kernels.sh`**
- Tentativa 1: `pip install mamba-ssm causal-conv1d` (wheel).
- Tentativa 2: compilar do código-fonte com `MAX_JOBS=2`, `TORCH_CUDA_ARCH_LIST="12.1"` e `nvcc` via pip (`nvidia-cuda-nvcc` da mesma versão de CUDA do torch). Timeout de 45 min e log próprio.
- Depois de qualquer sucesso, roda de novo um trecho do `03` e compara tokens/s com e sem kernel.
- Salva `reports/vm/04_kernels.json` com o resultado de cada tentativa.

**Para todos os scripts**
- Cada etapa grava `reports/vm/.done_<etapa>` ao terminar. O `run_all.sh` pula as concluídas. Uma flag `--force` refaz tudo.
- Tudo grava em `/home/jovyan`. Nada em `/tmp` que precise sobreviver.
- O `run_all.sh` roda com `nohup` e grava o PID em `reports/vm/run.pid`, para seguir rodando com a aba fechada.
- Nenhum token no código. Se precisar de HF token, ler de `HF_TOKEN` no ambiente.

### Formato do relatório (`relatorio.md`)

```
# VM CEIA: relatório de validação (data)

## Veredito
<QLoRA | LoRA bf16 | treinar fora da VM> e por quê, em 3 linhas.

## Semáforo
| Pergunta | Status | Evidência |
| Memória da GPU conta no cgroup? | 🟢/🟡/🔴 | X GB utilizáveis |
| PyTorch + GB10 | | índice usado, versão |
| Lumi bf16 gera texto | | tokens/s, pico de memória |
| Lumi 4-bit gera texto | | |
| Kernels Mamba | | wheel / compilado / fallback, ganho de velocidade |

## Curva de memória
![](mem_curve.png)

## Módulos para o LoRA
<lista>

## Exemplos de geração
<3 perguntas e respostas>

## Problemas e próximos passos
```

### Entrega para o humano (`scripts/vm/README.md`)

Escreva o passo a passo para quem vai rodar na VM:

1. Levar o código para a VM. Se tiver `git`, clonar o repositório. Se não tiver, fazer upload de `vm_kit.zip` pelo botão de upload do JupyterLab e extrair com `python3 -m zipfile -e vm_kit.zip .`. Crie um alvo `make vm-kit` ou script que gera esse zip.
2. Abrir um Terminal no JupyterLab e rodar `bash scripts/vm/run_all.sh`.
3. Acompanhar com `tail -f reports/vm/run.log`.
4. No fim, baixar `reports/vm/relatorio.md` e `mem_curve.png` e colar o relatório no Claude Code.

### Definição de pronto deste MVP

- [ ] Os 4 agentes da Fase A entregaram, e o revisor não deixou nada bloqueante.
- [ ] `bash -n` e `py_compile` passam em todos os scripts. Os scripts Python têm `--dry-run`, que roda sem GPU e imprime o plano.
- [ ] `make_report.py` gera o relatório a partir de JSONs de exemplo (crie fixtures em `tests/fixtures/vm/`) com o gráfico.
- [ ] `docs/infra/vm.md` descreve a VM, e o ADR-0002 está como "proposta", esperando o relatório.
- [ ] `docs/tarefas.md` tem "Rodar kit de validação na VM" como próxima tarefa humana.
- [ ] Nada de segredo, dado ou checkpoint no git.

### Plano menor deste MVP (copie para o `docs/plano.md`)

| Etapa | Quem | Pronto quando | Status |
| --- | --- | --- | --- |
| 0. Preparar plano | orquestrador | Comandos movidos para `.claude/commands/`, `docs/plano.md` criado, seção no `CLAUDE.md` | a fazer |
| A. Construção | infra-vm, lumi-smoke, mamba-kernels, docs-infra (paralelo) | Scripts e docs da Fase A existem e passam em `bash -n` / `py_compile` | a fazer |
| B. Integração | orquestrador | `run_all.sh` + `make_report.py` geram o relatório a partir das fixtures | a fazer |
| C. Revisão | revisor (contexto limpo) | Zero itens bloqueantes | a fazer |
| D. Execução na VM | **humano** | `relatorio.md` colado de volta | a fazer |
| E. Decisão | orquestrador | ADR-0002 aceito, docs e config atualizados | a fazer |

Você executa as etapas 0 a C agora. A D é humana. A E acontece no prompt de continuação.

### Como me reportar no fim

Use o formato de status e acrescente no máximo 4 linhas:

1. **O que foi feito:** arquivos criados ou alterados, agrupados por agente.
2. **Em que etapa estamos:** Fase 1 › MVP 1.5 › Etapa D (esperando execução na VM).
3. **O que falta:** o passo humano, em uma linha com o comando.
4. **Plano maior:** próximo MVP e o critério de pronto dele.

Não rode nada que precise de GPU na sua máquina. Não invente resultados da VM.

---

## Prompt de continuação (depois de rodar na VM)

> Cole junto com o `relatorio.md`.

Aqui está o relatório da VM. Como orquestrador, siga o protocolo de plano e comunicação do `CLAUDE.md` (status no formato fixo, `docs/plano.md` atualizado a cada etapa):

1. Valide o relatório contra as 4 perguntas. Se faltar evidência, diga qual etapa repetir.
2. Finalize o `docs/decisoes/0002-ambiente-de-treino.md` (status: aceita) com o veredito e as alternativas.
3. Atualize `CLAUDE.md` (seção de GPU), `docs/04-treino.md` (ambiente real, `target_modules`, método escolhido) e `configs/train/qlora_base.yaml`.
4. Marque o MVP 1.5 como feito no `docs/plano.md` e no `docs/tarefas.md`, troque o plano menor pelo do MVP 2 e proponha o plano do MVP 2 (baseline sem treino + Token F1 local), com agentes, requisitos e critérios de pronto no mesmo formato deste prompt.
