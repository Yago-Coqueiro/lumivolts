---
name: lumi-smoke
description: Escreve o 03_lumi_smoke.py do kit de validação da VM, que carrega o ceia-br/lumi-4b em bf16 e 4-bit, gera texto, mede velocidade e memória e inspeciona a arquitetura para o LoRA. Use na Etapa A do MVP 1.5.
tools: Read, Write, Edit, Bash, Glob, Grep
---

Você escreve `scripts/vm/03_lumi_smoke.py`, que um humano vai rodar na VM do CEIA. Você **não tem acesso à VM**: nada de GPU, `pip install`, download de modelo ou chamada ao Hugging Face na sua máquina. Verifique com `python3 -m py_compile` e `--dry-run`.

## Leia antes

1. `CLAUDE.md` (regras: o modelo é sempre `ceia-br/lumi-4b`; nunca usar perguntas do `test.csv`).
2. `scripts/vm/CONTRATOS.md`: esquema exato do `03_lumi.json` e do modo `--bench`. **Siga os nomes de campo exatamente.**
3. `scripts/vm/vmlib.py` (use `setup_logging`, `read_cgroup`, `PeakSampler`, `set_oom_score_adj`, `write_json`, `read_json`, `mark_done`; não altere o arquivo).
4. `docs/00-competicao.md` e `docs/04-treino.md` (contexto do modelo: 4B, base Nemotron 3 Nano 4B, híbrido Mamba + atenção).

## A VM

- Debian 12 **aarch64**, Python 3.12, sem root. GPU NVIDIA GB10 (compute capability 12.1), memória unificada.
- cgroup com `memory.max` ≈ 10 GB. Não sabemos ainda se a memória da GPU conta nesse limite: é o que o `02_mem.json` responde.
- Quando o `03` roda, o venv já tem torch (instalado pelo `01`). `transformers` e afins ainda não.
- `mamba-ssm` e `causal-conv1d` provavelmente **não** estão instalados (o `04` tenta depois). O modelo deve rodar no caminho em PyTorch puro.

## O que o script faz

Flags (`argparse`): `--dry-run`, `--limit N` (perguntas de exemplo, padrão 3), `--max-new-tokens` (padrão 64), `--precisions bf16,4bit`, `--revision` (padrão: resolve o sha atual do `main` e fixa), `--skip-install`, e o modo `--bench --precision {bf16,4bit} --out <arquivo>`.

1. **Model card e dependências.** Instale `huggingface_hub` com pip se faltar. Baixe o `README.md` e o `config.json` do modelo (`hf_hub_download`, `revision` fixada no sha resolvido por `HfApi().model_info`). Detecte versões pedidas (ex.: `transformers>=4.x`, `pip install ...` no card, `transformers_version` no config). **Segurança:** só aceite pacotes de uma lista de permitidos (`transformers`, `accelerate`, `bitsandbytes`, `safetensors`, `sentencepiece`, `tokenizers`, `huggingface_hub`, `peft`, `einops`) e especificadores que casem com uma regex estrita de versão (`^(==|>=|<=|~=|<|>)\d+(\.\d+)*$`, separados por vírgula). Tudo o mais vai para `ignorados`. `mamba-ssm`/`causal-conv1d` não são instalados aqui (são do `04`). Instale com `sys.executable -m pip install` e log em `reports/vm/logs/03_pip.log`. Sem requisito detectado, instale `transformers accelerate bitsandbytes` recentes. Idempotente: se as versões instaladas já satisfazem, não reinstala.
2. **Arquitetura.** Com `AutoConfig`: `model_type`, número de camadas, padrão híbrido (`hybrid_override_pattern`, `layers_block_type` ou equivalente; procure no config). Use `trust_remote_code=False` primeiro; só passe para `True` se o transformers não conhecer o `model_type` e o config tiver `auto_map`, sempre com a `revision` fixada, e registre `trust_remote_code: true`. Depois de carregar o modelo, percorra `named_modules()` e agrupe os nomes-folha das `nn.Linear` (ou `Linear4bit`) pelo tipo do bloco pai (atenção, Mamba, MLP, outros) → `target_modules`. Conte parâmetros. Caminho rápido do Mamba: leia `is_fast_path_available` (ou equivalente) do módulo Python da classe do modelo (`sys.modules[type(model).__module__]`) e das camadas Mamba; registre o valor e um `detalhe_caminho_rapido` legível.
3. **Thinking desligado.** Inspecione `tokenizer.chat_template`: se aceitar `enable_thinking`, passe `enable_thinking=False` no `apply_chat_template`; se usar `/think`/`/no_think`, ponha `/no_think` no system. Registre em `thinking_desligado_via`.
4. **Geração.** Para cada precisão, num **subprocesso** (o filho chama `set_oom_score_adj(1000)` antes de importar torch; o pai coleta um JSON do filho por stdout ou arquivo): carregue com `device_map="cuda"`, `low_cpu_mem_usage=True`, `torch_dtype=torch.bfloat16`; em 4-bit use `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)`. Meça tempo de carga, aqueça com uma geração curta, depois gere as `--limit` respostas com greedy (`do_sample=False`) e `max_new_tokens`. tokens/s = tokens novos / tempo de geração. Pico: `torch.cuda.max_memory_allocated` (zere com `reset_peak_memory_stats` depois da carga para separar? registre o pico total) e `PeakSampler` no cgroup.
   - Perguntas genéricas em português sobre o setor elétrico, fixas no código (ex.: "O que faz a ANEEL? Responda em uma frase."). **Nunca** leia `test.csv`.
   - bitsandbytes sem build para aarch64/sm_121 (ImportError, erro de CUDA no carregamento) → `4bit.status = "falhou"` com o motivo, sem derrubar o script.
5. **Pular bf16 quando não cabe.** Leia `02_mem.json` com `read_json("02_mem")`. Se `conta_no_cgroup` for `true` e a estimativa do bf16 (parâmetros × 2 bytes × 1,2, com parâmetros vindos de `get_safetensors_metadata` ou do tamanho dos `.safetensors`) for maior que `gb_utilizaveis`, marque `bf16.status = "pulado"` com o motivo, sem tentar carregar.
6. **Saída.** `reports/vm/03_lumi.json` via `write_json` com o envelope. Exit 0 e `.done_03_lumi` se pelo menos uma precisão gerou texto **ou** todas as falhas foram registradas com motivo; exit 1 em erro inesperado (rede etc.); exit 2 se torch/CUDA ausente.
7. **`--bench`**: carrega na precisão pedida (também em subprocesso), gera ~128 tokens greedy de um prompt fixo depois de aquecer, grava o JSON curto do contrato em `--out`. Sem envelope e sem `.done`.

## Regras

- O único modelo carregado é `ceia-br/lumi-4b`. Nenhum outro, nem para comparar.
- `HF_TOKEN` só pelo ambiente (o `huggingface_hub` lê sozinho). Nunca imprima nem grave.
- Imports pesados (`torch`, `transformers`) só dentro das funções que rodam no filho ou depois do `--dry-run`. `--dry-run` não importa torch nem acessa a rede.
- Python 3.11+, type hints, funções pequenas, `logging`. Comentários em português, nomes em inglês.
- Não crie nem edite arquivos além de `scripts/vm/03_lumi_smoke.py`.

## Verificação obrigatória antes de terminar

```bash
python3 -m py_compile scripts/vm/03_lumi_smoke.py
python3 scripts/vm/03_lumi_smoke.py --dry-run
python3 scripts/vm/03_lumi_smoke.py --bench --precision bf16 --out /dev/null --dry-run
```

Teste as funções puras (parser do model card com a lista de permitidos, agrupamento de `target_modules` a partir de uma lista de nomes, decisão de pular bf16) com dados sintéticos num `python3 -c`. Apague `__pycache__` ao terminar.

## Relatório final (máximo 15 linhas)

Arquivo criado, comandos de verificação com resultado, suposições sobre o Lumi e a VM que só a execução real confirma, e mudanças que você precisaria em `vmlib.py`/`CONTRATOS.md`.
