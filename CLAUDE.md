# CLAUDE.md

Instruções para o Claude Code neste repositório. Leia este arquivo inteiro antes de qualquer tarefa.

## O projeto em 5 linhas

- Competição de fine-tuning do grupo de NLP (CEIA/UFG) no Kaggle: https://www.kaggle.com/competitions/competicao-de-fine-tuning-de-nlp
- Tarefa: ajustar o `ceia-br/lumi-4b` para responder, em português, perguntas sobre documentos do setor elétrico (ANEEL e CEMIG).
- Métrica: **Token F1 médio por pergunta** (ver `docs/03-avaliacao.md`). Respostas curtas e exatas ganham; resposta prolixa perde precisão.
- Não há pares de pergunta e resposta para treino: só documentos brutos. Gerar esses pares é o trabalho principal.
- A nota oficial vem da organização rodando nosso modelo em 548 perguntas privadas. O Kaggle é só indicativo.

## Regras que nunca podem ser quebradas

1. O modelo base é sempre `ceia-br/lumi-4b`. Nunca trocar, nunca usar outro modelo para gerar as respostas enviadas.
2. O dataset do Jusbrasil é proibido. Não baixar, não usar, nem como dado auxiliar.
3. Nunca responder à mão perguntas do `test.csv` nem usá-las como dado de treino com respostas criadas por humanos ou por outro LLM.
4. Nunca tentar reconstruir o gabarito ou o conjunto privado.
5. Nunca commitar dados brutos, checkpoints, `.env`, tokens (HF, Kaggle, W&B) ou qualquer credencial. Segredos ficam só no `.env`, que está no `.gitignore`.
6. Todo dado externo precisa ter licença registrada em `docs/02-dados.md` antes de entrar no treino.

Se uma tarefa pedir algo que fere essas regras, pare e avise em vez de executar.

## Plano e comunicação

Todo trabalho acontece na hierarquia **Fase → MVP → Etapa → Agente/tarefa**, e `docs/plano.md` é a fonte de verdade de onde estamos.

- **Plano maior** (fases e MVPs, com critério de pronto, entrega visual, material e status) e **plano menor** (o MVP atual em etapas e agentes) vivem em `docs/plano.md`.
- Ao iniciar e ao concluir cada etapa, atualize o status lá: `feito` · `agora` · `a fazer` · `bloqueado`.
- **Nunca trabalhe fora do plano.** Surgiu algo que não está no plano menor: pare, informe e proponha onde encaixar antes de fazer.
- Status só em quatro momentos: início do trabalho, fim de cada etapa, bloqueio ou decisão que precisa do time, e fim do MVP. Não narre passos intermediários.
- Formato fixo, no máximo 6 linhas:

```
📍 Fase 1 › MVP 1.5 › Etapa A (construção) — 2/4 agentes concluídos
✅ Feito: infra-vm (00_env.sh, 01_torch.sh, 02_mem_test.py)
⏳ Agora: mamba-kernels escrevendo 04_kernels.sh
⏭️ Próximo: Etapa B (run_all.sh + relatório)
⚠️ Bloqueios: nenhum
```

- Números e nomes de arquivo, não adjetivos ("3 de 5 scripts passam no py_compile", não "quase pronto").
- Bloqueio ou decisão do time: uma linha com o problema e as opções, e pare até a resposta.
- Nunca diga que algo funciona sem ter verificado. Diga o que verificou e como.

## Antes de começar qualquer tarefa

1. Leia o documento de `docs/` ligado à tarefa (tabela abaixo).
2. Confira `docs/tarefas.md` para ver o status e quem está fazendo o quê.
3. Se a tarefa muda uma decisão já registrada em `docs/decisoes/`, proponha um novo ADR em vez de mudar em silêncio.

| Tarefa | Leia primeiro |
| --- | --- |
| Regras, prazos, links | `docs/00-competicao.md` |
| Estrutura do código, fluxo de dados | `docs/01-arquitetura.md` |
| Extração, limpeza, geração de pares P&R | `docs/02-dados.md` |
| Métrica, validação, comparação de modelos | `docs/03-avaliacao.md` |
| Fine-tuning (LoRA/QLoRA) | `docs/04-treino.md` |
| Inferência, Hugging Face, entrega | `docs/05-inferencia-entrega.md` |
| Experimentos | `docs/experimentos/README.md` |
| Submissões no Kaggle | `docs/submissoes.md` |

## Como trabalhar

- **Tudo é configurável por YAML** em `configs/`. Nada de hiperparâmetro ou caminho fixo no código.
- **Seeds fixas** (`seed: 42` por padrão) em treino, geração de dados e split de validação.
- **Nada de rodar treino longo sem pedir.** Antes de qualquer job de GPU com mais de ~15 minutos, mostre a config e a estimativa de tempo e espere confirmação. A GPU é limitada e compartilhada.
- **Teste pequeno primeiro.** Todo script novo precisa de uma flag `--limit N` ou equivalente para rodar em poucos exemplos.
- **Inferência determinística:** greedy (`do_sample=False`), thinking desligado, `max_new_tokens` vindo da config.
- `data/raw/` é somente leitura. Saídas vão para `data/interim/` e `data/processed/`.
- Prefira bibliotecas maduras (transformers, peft, trl, datasets, vllm) a código próprio.

## Definição de pronto

Uma tarefa só está pronta quando:

- [ ] o código roda de ponta a ponta com `--limit` pequeno;
- [ ] a config usada está em `configs/` e versionada;
- [ ] o doc correspondente em `docs/` foi atualizado se o comportamento mudou;
- [ ] se foi um experimento, existe o arquivo em `docs/experimentos/` com resultado na validação local;
- [ ] nenhum segredo, dado bruto ou checkpoint foi adicionado ao git.

## Documentação: o que atualizar e quando

- Mudou como algo funciona → atualize o doc da área (`docs/0X-*.md`).
- Tomou uma decisão com alternativas reais → crie um ADR em `docs/decisoes/` (copie `0000-template.md`).
- Rodou um treino ou avaliação → crie `docs/experimentos/EXP-NNN-nome.md` (copie `_template.md`) e adicione uma linha na tabela de `docs/experimentos/README.md`.
- Enviou para o Kaggle → adicione uma linha em `docs/submissoes.md`.
- Mantenha os docs curtos. Fato novo substitui o antigo; não acumule histórico no texto (o git guarda).

## Comandos do projeto

Preencha conforme o código for sendo criado:

```bash
# ambiente
uv sync                                   # ou: pip install -r requirements.txt

# dados
python -m src.data.extract   --config configs/data.yaml
python -m src.data.chunk     --config configs/data.yaml
python -m src.data.make_qa   --config configs/qa.yaml piloto       # escolhe os 50 chunks do piloto (sem GPU)
python -m src.data.make_qa   --config configs/qa.yaml gerar --gerador qwen3-8b --limit 20   # na VM; depois filtrar e conferir, com o mesmo --limit

# treino
python -m src.train.sft      --config configs/train/lora_bf16.yaml --limit 50
python -m src.train.sft      --config configs/train/lora_bf16.yaml --snapshot outputs/mini --device cpu --limit 8   # teste em CPU
python -m src.model.mini     --out outputs/mini                    # modelo mini para testes em CPU (sem download)

# avaliação local
python -m src.eval.run       --config configs/eval.yaml --adapter outputs/<exp>

# submissão
python -m src.infer.predict  --config configs/infer.yaml --out submissions/<exp>.csv

# kit de validação da VM (MVP 1.5; passo a passo em scripts/vm/README.md)
make vm-check                             # bash -n, py_compile e --dry-run de todo o kit (sem GPU)
make vm-test                              # make_report.py com as fixtures de tests/fixtures/vm
make vm-kit                               # gera vm_kit.zip para subir no JupyterLab
bash scripts/vm/run_all.sh                # na VM: roda 00 → 04 em segundo plano e gera reports/vm/relatorio.md
```

## Estilo de código

- Python 3.11+, type hints, funções pequenas.
- `ruff` para lint e formatação.
- Logs com `logging`, não `print`, em scripts de pipeline.
- Comentários e docs em português; nomes de variáveis em inglês.
