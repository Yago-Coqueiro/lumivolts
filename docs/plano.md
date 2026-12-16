# Plano

Fonte de verdade de onde estamos. Hierarquia: **Fase → MVP → Etapa → Agente/tarefa**.
Status: `feito` · `agora` · `a fazer` · `bloqueado`. Atualize ao iniciar e ao concluir cada etapa.

## Plano maior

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

## Plano menor: MVP 1.5 (VM validada)

| Etapa | Quem | Pronto quando | Status |
| --- | --- | --- | --- |
| 0. Preparar plano | orquestrador | `docs/plano.md` criado, seção no `CLAUDE.md`, comandos em `.claude/commands/` (`setup/` apagada) | feito |
| A. Construção | infra-vm, lumi-smoke, mamba-kernels, docs-infra (paralelo) | Scripts e docs da Fase A existem e passam em `bash -n` / `py_compile` | feito |
| B. Integração | orquestrador | `run_all.sh` + `make_report.py` geram o relatório a partir das fixtures | feito |
| C. Revisão e enxugamento | orquestrador + infra-vm, lumi-smoke, mamba-kernels; revisor (contexto limpo) | Scripts até ~400 linhas e kit até ~80 KB; zero itens bloqueantes; `vm_kit.zip` igual ao repo; commit no GitHub | feito (8 rodadas do revisor, a última com 0 bloqueantes; kit de 5905 para 2769 linhas e de 279 para 148 KB, mas 03, 04 e make_report entre 453 e 474 linhas e o kit acima, acima das metas de ~400 linhas e ~80 KB: as regras de falha passageira ficaram) |
| D. Execução na VM | **humano** | `relatorio.md` colado de volta | agora |
| E. Decisão | orquestrador | ADR-0002 aceito, docs e config atualizados | a fazer |
