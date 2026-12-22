# Tarefas

Espelho curto do `docs/plano.md` (a fonte de verdade). Status: `a fazer` · `fazendo` · `feito` · `bloqueado`.

## Fase 1: começar (feita)

| Tarefa | Responsável | Status |
| --- | --- | --- |
| Repositório, docs e `CLAUDE.md` (MVP 1) | Felipe + Claude | feito |
| VM validada, ADR-0002 aceito (MVP 1.5) | Felipe + Claude | feito |
| `token_f1` com testes e baseline no Kaggle, 0,17510 (MVP 2) | Felipe + Claude | feito |
| Extração v0: 900 documentos, 1 falha (MVP 3) | Claude | feito |

## Fase 2: melhorar

| Tarefa | Responsável | Status |
| --- | --- | --- |
| Pares P&R v1: 4.226 treino, 469 validação por documento (MVP 4) | Claude (VM) | feito |
| Primeiro LoRA, EXP-001: 0,2408 local, 0,31003 Kaggle (MVP 5) | Claude (VM) | feito |
| Erros por tipo, validação de vistos, EXP-002 e EXP-003 (MVP 6) | Claude (VM) | fazendo: Etapa E, esperando o OK do Felipe |
| Pares do resto do corpus, 51% dos trechos (MVP 6.5) | Claude (VM) | a fazer |
| Corrigir a ligadura "ti" na extração, com teste (junto do MVP 6.5) | Claude | a fazer |

## Fase 3: entregar

| Tarefa | Responsável | Status |
| --- | --- | --- |
| Adapter no HF com model card e README de reprodução (MVP 7) | Claude; publicar só com o "sim" do Felipe | a fazer |
| Testar inferência em ambiente limpo seguindo só o README (MVP 7) | Claude | a fazer |
| Escolher as 2 submissões finais pela validação local (MVP 8) | Felipe marca no Kaggle | a fazer |

## Em aberto

- Duas avaliações na VM que esta frente não rodou (`outputs/eval/exp-002-epoca-3_curto_diag_treino` e `..._diag_treino_reescrito`, 21/12): de quem são? Não apagar.
