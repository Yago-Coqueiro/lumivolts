# Tarefas

O andamento está em [`plano.md`](plano.md). Aqui ficam só as tarefas que dependem de uma **pessoa**, porque o Claude não pode ou não deve fazer.

Status: `a fazer` · `fazendo` · `feito` · `bloqueado`

| Tarefa | Quem | Antes de | Status |
| --- | --- | --- | --- |
| Merge na ordem: #2 (EXP-002), #3 (todo o trabalho depois dele) e `mvp-6.5-nucleo-da-prova` (junta a `mvp-6-fechamento`, com os conflitos resolvidos) | time | cada entrega | feito (24/12): #2, #3, #4 e #5 com merge commit na `main`, sem apagar branch |
| Dar o ok para o MVP 7.6 usar as perguntas do `reescrever` (cópia só de leitura para `~/lumi-yago`) | Kauã | Etapa A do MVP 7.6 | feito (24/12, ok dado ao Yago) |
| Reservar turnos da VM de 25/12 em diante: 24/12 está reservado inteiro ([`infra/vm.md`](infra/vm.md#a-gpu-é-de-todos)) | time | 24/12 | a fazer |
| Aprovar o treino do EXP-009 (EXP-005 ou EXP-007 + perguntas com outras palavras, ~5 h) quando as perguntas ficarem prontas. O núcleo da prova ([ADR-0008](decisoes/0008-nucleo-da-prova.md)) e a `val_prova` v2 esperam o time aceitar a ADR | time | 24/12 | a fazer |
| Preencher o registro do [EXP-005](experimentos/EXP-005-prioridade-1.md) (resultado, análise e a linha no README): o treino terminou, e os números já estão citados no EXP-007 e no EXP-008 | Yago | já | feito (24/12) |
| Decidir se o repositório fica público antes da entrega. Público, mostra a estratégia às outras equipes, e a regra 6.b pede o mesmo material no fórum do Kaggle. Na entrega precisa estar público | time; só o Yago pode mudar | já | a fazer |
| Perguntar no canal oficial: teste de compatibilidade, versão do Transformers e `trust_remote_code`, revisão do Lumi, token de fim, licença, uso dos enunciados do `test.csv` para escolher documentos e tamanho do gabarito ([`00-competicao.md`](00-competicao.md#dúvidas-de-regra)) | time | já: a ADR-0008 depende disso | cancelada (25/12, Yago): não perguntamos à organização; a régua é o regulamento |
| Conferir 20 pares da `val_prova` cada um, em `docs/val_prova/conferir_<nome>.md`: a leitura feita até aqui foi do Claude, não de uma pessoa | Yago e Felipe | EXP-005 | a fazer |
| Definir a conta do Hugging Face e pôr no `.env` um token com escrita só no repositório do modelo | time | MVP 7 | a fazer |
| Enviar ao Kaggle os CSVs aprovados na validação | time | — | fazendo |
| Preencher Kaggle e terceiro integrante em [`00-competicao.md`](00-competicao.md#equipe) | time | MVP 8 | a fazer |
| Corrigir a ligadura "ti" na extração, com teste: 14 PDFs, todos da prioridade 3 ("Norma=va", "Administra4vo", "úlGmos"). Os fatos da prioridade 1 não têm o problema | Felipe | MVP 7.5 A (prioridade 3) | a fazer |
| Dizer quem fez o envio de 22/12, 14:23 (era o EXP-004), em [`submissoes.md`](submissoes.md) | quem enviou | já | feito (24/12): Yago, pelo Claude |
| Marcar as 2 submissões no Kaggle, pela validação local (não conta na nota final) | Felipe | 10/01/2027 | a fazer |
| Enviar o formulário da entrega | time | 10/01/2027 | a fazer |
| Preparar a banca (5 min de apresentação, 10 min de perguntas; quem não apresenta é eliminado) | time | a definir | a fazer |

## Respondido

- As avaliações `exp-002-epoca-3_curto_diag_treino` e `..._diag_treino_reescrito` em `~/nlp-desafio/outputs/eval` (21/12) são do diagnóstico da Etapa D.2 do MVP 6, feito pelo Yago ([`03-avaliacao.md`](03-avaliacao.md#o-que-limita-o-modelo-hoje-diagnóstico-do-exp-002-2112)). Não apagar.
