# ADR-0009: o Kaggle decide os experimentos

- **Data:** 2026-12-24
- **Status:** aceita pelo Yago para a trilha dele (MVP 7.6). O time confirma se vale também para as outras trilhas.

## Contexto

Até aqui, a `val_prova` decidia: um modelo só ia ao Kaggle se ganhasse nela. Em 24/12, o EXP-007 empatou com o EXP-005 na `val_prova` (+0,004) e caiu 0,057 no Kaggle. Em sorteios de 32 perguntas da `val_prova`, uma queda dessas aparece em só 3% das vezes ([`03-avaliacao.md`](../03-avaliacao.md#régua--kaggle-2412)). As nossas réguas não medem o que o Kaggle pergunta.

O Kaggle usa perguntas da própria organização, já funciona e permite 5 envios por dia, dos quais a trilha do Yago usa no máximo 3 (eram 2 até 25/12). Ele fica fora da nota final, mas é a única medida feita com perguntas e gabaritos que não são nossos.

## Opções consideradas

1. **Construir uma régua nova, calibrada pelos envios.** A favor: dá para medir muitos modelos sem gastar envio. Contra: consome tempo e GPU numa parte acessória, e pode virar uma métrica que sobe sem que o Kaggle suba.
2. **O Kaggle decide.** A favor: é o avaliador da organização e não custa nada. Contra: ~32 perguntas no placar público, então só ganhos grandes aparecem; e muitos envios inflam o melhor placar por sorte.

## Decisão

Opção 2.

- Cada candidato gera um CSV no perfil oficial (`python -m src.infer.predict --config configs/infer_oficial.yaml --prompt oficial`). O que vai ao Kaggle é a saída do modelo, sem pós-processamento nenhum.
- Antes do envio, só a checagem que o `predict` já faz: 40 linhas, nenhuma vazia, nenhuma cortada no limite.
- **Ganha** quem passa o melhor Kaggle por **+0,03 ou mais** (cerca de 1 das ~32 perguntas). Entre −0,03 e +0,03 é **empate**, e fica o modelo mais simples. Abaixo de −0,03, o modelo sai.
- Cada envio continua com o ok do Yago, uma descrição neutra e uma linha em [`submissoes.md`](../submissoes.md).
- A `val_prova` roda no fim de cada experimento **só para o registro**: a banca dá 25 pontos para "dados e validação". Ela não decide.
- **O modelo entregue à organização é o melhor no Kaggle** (Yago, 25/12), mesmo quando a `val_prova` põe outro na frente: o melhor de lá deve se sair bem nas perguntas oficiais.

## Consequências

- O melhor modelo hoje é o EXP-005 (0,35237). Um candidato precisa de 0,38237 ou mais para tomar o lugar.
- Experimentos que só podem dar ganho pequeno não valem um envio. A trilha do MVP 7.6 escolhe técnicas com chance de ganho grande.
- Com 548 perguntas, a nota privada balança menos que a pública. Por isso, entre dois modelos empatados, fica o de explicação mais simples.
