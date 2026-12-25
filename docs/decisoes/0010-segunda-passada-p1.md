# ADR-0010: segunda passada na prioridade 1 inteira

- **Data:** 2026-12-25
- **Status:** aceita pelo Yago. Substitui o recorte do núcleo e a `val_prova` v2 do [ADR-0008](0008-nucleo-da-prova.md).

## Contexto

O melhor modelo (EXP-010) tira 0,43 no Kaggle e 0,66 na `val_prova`. A prova pergunta muito fato que o nosso gerador nunca escolheu. Pela fórmula de [`03-avaliacao.md`](../03-avaliacao.md#memória-com-outras-palavras) (nota ≈ cobertura × memória + resto × 0,32), só ~1 em cada 4 perguntas do Kaggle cairia num fato do treino. É uma estimativa grosseira, mas aponta a cobertura como o maior gargalo. O topo do placar está em 0,716.

O ADR-0008 propôs uma segunda passada só no núcleo (257 trechos) e uma `val_prova` v2. Desde o [ADR-0009](0009-kaggle-decide.md), quem decide é o Kaggle, e a régua nova não faz falta. O piloto do Kauã (EXP-013, 95 trechos) mostrou que a segunda passada rende 2,6 fatos novos por trecho.

## Opções consideradas

1. **Só o núcleo (ADR-0008).** A favor: ~1 h de GPU. Contra: aposta nos tipos de documento das 40 perguntas públicas, e as 548 cobrem mais.
2. **Só a ANEEL primeiro, depois a CEMIG se subir no Kaggle.** A favor: ~2 h e uma resposta rápida. Contra: atrasa a receita completa em um ciclo.
3. **A prioridade 1 inteira de uma vez.** A favor: ~9 mil fatos novos para a receita completa. Contra: ~14 h de GPU.

## Decisão

Opção 3, por decisão do Yago (25/12).

- Dois conjuntos em `configs/fatos.yaml`: `p1-aneel-lacunas` (536 trechos) e `p1-cemig-lacunas` (2.973). Cada um tem os mesmos parâmetros da primeira passada, então os alvos são os mesmos (conferido: mesmos ids, textos e número de fatos pedidos), e os fatos já aprovados de cada trecho entram no prompt (`com_lacunas`).
- O resto do caminho não muda: filtros, conferência (releitura com F1 ≥ 0,6 e 3 votos do juiz) e montagem com o filtro de contaminação.
- As perguntas do `test.csv` não entram no prompt do gerador. Elas só servem para o filtro de contaminação, como antes.

## Consequências

- ~2 h de GPU para a ANEEL e ~12 h para a CEMIG, em jobs retomáveis.
- A `val_prova` v2 e o conjunto `nucleo` saem do plano. Os trechos do núcleo estão dentro da prioridade 1 inteira.
- Os fatos novos entram na receita completa do MVP 7.7 (SFT com blocos novos e reforço por cima).
