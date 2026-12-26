# EXP-016: reforço 2.0 (gabarito no grupo)

- **Data:** 2026-12-26
- **Autor:** Yago (com o Claude)
- **Status:** concluído: descartado. Perde do EXP-010 por 0,084 no Kaggle (MVP 7.7 Etapa C)

## Hipótese

O reforço do EXP-010 só aprende onde alguma das 8 respostas sorteadas acerta. Quando as 8 erram (o erro do "documento vizinho"), o grupo não tem sinal. Pôr a resposta certa no lugar da pior, nesses grupos, ensina também o fato que o modelo não alcança sozinho ([GRIN / Golden-GRPO, 2026](https://arxiv.org/pdf/2608.25243); [ReLIFT, ICLR 2026](https://arxiv.org/abs/2506.07527)). Para ganhar, precisa passar o EXP-010 por +0,03 (≥ 0,46175).

## O que mudou em relação ao melhor anterior (EXP-010)

- Parte do adapter do EXP-010, não do EXP-005.
- `ouro`: se a melhor das 8 respostas tem F1 abaixo de 0,5, a pior vira o gabarito + `<|im_end|>`, com recompensa 1. As vantagens são recalculadas com ela.
- `pular_cheios`: grupo com as 8 respostas certas não faz backward.
- As 4.996 perguntas com outras palavras numa passada (o EXP-010 usou 2.000). As 2.000 primeiras são as mesmas do EXP-010.

## Como reproduzir

- Commit: o da Etapa C do MVP 7.7
- Config: `configs/train/exp016_grpo_ouro.yaml`
- Dados: `data/processed/outras_palavras_treino.jsonl` (as mesmas do EXP-010)
- Comando (na VM):

```bash
AMBIENTE=kernels bash scripts/vm/py_vm.sh -m src.train.grpo --config configs/train/exp016_grpo_ouro.yaml --limit 16 --output-dir outputs/exp-016-teste
AMBIENTE=kernels TIMEOUT=14400 bash scripts/vm/py_vm.sh -m src.train.grpo --config configs/train/exp016_grpo_ouro.yaml --resume
TIMEOUT=1200 bash scripts/vm/py_vm.sh -m src.infer.predict --config configs/infer_oficial.yaml --prompt oficial --adapter outputs/exp-016 --out submissions/exp-016_oficial.csv
```

Na VM, o treino rodou com o nome provisório `exp017` (os logs da fila ficam com ele); as pastas foram renomeadas antes do envio.

## Resultado

| Métrica | EXP-005 | EXP-010 | Este |
| --- | --- | --- | --- |
| Kaggle público | 0,35237 | **0,43175** | 0,34798 |
| `val_prova` (só registro) | 0,6546 | 0,6589 (ANEEL 0,722 · CEMIG 0,557) | 0,6526 (ANEEL 0,722 · CEMIG 0,541) |
| Respostas diferentes no `test.csv` | — | 13 de 40 do EXP-005 | 24 de 40 do EXP-005 · **20 de 40** do EXP-010 |
| Respostas que param sozinhas · cortadas | 40 · 0 | 40 · 0 | 40 · 0 |
| Tamanho médio da resposta (tokens) | 12,5 | 13,3 | 14,9 |
| Grupos com o gabarito · sem sinal | — | — | 809 · 1.028 de 4.996 |
| Tempo de GPU | — | 1 h 20 | 3 h 07 |

CSV `submissions/exp-016_oficial.csv` (sha `3644eee6`), ref 60496665.

## Análise

- Decide o Kaggle ([ADR-0009](../decisoes/0009-kaggle-decide.md)): **ficou 0,084 abaixo do EXP-010** e até um pouco abaixo do EXP-005. O reforço 2.0 desfez o ganho do EXP-010.
- Mudou metade das respostas do EXP-010 (20 de 40), e as respostas ficaram mais longas (14,9 tokens, contra 13,3). Na `val_prova` quase não mexeu (−0,006, só a CEMIG caiu), então o estrago está nas perguntas que o treino não cobre.
- No treino, a recompensa média das respostas sorteadas ficou plana (0,67 no começo e no fim), e a melhor das 8 subiu pouco (0,824 → 0,851). O gabarito entrou em 16% dos grupos.
- Duas mudanças vieram juntas: o gabarito no grupo e 2,5 vezes mais perguntas. Não dá para dizer qual pesou. O gabarito é uma resposta que o modelo quase nunca daria. Empurrá-lo com recompensa 1 funciona como um SFT forte nas perguntas com outras palavras, e o modelo saiu do lugar onde o EXP-010 estava bom.

## Próximo passo

O reforço por cima do SFT da Etapa D usa a receita do EXP-010 (2.000 perguntas, sem gabarito), como no EXP-014.
