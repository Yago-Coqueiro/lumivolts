# EXP-014: reforço (GRPO) por cima do EXP-012

- **Data:** 2026-12-25
- **Autor:** Yago (com o Claude)
- **Status:** rodando (MVP 7.6 Etapa E)

## Hipótese

As duas técnicas que ganharam do EXP-005 no Kaggle mexem em coisas diferentes. O reforço (EXP-010, +0,079) ensina o caminho até o fato que o modelo já guarda. Os blocos novos (EXP-012, +0,054) aumentam o que ele guarda. Somadas, devem passar o EXP-010 por +0,03 ou mais (≥ 0,46175).

O número EXP-013 está com o Kauã, então este é o EXP-014.

## O que mudou em relação ao melhor anterior (EXP-010)

- Só o ponto de partida: o adapter do EXP-012 (46 blocos, época 4) em vez do EXP-005. Perguntas, recompensa, lr e número de passos são os mesmos do EXP-010.
- Os 4 blocos novos ficam congelados, e só o LoRA treina (17,1 M parâmetros). O `expansao.json` vai junto para a pasta do adapter, e o `predict` remonta os 46 blocos sozinho.

## Teste pequeno (25/12)

`--limit 16`, 2 passos de 8 perguntas: roda sem erro. A carga achou os blocos novos (posições 6, 17, 25 e 37), com 17.054.208 parâmetros treináveis, só o LoRA. Recompensa média de 0,659 e 0,500, e melhor de 8 de 0,830 e 0,672. Cada resposta tem 11 a 12 tokens, e cada passo leva ~19 s, como no EXP-010.

## Como reproduzir

- Commit: a preencher
- Config: `configs/train/exp014_grpo_blocos.yaml`
- Dados: `data/processed/outras_palavras_treino.jsonl` (o mesmo do EXP-010)
- Comando (na VM, depois do EXP-012):

```bash
AMBIENTE=kernels TIMEOUT=1800 bash scripts/vm/py_vm.sh -m src.train.grpo --config configs/train/exp014_grpo_blocos.yaml --limit 16 --output-dir outputs/exp-014-teste
AMBIENTE=kernels TIMEOUT=10800 bash scripts/vm/py_vm.sh -m src.train.grpo --config configs/train/exp014_grpo_blocos.yaml --resume
TIMEOUT=1200 bash scripts/vm/py_vm.sh -m src.infer.predict --config configs/infer_oficial.yaml --prompt oficial --adapter outputs/exp-014 --out submissions/exp-014_oficial.csv
```

## Resultado

A preencher. Decide o Kaggle ([ADR-0009](../decisoes/0009-kaggle-decide.md)): ganha se passar o EXP-010 (0,43175) por +0,03 ou mais. A `val_prova` entra só no registro.

| Métrica | EXP-010 | EXP-012 | Este |
| --- | --- | --- | --- |
| Kaggle público | **0,43175** | 0,40667 | |
| `val_prova` (só registro) | 0,6589 | 0,6898 | |
| Tamanho médio da resposta no `test.csv` (tokens) | 13,3 | 13,1 | |
| Respostas vazias · cortadas | 0 · 0 | 0 · 0 | |
| Tempo de GPU | 1 h 20 | ~6 h | |

## Análise

A preencher.

## Próximo passo

A preencher.
