# EXP-014: reforço (GRPO) por cima do EXP-012

- **Data:** 2026-12-25
- **Autor:** Yago (com o Claude)
- **Status:** concluído: descartado. Perde do EXP-010 (−0,038) e empata com o EXP-012 (MVP 7.6 Etapa E)

## Hipótese

As duas técnicas que ganharam do EXP-005 no Kaggle mexem em coisas diferentes. O reforço (EXP-010, +0,079) ensina o caminho até o fato que o modelo já guarda. Os blocos novos (EXP-012, +0,054) aumentam o que ele guarda. Somadas, devem passar o EXP-010 por +0,03 ou mais (≥ 0,46175).

O número EXP-013 está com o Kauã, então este é o EXP-014.

## O que mudou em relação ao melhor anterior (EXP-010)

- Só o ponto de partida: o adapter do EXP-012 (46 blocos, época 4) em vez do EXP-005. Perguntas, recompensa, lr e número de passos são os mesmos do EXP-010.
- Os 4 blocos novos ficam congelados, e só o LoRA treina (17,1 M parâmetros). O `expansao.json` vai junto para a pasta do adapter, e o `predict` remonta os 46 blocos sozinho.

## Teste pequeno (25/12)

`--limit 16`, 2 passos de 8 perguntas: roda sem erro. A carga achou os blocos novos (posições 6, 17, 25 e 37), com 17.054.208 parâmetros treináveis, só o LoRA. Recompensa média de 0,659 e 0,500, e melhor de 8 de 0,830 e 0,672. Cada resposta tem 11 a 12 tokens, e cada passo leva ~19 s, como no EXP-010.

## Como reproduzir

- Commit: `a509ccf`
- Config: `configs/train/exp014_grpo_blocos.yaml`
- Dados: `data/processed/outras_palavras_treino.jsonl` (o mesmo do EXP-010)
- Comando (na VM, depois do EXP-012):

```bash
AMBIENTE=kernels TIMEOUT=1800 bash scripts/vm/py_vm.sh -m src.train.grpo --config configs/train/exp014_grpo_blocos.yaml --limit 16 --output-dir outputs/exp-014-teste
AMBIENTE=kernels TIMEOUT=10800 bash scripts/vm/py_vm.sh -m src.train.grpo --config configs/train/exp014_grpo_blocos.yaml --resume
TIMEOUT=1200 bash scripts/vm/py_vm.sh -m src.infer.predict --config configs/infer_oficial.yaml --prompt oficial --adapter outputs/exp-014 --out submissions/exp-014_oficial.csv
```

## Resultado

Decide o Kaggle ([ADR-0009](../decisoes/0009-kaggle-decide.md)): para ganhar, precisava passar o EXP-010 (0,43175) por +0,03. **Ficou 0,038 abaixo dele**, o que pela regra é derrota. Contra o EXP-012, de onde partiu, é empate (−0,013). A `val_prova` entra só no registro.

| Métrica | EXP-010 | EXP-012 | Este |
| --- | --- | --- | --- |
| Kaggle público | **0,43175** | 0,40667 | 0,39329 |
| `val_prova` (só registro) | 0,6589 | 0,6898 | 0,6901 (ANEEL 0,779 · CEMIG 0,548) |
| `val_prova` contra o EXP-005 (bootstrap por documento) | +0,004, empate | +0,035, ganha | +0,036 [+0,000, +0,071], ganha |
| `val_prova` contra o EXP-010 | — | +0,031 [−0,001, +0,064], empate | +0,031 [−0,004, +0,067], empate |
| Tamanho médio da resposta no `test.csv` (tokens) | 13,3 | 13,1 | 12,7 |
| Respostas vazias · cortadas | 0 · 0 | 0 · 0 | 0 · 0 |
| Respostas diferentes no `test.csv` | 13 de 40 do EXP-005 | 29 de 40 do EXP-005 | 6 de 40 do EXP-012 |
| Tempo de GPU | 1 h 20 | ~6 h | 1 h 20 (250 passos, ~19 s cada, sobre o EXP-012) |

Recompensa média no treino, em blocos de 25 passos: 0,722 · 0,741 · 0,713 · 0,704 · 0,735 · 0,740 · 0,704 · 0,740 · 0,758 · 0,750. A melhor das 8 ficou entre 0,83 e 0,89. CSV `submissions/exp-014_oficial.csv` (sha `830ef55f`).

## Análise

- O reforço não somou nada por cima dos blocos. Mudou só 6 das 40 respostas do EXP-012 (sobre o EXP-005, tinham sido 13), e a nota ficou no mesmo lugar: 0,393 contra 0,407, menos de meia pergunta do placar.
- O EXP-012 já parte mais alto nas perguntas com outras palavras: recompensa média de ~0,73, contra ~0,61 do EXP-005 no EXP-010. Sobra menos espaço entre a resposta gulosa e a melhor das 8, e é desse espaço que o reforço vive.
- **A régua e o Kaggle discordam na ordem.** Na `val_prova`, o EXP-012 e o EXP-014 ficam ~0,031 acima do EXP-010 (empate pelo intervalo, por pouco). No Kaggle, ficam 0,025 e 0,038 abaixo. São 154 perguntas de documentos vistos contra ~32 do placar público. Pelo ADR-0009, quem decide é o Kaggle, e o EXP-010 continua o melhor.

## Próximo passo

O EXP-010 fica como melhor modelo do MVP 7.6. O modelo entregue é o melhor do Kaggle ([ADR-0009](../decisoes/0009-kaggle-decide.md)), então a discordância da `val_prova` não muda a escolha.
