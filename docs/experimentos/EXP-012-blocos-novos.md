# EXP-012: 4 blocos MLP novos (receita do EXP-005)

- **Data:** 2026-12-24
- **Autor:** Yago (com o Claude)
- **Status:** concluído: ganhou do EXP-005 no Kaggle e na `val_prova`; empata com o EXP-010 (MVP 7.6 Etapa D)

## Hipótese

O LoRA aprende menos conhecimento novo que o treino completo (*LoRA Learns Less and Forgets Less*, TMLR 2024). Blocos novos treinados por inteiro dão capacidade de posto cheio sem mexer nos 42 da base, como no LLaMA Pro (ACL 2024). Expectativa menor que a do EXP-010 e do EXP-011: dobrar o LoRA (EXP-008) não ajudou, sinal de que capacidade não é o gargalo. É o caminho de arquitetura que o regulamento sinaliza (item 1.3 e manifesto).

## O que mudou em relação ao melhor anterior (EXP-005)

- 46 blocos: os 42 da base, na mesma ordem e com os mesmos pesos (retenção 42/42), mais 4 MLPs, um logo depois de cada um de 4 MLPs da base espalhados pela profundidade (`src/model/expandir.py`).
- Cada bloco novo começa como cópia do anterior, com o `down_proj` zerado: sem treino, o modelo responde exatamente como o base (teste em `tests/test_expandir.py`).
- `up_proj` e `down_proj` dos blocos novos treinam por inteiro, em float32 (+315 M parâmetros); o resto, com o LoRA r=16 do EXP-005.
- Dados, épocas e lr iguais aos do EXP-005, partindo do Lumi base: a única diferença é a arquitetura.

## Teste pequeno (24/12)

`configs/train/exp012_blocos_teste.yaml` (o mesmo do EXP-012 com `output_dir` próprio e 1 época) com `LIMIT=50`, 7 passos: roda sem erro. Os blocos novos entraram nas posições 6, 17, 25 e 37 do modelo de 46 blocos; 331.758.080 parâmetros treináveis (4 × 78,6 M dos blocos novos inteiros + o LoRA r=16); as 263 chaves da base casaram; perda de 3,58 para 1,66 e `eval_loss` 1,573. O CSV de 3 perguntas com esse adapter vem antes do treino completo, para provar que a inferência remonta os 46 blocos pelo `expansao.json`.

## Como reproduzir

- Commit: `bb5933b` (config com lote 4 × 2); o treino retomado rodou com o código de `a925ba4`
- Config: `configs/train/exp012_blocos.yaml`
- Comando (na VM):

```bash
AMBIENTE=kernels CONFIG=configs/train/exp012_blocos.yaml RESUME=1 bash scripts/train/sft_vm.sh
```

- A pasta do adapter guarda `expansao.json`: o `predict` e o `src.eval.run` remontam os 46 blocos sozinhos. Publicar no Hugging Face exige o `fundir.py` com 46 blocos, feito só se o EXP-012 ganhar.

## Resultado

Decide o Kaggle ([ADR-0009](../decisoes/0009-kaggle-decide.md)). A régua de cada técnica é o EXP-005, de onde todas partiram: **o EXP-012 passou dele por +0,054** e ganha. Contra o EXP-010, o melhor quando o EXP-012 ficou pronto, fica 0,025 abaixo: empate, e o EXP-010 continua o melhor. A `val_prova` entra só no registro.

| Métrica | EXP-005 | EXP-010 | Este |
| --- | --- | --- | --- |
| Kaggle público | 0,35237 | **0,43175** | 0,40667 |
| `val_prova` (só registro) | 0,6546 (ANEEL 0,726 · CEMIG 0,540) | 0,6589 | **0,6898** (ANEEL 0,775 · CEMIG 0,553) |
| `val_prova` contra o EXP-005 (bootstrap por documento) | — | +0,004 [−0,006, +0,013], empate | **+0,035 [+0,003, +0,068], ganha** (ANEEL +0,049, ganha; CEMIG +0,013, empate) |
| Tamanho médio da resposta no `test.csv` (tokens) | 10,0 | 13,3 | 13,1 |
| Respostas vazias · cortadas | 0 · 0 | 0 · 0 | 0 · 0 |
| Respostas diferentes das do EXP-005 no `test.csv` | — | 13 de 40 | 29 de 40 |
| Tempo de GPU | 4 h 12 (do zero) | 1 h 20 | ~6 h (24.220 passos de ~0,85 s; 18 min refeitos depois da pausa para o EXP-011) |

Treino: 48.437 exemplos, 4 épocas, perda final 0,325. `eval_loss` por época: 0,754 · 0,713 · 0,727 · 0,798 (a época 4, a mesma do EXP-005, foi a enviada). CSV `submissions/exp-012-epoca-4_oficial.csv` (sha `fa948216`), 0,82 s por pergunta.

## Análise

- Os blocos novos ajudaram. Com os mesmos dados, épocas e lr do EXP-005, o modelo de 46 blocos ganhou dele no Kaggle (+0,054) e na `val_prova` (+0,035, com o intervalo inteiro acima de zero). É o primeiro experimento em que a régua local e o Kaggle concordam num ganho.
- A expectativa era menor, porque dobrar o LoRA (EXP-008) não mudou nada. A diferença está no tipo de capacidade: o LoRA maior continua de posto baixo, e os blocos novos treinam por inteiro (posto cheio), como diz o *LoRA Learns Less and Forgets Less*. O ganho veio quase todo da ANEEL (+0,049).
- O EXP-012 troca 29 das 40 respostas do EXP-005, bem mais que o reforço (13). Parte das trocas é só de forma ("01/01/2027" em vez de "1º de janeiro de 2027"; "(SCL)" em vez de "- SCL"), o que o Token F1 pune.
- Limite: o placar público tem ~32 perguntas, e +0,054 ainda pode ter parte de acaso. A concordância com a `val_prova` dá mais confiança do que o Kaggle sozinho.
- As duas técnicas que ganharam mexem em coisas diferentes: o reforço, no caminho até o fato; os blocos, na capacidade de guardar. Por isso a combinação é o próximo passo.

## Próximo passo

Etapa E: o reforço do EXP-010 por cima do EXP-012 (EXP-014, `configs/train/exp014_grpo_blocos.yaml`), com os blocos novos congelados e só o LoRA treinando. Publicar exige o `fundir.py` com 46 blocos e o teste de carga com o código do Lumi, só se o modelo com blocos for escolhido para a entrega.
