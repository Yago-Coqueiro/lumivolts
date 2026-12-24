# EXP-010: reforço (GRPO) com o Token F1 como recompensa, sobre o EXP-005

- **Data:** 2026-12-24
- **Autor:** Yago (com o Claude)
- **Status:** concluído: ganhou no Kaggle (0,43175 contra 0,35237 do EXP-005), novo melhor

## Hipótese

O EXP-005 guarda o fato (93,7% do treino reproduzido), mas erra quando a pergunta vem com outras palavras (0,726), e o erro típico é responder o fato do documento vizinho. O reforço mostra ao modelo as próprias respostas erradas como piores que as certas, coisa que o SFT nunca faz, e otimiza a métrica da prova na resposta gulosa. Em QA sem consulta, sem raciocínio, o GRPO deu +27% relativo em média (*Beyond Reasoning: RL Unlocks Parametric Knowledge in LLMs*, preprint de mai/2026).

## O que mudou em relação ao melhor anterior (EXP-005)

- Parte do adapter do EXP-005 (época 4) e treina o mesmo adapter (`is_trainable`), sem SFT nenhum.
- Para cada pergunta, 8 respostas sorteadas (temperatura 1). Recompensa = Token F1 contra o gabarito; vantagem = recompensa − média do grupo; resposta sem fim em 64 tokens vale 0.
- On-policy, sem KL e sem modelo de referência; lr 1e-5; 8 perguntas por atualização; 2.000 perguntas, uma por fato.
- Perguntas: as com outras palavras do `reescrever` do Kauã, com o ok dele ao Yago em 24/12. Cópia só de leitura de `~/lumi-joel/data/interim/reescrever/gemma.jsonl` (sha `3e9ff8df`, 3.070 fatos, 5.538 perguntas). O `src.data.outras_palavras` tirou 2 parecidas com as validações (0 com o `test.csv`) e separou 300 fatos para o pré-teste (`outras_palavras_folga`, sha `f627336c`). Ficaram 4.996 perguntas de 2.770 fatos para o treino (`outras_palavras_treino`, sha `1f2e9d77`; ANEEL 1.041, CEMIG 3.955).
- O `</s>` depois do `<|im_end|>` entra com peso fixo (`fim_ancora`), para o fim duplo do EXP-005 continuar valendo.

## Pré-teste (Etapa A, 24/12)

`scripts/eval/folga.py` com o EXP-005 (época 4) nas 300 perguntas separadas para isso (`outras_palavras_folga`, uma por fato, fatos fora do treino do reforço). Perfil oficial; 8 respostas sorteadas a T=1 com até 64 tokens; 27 min de GPU.

| Medida | F1 |
| --- | --- |
| Resposta gulosa (a que vai para a prova) | 0,7051 |
| Média das 8 sorteadas | 0,6326 |
| Melhor das 8 sorteadas | 0,8129 |
| **Folga do reforço** (melhor − gulosa) | **+0,1078** (portão: 0,05) |
| Perguntas que a gulosa erra (F1 < 0,5) e alguma sorteada acerta (F1 ≥ 0,8) | 24 de 300 |
| Respostas cortadas | 0 |

Passou no portão: o modelo já acerta em alguma tentativa parte do que erra na gulosa, e é isso que o reforço tenta trazer para a primeira resposta. Teste pequeno na VM (`--limit 16`, 2 passos): roda sem erro, respostas de 9,7 e 13,3 tokens em média, todas param no fim; ~16 s por passo de 8 perguntas, então os 250 passos levam ~70 min.

## Como reproduzir

- Commit: `d4d1536` (código); dados e config iguais aos de `def95d7`
- Config: `configs/train/exp010_grpo.yaml`; dados: `python -m src.data.outras_palavras --config configs/outras_palavras.yaml`
- Comando (na VM):

```bash
AMBIENTE=kernels bash scripts/vm/py_vm.sh -m src.train.grpo --config configs/train/exp010_grpo.yaml --limit 20 --output-dir outputs/exp-010-teste
AMBIENTE=kernels TIMEOUT=10800 bash scripts/vm/py_vm.sh -m src.train.grpo --config configs/train/exp010_grpo.yaml --resume
bash scripts/vm/py_vm.sh -m src.infer.predict --config configs/infer_oficial.yaml --prompt oficial --adapter outputs/exp-010 --out submissions/exp-010_oficial.csv
```

## Resultado

Decide o Kaggle ([ADR-0009](../decisoes/0009-kaggle-decide.md)): ganha se passar o EXP-005 (0,35237) por +0,03 ou mais. **Passou por +0,079.** A `val_prova` entra só no registro.

| Métrica | EXP-005 | Este |
| --- | --- | --- |
| Kaggle público | 0,35237 | **0,43175** |
| `val_prova` (só registro) | 0,6546 (ANEEL 0,726 · CEMIG 0,540) | 0,6589 (ANEEL 0,722 · CEMIG 0,557), empate |
| Tamanho médio da resposta no `test.csv` (tokens) | 10,0 | 13,3 |
| Respostas vazias · cortadas | 0 · 0 | 0 · 0 |
| Respostas diferentes das do EXP-005 no `test.csv` | — | 13 de 40 |
| Tempo de GPU | 4 h 12 (do zero) | 1 h 20 (250 passos, ~19 s cada, sobre o EXP-005) |

Recompensa média no treino (respostas sorteadas a T=1, perguntas novas a cada passo), em blocos de 25 passos: 0,618 · 0,605 · 0,614 · 0,606 · 0,600 · 0,621 · 0,584 · 0,557 · 0,616 · 0,588. A melhor das 8 ficou entre 0,76 e 0,82 o tempo todo.

## Análise

- O reforço ganhou do EXP-005 no Kaggle por +0,079, ou ~2,5 das ~32 perguntas do placar público. É o maior salto desde o EXP-005, com 1 h 20 de GPU e sem dado novo, só com as perguntas em outras palavras.
- A recompensa média das respostas sorteadas não subiu no treino. O que mudou foi a resposta gulosa: 13 das 40 respostas do `test.csv` são outras. Isso combina com o que o reforço faz neste caso: concentra a probabilidade na resposta que já aparecia entre as sorteadas, em vez de ensinar fato novo (o *pass@k → pass@1* do artigo).
- Limite: 32 perguntas são poucas, e um ganho de +0,079 ainda pode ter parte de acaso. Por isso a regra pede +0,03 e só conta ganhos grandes. Na `val_prova`, o EXP-010 empata com o EXP-005 (0,6589 contra 0,6546). É mais um caso em que a régua e o Kaggle discordam, como no EXP-007, agora na direção contrária. Isso reforça o ADR-0009.

## Próximo passo

O EXP-010 vira a base da Etapa E. Se o EXP-011 ou o EXP-012 também ganharem, o próximo passo é o reforço por cima do vencedor.
