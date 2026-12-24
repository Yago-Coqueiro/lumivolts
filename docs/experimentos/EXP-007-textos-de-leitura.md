# EXP-007: o EXP-005 com os textos de leitura da prioridade 1

- **Data:** 2026-12-24 (planejado em 22/12 como EXP-006; renumerado para seguir o PR #4, em que o EXP-006 é o treino de 5 épocas do Felipe)
- **Autor:** Yago (execução na VM pelo Claude)
- **Status:** concluído em 24/12 às 06:09: empate com o EXP-005 (treino de 23:04 às 05:22 na VM, com o ok do Yago)

## Hipótese

O EXP-005 decorou 93,7% das 48.437 perguntas do próprio treino, e o adaptador maior (EXP-008, r=32) empatou com ele na `val_prova` (+0,005, IC95 [−0,028, +0,038]). Ou seja, o que falta não é capacidade. A distância entre a `val_prova` (0,6546) e o placar público do Kaggle (0,35237) indica perguntas sobre conteúdo que ficou sem pergunta no treino, ou escritas de outro jeito. Os fatos da prioridade 1 cobrem só o que o gerador escolheu perguntar. Os textos de leitura cobrem o documento inteiro, com o nome do documento no começo de cada passagem. Ler os 185 documentos deve ensinar também o que ficou sem pergunta e ligar cada conteúdo ao seu documento. Esperamos subir na `val_prova` sem perder nos vistos, nos novos e na memória.

## O que mudou em relação ao melhor anterior (EXP-005)

O melhor medido é o EXP-005 (0,6546 na `val_prova`; o EXP-008 empata com ele). Só uma coisa muda entre os dois.

- **+ textos de leitura da prioridade 1:** 12.180 passagens de 185 documentos (`src/data/leitura.py`; ANEEL 3.607, CEMIG 8.573). Cada passagem é texto corrido, sem chat, com o nome do documento no cabeçalho, loss só no texto e fim em `</s>`.
- **Tamanho:** 1,6 M de tokens por época (131 por passagem, contra 70 por pergunta; amostra de 2.000 com o tokenizer do Lumi; a maior tem 337). São ~6.100 passos a mais nas 4 épocas, cerca de 2 h a mais de GPU que o EXP-005.
- **Igual ao EXP-005:**
  - as mesmas perguntas (`qa_train_exp005.jsonl`);
  - LoRA bf16 r=16, α=32;
  - lr 2e-4 cosseno, lote efetivo 8 e 4 épocas;
  - fim duplo, só a pergunta, kernels da Mamba;
  - as mesmas réguas: `val_prova`, vistos, novos e memória.

## Como reproduzir

- Commit: código igual ao `eb74fc5`; só a config é nova.
- Config: `configs/train/exp007_leitura.yaml` (a do EXP-005 com a leitura somada a `data.train` e `output_dir` próprio)
- Dados: `qa_train_exp005.jsonl` (saída do `montar-exp005`) + `leitura_p1.jsonl` (sha `44e17557`)
- Comando (na VM, pela fila):

```bash
# teste pequeno: 50 perguntas + 50 passagens, pasta de saída própria
AMBIENTE=kernels; source scripts/vm/escolher_python.sh
HF_HUB_OFFLINE=1 "$PY" scripts/vm/vmlib.py watch --timeout 900 -- "$PY" -m src.train.sft \
  --config configs/train/exp007_leitura.yaml --limit 50 --output-dir outputs/exp-007-limit50
# treino completo e a régua de cada época
AMBIENTE=kernels CONFIG=configs/train/exp007_leitura.yaml RESUME=1 TIMEOUT=36000 bash scripts/train/sft_vm.sh
CONFIG=configs/eval_oficial.yaml ADAPTER=outputs/exp-007/epoca-N VAL=data/processed/val_prova.jsonl bash scripts/eval/val_vm.sh
```

Teste em CPU (22/12, modelo mini, `--limit 8` por arquivo): 16 exemplos de treino (8 perguntas e 8 passagens), 0 descartados, 8 passos, um adapter por época.

## Resultado

| Métrica | Anterior (EXP-005, época 4) | Este |
| --- | --- | --- |
| Token F1 val (`val_prova`) | 0,6546 | **0,6588** (+0,004, IC95 [−0,030, +0,036]: empate) |
| Precisão val | 0,6807 | 0,6881 |
| Revocação val | 0,6564 | 0,6569 |
| Tamanho médio da resposta | 10,0 tokens | 10,1 tokens |
| Vistos · novos · memória | 0,3939 · 0,3986 · 0,8607 | 0,3917 · **0,4260** · 0,8618 |
| Tempo de GPU | 4 h 12 | 6 h 18 |
| Kaggle público | 0,35237 | 0,29491 (ref 60387974, 24/12) |

## Análise

- **`val_prova` por época:** e1 0,5349 · e2 0,6003 · e3 0,6376 · e4 0,6588. O EXP-005 teve 0,5111 · 0,5932 · 0,6236 · 0,6546: o EXP-007 fica um pouco acima em todas as épocas, mas na época 4 a diferença (+0,004) é empate (ANEEL +0,007, CEMIG +0,000).
- **Novos** (perguntas sobre fatos que ficaram fora do treino, 469): +0,027, IC95 [−0,001, +0,050]. É empate pela nossa regra, mas o intervalo quase não encosta no zero (ANEEL +0,030, CEMIG +0,026). Era exatamente o efeito esperado da leitura: conteúdo sem pergunta no treino.
- **Vistos** (−0,002, IC95 [−0,023, +0,019]) e **memória** (0,8618 contra 0,8607) ficaram iguais: a leitura não atrapalhou o que o EXP-005 já sabia.
- **Custo:** 2 h a mais de GPU (378 min contra 252), como previsto.
- **CSV do Kaggle:** 40 linhas, ids iguais aos do `test.csv`, 0 vazias, 40 pararam sozinhas, 0 cortadas; 27 das 40 respostas diferem das do EXP-005; média de 6,6 palavras (máx. 23).
- **Leitura:** a hipótese não se confirmou na `val_prova`, a régua principal. O sinal favorável aparece só nos novos, e por pouco. No Kaggle deu 0,29491, 0,057 abaixo do EXP-005. Isso **não** se explica só pelo ruído: em 20.000 sorteios de 32 perguntas da `val_prova` (o tamanho do placar público), o EXP-007 fica 0,057 ou mais abaixo do EXP-005 em só 3,0% das vezes (1,8% nos novos); com 40 perguntas, 1,6%. Ou seja, as perguntas do Kaggle diferem das nossas réguas de um jeito que importa para esta mudança. As respostas do EXP-007 no Kaggle ficaram um pouco mais longas (13,4 tokens contra 12,5; máx. 23 palavras contra 16), um indício, não uma prova, de que a leitura puxou o estilo do documento.

Comparações em `reports/comparar/exp007_vs_exp005_{val_prova,qa_val_prova,qa_val_vistos_prova}.md` (na VM).

## Próximo passo

- Pela regra combinada (só entra o que ganha na `val_prova`), a leitura **não entra sozinha** na receita final. Com a queda no Kaggle, a sugestão é deixá-la de fora do modelo final (MVP 7.5 C); a decisão é do time.
- A distância entre a régua e o Kaggle pede uma régua mais parecida com a prova antes dos próximos experimentos de receita ([03-avaliacao](../03-avaliacao.md#régua--kaggle-2412)).
