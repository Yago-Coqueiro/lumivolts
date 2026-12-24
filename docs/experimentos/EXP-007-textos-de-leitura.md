# EXP-007: o EXP-005 com os textos de leitura da prioridade 1

- **Data:** 2026-12-24 (planejado em 22/12 como EXP-006; renumerado para seguir o PR #4, em que o EXP-006 é o treino de 5 épocas do Felipe)
- **Autor:** Yago (execução na VM pelo Claude)
- **Status:** rodando (VM, turno de 24/12 das 00:00 às 12:00, com o ok do Yago)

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
| Token F1 val (`val_prova`) | 0,6546 | |
| Precisão val | 0,6807 | |
| Revocação val | 0,6564 | |
| Tamanho médio da resposta | 10,0 tokens | |
| Vistos · novos · memória | 0,3939 · 0,3986 · 0,8607 | |
| Tempo de GPU | 4 h 12 | |
| Kaggle público | 0,35237 | |

## Análise

A preencher depois do treino.

## Próximo passo

- Se ganhar do EXP-005 na `val_prova` sem perder nos vistos, os textos de leitura entram na receita do modelo final (MVP 7.5 C) e se estendem às prioridades 2 e 3.
