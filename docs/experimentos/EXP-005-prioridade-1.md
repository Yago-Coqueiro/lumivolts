# EXP-005: o EXP-004 com os fatos da prioridade 1

- **Data:** 2026-12-22
- **Autor:** Yago (execução na VM pelo Claude)
- **Status:** concluído em 23/12 (treino das 04:53 às 09:05 na VM; fila religada pelo Kauã à 01:21)

## Hipótese

O EXP-004 guarda quase todo fato que estava no treino (0,966 na `memoria_prova`), mas acerta 0,30 a 0,34 quando o fato não estava. Ou seja, o que limita é a cobertura. Somar os fatos dos documentos que a prova cobra (atos principais da ANEEL e normas da CEMIG, a prioridade 1) deve subir a nota na `val_prova`, que pergunta sobre esses documentos, sem perder nos vistos.

## O que mudou em relação ao melhor anterior (EXP-004)

- **+ fatos da prioridade 1**, gerados pelo Gemma a partir de 536 trechos da ANEEL e 2.973 da CEMIG, com 3 perguntas por fato e a mesma conferência do portão ([ADR-0006](../decisoes/0006-gerador-de-fatos.md)).
- Os fatos antigos entram como no EXP-004, sem a conferência nova, para que só a prioridade 1 mude.
- Montagem por `src/data/montar.py`: 60% das perguntas citam o documento pelo nome principal e o resto por um apelido. Sai do treino a pergunta quase igual a uma do `test.csv` (de qualquer documento) ou de uma validação (do mesmo documento).
- Régua nova: a `val_prova` (Qwen, 154 perguntas, lidas uma a uma pelo Claude; falta a conferência do time) entra como `data.val` e decide.
- Igual: LoRA bf16 r=16, α=32, lr 2e-4 cosseno, lote efetivo 8, fim duplo, só a pergunta, kernels da Mamba.

## Como reproduzir

- Commit: `eb74fc5` (código que estava na VM)
- Configs: `configs/montar/exp005.yaml` (dados) e `configs/train/exp005_p1.yaml` (treino)
- Dados: `qa_train_exp005.jsonl` (sha `bb6b5b43`, 48.437 perguntas de 16.641 fatos e 591 documentos; CEMIG com 10.496 de 12.802 fatos aprovados)
- Comando (na VM, pela fila):

```bash
python -m src.data.montar --config configs/montar/exp005.yaml
AMBIENTE=kernels CONFIG=configs/train/exp005_p1.yaml bash scripts/train/sft_vm.sh
CONFIG=configs/eval_oficial.yaml ADAPTER=outputs/exp-005/epoca-N VAL=data/processed/val_prova.jsonl bash scripts/eval/val_vm.sh
```

## Resultado

| Métrica | Anterior (EXP-004, época 4) | Este (época 4) |
| --- | --- | --- |
| Token F1 val (`val_prova`) | 0,3834 | **0,6546** (+0,2713, IC95 [+0,21, +0,33]: ganha; ANEEL +0,22, CEMIG +0,36) |
| Precisão · revocação val | — | 0,6807 · 0,6564 |
| Tamanho médio da resposta | — | 10,0 tokens, 0 cortadas no limite |
| Vistos · novos | 0,3413 · 0,2954 | 0,3939 · 0,3986 |
| Memória (`memoria_exp005`, 296) | — | 0,8607 |
| Tempo de GPU | 1 h 51 | 4 h 12 (24.220 passos) |
| Kaggle público | 0,23043 | **0,35237** (enviado duas vezes, o mesmo arquivo) |

`val_prova` por época: 0,5111 · 0,5932 · 0,6236 · 0,6546. Ainda sobe na 4ª.

## Análise

- **A cobertura era o limite.** Somar os fatos da prioridade 1 subiu a `val_prova` em 0,27 e o Kaggle em 0,12, o maior salto até aqui, e sem perder nos vistos.
- **O que sobra é memória com outras palavras.** O Kauã mediu que o EXP-005 reproduz 93,7% das respostas do próprio treino, mas tira 0,726 quando o fato estava no treino e a pergunta vem com outras palavras, e 0,533 quando o fato não estava ([03-avaliacao](../03-avaliacao.md#memória-com-outras-palavras)).
- **O LoRA maior não muda isso:** o r=32 empata ([EXP-008](EXP-008-lora-r32.md)).
- **A régua fica acima do Kaggle** (0,65 contra 0,35): a `val_prova` pergunta sobre o que o gerador escolheu, e o Kaggle não ([03-avaliacao](../03-avaliacao.md#régua--kaggle-2412)).

## Próximo passo

- Melhor modelo medido até 24/12 e base de comparação do MVP 7.5. Os textos de leitura ([EXP-007](EXP-007-textos-de-leitura.md)) empataram na régua e caíram no Kaggle; as perguntas com outras palavras (EXP-009, proposta do Kauã) esperam o ok do time.
