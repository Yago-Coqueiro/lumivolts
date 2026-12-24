# EXP-011: destilação com o trecho, sobre o EXP-005

- **Data:** 2026-12-24
- **Autor:** Yago (com o Claude)
- **Status:** na fila (MVP 7.6 Etapa C; o pré-teste da Etapa A passou no portão)

## Hipótese

Com o trecho do documento na frente, o EXP-005 responde melhor do que de cabeça (o pré-teste mede quanto). Se o aluno, que só vê a pergunta, aprende a distribuição inteira do professor em cada token, e não só o token do gabarito, ele generaliza melhor para outras redações. A *prompt distillation* (Kujanpää et al., TMLR 2025) supera o SFT na injeção de conhecimento e, sem consulta, chega perto do RAG.

## O que mudou em relação ao melhor anterior (EXP-005)

- Dois adapters no mesmo Lumi: `professor` (o EXP-005, congelado, com o trecho antes da pergunta) e o aluno (o EXP-005, treinável, só com a pergunta).
- Perda = KL(professor ‖ aluno) nos tokens da resposta + 0,5 × CE do gabarito. Pergunta sem trecho conhecido entra só com a CE.
- 1 época, lr 5e-5 com aquecimento e cosseno, lote 8.
- Dados: as perguntas com outras palavras do EXP-010 + 10.000 perguntas do treino do EXP-005 (trecho pelo `chunk_id`), para não esquecer.

## Pré-teste (Etapa A, 24/12)

`scripts/eval/folga.py` com o EXP-005 (época 4) nas 300 perguntas separadas para isso (`outras_palavras_folga`), resposta gulosa no perfil oficial, com e sem o trecho do documento antes da pergunta (`prompt_trecho` de `configs/folga.yaml`).

| Medida | F1 |
| --- | --- |
| Sem o trecho (aluno) | 0,7051 |
| Com o trecho (professor) | 0,8626 |
| **Folga da destilação** (com − sem) | **+0,1575** (portão: 0,05) |

Passou no portão: com o trecho, o EXP-005 responde bem melhor, então o professor tem o que ensinar ao aluno.

## Como reproduzir

- Commit: a preencher
- Config: `configs/train/exp011_destilar.yaml`
- Comando (na VM):

```bash
AMBIENTE=kernels bash scripts/vm/py_vm.sh -m src.train.destilar --config configs/train/exp011_destilar.yaml --limit 20 --output-dir outputs/exp-011-teste
AMBIENTE=kernels TIMEOUT=7200 bash scripts/vm/py_vm.sh -m src.train.destilar --config configs/train/exp011_destilar.yaml --resume
```

## Resultado

A preencher depois do treino. Decide o Kaggle ([ADR-0009](../decisoes/0009-kaggle-decide.md)): ganha se passar o EXP-005 (0,35237) por +0,03 ou mais. A `val_prova` entra só no registro.

| Métrica | EXP-005 | Este |
| --- | --- | --- |
| Kaggle público | 0,35237 | |
| `val_prova` (só registro) | 0,6546 | |
| Tamanho médio da resposta (tokens) | 10,0 | |
| Respostas vazias · cortadas | 0 · 0 | |
| Tempo de GPU | 4 h 12 (do zero) | |

## Análise

A preencher.

## Próximo passo

A preencher.
