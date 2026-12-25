# EXP-011: destilação com o trecho, sobre o EXP-005

- **Data:** 2026-12-24
- **Autor:** Yago (com o Claude)
- **Status:** concluído: empate com o EXP-005 no Kaggle (0,35303) e 0,079 abaixo do EXP-010; descartado (ADR-0009)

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

- Commit: `bb5933b` (o professor lê um trecho por vez; o 1º treino, com o lote de 8 trechos de uma vez, estourou os 26 GB)
- Config: `configs/train/exp011_destilar.yaml`
- Comando (na VM):

```bash
AMBIENTE=kernels bash scripts/vm/py_vm.sh -m src.train.destilar --config configs/train/exp011_destilar.yaml --limit 20 --output-dir outputs/exp-011-teste
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True AMBIENTE=kernels TIMEOUT=14400 bash scripts/vm/py_vm.sh -m src.train.destilar --config configs/train/exp011_destilar.yaml --resume
bash scripts/vm/py_vm.sh -m src.infer.predict --config configs/infer_oficial.yaml --prompt oficial --adapter outputs/exp-011 --out submissions/exp-011_oficial.csv
```

## Resultado

Decide o Kaggle ([ADR-0009](../decisoes/0009-kaggle-decide.md)). Quando o EXP-011 ficou pronto, o melhor já era o EXP-010 (0,43175), e o EXP-011 fica 0,079 abaixo dele. Contra o EXP-005, de onde partiu, é empate (+0,0007). A `val_prova` entra só no registro.

| Métrica | EXP-005 | EXP-010 | Este |
| --- | --- | --- | --- |
| Kaggle público | 0,35237 | **0,43175** | 0,35303 |
| `val_prova` (só registro) | 0,6546 | 0,6589 | 0,6419 (ANEEL 0,694 · CEMIG 0,557); contra o EXP-005, −0,013 [−0,047, +0,019], empate |
| Tamanho médio da resposta no `test.csv` (tokens) | 10,0 | 13,3 | 14,6 |
| Respostas vazias · cortadas | 0 · 0 | 0 · 0 | 0 · 0 |
| Respostas diferentes das do EXP-005 no `test.csv` | — | 13 de 40 | 23 de 40 |
| Tempo de GPU | 4 h 12 (do zero) | 1 h 20 | ~2 h (1.875 passos de ~3,7 s; 1 h 30 perdida num estouro de memória) |

Treino: 14.996 exemplos (13.602 com trecho), 1 época. Médias por bloco de 250 passos: o KL caiu de 0,263 para 0,171, e a CE do gabarito ficou em ~0,10 o tempo todo.

## Análise

- O aluno chegou mais perto do professor (KL −35%), mas isso não virou acerto na prova. Ele trocou 23 das 40 respostas do EXP-005, mais que o reforço (13), e o saldo deu zero. Muitas das respostas novas são frases plausíveis com o fato errado ("compartimento subterrâneo que se destina à instalação de um manancial").
- O pré-teste mostrou que o professor com o trecho acerta mais (0,863 contra 0,705), mas só nas perguntas que têm trecho. Na prova não há trecho, e imitar o professor ensina a forma da resposta dele, não o fato que ele leu.
- O reforço, que só reforça respostas que o próprio modelo já dá, ganhou. A destilação, que tenta pôr no modelo a resposta de um professor que vê mais, empatou. Isso combina com o diagnóstico do MVP 7.6: o fato já está guardado, e o que falha é o caminho até ele.

## Próximo passo

Sai da fila. Não entra na combinação da Etapa E.
