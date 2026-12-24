# EXP-010: reforço (GRPO) com o Token F1 como recompensa, sobre o EXP-005

- **Data:** 2026-12-24
- **Autor:** Yago (com o Claude)
- **Status:** planejado (MVP 7.6 Etapa B; roda depois do pré-teste da Etapa A)

## Hipótese

O EXP-005 guarda o fato (93,7% do treino reproduzido), mas erra quando a pergunta vem com outras palavras (0,726), e o erro típico é responder o fato do documento vizinho. O reforço mostra ao modelo as próprias respostas erradas como piores que as certas, coisa que o SFT nunca faz, e otimiza a métrica da prova na resposta gulosa. Em QA sem consulta, sem raciocínio, o GRPO deu +27% relativo em média (*Beyond Reasoning: RL Unlocks Parametric Knowledge in LLMs*, preprint de mai/2026).

## O que mudou em relação ao melhor anterior (EXP-005)

- Parte do adapter do EXP-005 (época 4) e treina o mesmo adapter (`is_trainable`), sem SFT nenhum.
- Para cada pergunta, 8 respostas sorteadas (temperatura 1). Recompensa = Token F1 contra o gabarito; vantagem = recompensa − média do grupo; resposta sem fim em 64 tokens vale 0.
- On-policy, sem KL e sem modelo de referência; lr 1e-5; 8 perguntas por atualização; 2.000 perguntas, uma por fato.
- Perguntas: as com outras palavras do `reescrever` do Kauã (`outras_palavras_treino`), fora as 300 do pré-teste e as parecidas com o `test.csv` e as validações.
- O `</s>` depois do `<|im_end|>` entra com peso fixo (`fim_ancora`), para o fim duplo do EXP-005 continuar valendo.

## Como reproduzir

- Commit: a preencher
- Config: `configs/train/exp010_grpo.yaml`; dados: `python -m src.data.outras_palavras --config configs/outras_palavras.yaml`
- Comando (na VM):

```bash
AMBIENTE=kernels bash scripts/vm/py_vm.sh -m src.train.grpo --config configs/train/exp010_grpo.yaml --limit 20 --output-dir outputs/exp-010-teste
AMBIENTE=kernels TIMEOUT=10800 bash scripts/vm/py_vm.sh -m src.train.grpo --config configs/train/exp010_grpo.yaml --resume
bash scripts/vm/py_vm.sh -m src.infer.predict --config configs/infer_oficial.yaml --prompt oficial --adapter outputs/exp-010 --out submissions/exp-010_oficial.csv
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
