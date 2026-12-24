# EXP-012: 4 blocos MLP novos (receita do EXP-005)

- **Data:** 2026-12-24
- **Autor:** Yago (com o Claude)
- **Status:** planejado (MVP 7.6 Etapa D)

## Hipótese

O LoRA aprende menos conhecimento novo que o treino completo (*LoRA Learns Less and Forgets Less*, TMLR 2024). Blocos novos treinados por inteiro dão capacidade de posto cheio sem mexer nos 42 da base, como no LLaMA Pro (ACL 2024). Expectativa menor que a do EXP-010 e do EXP-011: dobrar o LoRA (EXP-008) não ajudou, sinal de que capacidade não é o gargalo. É o caminho de arquitetura que o regulamento sinaliza (item 1.3 e manifesto).

## O que mudou em relação ao melhor anterior (EXP-005)

- 46 blocos: os 42 da base, na mesma ordem e com os mesmos pesos (retenção 42/42), mais 4 MLPs, um logo depois de cada um de 4 MLPs da base espalhados pela profundidade (`src/model/expandir.py`).
- Cada bloco novo começa como cópia do anterior, com o `down_proj` zerado: sem treino, o modelo responde exatamente como o base (teste em `tests/test_expandir.py`).
- `up_proj` e `down_proj` dos blocos novos treinam por inteiro, em float32 (+315 M parâmetros); o resto, com o LoRA r=16 do EXP-005.
- Dados, épocas e lr iguais aos do EXP-005, partindo do Lumi base: a única diferença é a arquitetura.

## Como reproduzir

- Commit: a preencher
- Config: `configs/train/exp012_blocos.yaml`
- Comando (na VM):

```bash
AMBIENTE=kernels CONFIG=configs/train/exp012_blocos.yaml RESUME=1 bash scripts/train/sft_vm.sh
```

- A pasta do adapter guarda `expansao.json`: o `predict` e o `src.eval.run` remontam os 46 blocos sozinhos. Publicar no Hugging Face exige o `fundir.py` com 46 blocos, feito só se o EXP-012 ganhar.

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
