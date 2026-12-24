# EXP-005: o EXP-004 com os fatos da prioridade 1

- **Data:** 2026-12-22
- **Autor:** Yago (execução na VM pelo Claude)
- **Status:** planejado

## Hipótese

O EXP-004 guarda quase todo fato que estava no treino (0,966 na `memoria_prova`), mas acerta 0,30 a 0,34 quando o fato não estava. Ou seja, o que limita é a cobertura. Somar os fatos dos documentos que a prova cobra (atos principais da ANEEL e normas da CEMIG, a prioridade 1) deve subir a nota na `val_prova`, que pergunta sobre esses documentos, sem perder nos vistos.

## O que mudou em relação ao melhor anterior (EXP-004)

- **+ fatos da prioridade 1**, gerados pelo Gemma a partir de 536 trechos da ANEEL e 2.973 da CEMIG, com 3 perguntas por fato e a mesma conferência do portão ([ADR-0006](../decisoes/0006-gerador-de-fatos.md)).
- Os fatos antigos entram como no EXP-004, sem a conferência nova, para que só a prioridade 1 mude.
- Montagem por `src/data/montar.py`: 60% das perguntas citam o documento pelo nome principal e o resto por um apelido. Sai do treino a pergunta quase igual a uma do `test.csv` (de qualquer documento) ou de uma validação (do mesmo documento).
- Régua nova: a `val_prova` (Qwen, 154 perguntas, lidas uma a uma pelo Claude; falta a conferência do time) entra como `data.val` e decide.
- Igual: LoRA bf16 r=16, α=32, lr 2e-4 cosseno, lote efetivo 8, fim duplo, só a pergunta, kernels da Mamba.

## Como reproduzir

- Commit: COMMIT_AQUI
- Configs: `configs/montar/exp005.yaml` (dados) e `configs/train/exp005_p1.yaml` (treino)
- Dados: DADOS_AQUI
- Comando (na VM, pela fila):

```bash
python -m src.data.montar --config configs/montar/exp005.yaml
AMBIENTE=kernels CONFIG=configs/train/exp005_p1.yaml bash scripts/train/sft_vm.sh
CONFIG=configs/eval_oficial.yaml ADAPTER=outputs/exp-005/epoca-N VAL=data/processed/val_prova.jsonl bash scripts/eval/val_vm.sh
```

## Resultado

RESULTADOS_AQUI

## Análise

ANALISE_AQUI

## Próximo passo

PROXIMO_AQUI
