---
description: Gera e valida o CSV de submissão para o Kaggle
argument-hint: <EXP-NNN>
---

Prepare a submissão do experimento $ARGUMENTS.

1. Confirme em `docs/experimentos/` que ele melhorou a validação local em relação à melhor submissão anterior (`docs/submissoes.md`). Se não melhorou, avise e pare.
2. Rode a inferência em `test.csv` com `configs/infer.yaml` e salve em `submissions/<exp>.csv`.
3. Valide o arquivo: colunas `id,answer`, todos os IDs do `test.csv`, sem duplicados, sem respostas vazias.
4. Mostre o tamanho médio das respostas e 5 exemplos.
5. Adicione a linha em `docs/submissoes.md` (sem a nota do Kaggle; eu preencho depois de enviar).
6. Não envie para o Kaggle: o envio é feito por uma pessoa do time.
