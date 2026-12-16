---
description: Cria o registro de um novo experimento a partir do template
argument-hint: <nome-curto> <hipótese>
---

Crie um novo experimento com nome e hipótese: $ARGUMENTS

1. Veja o maior número em `docs/experimentos/README.md` e use o próximo (EXP-NNN).
2. Copie `docs/experimentos/_template.md` para `docs/experimentos/EXP-NNN-<nome-curto>.md`.
3. Preencha data de hoje, hipótese, o experimento de referência (melhor Token F1 val até agora) e o que muda.
4. Se precisar de config nova, crie em `configs/train/` copiando a do experimento de referência e mudando só o necessário.
5. Adicione a linha na tabela de `docs/experimentos/README.md` com status `planejado`.
6. Mostre o comando para rodar com `--limit 50` primeiro. Não rode o treino completo sem eu confirmar.
