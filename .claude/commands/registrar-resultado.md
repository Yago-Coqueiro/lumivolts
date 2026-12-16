---
description: Registra o resultado de um experimento depois do treino e da avaliação
argument-hint: <EXP-NNN>
---

Registre o resultado do experimento $ARGUMENTS.

1. Leia as métricas em `outputs/<exp>/` (Token F1, precisão, revocação, tamanho médio da resposta, tempo de GPU).
2. Preencha a seção Resultado do arquivo do experimento, comparando com o experimento de referência.
3. Pegue 5 exemplos de erro da validação (piores F1) e resuma o padrão na seção Análise.
4. Sugira o próximo passo em uma ou duas linhas.
5. Atualize a linha em `docs/experimentos/README.md` (Token F1 val e status `concluído`).
6. Se o comportamento do pipeline mudou, atualize o doc correspondente em `docs/`.
