# ADR-0005: portão do piloto de pares baixa de 85% para 80%

- **Data:** 2026-12-18
- **Status:** aceita (decisão do Felipe, 18/12)

## Contexto

O MVP 4 só passava para a geração em escala (Etapa D) com **≥ 85% dos pares corretos e úteis** na conferência do revisor, em 50 chunks fixos. Foram feitas as 3 rodadas previstas, sempre com o Qwen3-8B como gerador (ADR-0004):

| Rodada | O que mudou | Depois dos filtros | Com ida e volta (F1 ≥ 0,6) |
| --- | --- | --- | --- |
| 1 | prompt v1 | 87/131 (66,4%) | — |
| 2 | prompt v2, contexto de tabela, filtros novos | 77/111 (69,4%) | 50/66 (75,8%) |
| 3 | prompt v3, cabeçalho de tabela fundido | 83/114 (72,8%) | **56/70 (80,0%)**: ANEEL 76%, CEMIG 88% |

Detalhes em `reports/qa/piloto_rodadas.md` (fora do git) e em `docs/02-dados.md`.

## Opções consideradas

1. **Manter 85% e testar um juiz Qwen.** O próprio gerador confere cada par com os critérios do revisor, e ficam só os pares aprovados. A favor: pode passar do portão sem custo; dá para medir nos 114 pares da rodada 3 em ~10 min de GPU. Contra: mais uma etapa, e o resultado é incerto.
2. **Baixar o portão para 80% e seguir com o gerador da rodada 3.** A favor: libera a Etapa D já e usa o que foi medido. Contra: cerca de 1 em cada 5 pares de treino tem erro.
3. **Templates para tabelas e o Qwen só para texto.** Contra: ~meio dia de trabalho para ~7 dos erros.
4. **Modelo maior por API.** Contra: tem custo; fora sem autorização.

## Decisão

Opção 2. O portão passa a **≥ 80% corretos e úteis com a ida e volta ligada**. O gerador da rodada 3 (prompt v3, filtros, ida e volta com F1 ≥ 0,6) mediu 80,0% e vai para a escala sem mudanças.

## Consequências

- A Etapa D gera os pares do corpus todo com `configs/qa.yaml` da rodada 3. Os pares de treino são os que passam na ida e volta (`qa_<gerador>_conferido.jsonl`).
- Os ~20% de pares com erro entram no treino. Por isso a `qa_val` pede atenção: um F1 local baixo pode ser em parte gabarito errado. A Etapa E registra isso ao lado do resultado.
- O juiz Qwen (opção 1) continua como melhoria possível, se o EXP-001 mostrar que o ruído pesa.
