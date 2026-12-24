# EXP-002: três épocas, um adapter por época

- **Data:** 2026-12-21
- **Autor:** Felipe (execução na VM pelo Claude) · registro: Felipe e Yago
- **Status:** concluído

## Hipótese

O EXP-001 errou por fato trocado, não por formato, e a loss de validação ainda caía no fim da 2ª época. Mais repetições dos mesmos pares devem fixar mais fatos dos documentos, e o ganho deve aparecer mais nos documentos vistos (`qa_val_vistos`) do que nos inéditos (`qa_val`).

## O que mudou em relação ao melhor anterior (EXP-001)

- 3 épocas em vez de 2, com o adapter salvo no fim de cada uma (`salvar_por_epoca`).
- 3.803 pares de treino em vez de 4.226: saíram os 423 da `qa_val_vistos`, a segunda régua.
- O resto é igual: LoRA bf16 r=16, lr 2e-4 cosseno, lote efetivo 8, prompt "curto", geração greedy com até 64 tokens.

## Como reproduzir

- Commit: `f3e8926`
- Config: `configs/train/exp002_3ep.yaml`
- Dados: `qa_train_menos_vistos.jsonl` (sha `166f8bc3`), `qa_val.jsonl` (sha `d2100756`) e `qa_val_vistos.jsonl` (sha `6de17d29`), do `make_qa split` de 20/12
- Comando (na VM, depois de `make train-kit` e extrair):

```bash
CONFIG=configs/train/exp002_3ep.yaml bash scripts/train/sft_vm.sh
for n in 1 2 3; do
  ADAPTER=outputs/exp-002/epoca-$n bash scripts/eval/val_vm.sh
  ADAPTER=outputs/exp-002/epoca-$n VAL=data/processed/qa_val_vistos.jsonl bash scripts/eval/val_vm.sh
done
```

- Pesos (fora do git): `outputs/exp-002/epoca-{1,2,3}` na VM, com cópia da época 3 no computador do Yago; `adapter_model.safetensors` da época 3 com sha256 `df34e3239ba8b7b4db970e1608537aa3a928c35a2380455f8e0a83488fcc51d5`.

## Resultado

Documentos inéditos (`qa_val`, 469 pares):

| Métrica | EXP-001 (2 épocas) | Época 1 | Época 2 | Época 3 |
| --- | --- | --- | --- | --- |
| Token F1 | 0,2408 | 0,2107 | 0,2405 | **0,2544** |
| ANEEL · CEMIG | 0,299 · 0,219 | 0,293 · 0,180 | 0,297 · 0,220 | 0,318 · 0,231 |
| Precisão · revocação | 0,259 · 0,248 | 0,231 · 0,216 | 0,263 · 0,245 | 0,273 · 0,266 |
| Tokens por resposta | 5,9 | 5,5 | 5,9 | 6,0 |
| Cortadas em 64 tokens | 6 | 10 | 6 | 3 |

Documentos vistos, perguntas fora do treino (`qa_val_vistos`, 423 pares):

| Métrica | Época 1 | Época 2 | Época 3 |
| --- | --- | --- | --- |
| Token F1 | 0,2274 | 0,2729 | **0,2885** |
| ANEEL · CEMIG | 0,290 · 0,171 | 0,328 · 0,223 | 0,356 · 0,228 |
| Precisão · revocação | 0,252 · 0,226 | 0,294 · 0,274 | 0,306 · 0,293 |
| Tokens por resposta | 5,1 | 5,6 | 5,6 |
| Cortadas em 64 tokens | 12 | 10 | 6 |

| Custo | Valor |
| --- | --- |
| Treino | 1.428 passos em 2 h 20 min (4,4 s por passo, fora as avaliações); o vigia de memória não precisou agir |
| Avaliação | ~0,78 s por pergunta |
| Kaggle público | não enviado |

Loss por época:

| | Época 1 | Época 2 | Época 3 |
| --- | --- | --- | --- |
| Treino (média) | 1,80 | 1,20 | 0,76 |
| Validação (fim da época) | 1,780 | 1,722 | 1,862 |

## Análise

- **Mais época ajuda, e ainda não estabilizou.** O F1 subiu nas três épocas e nas duas validações. Da 2ª para a 3ª o ganho nos documentos vistos (+0,016) é real: intervalo de 95% de +0,002 a +0,030 (bootstrap pareado, 10 mil sorteios). Nos inéditos (+0,014) ele pode ser sorte: de −0,005 a +0,032.
- **Contra o EXP-001, empate técnico na `qa_val`:** +0,014, intervalo de −0,007 a +0,035, com 10% menos pares de treino. O modelo não regrediu, mas 3 épocas sozinhas não são o salto de que precisamos.
- **A loss de validação engana.** Ela tem o mínimo no passo 800 (1,718) e sobe na 3ª época (1,862), enquanto o F1 continua melhorando. A loss pune a resposta errada dada com confiança; o F1 só olha a resposta final. O número de épocas deve ser escolhido pelo F1.
- **O teto está longe.** Mesmo em documentos vistos, só 50 de 423 respostas ficam certas (F1 ≥ 0,8) e 159 zeram.
- A `qa_val_vistos` mede "visto" por documento: 94 dos 423 pares (22%) não têm outro par do mesmo chunk no treino, então o 0,2885 subestima quanto o modelo guarda dos fatos cobertos pelo treino.
- **Mais épocas:** o treino com 5 épocas está em [`EXP-006`](EXP-006-cinco-epocas.md). A 4ª ganha da 3ª daqui nos documentos novos, e a 5ª não acrescenta nada.

## Erros por tipo (`src/eval/erros.py`)

Documentos vistos, 423 pares. À direita, como a época 3 erra (certo = F1 ≥ 0,8; longo = tem o gabarito e sobra texto; curto = acerta mas falta parte; parcial = acerta algumas palavras; errado = F1 0).

| Grupo | n | Época 1 | Época 2 | Época 3 | certo | longo | curto | parcial | errado |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| todas | 423 | 0,227 | 0,273 | 0,288 | 12% | 1% | 1% | 48% | 37% |
| valor | 196 | 0,179 | 0,226 | 0,216 | 7% | 1% | 1% | 38% | 54% |
| texto | 120 | 0,240 | 0,260 | 0,331 | 12% | 0% | 1% | 69% | 17% |
| nome | 58 | 0,250 | 0,326 | 0,321 | 19% | 3% | 5% | 29% | 43% |
| data | 24 | 0,508 | 0,601 | 0,623 | 38% | 0% | 0% | 54% | 8% |
| lista | 21 | 0,223 | 0,242 | 0,236 | 10% | 0% | 0% | 71% | 19% |
| ANEEL | 200 | 0,290 | 0,328 | 0,356 | 18% | 0% | 1% | 46% | 34% |
| CEMIG | 223 | 0,171 | 0,223 | 0,228 | 6% | 1% | 1% | 51% | 40% |

- **Valores são o pior tipo e o maior grupo** (46% dos pares), e não melhoram da 2ª para a 3ª época. O modelo aprende a forma do valor e chuta o número: "R$ 1.000.000,00" para "3.214.717,16"; "1.200,00 kW" para "1.141,00 kW"; "3,2 mm" para "2 mm".
- **Textos são o que mais ganhou com a 3ª época** (0,260 → 0,331).
- Boa parte das perguntas de valor pede uma célula de tabela ("qual é o condutor por fase para o item 5?"), difícil de decorar e improvável numa prova.
- **Limite desta régua:** a `qa_val_vistos` pergunta fatos que ficaram fora do treino. O documento foi visto, o fato não. Ela mede quanto o modelo generaliza dentro do documento, não quanto ele decorou do que treinou.

## Próximo passo

- Medir a memória direto: perguntar ao modelo as próprias perguntas do treino, iguais e reescritas.
- Medir no perfil da avaliação oficial (só a pergunta, sem o nosso prompt).
- Mais repetições por fato só cabem no prazo com o treino mais rápido: testar isso antes do próximo experimento.
