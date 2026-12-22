# EXP-002: quantas épocas guardam os fatos

- **Data:** 2026-12-21
- **Autor:** Felipe Sene (orquestrado pelo Claude Code)
- **Status:** concluído

## Hipótese

A análise de erros do EXP-001 mostrou formato certo e fato trocado. Mais épocas devem fazer o modelo guardar mais fatos dos documentos que viu, e a `qa_val_vistos` mede isso; a `qa_val` (documentos não vistos) avisa se o modelo começa a decorar e piorar no geral.

## O que mudou em relação ao melhor anterior (EXP-001)

- Treino com `qa_train_menos_vistos` (3.803 pares): os 423 pares da `qa_val_vistos` ficaram de fora.
- 3 épocas em vez de 2, com o adapter de cada época gravado (`salvar_por_epoca`).
- O resto igual: LoRA bf16 r=16, lr 2e-4, lote efetivo 8, prompt "curto", greedy, `max_new_tokens` 64.

## Como reproduzir

- Commit: `f3e8926` (código e config)
- Config: `configs/train/exp002_3ep.yaml`
- Dados: `qa_train_menos_vistos` (sha `166f8bc3`), `qa_val` v1 (sha `d2100756`), `qa_val_vistos` (sha `6de17d29`)
- Comando (VM, kit de `make train-kit`):

```bash
CONFIG=configs/train/exp002_3ep.yaml nohup bash scripts/train/sft_vm.sh > reports/train/exp002.log 2>&1 &
ADAPTER=outputs/exp-002/epoca-3 bash scripts/eval/val_vm.sh
ADAPTER=outputs/exp-002/epoca-3 VAL=data/processed/qa_val_vistos.jsonl bash scripts/eval/val_vm.sh
```

## Resultado

Token F1 por época (prompt "curto"; F1 = 0 é o número de respostas sem nenhuma palavra certa):

| Adapter | `qa_val` (469, docs não vistos) | ANEEL · CEMIG | F1 = 0 | `qa_val_vistos` (423, docs vistos) | ANEEL · CEMIG | F1 = 0 |
| --- | --- | --- | --- | --- | --- | --- |
| EXP-001 (2 épocas, 4.226 pares) | 0,2408 | 0,299 · 0,219 | 173 | não mede (treinou com eles) | | |
| Época 1 | 0,2107 | 0,293 · 0,180 | 190 | 0,2274 | 0,290 · 0,171 | 182 |
| Época 2 | 0,2405 | 0,297 · 0,220 | 173 | 0,2729 | 0,328 · 0,223 | 162 |
| **Época 3** | **0,2544** | 0,318 · 0,231 | 166 | **0,2885** | 0,356 · 0,228 | 159 |

| Métrica (época 3) | EXP-001 | EXP-002 época 3 |
| --- | --- | --- |
| Token F1 `qa_val` | 0,2408 | **0,2544** |
| Precisão `qa_val` | n/d | 0,2732 |
| Revocação `qa_val` | n/d | 0,2664 |
| Tamanho médio da resposta (tokens) | 5,9 | 6,0 |
| Tempo de GPU (treino) | 1 h 45 min | 2 h 21 min (1.428 passos) + 6 avaliações de ~6 min |
| Kaggle público | 0,31003 | não enviado |

Duas avaliações extras, de 300 pares do próprio treino (`exp-002-epoca-3_curto_diag_treino`, F1 0,4896) e dos mesmos pares com a pergunta reescrita (`..._diag_treino_reescrito`, F1 0,4489), apareceram na VM às 15:49–15:53 do dia 21. Não foram rodadas por esta sessão: os números ficam aqui só como indicação, sem config registrada.

## Análise

- **Cada época melhora as duas validações, e a 3ª é a melhor nas duas.** Não há sinal de decorar: a `qa_val` também sobe (0,211 → 0,241 → 0,254), e o F1 = 0 cai em ambas.
- **Com 10% menos pares, 3 épocas passam o EXP-001** na `qa_val` (0,2544 contra 0,2408), com ganho nas duas fontes.
- **Documentos vistos ganham pouco sobre os não vistos** (0,289 contra 0,254). O modelo guarda os fatos fraco: mesmo nas perguntas do treino, o diagnóstico acima dá só ~0,49. A curva ainda sobe da 2ª para a 3ª época, então mais épocas podem render mais.
- A `qa_val_vistos` mede "visto" por documento: 94 dos 423 pares (22%) não têm outro par do mesmo chunk no treino, então o 0,2885 subestima quanto o modelo guarda dos fatos cobertos pelo treino.
- CEMIG fica para trás nas duas validações (0,228–0,231 contra 0,318–0,356 da ANEEL).

## Próximo passo

- Etapa D: modelo final com todos os pares (treino + vistos + `qa_val`, 4.695) em 3 épocas, a melhor medida. Sem validação local possível: vai ao Kaggle pela decisão do Felipe.
- Depois: testar mais épocas (a curva não achatou) e gerar o resto do corpus (MVP 6.5).
