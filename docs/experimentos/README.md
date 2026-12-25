# Experimentos

Cada experimento tem um arquivo `EXP-NNN-nome-curto.md` (copie `_template.md`) e uma linha aqui. Ordem crescente; nunca reaproveitar número.

| ID | Data | O que mudou | Dados | Token F1 val | Kaggle | Status |
| --- | --- | --- | --- | --- | --- | --- |
| EXP-000 | 2026-12-16 | Baseline sem treino, prompt "curto" | `qa_val` v1 (sha `d2100756`) | 0,1377 (ANEEL 0,174 · CEMIG 0,124) | 0,17510 | concluído |
| EXP-001 | 2026-12-20 | Primeiro LoRA bf16, r=16, 2 épocas | `qa_train` v1 (4.226 pares) | 0,2408 (ANEEL 0,299 · CEMIG 0,219) | **0,31003** | concluído |
| EXP-002 | 2026-12-21 | EXP-001 com 3 épocas, um adapter por época (melhor: a 3ª) | `qa_train_menos_vistos` (3.803 pares) | **0,2544** (ANEEL 0,318 · CEMIG 0,231); vistos **0,2885** | não enviado | concluído |
| EXP-003 | 2026-12-21 | Modelo final: todos os pares, 3 épocas | `qa_tudo` (4.695 pares) | não mede (tudo virou treino) | 0,29110 | concluído |
| EXP-004 | 2026-12-21 | Formato da prova: os fatos do EXP-002 com 3 redações, só a pergunta, fim duplo, 4 épocas (melhor: a 4ª) | `qa_train_prova` (12.261 perguntas de 4.107 fatos) | perfil oficial: **0,2954** nos novos (ANEEL 0,344 · CEMIG 0,277), **0,3413** nos vistos, 0,966 na memória; o EXP-002 no mesmo perfil: 0,2455 · 0,2791 · 0,416 | CSV pronto, não enviado | concluído |
| [EXP-005](EXP-005-prioridade-1.md) | 2026-12-23 | EXP-004 + fatos da prioridade 1 (Gemma, 3 perguntas por fato), 4 épocas | `qa_train_exp005` (48.437 perguntas de 16.641 fatos, 591 documentos) | `val_prova` **0,6546** (ANEEL 0,726 · CEMIG 0,540), ganha do EXP-004 (+0,271 [+0,21, +0,33]); vistos 0,3939 · novos 0,3986 · memória 0,8607 | **0,35237** | concluído |
| EXP-006 | 2026-12-22 | EXP-002 com 5 épocas (melhor: a 4ª). Rodou na VM como "EXP-004" (config `exp004_5ep.yaml`) | `qa_train_menos_vistos` (3.803 pares) | **0,2947** (ANEEL 0,347 · CEMIG 0,276), +0,040 [+0,019, +0,062] sobre o EXP-002; vistos 0,3029 (empate) | não enviado | concluído |
| [EXP-007](EXP-007-textos-de-leitura.md) | 2026-12-24 | EXP-005 + textos de leitura da prioridade 1 (12.180 passagens, loss no texto), 4 épocas | `qa_train_exp005` + `leitura_p1` (sha `44e17557`) | `val_prova` 0,6588, empate com o EXP-005 (+0,004 [−0,030, +0,036]); vistos 0,3917 · novos 0,4260 (+0,027 [−0,001, +0,050], empate) · memória 0,8618 | 0,29491 | concluído (empate na régua, queda no Kaggle) |
| [EXP-008](EXP-008-lora-r32.md) | 2026-12-23 | EXP-005 com LoRA r=32 em vez de r=16 | `qa_train_exp005` (48.437 perguntas de 16.641 fatos) | `val_prova` **0,6598** (ANEEL 0,729 · CEMIG 0,549), empate com o EXP-005 (0,6546): +0,005 [−0,028, +0,038]; memória 0,8789 contra 0,8607, também empate | não enviado | concluído: fica o r=16 |
| [EXP-010](EXP-010-grpo.md) | 2026-12-24 | Reforço (GRPO) com o Token F1 como recompensa, a partir do EXP-005 | 2.000 perguntas com outras palavras (`reescrever`, uma por fato) | `val_prova` 0,6589 (ANEEL 0,722 · CEMIG 0,557), empate com o EXP-005; só registro (ADR-0009) | **0,43175** (+0,079 sobre o EXP-005) | concluído: ganhou no Kaggle, novo melhor |
| [EXP-011](EXP-011-destilacao.md) | 2026-12-24 | Destilação: o EXP-005 com o trecho ensina o EXP-005 sem o trecho | outras palavras + 10.000 do `qa_train_exp005` | `val_prova` 0,6419 (ANEEL 0,694 · CEMIG 0,557), empate com o EXP-005; só registro | 0,35303 | concluído: empate com o EXP-005, abaixo do EXP-010; descartado |
| [EXP-012](EXP-012-blocos-novos.md) | 2026-12-24 | Receita do EXP-005 com 4 blocos MLP novos (46 blocos, retenção 42/42) | `qa_train_exp005` | `val_prova` **0,6898** (ANEEL 0,775 · CEMIG 0,553), ganha do EXP-005 (+0,035 [+0,003, +0,068]); só registro | 0,40667 (+0,054 sobre o EXP-005) | concluído: a técnica ganha; empata com o EXP-010 (−0,025) |
| [EXP-014](EXP-014-grpo-blocos.md) | 2026-12-25 | Reforço do EXP-010 a partir do EXP-012 (blocos novos congelados, só o LoRA treina) | as 2.000 perguntas do EXP-010 | `val_prova` 0,6901 (ANEEL 0,779 · CEMIG 0,548), ganha do EXP-005 (+0,036), empate com o EXP-010 (+0,031); só registro | 0,39329 | concluído: perde do EXP-010 (−0,038), empata com o EXP-012; descartado |

Número reservado: EXP-009 (Kauã, perguntas com outras palavras).
