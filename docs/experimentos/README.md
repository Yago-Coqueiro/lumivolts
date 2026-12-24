# Experimentos

Cada experimento tem um arquivo `EXP-NNN-nome-curto.md` (copie `_template.md`) e uma linha aqui. Ordem crescente; nunca reaproveitar número. Reservados: EXP-005 (prioridade 1) e EXP-007 (textos de leitura).

| ID | Data | O que mudou | Dados | Token F1 val | Kaggle | Status |
| --- | --- | --- | --- | --- | --- | --- |
| EXP-000 | 2026-12-16 | Baseline sem treino, prompt "curto" | `qa_val` v1 (sha `d2100756`) | 0,1377 (ANEEL 0,174 · CEMIG 0,124) | 0,17510 | concluído |
| EXP-001 | 2026-12-20 | Primeiro LoRA bf16, r=16, 2 épocas | `qa_train` v1 (4.226 pares) | 0,2408 (ANEEL 0,299 · CEMIG 0,219) | **0,31003** | concluído |
| EXP-002 | 2026-12-21 | EXP-001 com 3 épocas, um adapter por época (melhor: a 3ª) | `qa_train_menos_vistos` (3.803 pares) | **0,2544** (ANEEL 0,318 · CEMIG 0,231); vistos **0,2885** | não enviado | concluído |
| EXP-003 | 2026-12-21 | Modelo final: todos os pares, 3 épocas | `qa_tudo` (4.695 pares) | não mede (tudo virou treino) | 0,29110 | concluído |
| EXP-004 | 2026-12-21 | Formato da prova: os fatos do EXP-002 com 3 redações, só a pergunta, fim duplo, 4 épocas (melhor: a 4ª) | `qa_train_prova` (12.261 perguntas de 4.107 fatos) | perfil oficial: **0,2954** nos novos (ANEEL 0,344 · CEMIG 0,277), **0,3413** nos vistos, 0,966 na memória; o EXP-002 no mesmo perfil: 0,2455 · 0,2791 · 0,416 | CSV pronto, não enviado | concluído |
| EXP-006 | 2026-12-22 | EXP-002 com 5 épocas (melhor: a 4ª). Rodou na VM como "EXP-004" (config `exp004_5ep.yaml`) | `qa_train_menos_vistos` (3.803 pares) | **0,2947** (ANEEL 0,347 · CEMIG 0,276), +0,040 [+0,019, +0,062] sobre o EXP-002; vistos 0,3029 (empate) | não enviado | concluído |
| [EXP-008](EXP-008-lora-r32.md) | 2026-12-23 | EXP-005 com LoRA r=32 em vez de r=16 | `qa_train_exp005` (48.437 perguntas de 16.641 fatos) | `val_prova` **0,6598** (ANEEL 0,729 · CEMIG 0,549), empate com o EXP-005 (0,6546): +0,005 [−0,028, +0,038]; memória 0,8789 contra 0,8607, também empate | não enviado | concluído: fica o r=16 |
