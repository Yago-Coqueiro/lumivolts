# Experimentos

Cada experimento tem um arquivo `EXP-NNN-nome-curto.md` (copie `_template.md`) e uma linha aqui. Ordem crescente; nunca reaproveitar número.

| ID | Data | O que mudou | Dados | Token F1 val | Kaggle | Status |
| --- | --- | --- | --- | --- | --- | --- |
| EXP-000 | 2026-12-16 | Baseline sem treino, prompt "curto" | `qa_val` v1 (sha `d2100756`) | 0,1377 (ANEEL 0,174 · CEMIG 0,124) | 0,17510 | concluído |
| EXP-001 | 2026-12-20 | Primeiro LoRA bf16, r=16, 2 épocas | `qa_train` v1 (4.226 pares) | **0,2408** (ANEEL 0,299 · CEMIG 0,219) | **0,31003** | concluído |
| EXP-002 | 2026-12-21 | 3 épocas sem os 423 pares vistos, adapter por época | `qa_train_menos_vistos` (3.803 pares) | **0,2544** na época 3 (ANEEL 0,318 · CEMIG 0,231); `qa_val_vistos` 0,2885 | — | concluído |
| EXP-003 | 2026-12-21 | Modelo final: todos os pares, 3 épocas | `qa_tudo` (4.695 pares) | não mede (tudo virou treino) | 0,29110 | concluído |
| EXP-006 | 2026-12-22 | EXP-002 com 5 épocas (rodou na VM como "EXP-004"; 004 e 005 são do Yago) | `qa_train_menos_vistos` (3.803 pares) | **0,2947** na época 4 (ANEEL 0,347 · CEMIG 0,276), +0,040 [+0,019, +0,062] sobre o EXP-002; `qa_val_vistos` 0,3029 (empate) | — | concluído |
