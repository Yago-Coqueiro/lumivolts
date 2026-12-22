# Experimentos

Cada experimento tem um arquivo `EXP-NNN-nome-curto.md` (copie `_template.md`) e uma linha aqui. Ordem crescente; nunca reaproveitar número.

| ID | Data | O que mudou | Dados | Token F1 val | Kaggle | Status |
| --- | --- | --- | --- | --- | --- | --- |
| EXP-000 | 2026-12-16 | Baseline sem treino, prompt "curto" | `qa_val` v1 (sha `d2100756`) | 0,1377 (ANEEL 0,174 · CEMIG 0,124) | 0,17510 | concluído |
| EXP-001 | 2026-12-20 | Primeiro LoRA bf16, r=16, 2 épocas | `qa_train` v1 (4.226 pares) | 0,2408 (ANEEL 0,299 · CEMIG 0,219) | **0,31003** | concluído |
| EXP-002 | 2026-12-21 | EXP-001 com 3 épocas, um adapter por época (melhor: a 3ª) | `qa_train_menos_vistos` (3.803 pares) | **0,2544** (ANEEL 0,318 · CEMIG 0,231); vistos **0,2885** | não enviado | concluído |
| EXP-004 | 2026-12-21 | Formato da prova: os fatos do EXP-002 com 3 redações, só a pergunta, fim duplo, 4 épocas (melhor: a 4ª) | `qa_train_prova` (12.261 perguntas de 4.107 fatos) | perfil oficial: **0,2954** nos novos (ANEEL 0,344 · CEMIG 0,277), **0,3413** nos vistos, 0,966 na memória; o EXP-002 no mesmo perfil: 0,2455 · 0,2791 · 0,416 | CSV pronto, não enviado | concluído |
