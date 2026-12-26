# Submissões no Kaggle

Limite: 5 por dia. Desde 24/12, quem decide é o Kaggle ([ADR-0009](decisoes/0009-kaggle-decide.md)): ganha quem passa o melhor por +0,03 ou mais; entre −0,03 e +0,03 é empate. Antes de enviar, veja a lista de envios na hora: o do EXP-005 saiu em dobro.

| Data | Quem | Experimento | Arquivo | Token F1 val | Kaggle público | Escolhida p/ final? |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-16 | Felipe | EXP-000 | `submissions/baseline_curto.csv` (sha 3fa9c934…) | 0,1377 (medido em 20/12) | 0,17510 (3º de 4) | não |
| 2026-12-20 | Felipe | EXP-001 | `submissions/exp-001_curto.csv` (sha 51e51b19…) | 0,2408 | 0,31003 | a decidir |
| 2026-12-21 | Claude (pedido do Felipe) | EXP-003 | `submissions/exp-003_curto.csv` (sha a782ceea…) | não mede (tudo virou treino) | 0,29110 | a decidir |
| 2026-12-22, 14:23 | Yago (Claude, pela API) | EXP-004 (época 4) | `submissions/exp-004-epoca-4_oficial.csv` (sha ecbbf232…), perfil oficial | perfil oficial: 0,2954 nos novos · 0,3413 nos vistos | 0,23043 | a decidir |
| 2026-12-23, 13:20 | Yago (Claude, pela API) e Kauã (2 envios iguais, com 7 s de diferença) | EXP-005 (época 4) | `submissions/exp-005-epoca-4_oficial.csv` (sha 0f9b0a0e…), perfil oficial | `val_prova`: 0,6546 | **0,35237** | a decidir |
| 2026-12-24, 06:42 | Yago (Claude, pela API) | EXP-007 (época 4) | `submissions/exp-007-epoca-4_oficial.csv` (sha 51863e49…), perfil oficial | `val_prova`: 0,6588 (empate com o EXP-005) | 0,29491 | não |
| 2026-12-24, 15:13 | Yago (Claude, pela API, com a autorização dele) | EXP-010 | `submissions/exp-010_oficial.csv` (sha 8cba0e59…), perfil oficial | `val_prova`: 0,6589 (empate com o EXP-005, só registro) | **0,43175** (+0,079 sobre o EXP-005: ganha, ADR-0009) | a decidir |
| 2026-12-24, 20:21 | Yago (Claude, pela API, com a autorização dele) | EXP-011 | `submissions/exp-011_oficial.csv` (sha 9430210d…), perfil oficial | `val_prova`: 0,6419 (empate com o EXP-005, só registro) | 0,35303 (empate com o EXP-005; 0,079 abaixo do EXP-010) | não |
| 2026-12-25, 02:32 | Yago (Claude, pela API, com a autorização dele) | EXP-012 (época 4) | `submissions/exp-012-epoca-4_oficial.csv` (sha fa948216…), perfil oficial | `val_prova`: 0,6898 (ganha do EXP-005 por +0,035, só registro) | 0,40667 (+0,054 sobre o EXP-005: a técnica ganha; −0,025 do EXP-010: empate) | a decidir |
| 2026-12-25, 15:02 | Yago (Claude, pela API) | EXP-014 | `submissions/exp-014_oficial.csv` (sha 830ef55f…), perfil oficial | `val_prova`: 0,6901 (empate com o EXP-010, só registro) | 0,39329 (−0,038 do EXP-010: perde; −0,013 do EXP-012: empate) | não |
| 2026-12-25, 21:02 | Yago (Claude, pela API) | EXP-015 | `submissions/exp-015_oficial.csv` (sha 9905948b…), perfil oficial; no Kaggle a descrição diz EXP-015 e o arquivo é `exp-021_oficial.csv`, ref 60466530 (o Kaggle não renomeia arquivo) | `val_prova`: 0,6600 (empate com o EXP-010, só registro) | 0,39892 (−0,033 do EXP-010: perde; +0,047 sobre o EXP-005) | não |
| 2026-12-26, 08:13 | Yago (Claude, pela API) | EXP-016 | `submissions/exp-016_oficial.csv` (sha 3644eee6…), perfil oficial; ref 60496665 | `val_prova`: 0,6526 (empate com o EXP-010, só registro) | 0,34798 (−0,084 do EXP-010: perde) | não |

O placar público usa ~32 das 40 perguntas. O EXP-007 empatou com o EXP-005 na `val_prova` e caiu 0,057 no Kaggle: em sorteios de 32 perguntas da `val_prova`, uma queda assim aparece em só 3% das vezes. Ou seja, o Kaggle pergunta coisas que as nossas réguas não cobrem ([`03-avaliacao.md`](03-avaliacao.md#régua--kaggle-2412)).
