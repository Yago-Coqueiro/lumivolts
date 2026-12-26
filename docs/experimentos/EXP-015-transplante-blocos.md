# EXP-015: transplante do reforço para o EXP-012

- **Data:** 2026-12-25
- **Autor:** Yago (com o Claude)
- **Status:** concluído: descartado sem envio. O CSV saiu igual ao do EXP-012, resposta por resposta (MVP 7.7 Etapa A)

## Hipótese

O que o reforço mudou nos pesos (EXP-010 − EXP-005) é quase ortogonal ao que o SFT mudou ([PaST, ACL 2026](https://arxiv.org/abs/2601.11258)). Então pode ser somado a outro modelo de SFT sem treinar de novo. Somado ao EXP-012 (blocos novos), deve juntar os dois ganhos (+0,079 e +0,054 sobre o EXP-005) e passar o EXP-010 por +0,03 ou mais (≥ 0,46175). É o mesmo objetivo do EXP-014, por outro caminho: lá o reforço treinou de novo sobre o EXP-012 e mudou pouco.

## O que mudou em relação ao melhor anterior (EXP-010)

- Nenhum treino. `src/model/somar.py` monta um adapter = EXP-012 + 1 × (EXP-010 − EXP-005).
- A soma é exata: os fatores A dos 3 adapters ficam empilhados e os B lado a lado, com alpha/r e o coeficiente dentro do B (posto 16 + 16 + 16 = 48, alpha 48).
- As camadas do EXP-010 e do EXP-005 (42 blocos) são renumeradas para as posições do modelo de 46 blocos. Os 4 blocos novos e o `expansao.json` vêm do EXP-012.

## Como reproduzir

- Commit: o da Etapa A do MVP 7.7
- Adapters: `outputs/exp-012/epoca-4` (sha `ba5b2a6a`), `outputs/exp-010` (`94b5144a`), `outputs/exp-005/epoca-4` (`ebbd239c`)
- Comando (na VM; a soma leva 3 s, sem GPU):

```bash
python -m src.model.somar --alvo outputs/exp-012/epoca-4 --delta outputs/exp-010 outputs/exp-005/epoca-4 1 --out outputs/exp-015
TIMEOUT=1200 bash scripts/vm/py_vm.sh -m src.infer.predict --config configs/infer_oficial.yaml --prompt oficial --adapter outputs/exp-015 --out submissions/exp-015_oficial.csv
```

## Resultado

| Métrica | EXP-012 | EXP-010 | Este |
| --- | --- | --- | --- |
| Kaggle público | 0,40667 | **0,43175** | não enviado: o CSV é idêntico ao do EXP-012 (sha `fa948216`), então a nota seria 0,40667 |
| `val_prova` (só registro) | 0,6898 (ANEEL 0,775 · CEMIG 0,553) | 0,6589 (ANEEL 0,722 · CEMIG 0,557) | 0,6873 (ANEEL 0,781 · CEMIG 0,536) |
| Respostas diferentes no `test.csv` | — | 28 de 40 do EXP-012 | **0 de 40** do EXP-012 · 28 de 40 do EXP-010 |
| Respostas que param sozinhas · cortadas | 40 · 0 | 40 · 0 | 40 · 0 |
| Tamanho médio da resposta (tokens) | 13,1 | 13,3 | 13,1 |
| Tempo de GPU | ~6 h | 1 h 20 | ~1 min (só o CSV) |

## Análise

- **A soma está certa.** Conferido na VM, módulo a módulo: o ΔW do adapter somado bate com ΔW(EXP-012) + ΔW(EXP-010) − ΔW(EXP-005) nos 71 módulos, com erro máximo de 9e-8. Os 71 módulos do delta caem em módulos do EXP-012 depois da renumeração. O teste ponta a ponta no modelo mini (`tests/test_somar.py`) confere os logits com e sem blocos novos.
- **O delta do reforço é pequeno.** A norma dele é 2,29, contra 170 do LoRA do EXP-012 (~1,3%). No EXP-005 ele virou 13 das 40 respostas. No EXP-012 não virou nenhuma: as respostas gulosas do EXP-012 têm margem maior nesses tokens.
- Bate com o EXP-014: o reforço treinado de novo sobre o EXP-012 também mexeu pouco (6 de 40) e não subiu a nota. O reforço do EXP-010 corrigiu coisas do EXP-005 que o EXP-012 já não tinha.
- O envio foi poupado: o Kaggle daria a mesma nota do EXP-012.

## Próximo passo

O transplante sobre outro SFT só vale quando muda respostas. O EXP-016 (reforço esticado sobre o EXP-005) muda 8 das 40 do EXP-010 e vai ao Kaggle.
