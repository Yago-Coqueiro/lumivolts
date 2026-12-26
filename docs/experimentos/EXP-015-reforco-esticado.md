# EXP-015: reforço esticado (EXP-005 + 1,5 × reforço)

- **Data:** 2026-12-25
- **Autor:** Yago (com o Claude)
- **Status:** concluído: descartado. Perde do EXP-010 por 0,033 no Kaggle (MVP 7.7 Etapa A)

## Hipótese

O reforço do EXP-010 fez uma passada só, com a recompensa média ainda plana (0,58 a 0,62), então parou antes do ótimo. Andar 1,5 vez na mesma direção, EXP-005 + 1,5 × (EXP-010 − EXP-005), deve render mais sem treino ([ExPO, ICML 2024](https://arxiv.org/abs/2404.16792): extrapolar melhora modelos que não saturaram, com α = 0,5). Para ganhar, precisa passar o EXP-010 por +0,03 (≥ 0,46175).

## O que mudou em relação ao melhor anterior (EXP-010)

- Nenhum treino. `src/model/somar.py` monta o adapter: o EXP-005 com coeficiente 1, o EXP-010 com 1,5 e o EXP-005 de novo com −1,5 (posto 48, alpha 48). Em ΔW, é EXP-010 + 0,5 × (EXP-010 − EXP-005).

## Como reproduzir

- Commit: o da Etapa A do MVP 7.7
- Adapters: `outputs/exp-005/epoca-4` (sha `ebbd239c`), `outputs/exp-010` (`94b5144a`)
- Comando (na VM):

```bash
python -m src.model.somar --alvo outputs/exp-005/epoca-4 --delta outputs/exp-010 outputs/exp-005/epoca-4 1.5 --out outputs/exp-015
TIMEOUT=1200 bash scripts/vm/py_vm.sh -m src.infer.predict --config configs/infer_oficial.yaml --prompt oficial --adapter outputs/exp-015 --out submissions/exp-015_oficial.csv
```

## Resultado

| Métrica | EXP-005 | EXP-010 | Este |
| --- | --- | --- | --- |
| Kaggle público | 0,35237 | **0,43175** | 0,39892 |
| `val_prova` (só registro) | 0,6546 (ANEEL 0,726 · CEMIG 0,540) | 0,6589 (ANEEL 0,722 · CEMIG 0,557) | 0,6600 (ANEEL 0,723 · CEMIG 0,558) |
| Respostas diferentes no `test.csv` | — | 13 de 40 do EXP-005 | 15 de 40 do EXP-005 · 8 de 40 do EXP-010 |
| Respostas que param sozinhas · cortadas | 40 · 0 | 40 · 0 | 40 · 0 |
| Tamanho médio da resposta (tokens) | 12,5 | 13,3 | 14,4 |
| Tempo de GPU | — | 1 h 20 | ~1 min (só o CSV) |

CSV `submissions/exp-015_oficial.csv` (sha `9905948b`). No Kaggle, o envio de 25/12 às 21:02 tem a descrição "EXP-015" e o nome de arquivo antigo, `exp-021_oficial.csv` (ref 60466530), que o Kaggle não deixa trocar.

## Análise

- Decide o Kaggle ([ADR-0009](../decisoes/0009-kaggle-decide.md)): para ganhar, precisava de 0,46175. **Ficou 0,033 abaixo do EXP-010**, o que pela regra é derrota. Ainda fica +0,047 acima do EXP-005.
- Esticar o reforço passou do ponto: das 8 respostas que mudaram em relação ao EXP-010, o saldo foi de ~1 pergunta perdida no placar público. As respostas ficaram um pouco mais longas (14,4 tokens, contra 13,3).
- A recompensa plana no treino do EXP-010 não queria dizer espaço sobrando nessa direção. O que sobra para o reforço está nas perguntas em que as 8 respostas erram, e é isso que o reforço 2.0 (EXP-016) ataca, com o gabarito no grupo.

## O outro candidato da Etapa A: transplante para o EXP-012 (não foi ao Kaggle)

O reforço mudou os pesos de um jeito quase ortogonal ao SFT ([PaST, ACL 2026](https://arxiv.org/abs/2601.11258)), então o delta (EXP-010 − EXP-005) poderia ser somado ao EXP-012 (blocos novos) sem treino e juntar os dois ganhos. Como não foi enviado, não tem número próprio (a numeração segue o Kaggle).

- **Montagem:** `python -m src.model.somar --alvo outputs/exp-012/epoca-4 --delta outputs/exp-010 outputs/exp-005/epoca-4 1 --out outputs/exp-015-transplante`. As camadas do EXP-010 e do EXP-005 (42 blocos) são renumeradas para o modelo de 46 blocos, e os 4 blocos novos e o `expansao.json` vêm do EXP-012. Adapters: EXP-012 sha `ba5b2a6a`, EXP-010 `94b5144a`, EXP-005 `ebbd239c`.
- **Resultado:** o CSV saiu **idêntico ao do EXP-012**, resposta por resposta (sha `fa948216`, `submissions/exp-015-transplante_oficial.csv`), então a nota seria a mesma (0,40667) e o envio foi poupado. `val_prova` 0,6873 (ANEEL 0,781 · CEMIG 0,536), contra 0,6898 do EXP-012.
- **A soma está certa:** na VM, o ΔW somado bate com ΔW(EXP-012) + ΔW(EXP-010) − ΔW(EXP-005) nos 71 módulos, com erro máximo de 9e-8, e `tests/test_somar.py` confere os logits no modelo mini, com e sem blocos novos.
- **Por que não mudou nada:** o delta do reforço é pequeno (norma 2,29, contra 170 do LoRA do EXP-012, ~1,3%). No EXP-005 ele virou 13 das 40 respostas; no EXP-012, nenhuma. Bate com o EXP-014, em que o reforço treinado de novo sobre o EXP-012 também mexeu pouco.

## Próximo passo

O EXP-010 continua o melhor. A Etapa A fecha sem vencedor, e o reforço 2.0 parte do EXP-010.
