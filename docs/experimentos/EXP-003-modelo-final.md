# EXP-003: modelo final com todos os pares

- **Data:** 2026-12-21
- **Autor:** Felipe Sene (orquestrado pelo Claude Code)
- **Status:** rodando (CSV pronto, esperando a nota do Kaggle)

## Hipótese

A 3ª época foi a melhor nas duas validações do EXP-002. Treinar 3 épocas com todos os 4.695 pares (treino + `qa_val_vistos` + `qa_val`) põe mais fatos e mais documentos no modelo do que o EXP-001 tinha, e deve subir a nota do Kaggle.

## O que mudou em relação ao melhor anterior (EXP-001)

- Todos os pares (`qa_tudo`, 4.695) em vez de `qa_train` (4.226): os 469 da `qa_val` e os documentos deles entram no treino.
- 3 épocas em vez de 2 (escolhidas pelo EXP-002).
- Sem validação local: `data.val: null`, sem `eval_loss`.

## Como reproduzir

- Commit: `a319a4b`
- Config: `configs/train/exp003_final.yaml`
- Dados: `qa_tudo` (sha `901ad68a`)
- Comando (VM, kit de `make train-kit`):

```bash
CONFIG=configs/train/exp003_final.yaml nohup bash scripts/train/sft_vm.sh > reports/train/exp003.log 2>&1 &
python -m src.infer.predict --config configs/infer.yaml --prompt curto --adapter outputs/exp-003
```

## Resultado

| Métrica | EXP-001 | EXP-003 |
| --- | --- | --- |
| Token F1 val | 0,2408 | não mede (tudo virou treino) |
| Pares de treino · épocas | 4.226 · 2 | 4.695 · 3 |
| train_loss | 1,48 | 1,229 |
| Tempo de GPU | 1 h 45 min | 2 h 9 min (1.761 passos, 21/12 16:17–18:26) |
| CSV | 40/40, 5,6 palavras | 40/40, 5,6 palavras, 0 vazias, 0 cortadas; 35 das 40 respostas mudaram |
| Kaggle público | 0,31003 | a enviar |

`submissions/exp-003_curto.csv`: sha `a782ceea…`, adapter sha `6bab7303…`.

## Análise

Sem validação local, a única medida é o Kaggle (40 perguntas públicas, então ruidosa). Se a nota cair, o EXP-001 continua sendo a escolha segura e o EXP-002 época 3 (0,2544 na `qa_val`) é a alternativa medida.

## Próximo passo

- O Felipe envia o CSV e a nota entra aqui e em `submissoes.md`.
