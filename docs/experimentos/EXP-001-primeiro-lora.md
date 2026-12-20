# EXP-001: primeiro LoRA bf16

- **Data:** 2026-12-20
- **Autor:** Felipe (execução na VM pelo Claude)
- **Status:** concluído

## Hipótese

Treinar o Lumi com os pares gerados dos documentos (MVP 4) ensina o formato curto e exato que o Token F1 premia e parte do conteúdo dos documentos, e deve passar o Lumi sem treino (0,1377 na `qa_val`).

## O que mudou em relação ao melhor anterior (EXP-000)

- LoRA bf16 (ADR-0002): r=16, alpha 32, dropout 0,05, em `q/k/v/o_proj`, `in_proj`, `up/down_proj` (sem `out_proj`: o peft 0.22 recusa no Mamba).
- 4.226 pares de treino (`qa_train` v1), 2 épocas, lr 2e-4 cosseno, lote efetivo 8, loss só na resposta.
- Mesmo prompt "curto" e mesma geração do EXP-000 (greedy, thinking desligado, 64 tokens).

## Como reproduzir

- Commit: `f6b888e`
- Config: `configs/train/lora_bf16.yaml`
- Dados: `qa_train.jsonl` / `qa_val.jsonl` v1 (`qa_val` sha `d2100756`), gerados pelo `make_qa split` de 20/12
- Comando (na VM, depois de `make train-kit` e extrair):

```bash
nohup bash scripts/train/sft_vm.sh > reports/train/sft_exp001.log 2>&1 &
ADAPTER=outputs/exp-001 bash scripts/eval/val_vm.sh
```

## Resultado

| Métrica | EXP-000 (sem treino) | EXP-001 |
| --- | --- | --- |
| Token F1 val | 0,1377 (ANEEL 0,174 · CEMIG 0,124) | **0,2408** (ANEEL 0,299 · CEMIG 0,219) |
| Precisão val | 0,1151 | 0,2589 |
| Revocação val | 0,2256 | 0,2481 |
| Tamanho médio da resposta | 14,6 tokens | 5,9 tokens (6 de 469 cortadas em 64) |
| Tempo de GPU | 1,34 s/pergunta | treino 1 h 45 min (1.058 passos, 5,9 s/passo com as avaliações); ~0,9 s/pergunta |
| Kaggle público | 0,17510 | **0,31003** (`submissions/exp-001_curto.csv`, sha `51e51b19`, 40/40, 5,6 palavras por resposta) |

## Análise

- Teste pequeno (50 pares, 20/12): 4,3 s/passo, eval_loss 1,995 → 1,949, RAM de pico 4,8 de 10 GB.
- Treino completo: train_loss 1,48; eval_loss (469 pares) 2,009 no passo 50 → 1,845 (300) → 1,747 (época 1, passo ~550) → 1,724 no fim. A queda fica lenta na 2ª época, sem subir: ainda não é overfit, mas a 2ª época rendeu pouco (1,747 → 1,724). RAM de pico 5,4 de 10 GB.
- Token F1 +75% na validação (0,1377 → 0,2408), nas duas fontes. O ganho vem de responder curto (5,9 tokens contra 14,6) e do conteúdo: a precisão mais que dobrou.
- Ressalva: os pares de treino e de validação vêm do mesmo gerador e do mesmo estilo de pergunta. A nota local mede bem o formato; o quanto disso chega às perguntas da organização só o Kaggle diz.
- Kaggle 0,17510 → 0,31003 (+77%), o mesmo ganho relativo da validação (+75%). A validação local acompanhou o placar público nos dois experimentos e pode ser a régua do MVP 6.
- Perguntas com F1 0 na CEMIG subiram de 112 para 137: o modelo responde curto e seguro, e quando erra o valor erra tudo.

## Próximo passo

- MVP 6: olhar os erros por tipo (valor de tabela, lista, data) na validação; testar 1 época contra 2 e o resto do corpus (51%).
