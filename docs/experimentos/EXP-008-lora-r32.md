# EXP-008: o EXP-005 com LoRA r=32

- **Data:** 2026-12-23
- **Autor:** KauaSandes
- **Status:** concluído: empate com o EXP-005; o r=16 continua na receita

## Hipótese

Com 4 vezes mais fatos, a memória com redação quase igual à do treino caiu de 0,966 (EXP-004) para 0,861 (EXP-005). Se faltasse capacidade ao LoRA r=16, dobrar o rank faria o modelo guardar mais fatos e subir na `val_prova`.

## O que mudou em relação ao melhor anterior (EXP-005)

- **LoRA r=32, α=64**, em vez de r=16, α=32 (α/r continua 2): 34,1 M de parâmetros treináveis em vez de 17,1 M.
- Igual: `qa_train_exp005` (48.437 perguntas de 16.641 fatos), lr 2e-4 cosseno, lote efetivo 8, 4 épocas, fim duplo, só a pergunta, kernels da Mamba.

## Como reproduzir

- Commit: `187f1ef`
- Config: `configs/train/exp008_r32.yaml` (sha `b935b436`)
- Dados: `qa_train_exp005.jsonl` (sha `bb6b5b43`), `val_prova.jsonl` (sha `8c44d615`), `memoria_exp005.jsonl` (sha `9d98cb64`)
- Comando (na VM, pela fila, em `~/lumi-joel`):

```bash
AMBIENTE=kernels CONFIG=configs/train/exp008_r32.yaml RESUME=1 bash scripts/train/sft_vm.sh
for V in val_prova memoria_exp005; do
  CONFIG=configs/eval_oficial.yaml ADAPTER=outputs/exp-008/epoca-4 VAL=data/processed/$V.jsonl bash scripts/eval/val_vm.sh
done
# sem GPU: a diferença é real ou sorte?
python -m src.eval.comparar --val data/processed/val_prova.jsonl --preds exp005=<preds do EXP-005> exp008=<preds do EXP-008>
```

- Pesos (fora do git): `outputs/exp-008/epoca-{1..4}` em `~/lumi-joel` na VM; sha256 do `adapter_model.safetensors`: `d754bfa70d0026bc` (época 1), `d219fcbccbdc52fa` (2), `27e8a72579051dc3` (3), `f99f3632b607ad42` (4).

## Resultado

Perfil oficial, 4ª época dos dois. Só a 4ª época do EXP-008 foi medida.

| Métrica | EXP-005 (r=16) | EXP-008 (r=32) |
| --- | --- | --- |
| Token F1 `val_prova` (154) | 0,6546 | 0,6598 |
| ANEEL (95) · CEMIG (59) | 0,7261 · 0,5396 | 0,7287 · 0,5488 |
| Precisão · revocação | 0,6807 · 0,6564 | 0,6882 · 0,6618 |
| Fato que estava no treino (97) · que não estava (57) | 0,726 · 0,533 | 0,743 · 0,518 |
| Memória, redação que ficou de fora (`memoria_exp005`, 296) | 0,8607 | 0,8789 |
| Tamanho médio da resposta (tokens) | 10,0 | 10,0 |
| Respostas vazias · cortadas no limite | 0 · 0 | 0 · 0 |
| Tempo de GPU (treino, 24.220 passos) | 4 h 12 min | 4 h 13 min |
| Kaggle público | 0,35237 | não enviado |

Diferença do EXP-008 para o EXP-005 (bootstrap pareado, 10.000 sorteios, seed 42):

| Validação | Diferença | Intervalo de 95% | Veredito |
| --- | --- | --- | --- |
| `val_prova` | +0,005 | [−0,028, +0,038] | empate |
| `val_prova`, ANEEL | +0,003 | [−0,038, +0,043] | empate |
| `val_prova`, CEMIG | +0,009 | [−0,045, +0,065] | empate |
| `memoria_exp005` | +0,018 | [−0,008, +0,046] | empate |

Loss de validação por época: 0,789 · 0,723 · 0,748 · 0,801 (EXP-005: 0,793 · 0,721 · 0,768 · 0,802).

## Análise

- **Capacidade não é o gargalo.** Com o dobro de parâmetros, o ganho cabe no acaso nas duas réguas. Os dois modelos acertam e erram quase as mesmas perguntas: na `val_prova`, 67 certas (F1 ≥ 0,8) nos dois, 75 em nenhum, 5 só no r=16 e 7 só no r=32.
- **O r=16 já decorou o treino.** O EXP-005 reproduz palavra por palavra 93,7% das 48.437 respostas do próprio treino (ANEEL 88,1%, CEMIG 95,5%). O que se perde é a resposta quando a pergunta vem com outras palavras ([medição](../03-avaliacao.md#memória-com-outras-palavras)).
- **O erro típico continua sendo responder outro fato.** Exemplo: "Qual plano foi aprovado pela Portaria MME nº 938/2026?" (PNE 2055) recebeu do r=32 o plano de outra portaria; o r=16 acertou.
- **Limites:** com 154 perguntas, um ganho menor que ~0,03 não aparece. Não medimos os vistos nem os novos, porque o empate na régua que decide já responde à pergunta.

## Próximo passo

- Manter o **r=16**, com metade dos parâmetros. Assim o EXP-007 se compara direto com o EXP-005.
- Não testar r=64.
- Atacar a redação das perguntas, não o tamanho do LoRA: a proposta está em [`02-dados.md`](../02-dados.md#perguntas-com-outras-palavras-proposta), para o time decidir depois do EXP-007.
