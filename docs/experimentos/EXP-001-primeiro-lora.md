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

## Erros por tipo (MVP 6, Etapa A, `src/eval/erros.py`)

Token F1 na `qa_val` por tipo do gabarito; à direita, como o EXP-001 erra (certo = F1 ≥ 0,8; longo = tem o gabarito e sobra texto; curto = acerta mas falta parte; parcial = acerta algumas palavras; errado = F1 0).

| Grupo | n | F1 EXP-000 | F1 EXP-001 | certo | longo | curto | parcial | errado | vazio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| todas | 469 | 0,138 | 0,241 | 6% | 1% | 2% | 54% | 37% | 0% |
| valor | 212 | 0,097 | 0,229 | 7% | 1% | 0% | 41% | 50% | 0% |
| texto | 135 | 0,180 | 0,195 | 0% | 0% | 3% | 76% | 21% | 0% |
| nome | 56 | 0,083 | 0,248 | 12% | 4% | 2% | 36% | 46% | 0% |
| data | 41 | 0,281 | 0,474 | 17% | 0% | 5% | 68% | 10% | 0% |
| lista | 19 | 0,156 | 0,137 | 0% | 0% | 0% | 68% | 32% | 0% |
| norma | 6 | 0,093 | 0,354 | 0% | 0% | 17% | 50% | 33% | 0% |
| ANEEL | 126 | 0,174 | 0,299 | 10% | 0% | 2% | 60% | 29% | 0% |
| CEMIG | 343 | 0,124 | 0,219 | 5% | 1% | 2% | 52% | 40% | 0% |

- **O formato está resolvido:** só 1% das respostas sobra texto e 0% vem vazia. Cortar ou limpar a resposta quase não tem o que ganhar.
- **O erro é de conteúdo:** 91% das respostas são parciais ou erradas com o formato certo. Nos 20 exemplos lidos, o modelo responde no formato do gabarito com o fato errado: outra data ("16 de agosto de 2026" para "24 de setembro de 2026"), outro CNPJ, outro valor ("1,20" para "2,20"), outra caixa ("CM-18" para "CM-3LVP").
- **Por quê:** a `qa_val` só tem documentos que o modelo nunca viu no treino (split por documento). Ela mede formato e conhecimento geral do domínio, não os fatos dos documentos. As perguntas do Kaggle são sobre os documentos do corpus, que podemos treinar todos; o modelo final deve ver o corpus inteiro.
- Listas pioraram (0,156 → 0,137): a resposta curta corta itens. São 4% da validação.
- Ruído do gabarito também aparece ("1,0 pu" contra "1,00"; "amarelo" contra "faixa de advertência amarela").

## Próximo passo

- MVP 6: olhar os erros por tipo (valor de tabela, lista, data) na validação; testar 1 época contra 2 e o resto do corpus (51%).
