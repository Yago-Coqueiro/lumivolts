# EXP-000: baseline sem treino

- **Data:** 2026-12-16
- **Autor:** Felipe (execução na VM pelo Claude)
- **Status:** concluído

## Hipótese

O Lumi-4B sem treino, com greedy, sem thinking e um prompt pedindo resposta curta, dá o piso da competição. Pedir resposta curta deve ganhar de um prompt simples, porque o Token F1 pune palavras a mais.

## O que mudou em relação ao melhor anterior

- Primeiro experimento. Corrige a parada da geração: `eos_token_id=[<|im_end|>, </s>]` (o `generation_config` do Lumi só tem `</s>`).

## Como reproduzir

- Commit: o deste registro
- Config: `configs/infer.yaml` (revisão `27b30f4`, `max_new_tokens: 64`, prompts `simples` e `curto`)
- Dados: `data/raw/test.csv` (40 perguntas públicas)
- Comando (na VM, com o vigia de memória):

```bash
env -u HF_TOKEN HF_HOME=/home/jovyan/.cache/huggingface HF_HUB_OFFLINE=1 \
  ~/venvs/lumi/bin/python scripts/vm/vmlib.py watch --timeout 1200 -- \
  ~/venvs/lumi/bin/python -m src.infer.predict --prompt curto
```

## Resultado

| Métrica | simples | curto (enviado) |
| --- | --- | --- |
| Token F1 val (`qa_val`, 469 pares, 20/12) | — | **0,1377** (ANEEL 0,174 · CEMIG 0,124; precisão 0,115, revocação 0,226) |
| Tamanho médio da resposta | 47,1 tokens | 32,4 tokens |
| Pararam sozinhas / cortadas em 64 | 32 / 8 | 40 / 0 |
| Tempo de GPU | 2,31 s/pergunta + 7 s de carga | 1,64 s/pergunta + 7 s de carga |
| Kaggle público | não enviado | **0,17510** (3º de 4; líder 0,71646) |

## Análise

- A carga por pread e a geração funcionam de ponta a ponta na VM, sem estourar a RAM.
- Respostas fluentes, mas muitas inventadas (normas, números e distribuidoras erradas): o modelo não conhece os documentos de 2026. O ganho tem de vir de dados do domínio, não de prompt.
- As respostas repetem a pergunta ("As regras de comercialização aprovadas pela REN ... se aplicam ao ..."), o que derruba a precisão mesmo quando o núcleo está certo.
- O placar público tem só 40 perguntas: diferenças pequenas são ruído.
- Validação local (20/12, `qa_val` sha `d2100756`, `scripts/eval/val_vm.sh`): 0,1377 no geral, 0,174 na ANEEL e 0,124 na CEMIG; 156 de 469 com F1 0; 12 cortadas em 64 tokens; 1,34 s/pergunta. A ANEEL bate com o 0,175 do Kaggle. A validação tem 73% de CEMIG, por isso a média geral fica abaixo; comparar sempre por fonte também. Lembrar que ~20% dos gabaritos da `qa_val` têm erro (ADR-0005): a nota local é teto ruidoso, boa para comparar modelos, não para prever o Kaggle.

## Próximo passo

- MVP 3: extrair os documentos e gerar pares P&R com um conjunto de validação local, para medir F1 sem gastar submissão.
