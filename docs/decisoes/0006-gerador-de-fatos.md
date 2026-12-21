# ADR-0006: o Gemma gera os fatos de treino e o Qwen faz a `val_prova`

- **Data:** 2026-12-21
- **Status:** aceita. Conferência à mão feita pelo Claude para o Yago; o time ainda confere 20 pares da `val_prova` cada um.

## Contexto

A Etapa A do MVP 6.5 é um portão: o gerador novo (`src/data/fatos.py`) só vai para a prioridade 1 com **≥ 85% de fatos corretos** conferidos contra o texto. O plano compara dois modelos abertos, ambos Apache-2.0 (licenças em `docs/02-dados.md`), rodando no `llama-server` da VM. O vencedor gera o treino. O segundo colocado gera a `val_prova`, para a validação não medir o estilo de quem escreveu o treino.

Os dois receberam os mesmos 56 alvos do conjunto `piloto`, com o mesmo prompt, os mesmos filtros e a mesma conferência. Na conferência, cada modelo relê os próprios fatos e julga cada par.

| | Gemma-4-26B-A4B (q4_0) | Qwen3.6-35B-A3B (Q4) |
| --- | --- | --- |
| Fatos brutos → filtrados → aprovados | 213 → 189 → **154** (81,5%) | 239 → 190 → **167** (87,9%) |
| Perguntas aprovadas | 409 | 460 |
| **Conferência à mão** (25 ANEEL + 25 CEMIG, seed 42) | **50/50** | **50/50** |
| Palavras na resposta: média; acima de 15 | **8,2**; 15% | 9,0; 20% |
| Perguntas que começam por "qual" | **34%** | 49% |
| Fatos tirados de "Controle de Revisão" | 1 | 4 |
| Tempo do piloto na GPU | 12 min | 12 min |
| Pesos na GPU | **13,5 GiB** | 20,6 GiB |

Na primeira leitura, 3 fatos do Gemma pareceram duvidosos: um da REN 1.169 e dois da ND-2.13. Conferidos no documento inteiro, os três estão certos. A tabela da REN tem a coluna "Aprovação do documento", e a ND-2.13 inteira tem só os dois cabos e os dois terminais listados. No Qwen, nenhum fato errado, mas apareceram problemas de forma: uma pergunta de sim ou não com resposta longa, dois fatos do controle de revisão, uma resposta com "etc." e dois tipos trocados.

A conferência também achou um defeito nosso. Quando o gerador citava o documento por uma forma curta ("Nota Técnica ANEEL nº 11/2026"), o filtro punha o nome completo na frente de novo. Isso aconteceu em 48 perguntas aprovadas: 20 do Gemma e 28 do Qwen.

## Opções consideradas

1. **Gemma no treino, Qwen na `val_prova`.** A favor: respostas mais curtas (o Token F1 pune resposta longa), perguntas mais variadas, menos fatos de revisão e 7 GiB a menos na GPU dividida. Contra: 8% menos fatos por alvo.
2. **Qwen no treino, Gemma na `val_prova`.** A favor: 8% mais fatos e a maior taxa de aprovação. Contra: as respostas são mais longas e metade das perguntas começa por "qual". A taxa também não compara os dois, porque cada modelo julga os próprios fatos.
3. **Os dois no treino.** A favor: mais variedade de redação, que ajuda a decorar ([Physics of LMs 3.1](https://arxiv.org/abs/2309.14316)). Contra: dobra o tempo da prioridade 1 (~19 h, acima do teto de 11 h). Além disso, a `val_prova` precisaria de um terceiro gerador.

## Decisão

Opção 1. Os dois passaram no portão com folga, e o desempate é o que pesa no Token F1: resposta curta e pergunta variada.

## Consequências

- A `p1-aneel` e a `p1-cemig` são geradas pelo Gemma, e a `val` pelo Qwen. Os fatos antigos do Qwen3-8B passam pela conferência do Gemma.
- 50 de 50 não quer dizer 100% de acerto. Pela regra de três, o intervalo de 95% para a taxa real vai de ~94% a 100% em cada gerador.
- Commit `00ded85`: a pergunta que cita o documento pelo tipo e número, ou pelo ato principal de um voto ou anexo, não ganha o nome de novo. Citar o mesmo ato com outro ano tira a pergunta (2 no Qwen: "Portaria MME nº 143/2020" para a de 2026). Os trechos de "Controle de Revisão" deixam de virar alvo (32 na `p1-cemig`, 2 na `p2`).
- Como treino e validação vêm de geradores diferentes, uma melhora na `val_prova` não é o modelo imitando o estilo do gerador.
