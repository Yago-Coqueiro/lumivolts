# 02 · Dados novos: fatos dos documentos que a prova cobra

## A ideia em um minuto

A página 01 mostrou que a nota é **cobertura × memória**: o modelo só acerta o que estava nos cartões (cobertura) e o que guardou (memória). Esta entrega ataca os dois.

- **Cobertura.** As 20 perguntas públicas da ANEEL são todas sobre atos principais (resoluções, portarias), que tinham 7% dos nossos pares. Agora geramos fatos primeiro desses documentos, a **prioridade 1**: 185 documentos, cerca de 3.500 trechos.
- **Memória.** Cada fato vem com três perguntas diferentes, e o treino ficou 3 vezes mais rápido. A mesma hora de GPU rende mais repetições.

## O que fizemos

| Passo | O que é | Resultado |
| --- | --- | --- |
| Gerador de fatos | Um modelo aberto lê um trecho e escreve **fatos**: evidência copiada do texto, resposta curta e três perguntas. Depois ele mesmo relê o trecho, responde às perguntas sem ver a resposta e julga cada par | `src/data/fatos.py` |
| Portão | Dois geradores nos mesmos 56 trechos, 50 fatos de cada conferidos um a um contra o texto pelo Claude, a pedido do Yago | 50 de 50 nos dois. O Gemma gera o treino (respostas mais curtas) e o Qwen a validação ([ADR-0006](../decisoes/0006-gerador-de-fatos.md)) |
| `val_prova` | 154 perguntas no estilo da prova, escritas pelo gerador que **não** escreve o treino | `src/data/val_prova.py`; o time confere 20 cada |
| Memória sem gerar texto | Mede, token a token, se o modelo já "sabe" a resposta | `src/eval/memoria.py`, igual à geração gulosa e muito mais rápido |
| Leitura | O texto dos documentos em passagens curtas, para o modelo ler além de responder | `src/data/leitura.py`, para o EXP-007 |
| Velocidade | Kernels da Mamba e lote de 8 | 2,16 → 0,70 s por passo ([ADR-0007](../decisoes/0007-kernels-da-mamba.md)) |

## O que o EXP-004 mostrou

Os mesmos fatos do EXP-002, só que com três perguntas por fato, no formato da prova e terminando a resposta com o fim duplo ([registro](../experimentos/EXP-004-formato-da-prova.md)):

| Validação | EXP-002 | EXP-004 |
| --- | --- | --- |
| Fatos do treino, com o nome do documento escrito de outro jeito | 0,416 | **0,966** |
| Documentos do treino, fatos fora dele | 0,279 | **0,341** |
| Documentos fora do treino | 0,246 | **0,295** |

Quando o fato estava no treino, o modelo acerta quase tudo. Quando não estava, ele chuta no formato certo e ganha só crédito parcial. Por isso o próximo passo é **cobertura**: gerar fatos dos documentos que a prova cobra.

## Conceitos, na ordem de estudo

1. **Dados sintéticos.** Pares de pergunta e resposta escritos por outro modelo a partir dos nossos documentos. O regulamento permite, desde que as respostas enviadas venham do nosso modelo. O risco é o gerador errar; por isso conferimos.
2. **Fato × pergunta.** O fato é a informação ("o prazo de vistoria é 10 dias úteis"). A pergunta é uma das formas de pedir essa informação. Treinar várias perguntas para o mesmo fato ensina o fato, não a frase ([Physics of LMs 3.1](https://arxiv.org/abs/2309.14316)).
3. **Ida e volta.** O gerador responde à própria pergunta lendo o trecho, sem ver a resposta que escreveu. Se as duas não batem (Token F1 < 0,6), a pergunta é ambígua ou a resposta está errada, e o par sai.
4. **Modelo como juiz.** Um modelo avalia se o par está certo, completo e claro. É barato, mas ele tende a aprovar o que ele mesmo escreveu. Por isso existe uma conferência fora do gerador e a taxa de aprovação não compara geradores.
5. **Quantização (4 bits).** Guardar cada peso com menos bits. Um modelo de 26 bilhões de parâmetros cabe em 13,5 GiB e roda na nossa GPU. Usamos isso só para **gerar dados**; o modelo que treinamos e entregamos continua em BF16.
6. **Kernel.** Um programa feito sob medida para a GPU fazer uma conta específica. Os kernels da Mamba fazem a mesma conta que o PyTorch comum, só que muito mais rápido.
7. **Gradient checkpointing.** Economiza memória refazendo contas na volta do treino em vez de guardá-las. Desligado, o treino fica mais rápido e usa mais memória. Com os kernels, a memória coube (11 GB).
8. **Contaminação.** Quando uma pergunta da validação, ou quase igual a ela, aparece no treino, a nota sobe sem o modelo ter aprendido mais. Tiramos do treino a pergunta **do mesmo documento** quase igual a uma da validação (Token F1 ≥ 0,8 entre as duas). A de outro documento fica: "qual é o objeto da TS nº 40?" não entrega a resposta sobre a TS nº 37. Comparar com todas jogava fora ~800 perguntas boas.
9. **Crédito parcial no Token F1.** A nota conta as palavras em comum. "Processo nº 48500.024280/2025-15" contra o gabarito "Processo nº 48500.027294/2026-50" vale 0,5 mesmo com o número errado. Responder no formato esperado rende pontos, e "não sei" vale zero.
10. **Teacher forcing.** Dar ao modelo a resposta certa até o token anterior e ver se ele acerta o próximo. Se acerta todos, a geração gulosa sai igual ao gabarito. É assim que `memoria.py` mede sem gerar texto.

## A banca pode perguntar

- **Por que gerar dados com outro modelo?** Não há pares de pergunta e resposta para treinar, só os documentos. O regulamento proíbe usar outro modelo para responder à prova, não para preparar o treino.
- **Como sabem que os dados estão certos?** Filtros sem modelo (a resposta precisa estar no trecho), ida e volta, juiz e uma conferência contra o texto: 100 fatos lidos pelo Claude, nenhum errado. Não foi conferência humana; o time ainda confere 20 pares da `val_prova` por pessoa.
- **Por que a validação vem de outro gerador?** Se treino e validação viessem do mesmo, o modelo poderia ganhar só por imitar o jeito de perguntar do gerador.
- **Por que não juntar várias perguntas numa linha, se seria mais rápido?** Esta versão do modelo não separa as perguntas emendadas. Ele usaria a anterior como exemplo, coisa que a prova não dá.
- **Como garantem que a validação não vazou para o treino?** Nenhum par da validação entra no treino, e toda pergunta de treino do mesmo documento quase igual a uma dela sai. Medimos também quantas perguntas da validação têm uma gêmea no treino: 53% no EXP-002 e 46% no EXP-004 (documentos vistos), então a comparação entre os dois é justa.
- **Se o modelo acerta 97% do que treinou, por que a nota não é 0,97?** Porque a prova pergunta fatos que ainda não estão no treino. A nota é cobertura × memória: a memória está alta, e a cobertura é o que falta.
- **O que é "prioridade 1"?** Os tipos de documento sobre os quais a prova pergunta: atos principais da ANEEL e normas da CEMIG. Despachos, votos e anexos ficam para depois.

## Onde ver no repositório

- Gerador e conjuntos: [`docs/02-dados.md`](../02-dados.md#fatos-mvp-65), `src/data/fatos.py`, `configs/fatos.yaml`
- Escolha do gerador: [ADR-0006](../decisoes/0006-gerador-de-fatos.md)
- Validações: [`docs/03-avaliacao.md`](../03-avaliacao.md)
- Velocidade: [`docs/04-treino.md`](../04-treino.md#velocidade) e [ADR-0007](../decisoes/0007-kernels-da-mamba.md)
