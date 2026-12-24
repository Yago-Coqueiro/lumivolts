# 01 · Do EXP-002 ao formato da prova

## A ideia em um minuto

Temos um modelo pronto, o Lumi-4B, que fala português mas não conhece os documentos da ANEEL e da CEMIG. Na prova ele responde **de cabeça**: não pode abrir documento nenhum. Fazer fine-tuning, aqui, é fazer o modelo **decorar os fatos certos** e responder curto.

É como estudar para uma prova sem consulta com cartões de pergunta e resposta. Se a nota é baixa, só há três motivos: não havia cartão sobre aquilo, o cartão foi visto poucas vezes, ou a pergunta da prova veio com outras palavras.

## O que descobrimos

Medimos cada motivo com o mesmo modelo (EXP-002). A nota vai de 0 a 1.

| Teste | Nota | Tradução |
| --- | --- | --- |
| Perguntas que ele viu no treino, iguais | 0,49 | viu 3 vezes e ainda não guardou metade |
| As mesmas, com outras palavras | 0,45 | decorou a frase, não o fato |
| Fatos que não estavam nos cartões | 0,29 | sem cartão, quase não há resposta |

E um problema escondido: dependendo de como o avaliador reconhece o fim da resposta, o modelo repetia a mesma coisa sem parar e a nota caía para 0,09.

## O que mudamos

| Mudança | Por quê |
| --- | --- |
| Medir como a prova oficial mede: só a pergunta, sem instrução extra | O regulamento ignora qualquer instrução nossa |
| Três perguntas diferentes para cada fato, com o nome que a prova usa ("ND-5.31", não "ND.5.31") | O modelo precisa ligar várias formas de perguntar ao mesmo fato |
| Ensinar os dois sinais de fim de resposta | Funciona com qualquer avaliador |
| Treino 1,66 vez mais rápido, com o mesmo resultado | Cada hora de GPU rende mais repetições |
| Um teste que diz se a diferença entre dois modelos é real ou sorte | Com 400 perguntas, 1 ponto a mais pode ser acaso |

## Conceitos, na ordem de estudo

1. **Token.** O pedaço de texto que o modelo lê e escreve; mais ou menos ¾ de uma palavra. O modelo sempre escolhe o próximo token mais provável.
2. **Token F1.** A nota de cada resposta. *Precisão*: do que escrevi, quanto está no gabarito. *Revocação*: do gabarito, quanto escrevi. O F1 junta as duas. Gabarito "10 dias úteis" e resposta "O prazo é de 10 dias úteis": revocação 3/3, precisão 3/7, F1 0,60. A resposta está certa e perdeu 40% da nota por falar demais.
3. **Fine-tuning supervisionado (SFT).** Mostrar pares de pergunta e resposta e ajustar os pesos para a resposta certa ficar mais provável.
4. **Loss.** O tamanho do erro do modelo no par que está vendo. O treino existe para diminuí-la. Contamos a loss só na resposta, para ele aprender a responder, não a perguntar.
5. **LoRA.** Em vez de mexer nos 4 bilhões de pesos, congelamos o modelo e treinamos um "anexo" de 17 milhões. Cabe na GPU e é fácil de comparar. No fim, o anexo é somado ao modelo.
6. **Época.** Uma passada por todos os pares. Três épocas = cada cartão visto três vezes.
7. **Validação.** Perguntas que ficaram fora do treino, para medir sem enganar a si mesmo. Se uma pergunta de teste entra no treino, é *vazamento*, e a nota deixa de valer.
8. **Bootstrap.** Refazer a média milhares de vezes, sorteando as perguntas, para ver quanto ela balança. Se o modelo novo ganha em quase todos os sorteios, a melhora é real.

Leituras curtas: o [curso da Hugging Face sobre fine-tuning](https://huggingface.co/learn/llm-course/pt/chapter3/1) (capítulos 1 a 3) e, sobre LoRA, a [documentação do PEFT](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora).

## A banca pode perguntar

- **Por que LoRA e não o treino completo?** Cabe nos 26 GB de GPU, preserva a arquitetura exigida pelo regulamento e permite testar muitas ideias. Decisão no [ADR-0002](../decisoes/0002-ambiente-de-treino.md).
- **Como garantem que não houve vazamento?** Validação separada por documento, perguntas quase iguais às públicas tiradas do treino por programa, e nenhuma resposta do `test.csv` escrita por nós.
- **Como sabem que um modelo é melhor que o outro?** Comparação pergunta a pergunta, com intervalo de 95%. Só avança o que ganha.
- **O modelo aprendeu ou decorou?** Decorou, e era para decorar: a prova é sem consulta. O que medimos é se ele reconhece o fato perguntado de outro jeito.
- **Por que não escolher o modelo pela nota do Kaggle?** São 40 perguntas. Uma a mais muda a nota em 2,5 pontos, e o Kaggle não entra na nota final.

## Onde ver no repositório

- Resultado e erros do EXP-002: [`docs/experimentos/EXP-002-tres-epocas.md`](../experimentos/EXP-002-tres-epocas.md)
- Diagnóstico: [`docs/03-avaliacao.md`](../03-avaliacao.md#o-que-limita-o-modelo-hoje-diagnóstico-do-exp-002-2112)
- Nomes e redações: [`docs/02-dados.md`](../02-dados.md#catálogo-dos-documentos), `src/data/catalogo.py`, `src/data/variar.py`
- Regras da prova: [`docs/00-competicao.md`](../00-competicao.md)
