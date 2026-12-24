# 00. Competição

Fonte de verdade sobre regras, prazos e links. Base: o **Regulamento da Competição de Fine-Tuning** (Grupo de Estudos de NLP da UFG, dezembro de 2026) e a página do Kaggle, relidos por inteiro em 22/12/2026. O regulamento diz que pode mudar: releia os dois antes de entregar. Quando a organização mudar algo, atualize aqui primeiro.

## Links

- Kaggle: https://www.kaggle.com/competitions/competicao-de-fine-tuning-de-nlp
- Modelo base: https://huggingface.co/ceia-research/lumi-4b (o endereço `ceia-br/lumi-4b` leva ao mesmo repositório). Usamos a revisão `27b30f40b930fd05cee5e1c1f8790f70fa5b816d`.
- Nosso repositório: https://github.com/Yago-Coqueiro/lumivolts
- Nosso modelo no Hugging Face: a publicar no MVP 7

## Equipe

| Pessoa | GitHub | Kaggle | O que fez até aqui |
| --- | --- | --- | --- |
| Felipe | `orlowf` | a preencher | VM, métrica, extração, gerador, EXP-000 a EXP-003 |
| Yago | `Yago-Coqueiro` | a preencher | Registro do EXP-002, MVP 6 (Etapa D em diante), 6.5, 7 e 8 |
| a preencher | `KauaSandes` | a preencher | Pesquisa do método, EXP-008, cobertura e memória, defeito de carga do Lumi, ADR-0008 |

## Tarefa

Ajustar o Lumi-4B (4B parâmetros, 42 blocos: 21 Mamba-2, 17 MLP e 4 de atenção) para responder, em português e **sem consultar nada**, perguntas sobre documentos do setor elétrico brasileiro.

## Dados fornecidos

- Documentos brutos da ANEEL e da CEMIG, no formato original.
- `test.csv` (`id,question`): 40 perguntas de desenvolvimento, sem resposta.
- `sample_submission.csv` (`id,answer`).
- O gabarito de desenvolvimento fica só no Kaggle. O conjunto oficial de 548 perguntas e respostas é exclusivo da organização.

## Como a nota é formada

| Parte | Peso | Como |
| --- | --- | --- |
| Avaliação automática | 60% | Token F1 nas perguntas privadas, com o nosso checkpoint rodando no ambiente da organização |
| Banca técnica | 40% | 5 min de apresentação e 10 min de perguntas. Código e reprodutibilidade 30, dados e validação 25, método 25, resultados e autoria 20. **Quem não apresenta é eliminado** |

- O Kaggle **fica fora da nota final**: serve só para acompanhar.
- Desempate: maior Token F1; depois, maior proporção de respostas idênticas a uma referência (Exact Match). O regulamento fala em "respostas de referência", então pode haver mais de uma por pergunta.
- Detalhes da métrica em [`03-avaliacao.md`](03-avaliacao.md).

## Inferência oficial

O mesmo perfil vale para todas as equipes, e **os parâmetros que a equipe publicar não mudam a avaliação**.

| Parâmetro | Valor |
| --- | --- |
| Entrada | a pergunta no template de chat oficial, `add_generation_prompt=True`, `enable_thinking=False` |
| Limite | `max_new_tokens=2048`; para no token de fim (EOS) |
| Decodificação | `do_sample=False`, `num_beams=1`, `repetition_penalty=1.0`, `min_new_tokens=0` |
| Ambiente | Transformers e PyTorch, BF16, batch 1, semente 42, modo de avaliação |
| Pontuação | só os tokens gerados, sem os tokens especiais e sem espaços nas pontas; vazia vale 0 |

Consequências para nós: o modelo precisa responder curto **sem prompt de sistema** e precisa saber parar sozinho. Ver "Fim da resposta" em [`04-treino.md`](04-treino.md).

## O que pode e o que não pode

| Pode | Não pode |
| --- | --- |
| SFT, LoRA, QLoRA, reforço, preferências, destilação | Partir de outro modelo |
| Dados da ANEEL e da CEMIG, externos e sintéticos, respeitando os termos de cada fonte | Usar qualquer item do conjunto privado, ou tentar reconstruí-lo |
| Modelos professores e serviços externos **no treino**, declarados na entrega | Na avaliação: RAG, busca, outro modelo, API, resposta pré-calculada, lógica por pergunta |
| Mudar blocos, mantendo ≥ 70% (30 de 42) e um de cada família | Mudar tokenizer, vocabulário ou template de chat |
| | Dataset do Jusbrasil; rotular à mão perguntas do teste; trocar código ou dados em privado com outra equipe |

## O que entregar

Pelo formulário do canal oficial. Vale a última revisão marcada como final antes do prazo.

- [ ] **Formulário**: equipe, integrantes, contato, Kaggle e os links do GitHub e do Hugging Face com o **SHA completo**.
- [ ] **GitHub público**: preparação dos dados, treino e exportação, com README do método e os comandos.
- [ ] **Dados de treino e validação**: arquivos ou links versionados no GitHub.
- [ ] **Hugging Face público**: modelo **completo** em safetensors, com o LoRA já incorporado (só o adaptador não vale), configuração e model card com base, dados e método.
- [ ] **Manifesto de arquitetura**: SHA da base, sequência de blocos, mudanças e como os pesos originais foram usados.
- [ ] Passar no **teste público de compatibilidade** do canal oficial.

## Prazos

| Marco | Data |
| --- | --- |
| Início | dezembro de 2026 |
| Entrega final | **10/01/2027**, horário de Brasília. O Kaggle fecha às 23:59 (02:59:59 UTC de 11/01) |
| Janela de correção | depois do prazo, só ajustes de acesso ou empacotamento, com os mesmos pesos |
| Banca | a definir pela organização |

No Kaggle: até 5 submissões por dia; `id,answer`, uma linha por pergunta; ID ausente, duplicado ou desconhecido invalida o arquivo.

## Onde o Kaggle e o regulamento diferem

| Assunto | Kaggle | Regulamento | O que seguimos |
| --- | --- | --- | --- |
| Entrega dos finalistas | adaptador LoRA **ou** checkpoint, com instruções | modelo completo em safetensors, com o LoRA incorporado | regulamento |
| Troca de código e dados | regra 5.d: em privado, só dentro da equipe inscrita. Regra 6.b: o que for compartilhado em público vai também para o fórum ou os notebooks da competição | GitHub e dados públicos na entrega | as duas: os três integrantes na mesma equipe do Kaggle, e o time decide se o repositório fica público antes da entrega ([`tarefas.md`](tarefas.md)) |

## Perguntas para o canal oficial

- Qual é a revisão oficial do Lumi-4B? (usamos a `27b30f40`)
- Onde está o teste público de compatibilidade? (procurado em 22/12 no Hugging Face da organização, no GitHub e no Kaggle: não achamos)
- Qual versão do Transformers a avaliação usa, e com `trust_remote_code`? Em algumas versões o código do Lumi estraga pesos na carga ([`04-treino.md`](04-treino.md#defeito-de-carga-do-lumi)). O defeito é do modelo base e atinge todas as equipes.
- Podemos publicar o `modeling_nemotron_h.py` com as duas linhas que corrigem isso?
- O avaliador envia só a pergunta? Qual token encerra a resposta, `<|im_end|>` ou `</s>`? (treinamos para os dois)
- Que licença declarar no modelo publicado?
- Podemos usar os enunciados do `test.csv`, sem as respostas, para escolher quais **documentos** reforçar no treino? O regulamento proíbe itens do golden set privado, e a regra 4.b do Kaggle proíbe usar rotulação humana dos dados de teste. A [ADR-0008](decisoes/0008-nucleo-da-prova.md) depende da resposta.
- O gabarito é uma resposta curta ou uma frase inteira? (treinamos para resposta curta)
