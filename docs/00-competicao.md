# 00. Competição

Fonte de verdade sobre regras, prazos e links. Quando a organização mudar algo, atualize aqui primeiro.

## Links

- Kaggle: https://www.kaggle.com/competitions/competicao-de-fine-tuning-de-nlp
- Modelo base: https://huggingface.co/ceia-br/lumi-4b
- Nosso repositório: <preencher>
- Nosso modelo no Hugging Face: <preencher>

## Equipe

| Pessoa | Kaggle | Papel principal |
| --- | --- | --- |
| Felipe | <usuário> | <dados / treino / avaliação e infra> |
| <nome> | <usuário> | |
| <nome> | <usuário> | |

## Tarefa

Ajustar o `ceia-br/lumi-4b` (4B parâmetros, base Nemotron 3 Nano 4B, arquitetura híbrida Mamba + atenção) para responder, em português, perguntas sobre documentos do setor elétrico brasileiro.

## Dados fornecidos

- Documentos brutos da ANEEL e da CEMIG, no formato original.
- `test.csv` (`id,question`): perguntas de desenvolvimento, sem resposta.
- `sample_submission.csv` (`id,answer`).
- O gabarito de desenvolvimento fica só no Kaggle. O conjunto oficial de 548 perguntas e respostas é exclusivo da organização.

## Métrica

Token F1 médio por pergunta. Detalhes e implementação de referência em `03-avaliacao.md`.

## Submissão

- Arquivo `submission.csv` com colunas `id,answer`, uma linha por ID de `test.csv`.
- IDs ausentes, duplicados ou desconhecidos invalidam a submissão.
- Até **5 submissões por dia**. Podemos escolher **2** para o ranking privado do Kaggle.
- Leaderboard: ~80% das perguntas no público, ~20% no privado do Kaggle.

## Classificação oficial

A organização roda os modelos finalistas na infraestrutura dela, com as 548 perguntas privadas, usando o Token F1 médio. Por isso o que conta é **generalizar**, não decorar o leaderboard.

## Entrega

- Modelo final público no Hugging Face (adaptador LoRA ou checkpoint).
- Código público no GitHub (pré-processamento, treino e inferência) com instruções de reprodução.
- Modelo que a organização não conseguir carregar ou rodar pode ser desclassificado.

## Proibido

- Trocar o modelo base.
- Usar o dataset do Jusbrasil.
- Usar dados privados da avaliação ou tentar reconstruir o teste oculto.
- Rotular à mão perguntas do teste (regra geral do Kaggle).
- Compartilhar código ou dados em privado com outras equipes.

## Prazos

| Marco | Data |
| --- | --- |
| Início | 2026-12-03 (aprox.) |
| Encerramento | ~2027-01-11 (a página dizia "25 days to go" em 17/12; conferir no cronograma do Kaggle) |
| Entrega HF + GitHub | <a confirmar> |

## Perguntas em aberto

- Pode usar RAG na inferência ou só o modelo ajustado?
- Qual GPU e quantas horas cada equipe terá?
- Basta publicar o adaptador LoRA ou precisa do modelo mesclado?
