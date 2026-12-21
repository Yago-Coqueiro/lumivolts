# ADR-0004: Que modelo gera os pares de pergunta e resposta

- **Data:** 2026-12-17
- **Status:** aceita (2026-12-17, OK do Felipe: modelo aberto e Lumi no piloto)

## Contexto

Não há pares de pergunta e resposta para treino, só os 900 documentos extraídos no MVP 3. Algum modelo precisa ler cada trecho e escrever perguntas autocontidas com respostas curtas. A qualidade desses pares é o que mais pesa na nota (ver `02-dados.md`).

O que as regras dizem (página Rules do Kaggle, lida em 17/12; fórum sem tópicos):

- "As respostas enviadas devem ser geradas pelo modelo ajustado pela equipe." A restrição vale para as **respostas enviadas**, não para os dados de treino.
- "Cada equipe prepara seus dados e escolhe o método de fine-tuning." As regras não falam de modelos externos nem de dados sintéticos.
- Regras gerais do Kaggle:
  - 4b proíbe rotular à mão os dados de validação ou de teste. Isso não se aplica aos documentos de treino.
  - 6c exige licença OSI que permita uso comercial para código aberto **usado no modelo que gera a submissão**. O gerador fica fora do modelo final. Mesmo assim, um gerador com licença Apache-2.0 ou MIT tira qualquer dúvida.
  - 5d proíbe compartilhar código ou dados em privado com outras equipes. Mandar trechos para uma API não é compartilhar com participantes, mas os documentos estão sob "Subject to Competition Rules".

Números do nosso ambiente:

- O Lumi gera a 20,95 tok/s na VM, sem batch (ADR-0002).
- A VM tem 26 GiB de GPU e 9,31 GB de RAM. Só a carga por `pread` cabe na RAM.
- O corpus tem 11,6 M caracteres.

## Opções consideradas

1. **Lumi-4B na VM**
   - A favor: nenhuma dúvida de regra nem de licença. O modelo aprende com a própria distribuição.
   - Contra: no EXP-000 o Lumi inventou normas e números, embora aqui ele leia o trecho, o que ajuda. Perguntas e respostas tendem a sair fracas. São cerca de 10 h de GPU compartilhada para 5 mil pares sem batch.
2. **Modelo aberto maior na VM, com licença Apache-2.0 ou MIT** (por exemplo da família Qwen; a versão exata depende de caber em 26 GiB com a carga por `pread`)
   - A favor: qualidade melhor que a do Lumi, licença simples de registrar, os documentos não saem do nosso ambiente.
   - Contra: precisa adaptar `src/model/load.py` para outro modelo e ocupa horas de GPU compartilhada. A velocidade ainda não foi medida.
3. **LLM por API, com chave no `.env`**
   - A favor: a melhor qualidade, rápido, sem GPU.
   - Contra:
     - custa dinheiro;
     - os termos de uso do provedor precisam permitir treinar outro modelo com as saídas, e isso tem de ser registrado em `02-dados.md`;
     - os trechos saem para um serviço externo;
     - alguém do time precisa ter a chave.
4. **Regras e templates, sem LLM** (definições "Art. N", valores de tabela)
   - A favor: preciso e barato.
   - Contra: pouca variedade; não chega no estilo das perguntas do teste. Serve só como complemento.

## Decisão

Proposta: **opção 2 como gerador principal, comparada com a opção 1 no piloto da Etapa C.** Os dois rodam nos mesmos 50 trechos, e fica o que tiver mais pares corretos e úteis na conferência do revisor; o critério para seguir é 85% ou mais. A opção 3 só entra se o time tiver chave e aceitar os termos; nesse caso este ADR é revisto. A opção 4 fica para o MVP 6, se a análise de erros pedir.

## Consequências

- Etapa C: `src/data/make_qa.py` recebe o gerador pelo YAML (`gerador.modelo`), roda na VM e grava `data/interim/qa_raw_<gerador>.jsonl`.
- O modelo e a licença escolhidos vão para a tabela de fontes de `02-dados.md` antes de qualquer par entrar no treino.
- Geração em lote com estimativa de tempo antes; job com mais de 15 min de GPU só com OK do time.

## Nota de 18/12: resultado do piloto, rodada 1

- O Qwen3-8B (opção 2) fica como **único gerador**. Decisão do Felipe em 18/12.
- O Lumi (opção 1) sai do piloto pelos seguintes motivos:
  - foi pior nos filtros automáticos: 105/138 pares (76,1%) contra 131/142 (92,3%) do Qwen3-8B;
  - quebrou o JSON em 16 de 50 trechos, contra 3 do Qwen3-8B;
  - a conferência do revisor sobre os pares do Lumi foi interrompida pelas salvaguardas da API e não gerou resultado.
- A decisão não muda: a opção 2 já era a principal.
- O Qwen3-8B ainda não passou no portão: 87/131 pares corretos e úteis (66,4%), contra a meta de 85%. A meta continua a mesma.
- As correções do gerador ficam na rodada 2 do piloto (ver `docs/plano.md`).

## Nota de 18/12 (noite): portão

Depois de 3 rodadas, o portão baixou para 80% (ADR-0005). A rodada 3 mediu 80,0% com a ida e volta.
