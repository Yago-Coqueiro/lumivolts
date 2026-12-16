# 02. Dados

## Fontes

| Fonte | Origem | Formato | Licença / permissão | Uso |
| --- | --- | --- | --- | --- |
| Documentos ANEEL | Organização | PDF / original | Regras da competição | Treino |
| Documentos CEMIG | Organização | PDF / original | Regras da competição | Treino |
| `test.csv` | Organização | CSV | Regras da competição | Só inferência. Nunca rotular. |
| <externo> | <url> | | <licença> | |

Nenhum dado externo entra no treino sem licença preenchida aqui. **Jusbrasil é proibido.**

## Extração

- Ferramenta: <PyMuPDF / Docling / outra>
- Tabelas: <como tratar>
- Cabeçalhos, rodapés, numeração de página: removidos em `src/data/extract.py`.
- Problemas conhecidos: <listar aqui>

## Chunking

- Tamanho: <N tokens>, sobreposição: <M tokens>
- Quebra preferencial em artigos, parágrafos e seções.

## Geração de pares P&R

Esse é o ponto que mais pesa na nota.

- **Estilo da resposta:** curta e factual, no mesmo jeito das respostas do gabarito (número, nome, data, trecho curto). Evitar frases de abertura como "De acordo com o documento...".
- **Tipos de pergunta a cobrir:** <definições, valores e prazos, quem é responsável, número de resolução, ...>
- **Gerador:** <regras / LLM: nome e licença dos termos de uso>
- **Filtros de qualidade:** resposta precisa aparecer ou ser derivável do trecho; sem duplicatas; sem respostas longas demais (> <N> tokens).
- **Volume atual:** <N pares treino / M validação>

## Validação local

- Separada **por documento** (nenhum documento aparece em treino e validação ao mesmo tempo).
- Tamanho: <N> pares, seed 42.
- Ideia: escrever à mão um conjunto pequeno de perguntas **sobre os documentos** (não sobre o `test.csv`) para ter uma validação mais parecida com a real.

## Estatísticas

Atualizar a cada versão dos dados.

| Versão | Docs | Chunks | Pares treino | Pares val | Tamanho médio da resposta (tokens) |
| --- | --- | --- | --- | --- | --- |
| v0 | | | | | |
