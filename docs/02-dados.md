# 02. Dados

## Fontes

| Fonte | Origem | Formato | Licença / permissão | Uso |
| --- | --- | --- | --- | --- |
| Documentos ANEEL | Kaggle, aba Data da competição (zip baixado em 16/12, sha256 `a743aa61…`) | JSON + anexos PDF/DOCX | "Subject to Competition Rules" (página do Kaggle) | Treino |
| Documentos CEMIG | idem | PDF + extração `.md` | idem | Treino |
| `test.csv` | Organização | CSV | Regras da competição | Inferência para o Kaggle; tirar do treino pergunta quase igual a uma dele; ver a forma das perguntas e os tipos de documento. Nunca rotular, responder à mão nem treinar com ele |
| Gerador de pares: Qwen3-8B (piloto, ADR-0004) | https://huggingface.co/Qwen/Qwen3-8B | pesos | Apache-2.0 | Só gera pares de treino a partir dos nossos chunks; nunca responde o `test.csv` |
| Gerador de pares: Lumi-4B (piloto, ADR-0004) | https://huggingface.co/ceia-br/lumi-4b | pesos | a do modelo base | idem |
| Gerador de fatos: Gemma 4 26B A4B, 4 bits do Google (MVP 6.5) | https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf (revisão `d1c082be`) | pesos GGUF | [Apache-2.0](https://ai.google.dev/gemma/docs/gemma_4_license) | Só gera dados a partir dos nossos chunks; nunca responde o `test.csv` |
| Gerador de fatos: Qwen3.6 35B A3B, 4 bits da Unsloth (MVP 6.5) | https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF (revisão `a483e9e6`) | pesos GGUF | [Apache-2.0](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/LICENSE) | idem |

Nenhum dado externo entra no treino sem licença preenchida aqui. **Jusbrasil é proibido.**

## Inventário v0

Em `data/raw/`, extraído do zip com `zipfile`. As pastas vêm aninhadas assim do próprio zip: `aneel/aneel/aneel/aneel_regulatorio/{documentos,arquivos}/<tipo>/<ano>/` e `cemig/cemig/cemig/cemig/<área>/<tipo>/`.

| Fonte | Formato | Arquivos | MB | Páginas | Observação |
| --- | --- | --- | --- | --- | --- |
| ANEEL | json | 425 | 3,9 | — | ato com texto em `corpo` (Markdown, mediana de 1.819 caracteres, mínimo de 509) e metadados |
| ANEEL | pdf | 210 | 29,3 | 1.290 | anexos dos atos ("Voto", notas técnicas); todos com texto |
| ANEEL | docx | 164 | 13,7 | — | anexos ("Resumo" em sua maioria); todos legíveis |
| ANEEL | doc | 1 | 0,02 | — | é docx com a extensão errada |
| CEMIG | pdf | 100 | 255,4 | 4.426 | normas e especificações técnicas; 10 escaneados (sem camada de texto) |
| CEMIG | md | 100 | 11,2 | — | extrações prontas dos PDFs (99 casam pelo nome), com tabelas em HTML; cobrem os escaneados |

- Os 375 anexos da ANEEL são todos citados em `arquivos` de algum JSON. Nenhum órfão, nenhum faltando.
- Páginas de PDF: mínimo 1, mediana 5, máximo 265 (ND 5.5).
- Os temas do `test.csv` (só contagem, sem responder nada), em 40 perguntas: 15 citam norma técnica ou ND, 20 citam ANEEL, 6 citam CEMIG e 6 citam resolução.

## Extração

- Ferramenta: uma por formato, ver [ADR-0003](decisoes/0003-extratores-por-formato.md) (aceito): `corpo` dos JSON; `word/document.xml` lido com a stdlib (inclui caixas de texto); `pypdf`; `.md` da CEMIG convertido de HTML para texto.
- Como rodar: `uv pip install --python .venv/bin/python -r requirements-data.txt`, depois `python -m src.data.extract --config configs/data.yaml [--limit N]`. O `--limit` vale por fonte × formato e grava em `*_limit{N}.jsonl`, sem sobrescrever a extração completa.
- Saída: `data/interim/docs.jsonl`, com `id`, `fonte`, `formato`, `tipo`, `titulo`, `texto`, `origem`, `ato` (o ato pai, nos anexos), `meta` e `n_chars`.
  - O ID do anexo leva a extensão (`aneel:533433:anexo-x.pdf`).
  - Os `.md` da CEMIG herdam `tipo` (normas ou especificações técnicas) e `meta.area` da pasta do PDF de mesmo nome.
  - As falhas vão para `docs_falhas.jsonl` e as contagens para `docs_stats.json`. O campo `sem_documento` lista o que não virou nem documento nem falha (`pdf_coberto_por_md: 99`). O campo `avisos` lista o que virou documento mas merece conferência (anexo sem ato, item inválido em `arquivos`); hoje está vazio.
  - Um ID repetido vira falha; fica o primeiro.
- Tabelas: uma linha por linha da tabela, células separadas por ` | `.
  - A célula mesclada sai uma vez, pela estrutura (colspan/gridSpan).
  - A continuação de mesclagem vertical e as células vazias do meio saem vazias (`A | | 10`); só as vazias do fim da linha saem.
  - Valores iguais vizinhos (`0,00 | 0,00`) ficam.
  - No HTML do OCR: um `<` que não abre tag é texto (`600<E<=15000`), e um `<!--` sem `-->` também; `<tr>`/`<td>` sem fechar não perdem célula; tabela dentro de célula vira texto da célula (linhas separadas por ` ; `).
  - Só corridas de 20 ou mais células vazias encolhem (`md.max_vazias_seguidas`); corridas curtas são colunas e ficam.
  - Célula com mais de 5.000 caracteres (`md.max_celula`) **e** sinal de tag truncada (começa com `</` ou contém `\n\n#`) engoliu o resto do documento: vira parágrafos.
- Cabeçalho e rodapé dos PDFs: sai a linha curta (≤ 120 caracteres) que está nas 3 primeiras ou nas 3 últimas linhas da página e se repete em ≥ 50% das páginas (números trocados por `#` para comparar). Nos `.md` da CEMIG, que não têm páginas: primeiro sai o lixo do OCR: bloco `$$…$$` com o mesmo texto repetido 10 vezes ou mais (`$$ E = mc^2 $$`); linha que é só fórmula cuja forma, com números → `#`, se repete 10 vezes ou mais (`$3\sqrt{2}$`, `$4\sqrt{5}$`…); linha sem letra nem dígito; corridas de traços (`— — —…` → `———`); palavra repetida 8 vezes ou mais seguidas (`MÁS MÁS MÁS…` → três). Cálculos reais (`$$ Demanda = 5,97 × 0,64 = 3,82 kVA $$`, 55 no corpus) ficam; depois sai a linha curta idêntica que se repete 4 vezes ou mais, mas nunca linha de tabela.
- Limpeza: ligaduras (ﬁ → fi); links Markdown viram só o texto (3.351 no `corpo` da ANEEL); `u/lidade` → `utilidade` nos PDFs do SEI, que trocam a ligadura "ti" por "/" (cerca de 260 trocas, só em PDF; só troca se a palavra existir no corpus, então `e/ou` e `SCE/ANEEL` ficam).
- Arquivo de terceiros tem teto, vindo de `limites` no YAML: PDF com até 200 MB e 2.000 páginas, `document.xml` com até 64 MB, `.md` e `.json` com até 20 MB. Acima disso, o arquivo vira falha. Zip ou JSON corrompido também vira falha, sem derrubar a extração. JSON com UTF-8 inválido vira falha (o `.md` do OCR tolera e vira `�`). Se um `.md` da CEMIG falhar, entra o PDF de mesmo nome; a falha do `.md` fica marcada `substituido_por`.
- O formato vem do conteúdo, não da extensão: o `.doc` da ANEEL é um modelo do Word (`.dotx`) e o "Formulário APR Web.pdf" da CEMIG é uma planilha xlsx.
- Problemas conhecidos (v0):
  - "Formulário APR Web" (xlsx): única falha, por formato não suportado; é um formulário em branco.
  - `.md` da CEMIG: erros de OCR ("FISSORAS", "CEMIC") e tabelas de revisão/aprovação no topo. `AD_ES 28a` é só lixo de OCR ("1 | 90±1" repetido).
  - PDFs da ANEEL: palavras partidas pelo layout ("d o DESPACHO") e quebras de linha no meio da frase.
  - Uma linha do corpo que, nas bordas de todas as páginas, difira só no número sai junto com o cabeçalho.
  - PDFs curtos (< 4 repetições no `.md`): sobram cabeçalho e rodapé de página ("1 02.111-ED/ES-RT-117 / CEMIG").
  - Os `.md` não trazem o texto dos rótulos de desenho (F-20, A-2b); as notas e as listas de material vêm.
  - Sobra lixo de OCR que se repete menos de 10 vezes num documento: 55 `\sqrt` e 26 `mc^2` no corpus todo, contra 7.327 e milhares antes da limpeza. Baixar o limiar tira cálculos de verdade.
  - Linhas longas: tabelas aninhadas viram uma linha só e os despachos da ANEEL têm parágrafos de até 8 mil caracteres. O chunking vai ter de quebrar linhas longas.
  - Não há timeout por arquivo: um PDF hostil ainda pode travar o `pypdf` (os arquivos vêm do Kaggle da organização).

## Chunking

- Como rodar: `python -m src.data.chunk --config configs/data.yaml [--limit N]` (N documentos por fonte × formato). Saída: `data/interim/chunks.jsonl`, com `id` (`<doc_id>#<ordem>`), `doc_id`, `titulo`, `secao`, `texto` e `n_chars`; contagens em `chunks_stats.json`.
- Tamanho: até 2.000 caracteres (~500 tokens), sem sobreposição. O chunk é a entrada do gerador de pares, não do treino.
- Blocos são parágrafos. Parágrafo grande quebra por linha, depois por frase, depois por palavra; linha de tabela não é partida.
- Já com metade do tamanho, o chunk fecha antes de um título Markdown, "Art. N", capítulo ou seção. `secao` guarda o último título visto, para a pergunta poder citar a seção.
- Resto com menos de 200 caracteres junta no chunk anterior.
- Tabela (linhas com `|`): o chunk que começa no meio dela leva no começo o título da tabela e a linha de cabeçalho, no campo `contexto`, dentro de 20% do tamanho (`contexto_tabela`). Sem isso o gerador não sabe o que é cada coluna (piloto, rodada 1).
- v2 (18/12): 7.772 chunks de 900 documentos, 0 acima do limite e 696 com contexto de tabela (tabela colada em outra tabela tem cabeçalho próprio). Cabeçalho de várias linhas (colspan/rowspan) vira uma linha só, coluna a coluna ("TARIFAS DE APLICAÇÃO TUSD R$/kW"); se não couber no orçamento, vai só a 1ª linha. Isso muda o contexto de 110 chunks em 26 documentos. Mediana de 1.362 (atos) a 1.693 (anexos PDF) caracteres na v1, de 17/12.
- Problemas conhecidos: chunks de assinatura do SEI ("Documento assinado eletronicamente…", 200 chunks citam isso) não dão boas perguntas; o filtro fica para o gerador (Etapa C). 14 dos 210 PDFs da ANEEL (6,7%) têm a ligadura "ti" trocada por `G`, `=` ou `4` ("Norma=va", "Administra4vo", "úlGmos"). É um problema da extração (MVP 3), ainda não corrigido.

## Geração de pares P&R

Esse é o ponto que mais pesa na nota.

- **Estilo da resposta:** curta e factual, no mesmo jeito das respostas do gabarito (número, nome, data, trecho curto). Evitar frases de abertura como "De acordo com o documento...".
- **Tipos de pergunta a cobrir:** <definições, valores e prazos, quem é responsável, número de resolução, ...>
- **Gerador:** Qwen3-8B (Apache-2.0). O Lumi saiu do piloto em 18/12 (nota no [ADR-0004](decisoes/0004-gerador-de-pares.md)). Código: `src/data/make_qa.py` + `configs/qa.yaml`, com as etapas `piloto`, `prompt`, `gerar` (na VM), `filtrar` e `conferir` (ida e volta, na VM).
- **Limpeza da resposta** (`limpeza`), antes dos filtros:
  - sai sempre o "Resposta:";
  - sai o rótulo do tipo de ato antes de um número ("Processo nº 48500…" vira "48500…") só quando a pergunta pede o número. Quando a pergunta pede o ato, o nome dele é a resposta.
- **Filtros de qualidade** (`configs/qa.yaml`, `filtros`). Cada rejeição sai com o motivo.
  - Resposta com até 20 palavras, sem terminar em "...".
  - A pergunta cita o número do documento do título e não diz "neste documento" nem "no trecho".
  - 80% dos tokens da resposta e 90% dos da evidência estão no chunk.
  - A resposta aparece **em sequência** no chunk, depois da normalização (`exigir_resposta_literal`).
  - A resposta não repete a pergunta e não há pergunta duplicada.
- **Ida e volta** (`ida_volta`): o gerador responde a cada pergunta aprovada lendo o chunk. Fica o par em que essa resposta tem Token F1 ≥ 0,6 com a resposta do par.
- **Piloto, rodada 1** (17/12, 50 chunks): o revisor achou 87/131 pares do Qwen3-8B corretos e úteis (66,4%; ANEEL 72%, CEMIG 57%). A meta era 85% (baixou para 80% no ADR-0005).
  - Erros: tabela sem cabeçalho (valor ambíguo), resposta parcial, pergunta sem a condição, premissa falsa e rótulo na resposta.
  - Os filtros novos aplicados às saídas da rodada 1 deixam 77/118 bons (65,3%). O filtro literal tirou 10 pares bons e 3 ruins, porque o gerador corrige a ligadura quebrada do PDF e põe a unidade do cabeçalho na resposta. A limpeza corrigiu 7 respostas não enxutas.
- **Piloto, rodada 2** (18/12, mesmos 50 chunks, prompt v2 + contexto de tabela + filtros novos): 111 pares filtrados, 77 corretos e úteis (69,4%). Depois da ida e volta (F1 ≥ 0,6) ficaram 66, 50 bons (75,8%; ANEEL 71%, CEMIG 83%). A ida e volta tirou 27 bons e 18 ruins. Erros que sobram: tabela com várias colunas de mesmo nome (a extração perde a 2ª linha do cabeçalho, ex.: TUSD R$/kW, TUSD R$/MWh, TE), lista cortada, pergunta vaga, premissa errada.
- **Piloto, rodada 3** (18/12, prompt v3 + cabeçalho fundido): 114 pares filtrados, 83 corretos e úteis (72,8%). Depois da ida e volta ficaram 70, 56 bons (80,0%; ANEEL 76%, CEMIG 88%). A ida e volta tirou 27 bons e 17 ruins. O portão de 85% não passou em 3 rodadas. Erros que sobram: lista parcial, célula errada da tabela, pergunta ambígua, resposta sem conteúdo.
- **Escala (Etapa D)**: `make_qa escala` põe os 7.414 chunks elegíveis (mesmas regras do piloto) em ordem aleatória, seed 42, em `data/interim/qa_escala_chunks.jsonl`. Um job cortado no meio ainda deixa uma amostra do corpus todo, e a retomada continua de onde parou. A geração vai em lotes (`lote` no YAML; se um lote falhar, ele é refeito um por um). `make_qa split` separa os pares conferidos por documento, ~10% dos documentos de cada fonte na validação (`data/processed/qa_train.jsonl` e `qa_val.jsonl`, mais `qa_split_stats.json`). Na VM: `scripts/qa/escala_vm.sh bench|full`, com o kit de `make escala-kit`.
  - **Rodada de 19–20/12** (gerador da rodada 3, lote 8, ~7 s/chunk): 3.608 dos 7.414 chunks (49%, os primeiros da ordem aleatória) → 9.061 pares brutos → 7.418 nos filtros (82%; rejeitados: 508 não literais, 431 repetem a pergunta, 390 longos, 210 duplicados) → **4.695 na ida e volta** (63%, F1 mediano 0,86). 483 chunks (13%) saíram cortados em 450 tokens; o JSON recuperado salvou os pares inteiros. Pela taxa do piloto, ~20% dos pares têm erro (ADR-0005).
  - **Split** (seed 42, 10% dos documentos de cada fonte): treino 4.226 pares de 528 documentos (ANEEL 1.996, CEMIG 2.230); validação 469 pares de 59 documentos (ANEEL 126, CEMIG 343); 0 documento nos dois. A validação pende para a CEMIG porque a fonte tem só 87 documentos com ~28 pares cada, e a ND.5.1 (104 pares) caiu nela: reportar o F1 da validação também por fonte.
  - Palavras na resposta (mediana 4 no treino, 5 na validação):

| Palavras | 1 | 2 | 3 | 4 | 5 | 6–10 | 11–15 | 16+ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Treino | 1.046 | 568 | 349 | 278 | 440 | 849 | 482 | 214 |
| Validação | 99 | 51 | 46 | 33 | 73 | 91 | 46 | 30 |

  - **Validação de documentos vistos** (MVP 6 B; `frac_val_vistos: 0.1`, seed 42): 423 pares (ANEEL 200, CEMIG 223) saem do treino para `qa_val_vistos.jsonl`, e o resto fica em `qa_train_menos_vistos.jsonl` (3.803). 415 dos 423 têm o documento no treino e 329 têm outro par do mesmo chunk lá. Corta por par: o modelo só aprende pelos pares, então um fato só conta como visto se outro par o cobre. `qa_train` e `qa_val` não mudam (sha `cb470c4d` e `d2100756`). O EXP-001 treinou com esses 423 pares, então só modelos treinados com `qa_train_menos_vistos` podem ser medidos nela. Para o modelo final, `split.tudo` grava `qa_tudo.jsonl` (treino + validação, 4.695 pares).

- **Volume atual:** 4.226 pares de treino / 469 de validação (documentos não vistos) / 423 de validação de documentos vistos, tirados do treino (`data/processed/`, fora do git).

## Catálogo dos documentos

O modelo responde sem ver o documento: ele só liga a pergunta ao fato se já viu o documento **com aquele nome**. A prova escreve "REN ANEEL nº 1.170/2026" e "ND-5.31"; nossos pares diziam "Resolução Normativa nº 1170/2026" e "ND.5.31".

- `python -m src.data.catalogo --config configs/catalogo.yaml` grava `data/interim/catalogo.jsonl`: para cada um dos 900 documentos, o nome usado na prova, os apelidos, o artigo (a/o), o assunto e a **prioridade**.
- ANEEL: os nomes saem do metadado oficial. CEMIG: de uma tabela conferida no texto (38 dos 100 vêm sem título no arquivo).
- 91 documentos ficam sem assunto, porque a ementa oficial não diz nada. Nenhum nome é usado por dois atos.

| Prioridade | Documentos | Têm algum par hoje | Pares hoje |
| --- | --- | --- | --- |
| 1 · atos principais da ANEEL, sem despachos | 137 | 85 | 337 |
| 1 · normas e manuais da CEMIG | 48 | 47 | 1.988 |
| 2 · despachos da ANEEL | 290 | 149 | 646 |
| 2 · especificações técnicas da CEMIG | 52 | 40 | 585 |
| 3 · votos, notas técnicas e anexos da ANEEL | 373 | 266 | 1.139 |

As 20 perguntas públicas da ANEEL são todas sobre atos da prioridade 1, que têm só 7% dos nossos pares. É o maior buraco dos dados, e o MVP 6.5 começa por ele.

## Redações

`python -m src.data.variar --config configs/variar.yaml` transforma os pares que já existem em perguntas no formato da prova, sem usar modelo nenhum.

- **Por quê:** todos os 4.695 pares começam com "Segundo o documento X, …"; nas 40 perguntas públicas, isso acontece em 1. E o diagnóstico do EXP-002 mostrou que mudar só a redação derruba a nota ([`03-avaliacao.md`](03-avaliacao.md#o-que-limita-o-modelo-hoje-diagnóstico-do-exp-002-2112)). Na literatura, ver o mesmo fato em várias redações é o que faz o modelo guardar o fato, e não a frase ([Physics of LMs 3.1](https://arxiv.org/abs/2309.14316)).
- Cada fato vira 3 perguntas, com o nome do documento no meio, no fim ou no começo, metade das vezes com o nome da prova e metade com um apelido.
- **Pares por construção:** assunto, data do ato, data de publicação e período de contribuição saem do metadado oficial, então estão certos sem precisar de gerador.

| Arquivo (`data/processed/`) | Conteúdo |
| --- | --- |
| `qa_train_prova.jsonl` | 12.261 perguntas de 4.107 fatos e 575 documentos (CEMIG 6.162, ANEEL 6.099); 854 por construção; 5,6% começam com "Segundo" |
| `qa_val_vistos_prova.jsonl` | os 423 pares da `qa_val_vistos`, uma redação cada |
| `qa_val_prova.jsonl` | os 469 pares da `qa_val`, uma redação cada |

## Fatos (MVP 6.5)

`src/data/fatos.py` é o gerador novo. O antigo (`make_qa.py`) sorteava trechos do corpus todo e pedia perguntas prontas; o novo parte dos documentos que a prova cobra e pede **fatos**, cada um com a evidência, a resposta curta e três perguntas diferentes.

| Conjunto | O que cobre | Alvos | Fatos pedidos, no máximo |
| --- | --- | --- | --- |
| `piloto` | mistura das fontes, para comparar os dois geradores nos mesmos alvos | 56 | 252 |
| `p1-aneel` | atos principais da ANEEL, sem despachos | 536 | 4.435 |
| `p1-cemig` | normas e manuais da CEMIG | 2.973 | 15.885 |
| `p2` | despachos e especificações técnicas | 1.878 | 5.508 |
| `p3` | votos, notas técnicas e anexos | 2.186 | 4.322 |
| `val` | sorteio para a `val_prova`, uma pergunta por fato | 220 | 438 |
| `p1-aneel-lacunas` · `p1-cemig-lacunas` | segunda passada na prioridade 1 inteira, só com os fatos que faltam ([ADR-0010](decisoes/0010-segunda-passada-p1.md)) | 536 · 2.973 | 10 e 6 por alvo |
| `nucleo` | o recorte do [ADR-0008](decisoes/0008-nucleo-da-prova.md), que o ADR-0010 substituiu; não rodou | 257 | 1.393 |
| `val-nucleo` | o mesmo recorte, para a `val_prova` v2 | 174 | 689 |
| `val-grandes` | validação só dos 32 documentos com 100 fatos ou mais no treino (`configs/val_grandes.yaml`) | 203 | 811 |
| `antigos` | os 3.803 fatos do Qwen3-8B, que passam só pela conferência | 2.190 | — |

- **Alvo** é um trecho de até 2.000 caracteres ou a **visão geral** de um documento (o começo e a lista de seções e tabelas), de onde saem objetivo, escopo e vigência. Os atos prioritários da ANEEL têm 6 vezes menos texto que as normas da CEMIG e a prova pergunta igual dos dois, então cada trecho deles rende mais fatos.
- **Gerador:** o Gemma-4-26B-A4B gera o treino e o Qwen3.6-35B-A3B gera a `val_prova`. Os dois acertaram 50 de 50 fatos na conferência à mão; o Gemma dá respostas mais curtas e perguntas mais variadas ([ADR-0006](decisoes/0006-gerador-de-fatos.md)).
- **Geração:** saída em JSON garantida por esquema, no `llama-server` (`src/data/servidor.py`), só em `127.0.0.1`. Trechos de "Controle de Revisão" não viram alvo.
- **Filtros sem modelo:** resposta e evidência presentes no trecho, resposta com até 35 palavras, pergunta que não entrega a resposta nem depende do trecho. A pergunta que não cita o documento ganha "Segundo a <nome>," na frente. Citar pelo tipo e número ("Nota Técnica ANEEL nº 11/2026") ou pelo ato principal de um voto já conta como citar. Citar o mesmo ato com outro ano tira a pergunta.
- **Conferência:** o gerador relê o trecho e responde cada pergunta sem ver a resposta (fica quem tem Token F1 ≥ 0,6). Depois julga cada par: certo, completo e claro. O fato precisa dos três votos.
- **Montagem** (`src/data/montar.py`): junta os fatos aprovados e os pares por construção, troca o nome do documento pelos apelidos em parte das perguntas e tira do treino o que for repetido, contraditório ou quase igual ao `test.csv` e às validações. Com as validações, só sai a pergunta quase igual **do mesmo documento**: "qual é o objeto da TS nº 40/2026?" fica mesmo que a validação pergunte o mesmo da TS nº 37/2026, porque o molde igual não entrega fato (no teste com os dados de hoje, 798 perguntas a mais ficam no treino). Os pares por construção deixam de fora os documentos da `qa_val`, como no EXP-004.

```bash
python -m src.data.fatos alvos --conjunto p1-aneel                          # sem GPU
CONJUNTO=p1-aneel GERADOR=gemma bash scripts/qa/fatos_vm.sh                 # na VM: gera, filtra e confere; retoma
python -m src.data.fatos amostra --conjunto piloto --gerador gemma --n 50   # para conferir à mão
python -m src.data.montar --config configs/montar/exp005.yaml
```

### Segunda passada (ADR-0010, 25 e 26/12)

O Gemma relê os mesmos alvos da prioridade 1 com os fatos já aprovados no prompt e escreve só os que faltam (`com_lacunas` e o prompt `lacunas` de `fatos.py`). A conferência é a mesma.

| Conjunto | Fatos aprovados | Perguntas | Documentos | Taxa de aprovação | Palavras na resposta (mediana) | GPU |
| --- | --- | --- | --- | --- | --- | --- |
| `p1-aneel-lacunas` | 700 | 1.884 | 108 | 0,666 | 3 | 1 h 23 |
| `p1-cemig-lacunas` | 4.549 | 11.803 | 48 | 0,711 | 6 | 7 h 33 |

- 60 dos 700 fatos da ANEEL e 408 dos 4.549 da CEMIG (~9%) têm a mesma resposta de um fato antigo do mesmo alvo. Em ~metade é outro fato com a mesma resposta (outro polígono, outro prazo); na outra metade é o mesmo fato com outras palavras, que vira mais uma pergunta sobre ele, e a pergunta idêntica sai na montagem. Nas amostras de 15 fatos de cada fonte (seed 42), aparecem tarifas, garantias físicas, prazos de vigência, remissões, valores de tabela das NDs e condições de proteção.
- `configs/montar/exp017.yaml` = o do EXP-005 + os dois arquivos, com 3 cópias: **63.478 perguntas** de 21.882 fatos e 590 documentos (o EXP-005 tinha 48.437). O filtro de contaminação tirou 10 perguntas parecidas com o `test.csv` e 969 parecidas com as validações.

### Perguntas com outras palavras (proposta)

`src/data/reescrever.py` cria perguntas novas para fatos que **já estão** no treino. O EXP-005 guarda o fato na redação do treino e troca de fato quando a pergunta muda ([medição](03-avaliacao.md#memória-com-outras-palavras)). Por isso o Gemma recebe cada fato junto com os 5 que mais se parecem com ele, e a pergunta nova não pode servir para eles.

- **Quais fatos:** até 800 da ANEEL e 3.000 da CEMIG. Vêm primeiro os de documentos com 100 fatos ou mais e, entre eles, os que o EXP-005 não reproduz. São 32 documentos: 29 da CEMIG, que enchem a cota dela, e 3 da ANEEL. O resto da ANEEL começa pelos fatos que o EXP-005 não reproduz. O recorte usa o nosso treino, não o `test.csv`.
- **Conferência:** os mesmos filtros e a mesma releitura de `fatos.py`. Também sai a pergunta quase igual a uma que já existe.
- **Teste de 23/12 (20 fatos, ~1 min de GPU):** das 60 perguntas, 31 foram aprovadas, de 15 fatos. Uma das três formas saiu artificial ("Diferentemente de…"); o prompt foi corrigido e **ainda não foi testado de novo**.
- **Custo estimado:** ~4 h de GPU para os 3.800 fatos. No `montar.py`, o arquivo entra com `reescrito: true`, para a `memoria_exp005` continuar a mesma régua.

```bash
python -m src.data.reescrever escolher             # sem GPU
LIMIT=20 bash scripts/qa/reescrever_vm.sh          # na VM; sem LIMIT, todos, retomando de onde parou
```

## Leitura (EXP-007)

`python -m src.data.leitura --config configs/leitura.yaml` corta os documentos da prioridade 1 em passagens de até 500 caracteres, sem tabelas, sumário nem histórico de revisões. Cada uma leva na frente o nome do documento e a seção.

- **Por quê:** as perguntas cobrem só os fatos que o gerador escolheu. Treinar com o texto e com perguntas ao mesmo tempo deixa o modelo responder também sobre fatos que só viu no texto ([Pre-instruction-tuning](https://arxiv.org/abs/2402.12847), [Physics of LMs 3.1](https://arxiv.org/abs/2309.14316)).
- **Sem efeito no estilo da resposta:** a passagem entra como texto corrido, fora do formato de conversa, com a perda só no texto.
- **Volume:** 12.180 passagens de 185 documentos por época. As da ANEEL (3.607) aparecem 3 vezes, cada uma com outro nome do documento, porque ela tem 8 vezes menos texto que a CEMIG (8.573).

## Contaminação

`src/data/contaminacao.py` tira do treino toda pergunta quase igual a uma do `test.csv` (Token F1 entre as duas perguntas ≥ 0,8). Nesta rodada saíram 2. O `test.csv` serve só para isso e para observar a **forma** das perguntas: nenhuma resposta dele é escrita, usada ou estimada.

## Validação local

- Separada **por documento** (nenhum documento aparece em treino e validação ao mesmo tempo).
- `qa_val` (469 pares de documentos que o treino não viu) e `qa_val_vistos` (423 fatos fora do treino, de documentos vistos), seed 42, com a versão `_prova` de cada uma.
- Falta uma validação escrita no estilo da prova: a `val_prova` (MVP 6.5), feita por um gerador diferente do que faz o treino.

## Estatísticas

Atualizar a cada versão dos dados.

| Versão | Docs | Chunks | Pares treino | Pares val | Tamanho médio da resposta (tokens) |
| --- | --- | --- | --- | --- | --- |
| v1 (extração 16/12 + chunking 17/12) | 900 (aneel 425 atos + 375 anexos; cemig 100), 11,6 M caracteres; 1 falha em 901 lidos (0,1%); 99 PDFs da CEMIG cobertos pelo `.md` | 7.710 | | | |
