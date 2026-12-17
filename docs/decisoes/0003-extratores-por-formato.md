# ADR-0003: Extrator por formato (extração v0)

- **Data:** 2026-12-16
- **Status:** aceita (2026-12-16, OK do Felipe)

## Contexto

Os 1000 documentos da competição (inventário em [`02-dados.md`](../02-dados.md#inventário-v0)) vêm em 5 formatos, e dois deles já trazem o texto pronto:

- **ANEEL, 425 `.json`:** cada um é um ato (despacho, resolução, portaria…) com o texto em `corpo` (Markdown, de 509 a 51.743 caracteres, nenhum vazio) e metadados (`tipo`, `numero`, `titulo`, `ementa`, datas, `situacao`). A lista `arquivos` aponta os anexos.
- **ANEEL, 375 anexos (210 `.pdf`, 164 `.docx`, 1 `.doc`):** todos referenciados por algum JSON, nenhum órfão. São sobretudo "Resumo" (163) e "Voto" (137), mais notas técnicas. Todos os PDFs têm camada de texto. O `.doc` é, na verdade, um docx (começa com `PK`).
- **CEMIG, 100 `.pdf` + 100 `.md`:** os `.md` em `extracoes/` são extrações prontas, com tabelas em HTML, e 99 casam com um PDF de mesmo nome. Dez PDFs são escaneados (o `pdftotext` devolve 0 caracteres), e os `.md` deles têm texto (de 4,3 mil a 501 mil caracteres). Nos 89 PDFs com texto, a concordância entre o `.md` e o `pdftotext` é de token F1 0,92 na mediana. Nos piores casos (p10 = 0,40), o `.md` sai melhor: são desenhos técnicos de 1 página, em que o PDF vira números soltos, ou PDFs com fonte mal codificada.

No `test.csv`, das 40 perguntas, 15 citam norma técnica ou ND, 20 citam ANEEL, 6 citam CEMIG e 6 citam resolução. A CEMIG pesa mais do que seus 200 arquivos sugerem.

## Opções consideradas

**CEMIG**

1. **Usar o `.md` como fonte e o PDF só onde não houver `.md`:** a favor: já cobre os 10 escaneados sem OCR; tabelas estruturadas; melhor nos casos difíceis. Contra: há erros de OCR ("FISSORAS", "CEMIC"), e o HTML precisa ser convertido em texto.
2. **Extrair do PDF e usar OCR nos escaneados:** a favor: controle total. Contra: mais lento, cria uma dependência de OCR e sai pior nos desenhos e nas fontes quebradas.

**PDFs da ANEEL** (todos com texto)

1. **`pypdf`** (BSD, Python puro): a favor: sem código C lendo arquivo de terceiros; instala em qualquer lugar. Contra: layout de tabela mais pobre; mais lento.
2. **PyMuPDF** (AGPL, MuPDF em C): a favor: rápido e com bom layout. Contra: licença AGPL e um parser em C exposto a PDFs externos.
3. **`pdftotext`** (poppler, binário do sistema): a favor: já está no Mac. Contra: não instala via `pip` e não existe na VM, o que quebra o "tudo reprodutível pelo `uv sync`".

**DOCX:** `python-docx` (MIT) ou XML do `zipfile` (stdlib). As duas leem os 165 arquivos. O `python-docx` lida melhor com tabelas.

## Decisão

Aceita pelo Felipe em 16/12:

| Formato | Extrator | Saída |
| --- | --- | --- |
| ANEEL `.json` | `json` (stdlib): `corpo` + metadados | 1 documento por ato |
| ANEEL `.docx` / `.doc` | ~~`python-docx`~~ XML com a stdlib (ver Revisão), parágrafos, tabelas e caixas de texto em ordem | 1 documento por anexo, ligado ao ato pelo JSON |
| ANEEL `.pdf` | `pypdf` | idem |
| CEMIG `.md` | `html.parser` (stdlib): tabelas HTML → uma linha por `<tr>`, células separadas por ` | `; imagens e `<div>` removidos; limpeza de OCR (ver Revisão) | 1 documento por norma |
| CEMIG `.pdf` sem `.md` | `pypdf`; sem texto → registrado como falha | o único caso (Formulário APR Web) não tem texto em nenhum dos dois |

Motivo do `pypdf` em vez do PyMuPDF: os PDFs da ANEEL são texto corrido (votos, notas técnicas), em que o layout pesa pouco. Também preferimos não expor um parser em C a arquivos de terceiros. Se a Etapa D mostrar perda de texto, trocamos por PyMuPDF com um novo ADR.

O formato é decidido pelo conteúdo, não pela extensão: `PK` no começo indica docx, `%PDF` indica pdf.

## Consequências

- Entra uma dependência nova: `pypdf` (BSD), registrada em `requirements-data.txt` (o `python-docx` saiu na Revisão).
- `src/data/extract.py` lê `data/raw/` recursivamente, sem depender das pastas aninhadas (`aneel/aneel/aneel/...`), e escreve `data/interim/docs.jsonl`. Cada linha tem `id`, `fonte`, `tipo`, `titulo`, `texto`, `origem` (caminho relativo) e `ato` (ID do JSON pai, no caso dos anexos).
- Os erros de OCR dentro das palavras ("FISSORAS", "CEMIC") ficam na v0. Só sai o lixo de OCR descrito na Revisão (fórmulas inventadas e caixas desenhadas).
- Nenhuma dependência de OCR nem de binário do sistema.

## Revisão (2026-12-16, Etapa D)

A conferência contra o original e duas rodadas do revisor mudaram três pontos. O resto segue como acima.

1. **DOCX: XML com a stdlib no lugar do `python-docx`.** O `python-docx` não lê caixas de texto (`w:txbxContent`). No maior anexo da ANEEL, uma resolução com 4.312 caixas, perdíamos 28% das palavras. A leitura direta do `word/document.xml` com o `xml.etree` pega as caixas, pula a cópia `mc:Fallback` (que duplicaria o texto) e trata a mesclagem de células pela estrutura, sem deduplicar texto. Também lê modelos (`.dotx`), que o `python-docx` recusava. Resultado: os 165 docx cobrem 100% do vocabulário do `textutil` do macOS. A dependência `python-docx` sai.
2. **`.md` da CEMIG: limpeza de OCR em duas regras.** A regra de "linha repetida" comparava trocando números por `#`. Com isso, apagava linhas de tabela que só diferem no número e os cabeçalhos de tabela repetidos, chegando a 65% do texto no ND 2.7. Agora são duas regras:
   - **Lixo de OCR:** sai o bloco `$$…$$` com o **mesmo texto** repetido 10 vezes ou mais no documento, e a linha que é só fórmula (`$…$`) cuja **forma**, com os números trocados por `#`, se repete 10 vezes ou mais. É o caso de `$3\sqrt{2}$`, `$4\sqrt{5}$`… (7.327 vezes no ND 2.7) e de `$E = mc^2$`. Também sai a linha sem letra nem dígito (caixas `│ │`, `---`). Fórmula que aparece poucas vezes é cálculo de verdade e fica: `$$ Demanda = 5,97 × 0,64 = 3,82 kVA $$` (ND 5.x) e engastamento de poste (ND 2.4). Linha de tabela nunca sai. Corridas de traços do OCR (`— — — …`) viram `———`, e uma palavra repetida 8 vezes ou mais seguidas (`MÁS MÁS MÁS…`) vira três. A primeira versão tirava toda fórmula e perdia 14% do texto dos `.md`. A segunda agrupava também os blocos pela forma e perdia 23 cálculos de demanda (de mesma forma, números diferentes). O revisor pegou as duas.
   - **Repetição:** sai a linha curta idêntica repetida, mas nunca linha de tabela.
3. **HTML do OCR tolerado:** um `<` que não abre tag conhecida é texto (`600<E<=15000`, `1 kV<E ≤ 36,2 kV`). `<tr>`/`<td>` sem fechar, `<td>` fora de `<tr>` e tabela dentro de célula não perdem texto. Célula vazia no meio da linha fica (`A | | 10`), para as colunas não se deslocarem; só corridas de 20 ou mais vazias (linhas de OCR com 1.363 `<th>` vazios) encolhem. Célula com mais de 5.000 caracteres **e** sinal de tag truncada (começa com `</` ou contém `\n\n#`) engoliu o resto do documento: vira parágrafos.
