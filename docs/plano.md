# Plano

Fonte de verdade de onde estamos. Hierarquia: **Fase → MVP → Etapa → Agente/tarefa**.
Status: `feito` · `agora` · `a fazer` · `bloqueado`. Atualize ao iniciar e ao concluir cada etapa.

## Plano maior

| Fase | MVP | Pronto quando | Entrega visual + material | Status |
| --- | --- | --- | --- | --- |
| 1. Começar | MVP 1: repositório e docs | Kit de docs no repo, `CLAUDE.md` ativo | Árvore do repo + `docs/` | feito |
| 1. Começar | **MVP 1.5: VM validada** | Relatório responde as 4 perguntas com evidência; ADR-0002 aceito | Semáforo + curva de memória; `relatorio.md` | feito (ADR-0002 aceito em 16/12) |
| 1. Começar | MVP 2: baseline + métrica | Submissão sem treino no Kaggle com nota pública registrada; `token_f1` com um teste por regra descrita pelo Kaggle (sem gabarito local, a comparação local × Kaggle fica para o MVP 4) | Tabela baseline (prompt × nota pública); `submissoes.md` | feito (0,17510 público; OK do Felipe em 16/12) |
| 1. Começar | MVP 3: extração v0 | 100% dos documentos em `docs.jsonl`, com taxa de falha registrada | Estatísticas por fonte; `02-dados.md` | feito (17/12, OK do Felipe): 900 docs, 1 falha (0,1%), 11,6 M caracteres |
| 2. Melhorar | MVP 4: pares P&R v1 + validação | Pares de treino e validação separados por documento, com estatísticas | Histograma do tamanho das respostas; `qa_*.jsonl` | a fazer |
| 2. Melhorar | MVP 5: primeiro LoRA bf16 (ADR-0002) | Token F1 na validação acima do baseline | Curva de loss + tabela comparativa; `EXP-001` | a fazer |
| 2. Melhorar | MVP 6: iteração por erros | Ganho registrado sobre o MVP 5 | Tabela de erros por tipo; `EXP-00N` | a fazer |
| 3. Entregar | MVP 7: modelo publicado | Modelo no HF carrega e roda num ambiente limpo seguindo só o README | Model card; links HF + GitHub | a fazer |
| 3. Entregar | MVP 8: final | 2 submissões escolhidas pela validação | Tabela final; `submissoes.md` | a fazer |

## Plano menor: MVP 1.5 (VM validada)

| Etapa | Quem | Pronto quando | Status |
| --- | --- | --- | --- |
| 0. Preparar plano | orquestrador | `docs/plano.md` criado, seção no `CLAUDE.md`, comandos em `.claude/commands/` (`setup/` apagada) | feito |
| A. Construção | infra-vm, lumi-smoke, mamba-kernels, docs-infra (paralelo) | Scripts e docs da Fase A existem e passam em `bash -n` / `py_compile` | feito |
| B. Integração | orquestrador | `run_all.sh` + `make_report.py` geram o relatório a partir das fixtures | feito |
| C. Revisão e enxugamento | orquestrador + infra-vm, lumi-smoke, mamba-kernels; revisor (contexto limpo) | Scripts até ~400 linhas e kit até ~80 KB; zero itens bloqueantes; `vm_kit.zip` igual ao repo; commit no GitHub | feito (8 rodadas do revisor, a última com 0 bloqueantes; kit de 5905 para 2769 linhas e de 279 para 148 KB, mas 03, 04 e make_report entre 453 e 474 linhas e o kit acima, acima das metas de ~400 linhas e ~80 KB: as regras de falha passageira ficaram) |
| D. Execução na VM | **humano** | `relatorio.md` colado de volta | feito (16/12 15:55; veredito do kit: "treinar fora da VM". 01 e 02 ok; 03 morto pelo vigia a 7,9 GB de RAM na carga, bf16 e 4-bit; 04 fallback, sem gcc) |
| D.2 Diagnóstico da carga | orquestrador (script) + **humano** (roda na VM) | `05_carga.json`: que memória cresce na carga do `from_pretrained` e se a carga tensor a tensor direto na GPU cabe abaixo de 7,9 GB, com texto gerado | feito (16/12 21:13): carga por pread cabe com folga — pico 2,33 de 7,92 GB de RAM, 263/263 chaves, verificação byte a byte ok, carga em 12,7 s, 7,71 GB na GPU, 20,95 tok/s (kernels Mamba em fallback). Causa do 03: a leitura por mmap do safetensors (a cópia para a GPU não conta, 06_copia 6/6). JSON de 16/12 com tensor/hf guardado em 05_carga_1612.json na VM |
| E. Decisão | orquestrador | ADR-0002 aceito, docs e config atualizados | feito: ADR-0002 aceito (LoRA bf16 na VM, carga por pread); `docs/04-treino.md` atualizado |

## Plano menor: MVP 2 (baseline + métrica)

| Etapa | Quem | Pronto quando | Status |
| --- | --- | --- | --- |
| A. Métrica | orquestrador | `src/eval/token_f1.py` com um teste por regra do Kaggle (acentos, pontuação como separador, números, repetição, vazio) passando | feito: `src/eval/token_f1.py`, 8 testes (um por regra) |
| B. Dados de teste | orquestrador (Chrome) | `test.csv` e `sample_submission.csv` em `data/raw/` (fora do git) e na VM, com o número de perguntas registrado | feito: `test.csv` (40 perguntas, dev-0001..dev-0040) e `sample_submission.csv` em `data/raw/` (fora do git) e na VM |
| C. Inferência | orquestrador | `src/infer/predict.py` + `configs/infer.yaml`: carga por pread, greedy, thinking desligado, `--limit`; valida o CSV (todos os IDs, sem duplicados, sem vazios); roda em CPU com modelo mini | feito em CPU: `predict.py` + `src/model/load.py` (pread) + `configs/infer.yaml`; modelo mini com o tokenizer real: CSV válido, parada em `<|im_end|>` conferida, retomada por `.parcial.jsonl`; revisão 0 bloqueantes; `make infer-kit` empacota para a VM |
| D. Baselines na VM | orquestrador (Chrome) | 2 CSVs (prompt simples e "responda curto") gerados na VM e validados, tempo por pergunta medido | feito (16/12 21:53): simples 40/40, 47,1 tokens, 8 cortadas em 64, 2,31 s/pergunta; curto 40/40, 32,4 tokens, 0 cortadas, 1,64 s/pergunta; carga 7 s; os 2 CSVs válidos; `submissions/baseline_curto.csv` trazido (sha confere) |
| E. Submissão | orquestrador com o "sim" do Felipe | Nota pública em `submissoes.md` e em `docs/03-avaliacao.md` | feito: `baseline_curto.csv` enviado pelo Felipe, **0,17510** público (3º de 4); registrado em `submissoes.md`, `03-avaliacao.md` e EXP-000 |
| F. Fechar MVP 1.5 | orquestrador | ADR-0002 e `docs/04-treino.md` com o veredito da VM (carga por pread) | feito (ADR-0002 aceito) |

## Plano menor: MVP 3 (extração v0)

Fonte: aba Data do Kaggle, 1002 arquivos, 313,61 MB, pastas `aneel/` e `cemig/`, tipos json, pdf, docx e mais 3 (visto em 16/12). A extração roda no Mac; os documentos brutos não vão para o git nem para a VM.

| Etapa | Quem | Pronto quando | Status |
| --- | --- | --- | --- |
| A. Baixar os documentos | Felipe (login no Kaggle) + orquestrador (Chrome) | Os 1002 arquivos em `data/raw/aneel/` e `data/raw/cemig/`, com contagem e tamanho conferidos contra a página | feito (16/12): zip de 266,9 MB (sha256 a743aa61…), 1002 entradas e 313,61 MB descompactados, iguais à página; aneel 800 arquivos (46 MB: 425 json, 210 pdf, 164 docx, 1 doc), cemig 200 arquivos (255 MB: 100 pdf, 100 md); test.csv e sample_submission.csv do zip idênticos aos locais; extraído com `zipfile` (nomes UTF-8), pastas aninhadas mantidas como vieram, `data/raw/` sem permissão de escrita |
| B. Inventário | orquestrador | Tabela por fonte × formato (quantidade, MB, páginas); amostra de 3 arquivos de cada formato aberta; escolha do extrator por formato (ADR-0003 se houver alternativa real) | feito: inventário em `02-dados.md`; ADR-0003 proposto (aguarda OK do Felipe) |
| C. Extração | orquestrador | `src/data/extract.py` + `configs/data.yaml`, `--limit`, um extrator por formato, cabeçalho/rodapé removidos, falhas registradas sem parar; `data/interim/docs.jsonl` (id, fonte, título, texto) | feito: 900 documentos e 1 falha (xlsx), 11,0 M caracteres em 23 s; 14 testes em `tests/test_extract.py` (119 no total) |
| D. Conferência | orquestrador + revisor | 100% dos arquivos com registro ou falha explicada; estatísticas por fonte; 5 documentos comparados com o original; `02-dados.md` atualizado; revisor com 0 bloqueantes | feito: 1000/1000 arquivos com registro (900 docs, 1 falha xlsx, 99 PDFs cobertos pelo `.md`); 5 docs comparados com o original (PDF ANEEL, ND 2.1 escaneado, RT-117, docx vs `textutil` 165/165, json 425/425); 2 perdas achadas na conferência (caixas de texto do Word, regra de repetição) e 3 rodadas do revisor (3 → 1 → 0 bloqueantes); 142 testes |
| E. Fechar | orquestrador | Tabela de estatísticas + taxa de falha; commit; OK do Felipe | feito: OK do Felipe (17/12); commit na branch `mvp-2-baseline` |
