# Plano

Fonte de verdade de onde estamos. Hierarquia: **Fase → MVP → Etapa → Agente/tarefa**.
Status: `feito` · `agora` · `a fazer` · `bloqueado`. Atualize ao iniciar e ao concluir cada etapa.

**Prazo: 10/01/2027.** Entregar vem antes de melhorar: o MVP 7 publica um modelo cedo, e dali em diante sempre existe uma versão entregável. Nos 3 últimos dias não entra modelo novo.

**Git:** o PR #2 leva o EXP-002; o resto vai numa branch só (`mvp-6-formato-da-prova`, PR #3), com um commit por etapa.

## Plano maior

| Fase | MVP | Pronto quando | Entrega visual + material | Status |
| --- | --- | --- | --- | --- |
| 1. Começar | MVP 1: repositório e docs | Kit de docs no repo, `CLAUDE.md` ativo | Árvore do repo + `docs/` | feito |
| 1. Começar | **MVP 1.5: VM validada** | Relatório responde as 4 perguntas com evidência; ADR-0002 aceito | Semáforo + curva de memória; `relatorio.md` | feito (ADR-0002 aceito em 16/12) |
| 1. Começar | MVP 2: baseline + métrica | Submissão sem treino no Kaggle com nota pública registrada; `token_f1` com um teste por regra descrita pelo Kaggle (sem gabarito local, a comparação local × Kaggle fica para o MVP 4) | Tabela baseline (prompt × nota pública); `submissoes.md` | feito (0,17510 público; OK do Felipe em 16/12) |
| 1. Começar | MVP 3: extração v0 | 100% dos documentos em `docs.jsonl`, com taxa de falha registrada | Estatísticas por fonte; `02-dados.md` | feito (17/12, OK do Felipe): 900 docs, 1 falha (0,1%), 11,6 M caracteres |
| 2. Melhorar | MVP 4: pares P&R v1 + validação | Pares de treino e validação separados por documento, com estatísticas | Histograma do tamanho das respostas; `qa_*.jsonl` | feito (20/12, OK do Felipe): 4.226/469 pares; Lumi base 0,1377 na `qa_val` (ANEEL 0,174 · CEMIG 0,124); 51% do corpus fica para depois |
| 2. Melhorar | MVP 5: primeiro LoRA bf16 (ADR-0002) | Token F1 na validação acima do baseline | Curva de loss + tabela comparativa; `EXP-001` | feito (20/12, OK do Felipe): **0,2408** na `qa_val` e **0,31003** no Kaggle (base 0,17510) |
| 2. Melhorar | MVP 6: iteração por erros e formato da prova | Ganho registrado sobre o MVP 5, medido no perfil oficial | Tabela de erros por tipo; diagnóstico; `EXP-002` a `EXP-004` | agora: Etapas A, B, C, D.2, E e F feitas. O EXP-004 ganha do EXP-002 no perfil oficial nas três validações (vistos 0,3413, novos 0,2954, memória 0,966); falta o registro do EXP-003 (Felipe) e os merges dos PRs #2 e #3 |
| 2. Melhorar | MVP 6.5: dados novos | ≥ 85% de pares certos na conferência à mão; validação no estilo da prova; documentos da prioridade 1 cobertos; modelo que **ganha** do anterior | Tabela de cobertura por tipo; `EXP-005` | agora: Etapas B e C (`val_prova` e prioridade 1 na fila da GPU) |
| 3. Entregar | MVP 7: primeiro modelo publicado | Modelo completo no HF, com o LoRA somado, carrega e roda num ambiente limpo seguindo só o model card | Model card; manifesto de arquitetura; links HF + GitHub | a fazer |
| 2. Melhorar | MVP 7.5: cobertura completa | Prioridades 2 e 3 cobertas; modelo publicado trocado se o novo ganhar | `EXP-006` em diante | a fazer |
| 3. Entregar | MVP 8: entrega final | Formulário enviado até 10/01 com os SHAs completos | README, dados versionados, tabela final de experimentos | a fazer |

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

## Plano menor: MVP 4 (pares P&R v1 + validação)

Ponto de partida: `data/interim/docs.jsonl` (900 documentos, 11,6 M caracteres). Não há pares prontos. As perguntas do `test.csv` (só a forma, sem responder nada) têm mediana de 18 palavras e metade cita o número do ato ou da norma: a pergunta gerada precisa ser autocontida e dizer de que documento fala. Treino sem contexto (pergunta → resposta curta), porque não sabemos se RAG vale na inferência (pergunta em aberto em `00-competicao.md`).

| Etapa | Quem | Pronto quando | Status |
| --- | --- | --- | --- |
| A. Regras e gerador | orquestrador (lê a página Rules do Kaggle pelo Chrome) + **Felipe decide** | ADR-0004 aceito: que modelo gera os pares, com termos de uso registrados em `02-dados.md`; o que as regras dizem sobre modelos externos e dados sintéticos, citado | feito (17/12): ADR-0004 aceito; regras lidas (só as respostas enviadas precisam ser do nosso modelo); piloto compara um modelo aberto Apache-2.0 com o Lumi |
| B. Chunking | orquestrador | `src/data/chunk.py` + `configs/data.yaml`, `--limit`: quebra por artigo, seção e parágrafo, linhas longas cortadas; `data/interim/chunks.jsonl` com `doc_id`; 0 chunk acima do limite (teste) | feito (17/12): 7.710 chunks de 900 documentos, 0 acima do limite, 0 texto perdido; 8 testes em `tests/test_chunk.py` (150 no total) |
| C. Piloto (portão) | orquestrador + revisor + **Felipe olha 20 pares** | `src/data/make_qa.py` em 50 chunks variados (ANEEL ato/anexo, CEMIG norma/tabela) → ~150 pares, com filtros automáticos: resposta ancorada no trecho, resposta curta (limite no YAML), pergunta cita o documento, sem duplicata. O revisor confere 100% do piloto contra o trecho: **≥ 85% corretos e úteis** para seguir | agora (rodada 2 do piloto): rodada 1 em 17/12 com Qwen3-8B 87/131 corretos e úteis (66,4%; ANEEL 72%, CEMIG 57%), abaixo dos 85%. Erros: tabela sem cabeçalho, resposta parcial, pergunta sem a condição, premissa falsa, prefixo "Processo nº". Gerador agora é só o Qwen3-8B (decisão do Felipe em 18/12, nota no ADR-0004). Rodadas em `reports/qa/piloto_rodadas.md` |
| C.2 Rodada 2 do piloto | orquestrador + revisor | Gerador corrigido, um erro por vez, no máximo 3 rodadas: contexto de tabela no chunk, resposta copiada do trecho (filtro literal), pergunta com a condição, limpeza de rótulos, ida e volta com Token F1 ≥ 0,6. Cada rodada: piloto nos mesmos 50 chunks na VM, revisor em 100% e uma linha em `reports/qa/piloto_rodadas.md`. **≥ 85% corretos e úteis** | feito (18/12): 3 rodadas; a melhor, r3, mediu 80,0% com ida e volta (56/70). Portão baixado para 80% pelo Felipe (ADR-0005) |
| D. Escala e split | orquestrador (job de GPU com estimativa e OK antes, se passar de 15 min) | Pares do corpus todo; split **por documento**, seed 42, ~10% dos documentos na validação (300 a 500 pares); `data/processed/qa_train.jsonl` e `qa_val.jsonl`; teste com 0 documento nos dois; estatísticas + histograma do tamanho das respostas em `02-dados.md` | feito em parte (20/12): 3.608 dos 7.414 chunks (49%) → 4.695 pares (ida e volta); split 4.226 treino / 469 validação, 0 documento nos dois; estatísticas e histograma em `02-dados.md`. ❌ "corpus todo": faltam 3.806 chunks (~9 h de GPU), decisão do Felipe |
| E. Validação local e fechar | orquestrador (VM pelo Chrome) + revisor | Lumi sem treino (prompt do EXP-000) roda na `qa_val`: Token F1 local registrado ao lado do 0,17510 do Kaggle; revisor com 0 bloqueantes; docs, commit e OK do Felipe | feito em parte (20/12): Lumi sem treino na `qa_val` (469): **Token F1 0,1377** (ANEEL 0,174 · CEMIG 0,124) ao lado do 0,17510 do Kaggle; `scripts/eval/val_vm.sh`; revisor com 0 bloqueantes (3 de 4 notas corrigidas em `0ea76ba`). OK do Felipe (20/12, "Pode seguir") |

## Plano menor: MVP 5 (primeiro LoRA bf16), começou em 20/12 (OK do Felipe)

Depende do MVP 4: `qa_train.jsonl` e `qa_val.jsonl` prontos e o Token F1 local do Lumi base (Etapa E) registrado. Método do ADR-0002: LoRA em bf16, loss só na resposta, carga por pread.

| Etapa | Quem | Pronto quando | Status |
| --- | --- | --- | --- |
| 0. Esqueleto em CPU | orquestrador | `src/train/sft.py` + `configs/train/lora_bf16.yaml` + `src/model/mini.py`; teste ponta a ponta no modelo mini com `--limit 8` (treino → adapter → `src.eval.run --adapter`); retomada por checkpoint testada | feito (18/12): 5 testes em `tests/test_sft.py`, 184 no total; retomada conferida depois de uma queda simulada |
| A. Teste pequeno na VM | orquestrador (VM pelo Chrome) | `--limit 50`, menos de 15 min: a loss cai, o adapter carrega no `src.eval.run`, o pico de memória fica dentro do vigia (RAM < 80% do cgroup); segundos por passo medidos | feito (20/12): 50 pares, 14 passos em 80 s (4,3 s/passo, lote efetivo 8); eval_loss 1,995 → 1,957 → 1,949; RAM de pico 4,8 de 10 GB (48%); adapter de 17 M parâmetros carrega no `src.eval.run` (10 perguntas: respostas de 19 → 4,9 tokens). Achado: o peft 0.22 recusa `out_proj` no Mamba, tirado da config (`61246cf`) |
| B. Estimativa e OK | orquestrador + **time aprova** | Config final, tempo estimado da época (s/passo × passos) e plano de retomada. Job acima de 15 min só com OK; acima de 6 h, nunca de uma vez | feito (20/12): estimativa de ~1 h 45 min; OK do Felipe |
| C. Treino completo | orquestrador (job de GPU) | Treino até o fim, com retomada se cair; `outputs/exp-001/` com o adapter, `loss.csv` e `train.json`; só o adapter, sem o modelo base | feito (20/12, 16:48–18:33): 1.058 passos, train_loss 1,48, eval_loss 2,009 → 1,724, RAM 5,4 de 10 GB; `outputs/exp-001` na VM |
| D. Avaliação e registro | orquestrador + revisor | `src.eval.run --adapter outputs/exp-001` na `qa_val`, com Token F1 **acima do Lumi base** (Etapa E do MVP 4); `EXP-001` com curva de loss e tabela comparativa; revisor com 0 bloqueantes | feito: Token F1 **0,2408** na `qa_val` (ANEEL 0,299 · CEMIG 0,219) contra 0,1377 do Lumi base; `EXP-001`; CSV `exp-001_curto.csv` enviado pelo Felipe: **0,31003** no Kaggle (base 0,17510); revisor: 1 bloqueante na 1ª rodada (retomada do predict sem assinatura, corrigido em `34bec01`), 0 na 2ª |
| E. Fechar | orquestrador + **Felipe** | Docs, commit, OK do Felipe. A submissão no Kaggle só com o OK dele | feito (20/12): OK do Felipe |

## Plano menor: MVP 6 (iteração por erros), proposto em 20/12

Parte do EXP-001 (0,2408 na `qa_val`, 0,31003 no Kaggle). Réguas: a `qa_val` v1 (sha `d2100756`, documentos não vistos) e, a partir da Etapa B, a `qa_val_vistos` (pares fora do treino de documentos vistos, o mais perto do que o Kaggle pergunta), sempre também por fonte; só vai ao Kaggle o que passar o EXP-001 na validação. Gerar os outros 51% do corpus fica para um MVP próprio (6.5), porque são ~9 h de GPU e mudam o split.

| Etapa | Quem | Pronto quando | Status |
| --- | --- | --- | --- |
| A. Erros por tipo | orquestrador | `src/eval/erros.py` (`--limit`, sem GPU) lê `preds.jsonl` do EXP-000 e do EXP-001 e classifica cada par pelo tipo do gabarito (número/valor, data, sigla ou nome de norma, lista, texto) e pelo erro (vazio, errado, parcial, longo demais); tabela F1 × tipo × fonte em `docs/experimentos/EXP-001`, com 20 exemplos de erro lidos à mão; testes das regras | feito (20/12): tabela no `EXP-001`; formato resolvido (1% longo, 0% vazio), 91% parcial ou errado com fato trocado; a `qa_val` (documentos não vistos) não mede os fatos que o Kaggle pergunta |
| B. Validação de documentos vistos | orquestrador (sem GPU) | `make_qa split` separa ~10% dos pares de treino (por fonte, seed 42) em `qa_val_vistos.jsonl` e grava `qa_train_menos_vistos.jsonl`; `qa_train` e `qa_val` ficam byte a byte iguais (EXP-001 reproduzível); testes; stats de quantos pares vistos têm irmão do mesmo chunk no treino | feito (20/12): 423 pares (ANEEL 200, CEMIG 223), 3.803 no treino; 415 com o documento e 329 com o chunk no treino; `qa_train`/`qa_val` com o mesmo sha; adapter por época (`salvar_por_epoca`), `VAL=` no `val_vm.sh`, `exp002_3ep.yaml`; 231 testes |
| C. Quantas épocas guardam os fatos | orquestrador (VM, ~3 h, com OK) | EXP-002: config do EXP-001 com `qa_train_menos_vistos`, 3 épocas, um checkpoint por época; Token F1 de cada época na `qa_val` e na `qa_val_vistos`; escolhe o número de épocas | feito (21/12, 12:16–15:13): 1.428 passos em 2 h 20 min e 6 avaliações. A 3ª época é a melhor nas duas validações: 0,2107 → 0,2405 → **0,2544** na `qa_val` e 0,2274 → 0,2729 → **0,2885** na `qa_val_vistos`. O F1 ainda sobe, então 3 é o mínimo, não o ideal. `EXP-002` registrado com erros por tipo |
| D. Modelo final → Kaggle | orquestrador (VM, com OK) + **Felipe envia** | Treino com todos os pares (treino + vistos + `qa_val`) no número de épocas de C (3); CSV com predict assinado; o Felipe envia; nota em `submissoes.md`. Sem validação local possível (tudo vira treino): só vai se C mostrar ganho na `qa_val_vistos` sem perder na `qa_val` (mostrou) | agora (21/12): EXP-003 treinando desde 16:17, com os 4.695 pares e o formato antigo |
| D.2 Medir e treinar como a prova pede | Yago (com o Claude) | Regulamento nos docs; validação no perfil oficial; causas do erro separadas; treino mais rápido com a conta conferida; nome e apelidos dos 900 documentos; perguntas reescritas no formato da prova | feito (21/12): perfil oficial **0,2852** nos vistos (empate com o prompt antigo); repetição infinita se o avaliador só parar em `</s>` (F1 0,087), corrigida no treino com o fim duplo; perguntas do treino valem 0,490 iguais e 0,449 reescritas; treino 1,66× mais rápido (`chunk_size` 64); catálogo de 900 documentos; 12.261 perguntas de 4.107 fatos; `comparar.py` diz se a diferença é sorte |
| E. EXP-004, os mesmos fatos no formato da prova | Yago (VM) | Mesmos fatos do EXP-002, 3 redações por fato, só a pergunta, fim duplo, 4 épocas; cada época medida no perfil oficial contra o EXP-002 | feito (21/12): 6.132 passos em 1 h 51 min. Contra o EXP-002, ganha nos vistos (0,2791 → **0,3413**), nos novos (0,2455 → **0,2954**) e na memória (0,416 → **0,966**), com intervalo acima de zero; nenhuma resposta cortada no limite. CSV do Kaggle da 4ª época na fila. Registro em [`EXP-004`](experimentos/EXP-004-formato-da-prova.md), no PR da entrega 3 |
| F. Fechar | Yago + **time faz o merge** | Docs e PR da entrega 2 | feito (21/12): PR #3, empilhado sobre o #2 |

## Plano menor: MVP 6.5 (dados novos), começou em 21/12

O diagnóstico do MVP 6 mostrou o caminho: a nota é cobertura × memória. As perguntas públicas da ANEEL são todas sobre documentos da prioridade 1, que têm 7% dos nossos pares.

| Etapa | Quem | Pronto quando | Status |
| --- | --- | --- | --- |
| A. Gerador (portão) | Yago (VM) | `src/data/fatos.py`: fato com evidência, resposta curta e 3 perguntas, citando o documento como a prova cita. Gemma-4-26B-A4B e Qwen3.6-35B-A3B nos mesmos 56 alvos; **≥ 85% corretos** em 100 pares conferidos contra o texto; ADR-0006 | feito (21/12): os dois acertaram 50 de 50 na conferência à mão; o Gemma gera o treino (respostas mais curtas, perguntas mais variadas) e o Qwen a `val_prova` ([ADR-0006](decisoes/0006-gerador-de-fatos.md)); corrigido o nome duplicado em 48 perguntas |
| B. `val_prova` | Yago + **time confere 20 pares cada** | ~300 perguntas feitas pelo segundo colocado do piloto, meio ANEEL e meio CEMIG, conferidas; arquivo congelado com sha; nenhuma no treino | agora: 154 perguntas conferidas e congeladas (95 da ANEEL e 59 da CEMIG; sha `8c44d615`), em vez de ~300 meio a meio, porque o Qwen aprovou só 159 fatos. As réguas do EXP-004 e do EXP-002 rodam de novo na val corrigida (a primeira versão trazia as três redações emendadas). Falta a conferência do time (`docs/val_prova/`) e decidir se a val cresce |
| C. Prioridade 1 | Yago (VM, até 14 h) | Fatos dos 185 documentos da prioridade 1; cobertura publicada em `02-dados.md` | agora: na fila da GPU, com o Gemma (`p1-aneel` 536 alvos e `p1-cemig` 2.973). Medido em 21/12: 7 s por trecho para gerar e outro tanto para conferir, ~13 h no total. Limite aprovado pelo Yago em 21/12: até 14 h, com a CEMIG rodando até 12 h para terminar inteira. 16 conversas ao mesmo tempo estouram a RAM |
| C.2 Textos de leitura | Yago (sem GPU) | `src/data/leitura.py`: os documentos da prioridade 1 em passagens curtas com o nome do documento, prontos para o EXP-006 | feito (21/12): 12.180 passagens de 185 documentos; o `sft.py` treina com textos e perguntas juntos |
| D. EXP-005 | Yago (VM, até 5 h) | EXP-004 + prioridade 1, comparado na `val_prova` | a fazer: na fila da VM, começa sozinho quando a prioridade 1 terminar (`montar-exp005`, `exp-005` com 4 épocas e as avaliações). Filtro de contaminação só tira a gêmea do mesmo documento |
| E. Fechar | Yago + **time faz o merge** | `EXP-005`, docs, PR | a fazer |

## Plano menor: MVP 7, 7.5 e 8

| MVP | Etapa | Pronto quando | Status |
| --- | --- | --- | --- |
| 7 | A. Somar o LoRA | `src/model/fundir.py`: modelo completo em BF16, mesma resposta que o adaptador em 50 perguntas, manifesto 42/42 | agora: código e testes prontos; falta rodar com o modelo real |
| 7 | B. Publicar | Conta e token do Hugging Face definidos pelo time; model card; dados versionados | a fazer |
| 7 | C. Testar de fora | Baixar em ambiente limpo só com o model card; teste oficial de compatibilidade | a fazer |
| 7.5 | A. Prioridades 2 e 3 | Fatos de despachos, especificações, votos e anexos | a fazer |
| 7.5 | B. Receita | Um experimento por pergunta: textos de leitura, LoRA maior, número de épocas | a fazer |
| 7.5 | C. Modelo final | Melhor receita com todos os dados, publicada se ganhar | a fazer |
| 8 | A. Reproduzir | README com os comandos, testado do zero | a fazer |
| 8 | B. Entregar | `/checar-entrega` sem pendência; formulário enviado pelo time | a fazer |
