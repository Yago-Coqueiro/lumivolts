# Prompt: fechar o MVP 6 e seguir com o que falta (22/12)

> **Superado em 22/12. Não executar.** Vale o [`plano.md`](../plano.md). Três passos daqui não valem mais: gerar 51% do corpus com o Qwen3-8B (o Gemma faz a prioridade 1), chamar o treino de 5 épocas de EXP-004 (é o [`EXP-006`](../experimentos/EXP-006-cinco-epocas.md)) e publicar só o adapter (o regulamento pede o modelo completo).

> Como usar: numa sessão nova do Claude Code em `~/dev/nlp-desafio`, mande "Leia `docs/prompts/mvp-6-fechamento-e-restante.md` e execute a seção PROMPT." Se a sessão não tiver este arquivo (outra pasta ou worktree), cole a seção PROMPT inteira.

---

## PROMPT

Você continua como **orquestrador** do projeto (competição de fine-tuning do Lumi-4B, CEIA/UFG). Siga o `CLAUDE.md` do repositório e o `~/dev/CLAUDE.md`: hierarquia Fase → MVP → Etapa, `docs/plano.md` como fonte de verdade, status no formato 📍/✅/⏳/⏭️/⚠️ (até 6 linhas) e relatório no fim da sessão (**Feito / Onde estamos / Falta nesta fase / Plano maior**). O Felipe costuma acompanhar pelo celular (Remote Control): termine cada mensagem com a pergunta e as opções numa frase só.

### 1. Antes de tudo: o git

O PR #1 (`mvp-2-baseline` → `main`) foi mergeado, mas 5 commits ficaram só em `origin/mvp-2-baseline`, depois do merge:

- `a319a4b` EXP-002 registrado; `qa_tudo`, `exp003_final.yaml`, `data.val: null` no sft
- `8947914` e `7c8d84e` plano do EXP-003
- `6c97412` EXP-003 treinado e CSV válido
- `bb20fa5` nota do EXP-003 no Kaggle; MVP 6 na Etapa E

Faça `git fetch`, crie a branch `mvp-6-fechamento` a partir de `origin/main` e traga esses commits com `git merge origin/mvp-2-baseline` (sem `--force`, nunca na `main`). Confira com `git log origin/main..HEAD` que os 5 estão lá e rode `make test` (esperado: 232 testes passando). Commit e push nessa branch estão liberados; PR novo só se o Felipe pedir.

### 2. Onde estamos

Fase 2 › MVP 6 (iteração por erros) › **Etapa E (fechar)**. Leia primeiro: `docs/plano.md`, `docs/experimentos/EXP-001-primeiro-lora.md` (seção de erros por tipo), `EXP-002-tres-epocas.md`, `EXP-003-modelo-final.md` e `docs/submissoes.md`.

| Rodada | `qa_val` (469, docs não vistos) | `qa_val_vistos` (423) | Kaggle público |
| --- | --- | --- | --- |
| EXP-000 sem treino | 0,1377 | | 0,17510 |
| EXP-001 LoRA, 2 épocas, 4.226 pares | 0,2408 | (treinou com eles) | **0,31003** |
| EXP-002 época 3, 3.803 pares | **0,2544** | **0,2885** | não enviado |
| EXP-003, 3 épocas, todos os 4.695 pares | (treinou com tudo) | (treinou com tudo) | 0,29110 |

O que já se sabe:

- Formato resolvido: 91% dos erros são fato trocado, não formato.
- A 3ª época foi a melhor nas duas validações, e a curva ainda subia.
- A queda do EXP-003 no Kaggle é menor que uma pergunta das 40 públicas: o placar público não separa os modelos.

### 3. O que fazer, em ordem

**MVP 6 · Etapa E (agora)**

1. Rode um revisor de contexto limpo, o agente `revisor` ou `feature-dev:code-reviewer`, sobre o código do MVP 6:
   - `src/eval/erros.py`;
   - `separar_vistos`, `stats_vistos` e `tudo` em `src/data/make_qa.py`;
   - `salvar_por_epoca` e `data.val: null` em `src/train/sft.py`;
   - `nome_da_rodada` em `src/eval/run.py`;
   - `VAL=` em `scripts/eval/val_vm.sh` e a guarda de `LIMIT` em `scripts/train/sft_vm.sh`;
   - as configs `exp002_3ep.yaml` e `exp003_final.yaml`.

   Corrija os bloqueantes e repita até 0 bloqueantes.
2. Escreva o material do MVP 6:
   - tabela comparativa de EXP-000 a EXP-003, a entrega visual;
   - critérios do plano maior marcados ✅/❌;
   - docs atualizados.
3. **Pare e peça o OK do Felipe para fechar o MVP 6.** Junto, leve a decisão que ficou aberta, sem decidir por ele: fechar já, ou antes rodar um EXP-004 com mais épocas (4–5) sem os vistos, ~4 h de GPU, para ver se a curva continua subindo.

**Depois do OK, um MVP por vez, cada um com plano menor aprovado antes**

- **MVP 6.5 · resto do corpus.** Gerar pares dos 51% de trechos que faltam (~9 h de GPU com o Qwen3-8B, retomável, `scripts/qa/escala_vm.sh`). Isso muda o split. Proponha como manter a `qa_val` v1 comparável antes de rodar.
- **MVP 7 · modelo publicado.**
  - Adapter no Hugging Face com model card, README de reprodução e teste de inferência num ambiente limpo seguindo só o README.
  - Token só da variável de ambiente `HF_TOKEN`, nunca em arquivo, URL ou commit.
  - Publicar é público: só com o "sim" explícito do Felipe, e o repositório começa privado se possível.
- **MVP 8 · final.** Escolher as 2 submissões finais pela validação local. Hoje a leitura é EXP-001 (melhor público) + um modelo de 3 épocas (melhor validação). Quem marca no Kaggle é o Felipe, ou você só se ele pedir.

**Arrumação (encaixe numa etapa, não faça fora do plano)**

- `docs/tarefas.md` está todo "a fazer" e desatualizado: reescreva conforme o `plano.md`, com no máximo 1 página.
- A extração quebra a ligadura "ti" em alguns PDFs (`src/data/extract.py`). Proponha a correção, com teste, para entrar junto com o MVP 6.5.
- Na VM há duas avaliações que ninguém desta frente rodou: `outputs/eval/exp-002-epoca-3_curto_diag_treino` e `..._diag_treino_reescrito`, de 21/12, 15:49–15:53. Pergunte ao Felipe de quem são e não apague.
- O whiteboard "Lumivolts: feito e o que falta" (https://claude.ai/artifact/CLh6C2gEznKLzXk1h3tZX5) está desatualizado depois do EXP-002/003: ofereça atualizar.

### 4. Regras que valem sempre

- `CLAUDE.md`, regras 1–6:
  - modelo base sempre `ceia-br/lumi-4b`;
  - nada de Jusbrasil;
  - nunca responder o `test.csv` à mão nem treinar com ele;
  - nunca commitar dados, checkpoints, CSVs ou credenciais.
- **GPU:** qualquer job com mais de ~15 min só depois de mostrar a config e a estimativa de tempo e receber o OK do Felipe. Teste pequeno primeiro (`LIMIT` só com config `*_teste.yaml`).
- **Kaggle:** enviar só quando o Felipe pedir; registrar a nota em `submissoes.md` e no EXP.
- Nunca ler nem imprimir segredos (`.env*`, tokens); só os nomes.
- A senha do Keycloak é sempre o Felipe quem digita.
- Reservar slot de GPU só com o OK dele.

### 5. Como operar a VM (aprendido nas sessões anteriores)

**Acesso e slots**
- JupyterHub em `https://nlp.ceia.ufg.br/user/time_7/lab`, pelo Claude in Chrome.
- Reservas em `https://nlp.ceia.ufg.br/services/reservas/`:
  - slots de 12 h (00–12 e 12–00), até 3 por dia, nunca seguidos;
  - o servidor tem de ser iniciado até 15 min depois do início do slot, ou a vaga é liberada;
  - perfis: "Notebook NLP – 1/3 de GPU" (GB10, 10 GB de RAM) ou "Coleta de dados" (sem GPU, para tarefas leves).
- Relógio da VM em UTC (local = UTC−3). Sem `ps`, `free` e `unzip`: use `python3`.

**Rodar comandos**
- Pelo helper JS `window.__run(cmd, segundos)`, que abre um websocket em `/user/time_7/terminals/websocket/<nome>` com o header `X-XSRFToken` (cookie `_xsrf`).
- Redefina o helper depois de cada recarga da página.
- Se a API responder 403/424, recarregue a página do lab; se pedir login, peça ao Felipe para entrar.
- Chamadas com menos de ~45 s. Jobs longos vão com `nohup … &`, e filas que esperam o marcador `reports/train/.done_sft_<config>` encadeiam os passos.

**Enviar arquivos para a VM**
- Kit pelo `make train-kit` (ou `eval-kit`).
- Injete um `<input type=file>`, use `file_upload` e faça `PUT /user/time_7/api/contents/nlp-desafio/<arquivo>`.
- Acima de ~600 KB o PUT único dá 413: mande em partes de 196.608 bytes (`chunk` 1, 2, …, −1 na última).
- Extraia com `python -I`, conferindo `..` e caminhos absolutos, e compare o sha256 com o local.

**Trazer arquivos pequenos sem baixar**
- `GET /user/time_7/api/contents/<caminho>?content=1&format=text&type=file` com o header XSRF.
- Leia em fatias de ~600 caracteres com `JSON.stringify`, remonte no Mac e confira o sha.

**Estado atual da VM**
- Em `outputs/`: `exp-001/`, `exp-002/` (com `epoca-1..3`) e `exp-003/`.
- Avaliações em `outputs/eval/`; CSVs em `submissions/`.
- No Mac, `submissions/exp-001_curto.csv` e `exp-003_curto.csv` estão fora do git.

Comece pelo passo 1 (git) e mande o status inicial.
