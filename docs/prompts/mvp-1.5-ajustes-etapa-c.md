# Prompt: ajustes da Etapa C, kit da VM e GitHub (MVP 1.5)

> Como usar: no Claude Code, mande "Leia `docs/prompts/mvp-1.5-ajustes-etapa-c.md` e execute a seção PROMPT."

---

## PROMPT

Continue como **orquestrador** do MVP 1.5, seguindo o protocolo "Plano e comunicação" do `CLAUDE.md` (status no formato fixo e `docs/plano.md` atualizado a cada etapa).

### 1. Decisão: OK para mover os comandos

Aprovado. Encaixe na Etapa 0: mova `setup/claude-commands/*.md` para `.claude/commands/`, apague `setup/` e tire o item da seção "Fora do plano" do `docs/plano.md`.

### 2. Ajustar os scripts (enxugar sem perder o objetivo)

O kit ficou grande demais para uma validação (`03_lumi_smoke.py` ≈ 70 KB, `04_kernels.sh` ≈ 57 KB). Na VM, código a mais significa mais chance de erro. Enxugue mantendo **só** o que responde às 4 perguntas do relatório (memória, PyTorch, Lumi bf16/4-bit, kernels Mamba) e o veredito.

**Mantenha:**
- as travas do teste de memória (parada em 80% do `memory.max`, subprocesso, vigia em 85%, teto de 60 GB);
- etapas idempotentes com `.done_<etapa>`, `--force` e `--dry-run`;
- os JSONs de saída no formato do `scripts/vm/CONTRATOS.md` e o relatório com semáforo e curva;
- tudo gravando em `/home/jovyan`, sem root, curl ou tmux.

**Corte:** caminhos alternativos que não mudam o veredito, logs e heurísticas redundantes, validações duplicadas entre scripts (centralize no `vmlib.py` / `lib.sh`) e opções que ninguém vai usar.

**Metas:**
- cada script com **até ~400 linhas**;
- o kit inteiro (`scripts/vm/`) com **até ~80 KB**.

Se alguma meta não der sem perder uma das 4 respostas, explique em uma linha e siga.

**Antes de cortar**, mostre uma tabela com tamanho atual (linhas e KB) por arquivo e o que pretende remover de cada um. Depois de cortar, mostre a mesma tabela com antes e depois.

**Depois de cortar:**
- `bash -n` e `py_compile` em tudo;
- `--dry-run` de cada etapa;
- os testes com as fixtures (`tests/test_make_report.py`) passando nos dois cenários (`conta_no_cgroup` e `nao_conta`);
- o revisor roda de novo, em contexto limpo, até zero itens bloqueantes.

Atualize o `CONTRATOS.md` e o `scripts/vm/README.md` se algo mudou.

### 3. Regenerar o kit da VM

- Só depois da revisão limpa, regenere o `vm_kit.zip` (`make vm-kit`).
- Confirme que **cada arquivo do zip é idêntico** ao do repositório (compare o conteúdo) e mostre o resultado ("12/12 iguais").
- Coloque `vm_kit.zip` no `.gitignore`: é um artefato gerado, não vai para o git.

### 4. Repositório no GitHub

Remoto: `https://github.com/Yago-Coqueiro/lumivolts.git`

1. Confira o `.gitignore`. Ele precisa cobrir `.venv/`, `.pytest_cache/`, `__pycache__/`, `.env`, `data/` (exceto `.gitkeep`), `outputs/`, `submissions/`, `reports/` e `vm_kit.zip`.
2. Antes do primeiro commit, procure segredos em todos os arquivos que vão entrar (tokens do HF, Kaggle, W&B, chaves de API). Se achar algo, **pare** e me avise sem mostrar o valor.
3. Rode `git init -b main`, `git add` e um primeiro commit com a mensagem `MVP 1.5: docs, plano e kit de validação da VM`.
4. Adicione o remoto `origin` e verifique se ele já tem commits (`git ls-remote origin`).
   - **Vazio:** `git push -u origin main`.
   - **Já tem conteúdo:** **não force**. Pare e me mostre o que existe lá (branches e últimos commits), com uma proposta para juntar.
5. Se o push falhar por autenticação, pare e me diga o que configurar (`gh auth login` ou credencial do git). Nunca coloque um token em arquivo ou na URL do remoto.

### 5. Fechar a etapa

- Etapa C como `feito` no `docs/plano.md`, Etapa D como `agora`.
- `docs/tarefas.md` com "Rodar kit de validação na VM" como próxima tarefa humana.
- Status final no formato fixo. Acrescente:
  - a tabela antes/depois dos scripts;
  - o resultado da comparação do zip;
  - o link do commit no GitHub;
  - **o passo da Etapa D em até 4 linhas**: como levar o kit para a VM e o comando para rodar.

Não rode nada que precise de GPU na sua máquina. Não invente resultados da VM.
