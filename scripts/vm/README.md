# Kit de validação da VM: passo a passo

O kit descobre o que dá para fazer na VM do CEIA (memória da GPU, PyTorch, Lumi em bf16 e 4-bit, kernels Mamba) e gera um relatório com veredito: **QLoRA**, **LoRA bf16**, **treinar fora da VM** ou **inconclusivo** (com as etapas a refazer).

Não precisa de root e grava tudo em `/home/jovyan`. Leva de ~40 min a ~2,5 h. Pode parar e retomar: cada etapa concluída grava `reports/vm/.done_<etapa>` e é pulada na próxima vez.

## 1. Levar o kit para a VM

1. Na sua máquina, na raiz do repositório: `make vm-kit` (gera `vm_kit.zip`, só scripts e docs do kit).
2. No JupyterLab da equipe (`https://nlp.ceia.ufg.br/user/time_7/lab`), crie a pasta `nlp-desafio` na home e suba o `vm_kit.zip` nela.
3. **File › New › Terminal**:
   ```bash
   cd ~/nlp-desafio && python3 -m zipfile -e vm_kit.zip .
   ```

Com git na VM, um `git clone` do repositório dentro de `/home/jovyan` também serve.

**Não exporte `HF_TOKEN` nem rode `hf auth login`** (com um token salvo, o kit se recusa a rodar: `hf auth logout`). O Lumi é público. O kit executa código de terceiros (o `trust_remote_code` do modelo, o `setup.py` dos kernels) com o seu usuário, e um processo do mesmo usuário consegue ler o ambiente e o token dos outros.

## 2. Rodar

Antes: **feche os outros notebooks do servidor** (*Kernel › Shut Down All Kernels*) e combine com o time que ninguém use o `time_7` enquanto o kit roda. O limite de ~10 GB vale para o servidor inteiro da equipe.

```bash
bash scripts/vm/run_all.sh
```

O kit vai para segundo plano (`nohup`). **Deixe a aba do JupyterLab aberta e o computador acordado**: o JupyterHub derruba servidor ocioso. Para conferir o plano sem instalar nada: `bash scripts/vm/run_all.sh --dry-run`.

## 3. Acompanhar

```bash
tail -f reports/vm/run.log
```

`Ctrl+C` só para de acompanhar. Nas etapas longas aparece `... ainda rodando (N min)` a cada 2 min; o fim é `===== fim =====`.

| Etapa | O que faz | Duração |
| --- | --- | --- |
| `00_env` | cria o venv em `~/venvs/lumi` | ~1 min |
| `01_torch` | instala o PyTorch aarch64 (cu130 → cu129 → cu128) e testa a GB10 | 15–40 min |
| `02_mem` | mede se a memória da GPU conta no limite do contêiner | ~1 min |
| `03_lumi` | baixa o Lumi (~8 GB) e gera 3 respostas em bf16 e em 4-bit | 15–30 min |
| `04_kernels` | tenta instalar `mamba-ssm` e `causal-conv1d` (wheel, depois compilação) | 2–70 min |

## 4. Trazer o resultado

1. **Depois de `===== fim =====`**, baixe `reports/vm/relatorio.md` e `reports/vm/mem_curve.png` (clique direito › Download).
2. Cole o `relatorio.md` no Claude Code com o "Prompt de continuação" de `docs/prompts/mvp-1.5-vm-validada.md`.
3. Se alguma etapa falhou, baixe também os logs: `python3 -m zipfile -c relatorio_vm.zip reports/vm`.

## 5. Diagnóstico da carga (Etapa D.2)

Se o `03` foi morto pelo vigia na carga, rode no terminal, com os notebooks fechados (~10 min, o Lumi já está no cache):

```bash
cd ~/nlp-desafio && cp -n reports/vm/05_carga.json reports/vm/05_carga_1612.json 2>/dev/null; ~/venvs/lumi/bin/python scripts/vm/05_carga.py 2>&1 | tee -a reports/vm/logs/05_carga.log
```

Ele fica neste terminal e termina com `===== fim =====` (o prompt volta; com erro de pré-requisito ou Ctrl+C, não aparece). Por padrão roda só o modo `pread`: lê cada tensor do arquivo para um buffer reaproveitado e copia direto para a GPU. Os modos `tensor` e `hf` (`--modos pread,tensor,hf`) morreram no vigia em 16/12 e ficam só para comparação: **eles devem morrer no vigia** (`morto pelo vigia de memória`), não é defeito. O `cp -n` guarda o JSON da rodada de 16/12 antes de ele ser regravado. Se o `pread` também morrer no vigia, isso é resultado: não rode de novo, traga os arquivos. Se o servidor cair, **não rode de novo**: o `05_carga.json` já tem os modos que terminaram, e as curvas `.jsonl` sobrevivem à queda. A última linha de `reports/vm/logs/05_carga.log` mostra em que modo caiu; traga os arquivos como estão.

Depois, junte tudo num zip, baixe e extraia em `reports/vm/carga05/` no repositório local (`python3 -m zipfile -e carga05.zip reports/vm/carga05/`; o zip guarda só os nomes) (as curvas têm centenas de KB, não cabem no chat):

```bash
python3 -m zipfile -c carga05.zip reports/vm/05_carga*.json reports/vm/logs/05_carga.log reports/vm/logs/05_*_curva.jsonl
```

## 6. Micro-teste de cópia para a GPU (Etapa D.2)

Sem modelo, ~2 min. Com os notebooks fechados e nada do kit rodando:

```bash
cd ~/nlp-desafio && ~/venvs/lumi/bin/python scripts/vm/06_copia.py 2>&1 | tee -a reports/vm/logs/06_copia.log
```

Termina com `===== fim =====` e grava `reports/vm/06_copia.json`. Cada método usa no máximo ~4,7 GB de RAM e é pulado se não couber abaixo do vigia.

Se o servidor cair, **não rode de novo**: o `06_copia.json` já tem os métodos que terminaram. Para trazer o resultado: `python3 -m zipfile -c copia06.zip reports/vm/06_copia.json reports/vm/logs/06_copia.log`.

## Se algo der errado

| Situação | O que fazer |
| --- | --- |
| O servidor caiu ou reiniciou | `cd ~/nlp-desafio && bash scripts/vm/run_all.sh`: as etapas concluídas são puladas. |
| "o kit já está rodando" | Acompanhe com `tail -f reports/vm/run.log`. |
| Parar o kit (outra equipe pediu a GPU) | `bash scripts/vm/run_all.sh --stop` (para também a etapa em andamento). Se não parar em 30 s: *File › Hub Control Panel › Stop My Server*. Não use `kill` no PID. |
| "GPU ocupada" no log | Outra equipe está usando a GB10. Espere e rode de novo. |
| Relatório **inconclusivo** | Ele lista as etapas a refazer: apague o `.done_<etapa>` de cada uma (e das seguintes que leem dela) e rode de novo. |
| Refazer tudo | `bash scripts/vm/run_all.sh --force` (o anterior fica em `reports/vm/anterior/`). |
| Ver no próprio terminal | `bash scripts/vm/run_all.sh --foreground` (aqui `Ctrl+C` para o kit). |

## GPU compartilhada

O `02` aloca na GB10 em passos de 1 GB e para em 80% do limite do contêiner, em 1,3 × esse limite (no máximo 60 GB, `MEM_TETO_GB`) ou quando a GPU ficaria com menos de 16 GB livres (`MEM_MIN_LIVRE_GB`). O `03` nem carrega o modelo se a carga passaria desse mínimo. Toda carga e a compilação rodam sob um vigia que mata o processo antes de o contêiner passar de 85% do limite, para um OOM não derrubar o Jupyter.

Detalhes técnicos: `CONTRATOS.md`. Sobre a VM: `docs/infra/vm.md`.
