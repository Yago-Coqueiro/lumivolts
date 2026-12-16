# Contratos do kit de validação da VM

Para quem mexe em `scripts/vm/`. Quem roda na VM segue o `README.md`.

## Arquivos e comuns

| Etapa | Script | Saída |
| --- | --- | --- |
| `00_env` | `00_env.sh` | `00_env.json`, `scripts/vm/env.sh` (só caminhos, nunca segredo) |
| `01_torch` | `01_torch.sh` | `01_torch.json` |
| `02_mem` | `02_mem_test.py` | `02_mem.json` |
| `03_lumi` | `03_lumi_smoke.py` | `03_lumi.json` (e `04_bench_*.json` no `--bench`) |
| `04_kernels` | `04_kernels.sh` | `04_kernels.json` |
| relatório | `make_report.py` | `relatorio.md`, `relatorio.json`, `mem_curve.png` |

Saídas em `reports/vm/` (`VM_REPORTS_DIR`), logs em `reports/vm/logs/`. Comuns: `lib.sh` (bash: caminhos, `log`, `notoken`, `run_timeout`, `pip_venv`, `json_write`, marcadores) e `vmlib.py` (Python, só biblioteca padrão: cgroup, working set, memória livre, vigia, JSON, marcadores). O modelo é sempre `ceia-br/lumi-4b`.

| Variável | Padrão | Para quê |
| --- | --- | --- |
| `VM_HOME` | `/home/jovyan` | Raiz persistente: nada que precise sobreviver fica fora dela |
| `VENV` | `$VM_HOME/venvs/lumi` | venv do kit |
| `HF_HOME`, `PIP_CACHE_DIR`, `TMPDIR` | em `$VM_HOME` | caches e builds (o `/` é overlay pequeno) |
| `MEM_TETO_GB` | 60 | teto do teste de memória (`02 --teto-gb`) |
| `WS_BASE_MAX_GB` | 3 | working set acima disto antes de uma medida = outros processos no servidor: a medida não conclui |
| `MEM_MIN_LIVRE_GB` | 16 | memória que o kit sempre deixa livre na GPU (`02` e cargas do `03`) |
| `VM_BATIMENTO_S` | 120 | intervalo do "ainda rodando" no `run.log` |

O kit não usa token do Hugging Face: o Lumi é público. `vmlib.env_sem_token()` e `notoken` tiram `HF_TOKEN` e `HUGGING_FACE_HUB_TOKEN` do ambiente de todo pip e de toda carga.

## Proteções

- **Vigia** (`vmlib.run_watched`, ou `python3 vmlib.py watch [--timeout S] -- cmd` no bash): roda o comando numa sessão própria e mata o grupo se o **working set** do cgroup passar de 85% do `memory.max` (SIGKILL na hora) ou se estourar o tempo (SIGTERM, 5 s, SIGKILL). Códigos: o do comando; 124 timeout; 125 vigia de memória. Se o próprio vigia morre (Ctrl+C, SIGTERM, SIGHUP fora do `nohup`), mata o grupo do filho antes de sair. Sem `memory.max` legível, vigia só o tempo. **Nunca aninhe dois vigias de memória.**
- Vai sob o vigia: alocação do `02`, toda carga do modelo no `03` e a compilação e a verificação do `04`. Os benches do `04` são o `03 --bench` (com o vigia dele) sob `timeout --foreground -k 60 70m`. Todo pip e teste curto vai sob `run_timeout` (`timeout --foreground -k 30`), para o Ctrl+C e o `--stop` chegarem até ele.
- **Working set** = `memory.current` − (`active_file` + `inactive_file`). O cache de arquivos é devolvido pelo kernel antes do OOM.
- **Memória livre na GPU** = `vmlib.memoria_livre_gpu()`: com memória unificada (total do CUDA a até 15% do `MemTotal`), `max(cudaMemGetInfo, MemAvailable)`; senão o `cudaMemGetInfo`. Uma carga só começa com `livre − estimativa ≥ MEM_MIN_LIVRE_GB`; senão a etapa grava "GPU ocupada" (passageiro).
- Sem `memory.max` legível: o `02` usa teto de 3 GB e o `03` não carrega precisão com estimativa acima de 3 GB.
- Token do Hugging Face no ambiente (`HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`) ou salvo em disco (`token`/`stored_tokens` em `~/.cache/huggingface` ou `$HF_HOME`, `$HF_TOKEN_PATH`): o `run_all.sh` não roda. O kit executa código de terceiros com o usuário da equipe. Os outros segredos do ambiente (`*TOKEN*`, `*KEY*`, `*SECRET*`, `*PASSWORD*`, como `JUPYTERHUB_API_TOKEN`) saem do ambiente do kit (`run_all` se reexecuta sem eles; `notoken`/`env_sem_token` nos filhos).

## Envelope, códigos de saída e marcadores

Todo JSON de etapa tem `etapa`, `status` (`ok` · `parcial` · `falhou` · `pulado`), `inicio`, `fim`, `duracao_s`, `erros` (lista de texto) e `fixture`, gravado por `vmlib.write_json` / `json_write`.

| Saída | Quando | `.done_<etapa>` |
| --- | --- | --- |
| 0 | a etapa respondeu a pergunta dela, mesmo com resposta negativa (ex.: fallback) | sim |
| 1 | falha ou falha passageira; o JSON diz o motivo | não |
| 2 | pré-requisito ausente (venv, torch); `status: pulado` | não |

Todo script aceita `--dry-run` (mostra o plano, não importa torch, não instala, não grava nada, roda num Mac) e `-h`.

`run_all.sh`: roda 00 → 04 e o relatório. Por padrão vai para segundo plano com `nohup`, como líder do próprio grupo (`set -m`), com PID em `run.pid` (lock) e log em `run.log`. Pula etapas com `.done_*`; para depois de falha no `00` ou no `01`. `--force` copia os resultados para `anterior/<data>/`, tira de lá os `04_bench_*.json` e apaga os `.done_*`. `--stop` manda SIGTERM ao grupo do kit. O relatório anterior sai do lugar no início. Etapa que sai com erro sem gravar JSON novo ganha um JSON mínimo (`falhou`, ou `pulado` se saiu com 2): nunca fica o JSON de uma rodada velha.

## `00_env.json`

`python`, `pip`, `venv`, `arch`, `ferramentas` (`{nome: versão ou null}`: gcc, g++, nvcc, git, nvidia-smi), `driver_nvidia`, `cgroup` (`versao`, `memory_max_gb`, `memory_current_gb`, `cpus`, `oom_group`), `disco` (`home_livre_gb`, `tmp_livre_gb`). `ok` com o venv criado.

## `01_torch.json`

`indice_usado`, `torch_versao`, `cuda_runtime`, `cuda_disponivel`, `gpu_nome`, `capability`, `matmul_bf16` (`{ok, tflops, erro_relativo, avisos}`) e `tentativas`:

```json
{"indice": "cu130", "instalou": true, "teste_ok": false, "conclusivo": true, "motivo": "no kernel image is available", "duracao_s": 210}
```

- Índices na ordem cu130 → cu129 → cu128, `pip --only-binary`. O primeiro build que passa (mesmo só com aviso de arquitetura) é o escolhido. Teste de aceite: CUDA disponível, matmul bf16 na GPU igual à da CPU (erro relativo < 2%), sem NaN/Inf. Aviso de arquitetura com o cálculo certo = `parcial` (funciona).
- `conclusivo: true` só em reprovação do build (resultado divergente, NaN/Inf, "no kernel image", "invalid device function", sm_121 sem suporte, build sem CUDA). Pip que falha = `instalou: false, conclusivo: false` e segue para o próximo índice. Falha passageira no teste (timeout, OOM, "busy", "unavailable", erro de inicialização, sinal, erro desconhecido) = para ali, sem desinstalar, `falhou`, exit 1.
- Um torch pré-existente que passa no teste é mantido (tentativa `pre_existente`); um que não importa (instalação pela metade) é desinstalado e reinstalado.
- `ok`/`parcial` com exit 0 só se um build passou; senão `falhou`, exit 1.

## `02_mem.json`

`memory_max_gb`, `limite_pct` (0,8), `teto_gb`, `min_livre_gb`, `working_set_inicial_gb` (no pai, antes do CUDA), `memoria_unificada`, `fonte_memoria_livre`, `curva` (`[{gb_alocados, memory_current_gb, working_set_gb, cuda_livre_gb, livre_gb}]`, ponto 0 depois de iniciar o CUDA), `motivo_parada` (`cgroup_80pct` · `teto_gb` · `livre_minimo` · `oom_cuda` · `morto_sinal` · `erro`), `inclinacao`, `inclinacao_memory_current`, `conta_no_cgroup`, `gb_utilizaveis`.

- Um filho aloca na GPU em passos de 1 GB sob o vigia e para no primeiro de: working set ≥ 80% do `memory.max`, teto (o menor entre `--teto-gb` e 1,3 × `memory.max`: passar do `memory.max` sem cair já prova que não conta), livre < `MEM_MIN_LIVRE_GB`, contabilidade ambígua (`ambiguo`: com ≥ 3 pontos, `memory.current` sobe ≥ 0,5 por GB e o working set não; o vigia só olha o working set), OOM do CUDA.
- `inclinacao` = regressão do working set sobre `gb_alocados`. `conta_no_cgroup`: `true` se ≥ 0,5 com ≥ 3 pontos; `false` se < 0,5 com ≥ 3 pontos; `null` senão, ou se `inclinacao_memory_current` ≥ 0,5 com a do working set < 0,5 (contabilidade ambígua). Também `null` se o working set do ponto 0 passa de `WS_BASE_MAX_GB` ("feche os notebooks").
- `gb_utilizaveis` (só com `conta: true`) = `(0,85 × memory.max − working set do ponto 0) / max(inclinacao, 1) − 0,5`. Com `false`, o teto alcançado.
- `ok` com `conta_no_cgroup` definido; `parcial` e exit 1 com `null`.

## `03_lumi.json`

`modelo`, `revisao` (SHA do `main`), `trust_remote_code`, `transformers_versao`, `bitsandbytes_versao`, `arquitetura` (`model_type`, `num_parametros_b`, `tipos_camada` `{mamba, atencao, mlp, outro}`, `target_modules` `{atencao, mamba, mlp, outros}`: sufixos dos `nn.Linear`, `kernels_mamba_instalados`) e um bloco por precisão (`bf16`, `4bit`):

```json
{"status": "ok", "motivo": null, "conclusivo": true, "estimativa_gb": 9.5, "livre_antes_gb": 80.1,
 "working_set_antes_gb": 1.4, "tempo_carga_s": 41, "tokens_por_s": 9.8, "pico_cuda_gb": 8.3,
 "pico_cgroup_gb": 1.9, "exemplos": [{"pergunta": "...", "resposta": "..."}]}
```

- Instala `transformers>=<transformers_version do config.json>`, `accelerate` e `bitsandbytes` (sem token, com o torch preso por constraint). Geração greedy, `enable_thinking=False`, 3 perguntas fixas sobre o setor elétrico, 128 tokens novos.
- Estimativa = bytes dos safetensors × 1,2 (bf16) ou × 0,4 × 1,2 (4-bit). Regra (a): `02` diz `conta: true` e a estimativa bf16 + 3 GB passa de `gb_utilizaveis` → bf16 `pulado`, `conclusivo: true`, motivo começando por "regra (a)". Regra (b): `02` ausente ou `null` → bf16 `pulado`, `conclusivo: false`.
- `conclusivo` de uma falha: `true` para vigia de memória (fora do `--bench` e só com `working_set_antes_gb` ≤ `WS_BASE_MAX_GB` e sem os outros processos crescerem mais de 1 GB durante a carga, medido 2 s depois da morte), "no kernel image"/"invalid device function", bitsandbytes sem wheel para aarch64 ou sem suporte à GPU. `false` para todo o resto: OOM do CUDA (na GB10 nunca prova que não cabe), GPU ocupada, pip, rede (inclusive HTTP 4xx/5xx do índice), pesos não carregados (`missing_keys` fora do `lm_head`), timeout, erro desconhecido.
- `ok` com as duas precisões respondidas de forma conclusiva (exit 0); `parcial`/`falhou` e exit 1 se alguma ficou não conclusiva.
- `--bench --precision P --out ARQ` grava só `{precisao, tokens_por_s, tokens_gerados, tempo_s, caminho_rapido_mamba, gpu_util_antes_pct, tokens_por_s_repeticoes, erro, conclusivo}`; `tokens_por_s` é a mediana de 3 gerações cronometradas, e a medida é "GPU ocupada" (passageira) se a GB10 estava acima de 10% de uso antes (`nvidia-smi`, quando existe) ou se as 3 variam mais de 15%; `caminho_rapido_mamba` é `true` se alguma função de kernel do módulo do modelo (ou a implementação guardada na closure do decorador do transformers 5.2x) vem de `mamba_ssm`/`causal_conv1d`, `false` só se `is_fast_path_available` diz que não, e `null` sem evidência; erro de GPU ocupada ou OOM do CUDA começa por "GPU ocupada", morte pelo vigia por "morto pelo vigia de memória", e erro fora da geração (no pai: cache, rede, filho que não gravou resultado) por "não concluiu". Sai com 1 em erro.

## `04_kernels.json`

`torch_cuda`, `tentativas` (`[{nome: wheel|compilacao, ok, pulado, motivo, duracao_s, log}]`), `resultado` (`wheel` · `compilado` · `ja_instalado` · `fallback`), `versoes` (`mamba_ssm`, `causal_conv1d`, `nvcc`), `velocidade` (`{precisao, sem_kernel_tps, com_kernel_tps, ganho_x, caminho_rapido_mamba}` ou `null`).

- Precisão do bench: a primeira com `ok` no `03` (bf16, depois 4-bit). Nenhuma `ok` com as duas conclusivas → sem bench (`velocidade: null`), segue para instalar. `03` ausente ou sem `ok` por falha passageira, ou bench sem kernel que não conclui → para **antes de instalar** (depois não dá mais para medir sem kernel): `parcial`, exit 1.
- Tentativa 1: wheel pré-compilado (`*_SKIP_CUDA_BUILD=TRUE`). Tentativa 2: compilação com nvcc do pip, `CUDA_HOME` montado só com os pacotes `nvidia/*` da versão maior do CUDA do torch, sob o vigia com 45 min; morte por 125 repete uma vez com `MAX_JOBS=1`. Sem gcc/g++, a compilação é `pulado` com o motivo. Timeout (124) ou vigia (125) também com `MAX_JOBS=1` = limite de recurso, não incompatibilidade: desinstala, `parcial`, exit 1. Ferramentas de build que não instalam, pip com rede/índice/tempo (`pip_passageiro`) e wheel instalado sem extensão CUDA com github.com inacessível = falha passageira: desinstala, `parcial`, exit 1.
- Verificação (sob o vigia): forward e backward de `causal_conv1d_fn`, `mamba_chunk_scan_combined` e `mamba_split_conv1d_scan_combined`, e `selective_state_update` e `causal_conv1d_update`. Reprovou = desinstala e passa à próxima. Passageira (OOM, "busy", inicialização, 124, 125) = não desinstala, `parcial`, exit 1.
- Bench com kernel que sai com 1 e um `erro` da geração (que não começa por "GPU ocupada", "morto pelo vigia" nem "não concluiu", e não é timeout nem GPU disputada: busy, unavailable, initialization error, out of memory), com o bench sem kernel `ok` → os kernels quebram a geração: desinstala e grava `fallback`. Timeout, esses prefixos ou bench sem JSON → mantém, `parcial`, exit 1.
- Com `fallback`, `velocidade` traz só `precisao` e `sem_kernel_tps`. Kernels já instalados no início (rodada anterior): `resultado` lido de `$VENV/.kernels_metodo` (gravado quando uma instalação passa na verificação; apagado ao desinstalar), ou `ja_instalado` sem ele; tentativa `pulado: true`; `sem_kernel_tps` do `04_bench_sem.json` anterior da mesma precisão, ou `null` com `parcial` e `.done`. `parcial` sem `resultado` = a pergunta 4 não foi respondida: o relatório mostra "inconclusivo, rode de novo", nunca fallback.
- Constraints prendem `torch`, `triton` e `transformers`: o pip nunca troca o torch do `01`.

## `05_carga.json` (Etapa D.2, fora do `run_all`)

Diagnóstico da carga do Lumi, rodado à mão: `~/venvs/lumi/bin/python scripts/vm/05_carga.py [--modos pread,tensor,hf] [--limit 2]` (padrão: só `pread`). Sem `.done`: cada execução regrava o JSON, depois de cada modo (um Ctrl+C grava o que já foi medido e sai com 130).

- Pré-requisitos (senão sai com 2, sem gravar): sem token do HF em disco (mesma regra do `run_all.sh`), `revisao` no `03_lumi.json`, `memory.max` legível, nenhum `run_all.sh` vivo em `run.pid` e nenhum outro 05 vivo em `05_carga.pid` (o `run_all.sh` também recusa com um 05 vivo). Antes de cada modo, working set > `WS_BASE_MAX_GB` = modo `pulado`, `passageiro: true`.
- Cada modo roda num filho sob `vmlib.run_watched` (85%, 1800 s), com `env_sem_token`, `HF_HUB_OFFLINE=1`, `HF_HOME` e `TMPDIR` do kit (os do `env.sh`) e `PR_SET_PDEATHSIG`. "busy" (Exclusive_Process): o filho tenta abrir a GPU 3 vezes (5 s) e o pai relança o filho até 3 vezes (`tentativas`); e o filho só carrega se `gpu_busy` do `03` deixar (a GPU fica fora do cgroup e do vigia). Modos, na ordem: `pread` (como `tensor`, mas sem o pacote safetensors: lê o cabeçalho à mão, cada tensor com `readinto` para um buffer uint8 de CPU do tamanho do maior tensor, reaproveitado, e `posix_fadvise(DONTNEED)` no trecho lido; o 06 descartou a cópia para a GPU; hipótese em teste: o mmap privado do safetensors). Cabeçalho validado (offsets dentro do arquivo, bytes = shape × dtype), leitura na ordem dos bytes e, depois da carga, os 3 menores tensores conferidos byte a byte contra o `safe_open` (`verificacao_pread`; divergência = erro, nunca texto com pesos errados), `tensor` (`from_config` dentro de `torch.device("cuda")`, `generation_config` do repositório, cópia tensor a tensor pelos arquivos do `model.safetensors.index.json`, ou do único `*.safetensors`), depois `hf` (o `_load("bf16")` do `03`).
- `casar_chaves`: nome igual depois das renomeações simples (`WeightRenaming`) que o transformers aplica ao `model_type`, em sequência (sem elas, `backbone.`→`model.`), com o mesmo shape; nunca por sufixo ou shape. As regras usadas vão em `chaves.renomeacoes`. Chaves em `_keys_to_ignore_on_load_unexpected` do modelo contam como `ignoradas`; pesos em `_keys_to_ignore_on_load_missing` podem faltar. Outro peso do modelo sem chave = erro (com `chaves` já no JSON): nunca gera com pesos aleatórios.
- Raio-x amostrado **pelo pai** a cada 0,1 s em `logs/05_<modo>_curva.jsonl`, gravado linha a linha: `t`, `fase` (escrita pelo filho num arquivo: `import`, `cuda_init`, `modelo_vazio`, `pesos i/N` ou `from_pretrained`, `tokenizer`, `gerando`, `fim`), `ws`, `current` (memory.current), `anon`, `shmem`, `unevictable`, `kernel`, `file`, `file_mapped`, `active_file`, `inactive_file` (do `memory.stat`; as fatias se sobrepõem) e `rss_anon`, `rss_file`, `rss_shmem`, `vm_lck`, `vm_pin` do filho, em bytes.
- Campos: `modelo`, `revisao`, `limite_vigia_gb`, `working_set_inicial_gb`, `diagnostico` (frases) e `modos.<modo>` com `status`, `motivo`, `passageiro` (GPU ocupada, OOM do CUDA, timeout, notebooks abertos ou outros processos cresceram > 1 GB depois da morte; shmem deixado pelo filho vai para o motivo e não é passageiro), `livre_antes_gb`, `tempo_carga_s`, `pontos`, `pico_working_set_gb`, `fase_no_pico`, `ultima_fase`, `composicao_no_pico` e `crescimento_no_pico` (GB, desde o primeiro ponto), `pico_cuda_gb`, `tokens_por_s` (depois de um aquecimento), `exemplos`, `target_modules`, `num_parametros_b`, `chaves` (`pread` e `tensor`), `buffer_pread_gb` e `verificacao_pread` (só `pread`), `working_set_antes_gb`, `curva`.
- `diagnostico`: para `pread` e `tensor`, "cabe com folga" só com pico ≤ limite do vigia − 1,5 GB; senão "coube no limite"; sem raio-x, nada concluído. "A maior parte" só quando a fatia (anon, shmem ou kernel) é ≥ 50% do crescimento. `unevictable` entra no working set; `file_mapped` sai como "fora do working set do vigia" (o mmap fica no cache de arquivo, que o vigia desconta), salvo com shmem crescendo ≥ 0,5 GB (o file_mapped inclui shmem mapeado); `vm_pin` como "à parte". Cita o `memory.current` no pico contra o OOM do cgroup. Falha passageira vira "nada concluído; rode de novo", nunca medida.
- `status`: `ok` se algum modo gerou texto; `parcial` se só há raio-x; `falhou` sem nada. O `make_report.py` não lê este JSON: o veredito final sai no ADR-0002. Os cabeçalhos aceitos têm até 100 MB; dtypes BF16, F16, F32, F64, I64, I32, I16, I8, U8, BOOL, U16, U32, U64, F8_E4M3 e F8_E5M2 (outro dtype só é erro num tensor que seria carregado).

## `06_copia.json` (Etapa D.2, fora do `run_all`)

Micro-teste sem modelo: que jeito de pôr dados na GPU conta no limite de RAM do contêiner. Recusa (saída 2) sem `memory.max` legível ou com `run_all`, `05_carga` ou outro `06_copia` vivos; grava `06_copia.pid` (o `run_all` e o 05 também recusam enquanto ele vive). Seis métodos, cada um num filho com `run_watched` (85% do `memory.max`, 600 s) e PDEATHSIG: `gpu` (fill_ na GPU, controle), `pageavel`, `pinned` (criado já pinned), `pedacos` e `pedacos_pinned` (blocos de 64 MB) e `gpu_antes` (zero_ na GPU, depois cópia pageável). `--gb` padrão 2, entre 0,25 e 2. O método é pulado se o working set antes passar de `WS_BASE_MAX_GB` ou se o pico estimado (antes + 0,5 + 2×gb com buffer inteiro, senão gb) passar de 85% do `memory.max` − 0,5 GB. O JSON é regravado depois de cada método; Ctrl+C grava o parcial e sai com 130.

- `metodos.<m>`: `status` (`ok`, `falhou`, `pulado`), `motivo`, `ws_antes_gb`, `pico_estimado_gb`, `soma_ok` (a cópia chegou à GPU), `cache_pinned_esvaziado` (só pinned), `pontos` (`antes`, `cpu_pronta`, `copiado`, `cpu_solta`, `gpu_solta`, cada um com `ws_gb`, `current_gb`, `rss_anon_gb`, `rss_file_gb`, `rss_shmem_gb`, `vm_lck_gb`, `vm_pin_gb`, medidos 2 s depois de `gc.collect`; gravação atômica, então um filho morto pelo vigia guarda os pontos que já mediu) e `conclusao`.
- `conclusao`, pelo working set do cgroup: `cobrado_gb` (`cpu_solta` − `antes`), `conta_no_limite` (cobrado ≥ 50% do volume), `sobra_depois_de_liberar_gb` e `volta_ao_liberar` (sobra < 25%; só quando conta), com `rss_anon_cobrado_gb` e `buffer_visivel_gb` ao lado. `null` e `motivo_sem_conclusao` quando a cópia não foi conferida (`soma_ok`) ou quando o buffer pageável inteiro não apareceu no working set (< 80% do volume); sem medida, `null`, nunca um chute.
- `resumo`: uma linha por método. Status `ok` se todos concluíram, `parcial` se algum, senão `falhou`.

## Veredito (`make_report.py`)

Ordem: torch → `02` → Lumi → bf16 cabe → QLoRA cabe → fora. **Falta de evidência nunca vira "treinar fora"**: dá `inconclusivo` com as etapas a refazer.

- Torch "não serve" só com todas as tentativas reprovadas com `conclusivo: true` **e** pelo menos uma com `instalou: true`.
- Precisão "não roda": `falhou`/`pulado` com motivo e sem `conclusivo: false`; `pulado` só conta com `conta: true` e motivo começando por "regra (a)".
- `cabe()`: com `conta: true`, `pico_cuda + margem ≤ gb_utilizaveis` e `pico_cgroup + margem ≤ 0,85 × memory.max`; com `conta: false`, `pico_cgroup + 1,5 ≤ 0,85 × memory.max`. Margem: 4 GB (LoRA bf16), 3 GB (QLoRA). Medida faltando = `None` → inconclusivo. Pico de uma precisão com `working_set_antes_gb` > `WS_BASE_MAX_GB` (outros processos no servidor) conta como medida faltando.
- Velocidade (kernels) ainda não muda o veredito: `ajustar_por_velocidade()` é decisão do time.
