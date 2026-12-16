#!/usr/bin/env bash
# Roda o kit de validação da VM: 00 → 04 e o relatório, em segundo plano com nohup.
# Etapas com reports/vm/.done_<etapa> são puladas. Contratos: scripts/vm/CONTRATOS.md
set -euo pipefail
# shellcheck source=lib.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"
# Token do HF no ambiente: o kit executa código de terceiros (trust_remote_code, setup.py), que lê o ambiente
# de qualquer processo do mesmo usuário em /proc. O Lumi é público: não rode com token.
[[ -n "${HF_TOKEN:-}${HUGGING_FACE_HUB_TOKEN:-}" ]] && die "HF_TOKEN no ambiente: rode 'unset HF_TOKEN HUGGING_FACE_HUB_TOKEN' e rode de novo. O kit não precisa de token."
# Os demais segredos (JUPYTERHUB_API_TOKEN, KAGGLE_KEY, ...) saem do ambiente do próprio kit: reexecuta sem eles.
if [[ -z "${KIT_SEM_SEGREDOS:-}" ]]; then
  limpa=(); for v in $(compgen -e); do case "$v" in *TOKEN*|*KEY*|*SECRET*|*PASSWORD*) limpa+=(-u "$v") ;; esac; done
  exec env ${limpa[@]+"${limpa[@]}"} KIT_SEM_SEGREDOS=1 bash "${BASH_SOURCE[0]}" "$@"
fi

usage() {
  cat <<EOF
Uso: bash scripts/vm/run_all.sh [--force] [--dry-run] [--foreground] [--stop]

  --force       refaz todas as etapas (resultados antigos vão para reports/vm/anterior/<data>/)
  --dry-run     mostra o plano e roda cada etapa com --dry-run (sem instalar, sem GPU)
  --foreground  roda neste terminal em vez de nohup (Ctrl+C para o kit)
  --stop        para o kit que está rodando, inclusive a etapa em andamento

Variáveis: MEM_TETO_GB (padrão 60) e MEM_MIN_LIVRE_GB (padrão 16, memória sempre livre na GPU).
EOF
}

FORCE=0 DRY_RUN=0 FOREGROUND=0 DETACHED=0 STOP=0
for arg in "$@"; do
  case "$arg" in
    --force) FORCE=1 ;;
    --dry-run) DRY_RUN=1 ;;
    --foreground) FOREGROUND=1 ;;
    --detached) FOREGROUND=1; DETACHED=1 ;;   # interno: a execução lançada pelo nohup
    --stop) STOP=1 ;;
    -h|--help) usage; exit 0 ;;
    *) usage; die "argumento desconhecido: $arg" ;;
  esac
done

export MEM_MIN_LIVRE_GB="${MEM_MIN_LIVRE_GB:-16}"   # o 03 lê do ambiente
PID_FILE="$REPORTS_DIR/run.pid"
RUN_LOG="$REPORTS_DIR/run.log"
ETAPAS=(00_env 01_torch 02_mem 03_lumi 04_kernels)
CRITICAS=" 00_env 01_torch "   # sem elas as seguintes não têm como rodar

# O PID do arquivo ainda é este kit? (Depois de um restart, o número pode ser de outro processo.)
kit_rodando() {
  local pid
  pid="$(cat "$PID_FILE" 2>/dev/null)" || return 1
  [[ -n "$pid" && "$pid" != "$$" ]] && kill -0 "$pid" 2>/dev/null || return 1
  if [[ -r "/proc/$pid/cmdline" ]]; then          # Linux (a VM não tem ps)
    tr '\0' ' ' < "/proc/$pid/cmdline" | grep -q "run_all.sh"
  else                                             # macOS, para testes locais
    ps -p "$pid" -o command= 2>/dev/null | grep -q "run_all.sh"
  fi
}

grupo_do_pid() {
  if [[ -r "/proc/$1/stat" ]]; then sed 's/.*) //' "/proc/$1/stat" | cut -d' ' -f3
  else ps -o pgid= -p "$1" 2>/dev/null | tr -d ' '; fi
}

# SIGTERM no grupo do kit: run_all, etapa atual e batimento. As etapas sob o vigia do vmlib
# repassam o sinal ao filho (carga do modelo, compilação) antes de sair.
parar_kit() {
  local pid grupo
  kit_rodando || { log "O kit não está rodando."; return 0; }
  pid="$(cat "$PID_FILE")"
  grupo="$(grupo_do_pid "$pid")"
  if [[ "$grupo" == "$pid" ]]; then kill -TERM -- "-$grupo" 2>/dev/null || true
  else kill -TERM "$pid" 2>/dev/null || true; fi
  log "Parando o kit (PID $pid)..."
  for _ in $(seq 1 30); do
    kit_rodando || { log "Kit parado. Para retomar: bash scripts/vm/run_all.sh"; return 0; }
    sleep 1
  done
  die "o kit segue rodando após 30 s (PID $pid). Pare o servidor em File › Hub Control Panel › Stop My Server."
}

step_cmd() {  # $1 = etapa; $2 = "dry" usa o python do sistema se o venv ainda não existe
  local py="$VENV/bin/python"
  if [[ "${2:-}" == dry && ! -x "$py" ]]; then py="python3"; fi
  case "$1" in
    00_env) CMD=(bash "$VM_DIR/00_env.sh") ;;
    01_torch) CMD=(bash "$VM_DIR/01_torch.sh") ;;
    02_mem) CMD=("$py" "$VM_DIR/02_mem_test.py" --teto-gb "${MEM_TETO_GB:-60}" --min-livre-gb "$MEM_MIN_LIVRE_GB") ;;
    03_lumi) CMD=("$py" "$VM_DIR/03_lumi_smoke.py") ;;
    04_kernels) CMD=(bash "$VM_DIR/04_kernels.sh") ;;
  esac
}

if [[ "$STOP" == 1 ]]; then parar_kit; exit 0; fi

if [[ "$DRY_RUN" == 1 ]]; then
  log "DRY-RUN: repo em $REPO_ROOT, relatórios em $REPORTS_DIR"
  for etapa in "${ETAPAS[@]}"; do
    if [[ "$FORCE" == 0 ]] && is_done "$etapa"; then log "  $etapa: pularia (.done_$etapa)"; continue; fi
    step_cmd "$etapa"; log "  $etapa: rodaria '${CMD[*]}'"
    step_cmd "$etapa" dry; "${CMD[@]}" --dry-run 2>&1 | sed 's/^/      /'
  done
  log "  relatório: rodaria '$VENV/bin/python $VM_DIR/make_report.py'"
  log "DRY-RUN concluído: nada foi instalado, gravado em .done_* ou executado na GPU"
  exit 0
fi

check_home_path "$REPO_ROOT"   # o resto do disco some no restart do servidor
check_home_path "$VENV"
# O kit executa código de terceiros (trust_remote_code, setup.py dos kernels) com este usuário, e esse
# código lê o token direto do disco: com um token salvo, não roda. O Lumi é público.
for tok in {"$VM_HOME","$HOME"}/.cache/huggingface/{token,stored_tokens} "${HF_HOME:-$VM_HOME/.cache/huggingface}"/{token,stored_tokens} ${HF_TOKEN_PATH:+"$HF_TOKEN_PATH"}; do
  [[ -e "$tok" ]] && die "token do Hugging Face salvo em $tok: rode 'hf auth logout' (ou apague o arquivo) e rode de novo. O kit não precisa de token."
done
ensure_dirs
# Os diagnósticos 05_carga e 06_copia (Etapa D.2) usam o mesmo cgroup: duas cargas juntas derrubariam o Jupyter
for diag in 05_carga 06_copia; do
  pd="$(cat "$REPORTS_DIR/$diag.pid" 2>/dev/null || true)"
  if [[ -n "$pd" ]] && kill -0 "$pd" 2>/dev/null && tr '\0' ' ' < "/proc/$pd/cmdline" 2>/dev/null | grep -q "$diag.py"; then
    die "o diagnóstico $diag está rodando (PID $pd): espere o fim"
  fi
done

if [[ "$FOREGROUND" == 0 ]]; then
  if kit_rodando; then die "o kit já está rodando (PID $(cat "$PID_FILE")). Acompanhe com: tail -f $RUN_LOG"; fi
  extra=()
  if [[ "$FORCE" == 1 ]]; then extra+=(--force); fi
  set -m   # o kit vira líder do próprio grupo: o --stop alcança a etapa em andamento
  nohup bash "$VM_DIR/run_all.sh" --detached ${extra[@]+"${extra[@]}"} >> "$RUN_LOG" 2>&1 < /dev/null &
  echo "$!" > "$PID_FILE"
  set +m
  log "Rodando em segundo plano (PID $!). Acompanhe com: tail -f $RUN_LOG"
  log "Deixe a aba do JupyterLab aberta: o servidor pode ser derrubado por inatividade."
  exit 0
fi

if kit_rodando; then die "outra execução está ativa (PID $(cat "$PID_FILE"))"; fi
echo "$$" > "$PID_FILE"
HB_PID=""
limpar() {
  if [[ -n "$HB_PID" ]]; then kill "$HB_PID" 2>/dev/null || true; fi
  if [[ "$(cat "$PID_FILE" 2>/dev/null)" == "$$" ]]; then rm -f "$PID_FILE"; fi
}
trap limpar EXIT
trap 'log "SIGTERM recebido: kit parado. Para retomar: bash scripts/vm/run_all.sh"; exit 143' TERM

assinatura() { if [[ -e "$1" ]]; then cksum < "$1"; fi; }   # mudou = a etapa gravou um JSON novo
guardar_anterior() {
  if [[ -e "$REPORTS_DIR/$1.json" ]]; then
    mkdir -p "$REPORTS_DIR/anterior"; cp -p "$REPORTS_DIR/$1.json" "$REPORTS_DIR/anterior/ultimo_$1.json"
  fi
}
# Uma linha a cada VM_BATIMENTO_S: a compilação do 04 fica muda até 45 min.
batimento() {
  local s=""
  trap 'if [[ -n "$s" ]]; then kill "$s" 2>/dev/null; fi; exit 0' TERM   # não deixa o sleep órfão
  while :; do
    sleep "${VM_BATIMENTO_S:-120}" & s=$!
    wait "$s"
    log "      ... $1 ainda rodando ($(( ($(date +%s) - $2) / 60 )) min)"
  done
}

if [[ "$DETACHED" == 0 ]]; then exec > >(tee -a "$RUN_LOG") 2>&1; fi

log "===== kit de validação da VM: início (PID $$) ====="
if [[ "$FORCE" == 1 ]]; then
  anterior="$REPORTS_DIR/anterior/$(date +%Y%m%d-%H%M%S)"
  mkdir -p "$anterior"
  # os benches saem do lugar: o ganho com kernels é medido de novo, sem misturar rodadas
  for f in "$REPORTS_DIR"/04_bench_*.json; do if [[ -e "$f" ]]; then mv "$f" "$anterior/"; fi; done
  # cópia, não mv: o 03 e o 04 releem os próprios JSONs
  for f in "$REPORTS_DIR"/*.json "$REPORTS_DIR"/relatorio.md "$REPORTS_DIR"/mem_curve.png; do
    if [[ -e "$f" ]]; then cp -p "$f" "$anterior/"; fi
  done
  rm -f "$REPORTS_DIR"/.done_*
  log "--force: marcadores apagados; resultados anteriores em $anterior"
fi
# o relatório anterior sai já no início: se esta rodada cair, ninguém baixa o velho achando que é o novo
for f in relatorio.md relatorio.json mem_curve.png; do
  if [[ -e "$REPORTS_DIR/$f" ]]; then mkdir -p "$REPORTS_DIR/anterior"; mv "$REPORTS_DIR/$f" "$REPORTS_DIR/anterior/ultimo_$f"; fi
done

RESULTADO=()   # mesmo índice de ETAPAS (bash 3.2 do Mac não tem array associativo)
interromper=0
for i in "${!ETAPAS[@]}"; do
  etapa="${ETAPAS[i]}"
  json_etapa="$REPORTS_DIR/$etapa.json"
  if [[ "$interromper" == 1 ]]; then
    RESULTADO[i]="não rodou (etapa crítica anterior falhou)"
    if ! is_done "$etapa" && [[ -e "$json_etapa" ]]; then   # JSON de tentativa antiga: fora do relatório
      guardar_anterior "$etapa"; rm -f "$json_etapa"
    fi
    continue
  fi
  if is_done "$etapa"; then log "----- $etapa: pulando (.done_$etapa)"; RESULTADO[i]="pulada (já concluída)"; continue; fi
  load_env
  step_cmd "$etapa"
  log "----- $etapa: ${CMD[*]}"
  antes="$(assinatura "$json_etapa")"
  inicio=$(date +%s)
  batimento "$etapa" "$inicio" &
  HB_PID=$!
  set +e; "${CMD[@]}"; rc=$?; set -e
  kill "$HB_PID" 2>/dev/null; wait "$HB_PID" 2>/dev/null || true; HB_PID=""
  dur=$(( $(date +%s) - inicio ))
  depois="$(assinatura "$json_etapa")"
  if [[ "$rc" != 0 && ( -z "$depois" || "$depois" == "$antes" ) ]]; then
    status_min=falhou
    if [[ "$rc" == 2 ]]; then status_min=pulado; fi
    warn "$etapa saiu com código $rc sem gravar JSON novo: gravando '$status_min' mínimo"
    guardar_anterior "$etapa"
    echo "{\"erros\": [\"a etapa saiu com código $rc sem gravar o JSON; veja reports/vm/run.log\"]}" > "$LOGS_DIR/campos_$etapa.json"
    json_write "$etapa" "$status_min" "$inicio" "$LOGS_DIR/campos_$etapa.json" > /dev/null || warn "não gravei $json_etapa"
  fi
  case "$rc" in
    0) RESULTADO[i]="ok (${dur}s)" ;;
    2) RESULTADO[i]="pulada: pré-requisito ausente (${dur}s)" ;;
    *) RESULTADO[i]="falhou com código $rc (${dur}s)" ;;
  esac
  log "----- $etapa: ${RESULTADO[i]}"
  if [[ "$rc" != 0 && "$CRITICAS" == *" $etapa "* ]]; then
    warn "$etapa é crítica: as seguintes não vão rodar. Corrija e rode de novo (as concluídas são puladas)."
    interromper=1
  fi
done

log "----- relatório"
PY="python3"
if [[ -x "$VENV/bin/python" ]]; then
  PY="$VENV/bin/python"
  if ! "$PY" -c "import matplotlib" 2>/dev/null; then
    log "instalando matplotlib para o gráfico (log em $LOGS_DIR/matplotlib.log)"
    restricoes="$LOGS_DIR/matplotlib_constraints.txt"   # só wheel, sem trocar torch, numpy & cia.
    "$PY" -c 'import importlib.metadata as md
for n in ("torch", "triton", "transformers", "numpy"):
    try: print(f"{n}=={md.version(n)}")
    except md.PackageNotFoundError: pass' > "$restricoes"
    pip_venv "$LOGS_DIR/matplotlib.log" 15m install --only-binary=:all: -c "$restricoes" matplotlib \
      || warn "matplotlib não instalou: relatório sai sem gráfico"
  fi
fi
"$PY" "$VM_DIR/make_report.py" || warn "make_report.py falhou"

log "===== resumo ====="
for i in "${!ETAPAS[@]}"; do log "  ${ETAPAS[i]}: ${RESULTADO[i]}"; done
log "Relatório: $REPORTS_DIR/relatorio.md (baixe também mem_curve.png)"
log "===== fim ====="
