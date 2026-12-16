# shellcheck shell=bash
# Funções comuns do kit da VM. No topo de cada script:
#   source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"
# Contratos: scripts/vm/CONTRATOS.md

VM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$VM_DIR/../.." && pwd)"
VM_HOME="${VM_HOME:-/home/jovyan}"
VENV="${VENV:-$VM_HOME/venvs/lumi}"
REPORTS_DIR="${VM_REPORTS_DIR:-$REPO_ROOT/reports/vm}"
LOGS_DIR="$REPORTS_DIR/logs"
MODEL_ID="ceia-br/lumi-4b"
export VM_HOME VENV MODEL_ID
export VM_REPORTS_DIR="$REPORTS_DIR"

log() { printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"; }
warn() { log "AVISO: $*" >&2; }
die() { log "ERRO: $*" >&2; exit 1; }

ensure_dirs() { mkdir -p "$REPORTS_DIR" "$LOGS_DIR"; }
mark_done() { ensure_dirs; touch "$REPORTS_DIR/.done_$1"; }
is_done() { [[ -f "$REPORTS_DIR/.done_$1" ]]; }

# scripts/vm/env.sh (gerado pelo 00_env.sh; só caminhos e caches).
load_env() {
  # shellcheck disable=SC1091
  if [[ -f "$VM_DIR/env.sh" ]]; then source "$VM_DIR/env.sh"; fi
}

venv_python() { printf '%s\n' "$VENV/bin/python"; }

# Sai com 2 (pré-requisito ausente) se o venv não existe.
require_venv() {
  if [[ ! -x "$VENV/bin/python" ]]; then
    log "venv ausente em $VENV: rode scripts/vm/00_env.sh primeiro"
    exit 2
  fi
}

# Tudo que precisa sobreviver fica dentro de $VM_HOME.
check_home_path() {
  case "$1" in
    "$VM_HOME"|"$VM_HOME"/*) ;;
    *) die "caminho fora de $VM_HOME: $1" ;;
  esac
}

# O kit não usa token do Hugging Face: nenhum filho o recebe.
# Subshell com unset (e não `env -u`): funciona também com funções de shell, como run_timeout.
notoken() ( for v in $(compgen -e); do case "$v" in *TOKEN*|*KEY*|*SECRET*|*PASSWORD*) unset "$v" ;; esac; done; "$@" )

# run_timeout <duração> cmd...: timeout no primeiro plano (Ctrl+C e --stop chegam ao comando).
run_timeout() { local d="$1"; shift; timeout --foreground -k 30 "$d" "$@"; }

# pip_venv <log> <duração> args...: pip do venv, sem token e com timeout; a saída vai para o log.
pip_venv() {
  local logf="$1" d="$2"; shift 2
  notoken run_timeout "$d" "$VENV/bin/python" -m pip --disable-pip-version-check "$@" >>"$logf" 2>&1
}

# json_write <etapa> <status> <inicio_epoch> <arquivo_com_campos.json>: grava o JSON com o envelope padrão.
json_write() { python3 "$VM_DIR/vmlib.py" write-json "$1" "$2" "$3" < "$4"; }
