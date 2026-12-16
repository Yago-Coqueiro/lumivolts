#!/usr/bin/env bash
# 00_env.sh: cria o venv e os caches em $VM_HOME, gera scripts/vm/env.sh (só caminhos)
# e grava reports/vm/00_env.json. Contrato: scripts/vm/CONTRATOS.md.
set -euo pipefail
# shellcheck source=lib.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"

ETAPA="00_env"
usage() { echo "Uso: bash scripts/vm/00_env.sh [--dry-run] [-h]  (0 ok, 1 falha)"; }
DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h | --help) usage; exit 0 ;;
    *) usage >&2; die "argumento desconhecido: $arg" ;;
  esac
done

START="$(date +%s)"
abspath() { python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$1"; }
VM_HOME="$(abspath "$VM_HOME")"
VENV="$(abspath "$VENV")"
export VM_HOME VENV
ENV_SH="$VM_DIR/env.sh"
PIP_LOG="$LOGS_DIR/00_env_pip.log"

if [[ "$DRY_RUN" -eq 1 ]]; then
  log "[dry-run] venv $VENV ($([[ -x "$VENV/bin/python" ]] && echo existe || echo seria criado)) + pip atualizado"
  log "[dry-run] caches e TMPDIR em $VM_HOME; geraria $ENV_SH; gravaria $REPORTS_DIR/$ETAPA.json"
  exit 0
fi

check_home_path "$(abspath "$REPO_ROOT")"
check_home_path "$VENV"
ensure_dirs
mkdir -p "$VM_HOME/.cache/huggingface" "$VM_HOME/.cache/pip" "$VM_HOME/.tmp"
export PIP_CACHE_DIR="$VM_HOME/.cache/pip" TMPDIR="$VM_HOME/.tmp"
: >"$PIP_LOG"
ERROS=""

# venv só se não existir; sem ensurepip, cria sem pip e instala o pip pelo pip do sistema
if [[ ! -x "$VENV/bin/python" ]]; then
  python3 -m venv "$VENV" >>"$PIP_LOG" 2>&1 ||
    { python3 -m venv --clear --without-pip "$VENV" >>"$PIP_LOG" 2>&1 &&
      notoken run_timeout 600 python3 -m pip --python "$VENV/bin/python" install pip >>"$PIP_LOG" 2>&1; } ||
    die "não consegui criar o venv em $VENV (ver $PIP_LOG)"
fi
pip_venv "$PIP_LOG" 600 install --no-input --progress-bar off --upgrade pip ||
  ERROS="não atualizei o pip do venv (ver $PIP_LOG)"
"$VENV/bin/python" -m pip --version >/dev/null 2>&1 || die "pip do venv não responde (ver $PIP_LOG)"

# env.sh: só caminhos e caches, nunca token
{
  echo "# Gerado por scripts/vm/00_env.sh. Só caminhos: nunca token aqui."
  for kv in "VM_HOME=$VM_HOME" "VENV=$VENV" "HF_HOME=$VM_HOME/.cache/huggingface" \
    "PIP_CACHE_DIR=$VM_HOME/.cache/pip" "TMPDIR=$VM_HOME/.tmp" "XDG_CACHE_HOME=$VM_HOME/.cache" \
    "TRITON_CACHE_DIR=$VM_HOME/.cache/triton" "TORCH_EXTENSIONS_DIR=$VM_HOME/.cache/torch_extensions"; do
    printf 'export %s=%q\n' "${kv%%=*}" "${kv#*=}"
  done
  echo 'export VIRTUAL_ENV="$VENV" PATH="$VENV/bin:$PATH"; unset PYTHONHOME'
} >"$ENV_SH.tmp.$$"
mv -f "$ENV_SH.tmp.$$" "$ENV_SH"

ver() {
  command -v "$1" >/dev/null 2>&1 || return 0
  local v
  v="$(run_timeout 10 "$1" --version 2>&1 </dev/null | grep -Eo '[0-9]+(\.[0-9]+)+' | head -n 1 || true)"
  echo "${v:-presente}"
}
DRIVER=""
command -v nvidia-smi >/dev/null 2>&1 &&
  DRIVER="$(run_timeout 30 nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' ')" || true
CGROUP="$(python3 "$VM_DIR/vmlib.py" cgroup 2>/dev/null || true)"
"$VENV/bin/python" -I - "$VENV" "$DRIVER" "$CGROUP" "$ERROS" "gcc=$(ver gcc)" "g++=$(ver g++)" "nvcc=$(ver nvcc)" \
  "git=$(ver git)" "nvidia-smi=$DRIVER" <<'PY' | json_write "$ETAPA" ok "$START" /dev/stdin >/dev/null
import json, os, platform, shutil, sys
from importlib.metadata import version
venv, driver, cg_raw, erro, *tools = sys.argv[1:]
try:
    cg = json.loads(cg_raw)
except ValueError:
    cg = {}
gb = lambda p: round(shutil.disk_usage(p).free / 1024**3, 2) if os.path.isdir(p) else None
erros = [erro] if erro else []
if cg.get("oom_group") == 1:
    erros.append("memory.oom.group=1: um OOM do cgroup derruba o contêiner inteiro, inclusive o Jupyter")
print(json.dumps({
    "python": platform.python_version(), "pip": version("pip"), "venv": venv, "arch": platform.machine(),
    "ferramentas": {k: v or None for k, _, v in (t.partition("=") for t in tools)}, "driver_nvidia": driver or None,
    "cgroup": {k: cg.get(k) for k in ("versao", "memory_max_gb", "memory_current_gb", "cpus", "oom_group")},
    "disco": {"home_livre_gb": gb(os.environ["VM_HOME"]), "tmp_livre_gb": gb("/tmp")}, "erros": erros,
}, ensure_ascii=False))
PY
mark_done "$ETAPA"
log "00_env ok: venv $VENV, driver ${DRIVER:-ausente}; gravado $REPORTS_DIR/$ETAPA.json"
