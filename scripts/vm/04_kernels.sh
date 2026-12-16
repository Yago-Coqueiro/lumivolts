#!/usr/bin/env bash
# 04_kernels.sh: os kernels Mamba (causal-conv1d + mamba-ssm) instalam (wheel ou compilação)? Se não,
# quão mais lento é o Lumi em PyTorch puro? Ordem: torch → precisão do bench (03_lumi.json) → já
# instalados? → bench sem kernel → wheel → compilação → bench com kernel. Contrato: CONTRATOS.md.
set -Eeuo pipefail
# shellcheck source=lib.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"

ETAPA="04_kernels"
usage() { echo "Uso: bash scripts/vm/04_kernels.sh [--dry-run] [-h]  (0 resultado, 1 falha ou parcial, 2 sem torch)"; }
DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h | --help) usage; exit 0 ;;
    *) usage >&2; die "argumento desconhecido: $arg" ;;
  esac
done
load_env
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN   # o 04 não usa token

PKGS=(causal-conv1d mamba-ssm)
PY="$VENV/bin/python"
KLOG="$LOGS_DIR/04_kernels.log" WHEEL_LOG="$LOGS_DIR/04_wheel.log" BUILD_LOG="$LOGS_DIR/04_build.log"
BENCH_TIMEOUT=70m BUILD_S=2700 VERIFY_S=900

# Pacotes do nvcc para a CUDA do torch ($1 = 13.0, 12.9...; $2 = sufixo alternativo, só CUDA 13).
nvcc_pkgs() {
  local s
  case "$1" in 12.*) s="-cu12" ;; 13.*) s="${2:-}" ;; *) return 1 ;; esac
  echo "nvidia-cuda-nvcc$s==$1.* nvidia-cuda-runtime$s==$1.* nvidia-cuda-cccl$s==$1.*"
}

if [[ "$DRY_RUN" -eq 1 ]]; then
  log "[dry-run] nada é instalado, executado ou gravado. Venv $VENV"
  log "[dry-run] torch.version.cuda (sem torch: exit 2); bench na 1ª precisão ok do 03_lumi.json; verificação sob o vigia"
  log "[dry-run] bench: timeout --foreground -k 60 $BENCH_TIMEOUT $PY scripts/vm/03_lumi_smoke.py --bench --precision P --out reports/vm/04_bench_{sem,com}.json"
  log "[dry-run] wheel: *_SKIP_CUDA_BUILD=TRUE pip install --no-build-isolation -c <torch triton transformers> ${PKGS[*]}"
  log "[dry-run] compilação: gcc/g++, CUDA_HOME=$VM_HOME/cuda-pip-<cuda>, vigia ${BUILD_S}s, MAX_JOBS=2 (125 → 1); nvcc:"
  for c in 13.0 12.9 12.8; do log "[dry-run]   CUDA $c: $(nvcc_pkgs "$c")"; done
  log "[dry-run]   CUDA 13.0, se o anterior falhar: $(nvcc_pkgs 13.0 -cu13)"
  log "[dry-run] nada passou ou kernels quebram a geração: pip uninstall -y ${PKGS[*]} (fallback)"
  exit 0
fi

require_venv
START="$(date +%s)"
ensure_dirs
rm -f "$REPORTS_DIR/.done_$ETAPA"
case "${TMPDIR:-}" in "$VM_HOME"/*) ;; *) export TMPDIR="$VM_HOME/.tmp" ;; esac
mkdir -p "$TMPDIR"
WORK="$(mktemp -d "$TMPDIR/04_kernels.XXXXXX")"
CONS="$WORK/constraints.txt"
: >"$KLOG"; : >"$WORK/tentativas.jsonl"; : >"$WORK/erros.txt"
TORCH_CUDA="" RESULTADO="" NVCC_V="" PREC="" SEM_TPS="" COM_TPS="" RAPIDO="" QUEBRA="" DIRTY=0 FIM=0 LINHA="?"

rel() { printf '%s' "${1#"$REPO_ROOT"/}"; }
erro() { warn "$*"; printf '%s\n' "$*" >>"$WORK/erros.txt"; }
pip_k() { local lg="$1" d="$2"; shift 2; pip_venv "$lg" "$d" install --no-input --progress-bar off -c "$CONS" "$@"; }
# método (wheel|compilado) e nvcc da instalação que passou na verificação: a rodada seguinte não adivinha
METODO_F="$VENV/.kernels_metodo"
desinstala() { rm -f "$METODO_F"; pip_venv "$KLOG" 10m uninstall -y "${PKGS[@]}"; }
# pip_passageiro <log> <rc>: o pip falhou por rede, índice (403/407/429/5xx) ou tempo? O 404 fica de fora:
# é o sinal de "sem wheel pré-compilado" do setup.py.
pip_passageiro() {
  [[ "$2" == 124 ]] || grep -qiE 'newconnectionerror|connectionerror|readtimeout|read timed out|max retries|name resolution|temporary failure|proxyerror|sslerror|retrying \(retry\(|could not fetch url|http error (403|407|429|5[0-9][0-9])|(403|407|429|5[0-9][0-9]) (client|server) error' "$1"
}
# aborta_passageiro <nome> <t0> <log> <motivo>: desfaz a tentativa e termina sem responder a pergunta 4.
aborta_passageiro() {
  tent "$1" 0 0 "$4: falha passageira (rede, índice ou tempo), não incompatibilidade" "$2" "$3"
  desinstala || erro "pip uninstall falhou depois da tentativa $1"
  DIRTY=0; erro "tentativa $1 não concluiu ($4): rode de novo"; fim parcial 1
}

# tent <nome> <ok 0|1> <pulado 0|1> <motivo> <t0 em SECONDS> [log]
tent() {
  python3 -c 'import json, sys; n, ok, pu, m, d, lg = sys.argv[1:]
print(json.dumps({"nome": n, "ok": ok == "1", "pulado": pu == "1", "motivo": m or None, "duracao_s": float(d), "log": lg or None}))' \
    "$1" "$2" "$3" "$4" "$((SECONDS - $5))" "$(rel "${6:-}")" >>"$WORK/tentativas.jsonl"
}

# fim <status> <código>: monta os campos do contrato, grava, marca .done no 0 e sai.
fim() {
  K_CUDA="$TORCH_CUDA" K_RES="$RESULTADO" K_NVCC="$NVCC_V" K_PREC="$PREC" K_SEM="$SEM_TPS" K_COM="$COM_TPS" \
    K_RAPIDO="$RAPIDO" K_QUEBRA="$QUEBRA" python3 - "$WORK" "$REPO_ROOT" >"$WORK/campos.json" <<'PY'
import json, os, re, sys
from pathlib import Path
w, repo = Path(sys.argv[1]), Path(sys.argv[2])
e = lambda k: os.environ.get(k) or None
limpa = lambda s: re.sub(r"\S*/\S*token\S*|hf_\w{6,}", "<omitido>", s, flags=re.I).strip()[:300]
SINAL = re.compile(r"error|erro|fail|falh|traceback|killed|not found|no module|timeout|cannot|unsupported|vigia", re.I)
def resumo(log):  # últimas linhas relevantes do log
    linhas = [l for l in (repo / log).read_text(errors="replace").splitlines() if l.strip()]
    return "\n".join(limpa(l) for l in ([l for l in linhas if SINAL.search(l)] or linhas)[-5:]) or None
tent = [json.loads(l) for l in (w / "tentativas.jsonl").read_text().splitlines()]
if e("K_QUEBRA"):
    tent[-1].update(ok=False, motivo=e("K_QUEBRA"))
for t in tent:
    t["erro_resumo"] = resumo(t["log"]) if t["log"] and not (t["ok"] or t["pulado"]) else None
res, vf = e("K_RES"), w / "versoes.json"
v = json.loads(vf.read_text()) if res in ("wheel", "compilado") and vf.exists() else {}
sem, com = (float(e(k)) if e(k) else None for k in ("K_SEM", "K_COM"))
print(json.dumps({"torch_cuda": e("K_CUDA"), "tentativas": tent, "resultado": res,
    "versoes": {"mamba_ssm": v.get("mamba_ssm"), "causal_conv1d": v.get("causal_conv1d"), "nvcc": e("K_NVCC")},
    "velocidade": e("K_PREC") and {"precisao": e("K_PREC"), "sem_kernel_tps": sem, "com_kernel_tps": com,
        "ganho_x": round(com / sem, 2) if sem and com else None,
        "caminho_rapido_mamba": {"true": True, "false": False}.get(e("K_RAPIDO"))},
    "erros": [limpa(l) for l in (w / "erros.txt").read_text().splitlines() if l.strip()]}, ensure_ascii=False))
PY
  json_write "$ETAPA" "$1" "$START" "$WORK/campos.json" >/dev/null
  log "gravado $(rel "$REPORTS_DIR/$ETAPA.json"): status $1, resultado ${RESULTADO:-null}"
  if [[ "$2" == 0 ]]; then mark_done "$ETAPA"; fi
  FIM=1
  exit "$2"
}

on_exit() {
  local rc=$?
  if [[ "$FIM" != 1 ]]; then
    if [[ "$DIRTY" == 1 ]]; then desinstala || true; fi   # não deixa pacote pela metade
    echo "erro inesperado (código $rc) na linha $LINHA" >>"$WORK/erros.txt"
    (fim falhou 1) || true
  fi
  rm -rf "$WORK"
  if [[ "$FIM" != 1 ]]; then exit 1; fi
}
trap 'LINHA=$LINENO' ERR
trap on_exit EXIT

# verifica <log>: os 5 kernels com tensores pequenos, sob o vigia. 0 passou; 1 reprovou;
# 3 passageira (OOM, busy, inicialização, 124, 125), com o motivo em V_ERR.
verifica() {
  local rc=0
  V_ERR=""
  rm -f "$WORK/versoes.json" "$WORK/motivo.txt"
  printf '\n=== verificação (%s) ===\n' "$(date '+%F %T')" >>"$1"
  notoken python3 "$VM_DIR/vmlib.py" watch --timeout "$VERIFY_S" -- "$PY" - "$WORK" >>"$1" 2>&1 <<'PY' || rc=$?
import json, re, sys, traceback
from importlib.metadata import version
try:
    import torch
    import torch.nn.functional as F
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
    from mamba_ssm.ops.triton.selective_state_update import selective_state_update
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined, mamba_split_conv1d_scan_combined
    torch.manual_seed(0)
    dev, bf, f32 = "cuda", torch.bfloat16, torch.float32
    r = lambda *s, dtype=bf, grad=True: torch.randn(*s, device=dev, dtype=dtype).requires_grad_(grad)
    neg = lambda *s, grad=True: (-torch.rand(*s, device=dev).exp()).requires_grad_(grad)  # A < 0
    def confere(nome, y, *folhas):  # com folhas: backward também
        if folhas:
            y.float().sum().backward()
        torch.cuda.synchronize()
        if not all(t is not None and bool(torch.isfinite(t).all()) for t in (y, *(f.grad for f in folhas))):
            raise RuntimeError(f"{nome}: saída ou gradiente ausente, NaN ou inf")
        print(nome, "ok", flush=True)
    b, l, h, p, g, n = 1, 128, 4, 32, 1, 16  # batch, seqlen, cabeças, headdim, grupos, d_state
    x, w, bias = r(2, 64, l), r(64, 4), r(64)
    confere("causal_conv1d_fn", causal_conv1d_fn(x, w, bias, activation="silu"), x, w, bias)
    xs, B, C, A = r(b, l, h, p), r(b, l, g, n), r(b, l, g, n), neg(h)
    dt = F.softplus(torch.randn(b, l, h, device=dev) - 4).requires_grad_()
    confere("mamba_chunk_scan_combined", mamba_chunk_scan_combined(xs, dt, A, B, C, chunk_size=64), xs, dt, A, B, C)
    cdim = h * p + 2 * g * n
    zx, cw, cb, dtb, A2, D = r(b, l, h * p + cdim + h), r(cdim, 4), r(cdim), r(h, dtype=f32), neg(h), r(h, dtype=f32)
    confere("mamba_split_conv1d_scan_combined",
            mamba_split_conv1d_scan_combined(zx, cw, cb, dtb, A2, D, 64, headdim=p, ngroups=g), zx, cw, cb, dtb, A2, D)
    with torch.no_grad():  # passos da geração
        st = torch.zeros(2, 64, 4, device=dev, dtype=bf)
        confere("causal_conv1d_update", causal_conv1d_update(r(2, 64, grad=False), st, w, bias, activation="silu"))
        rr = lambda *s: r(*s, grad=False)
        confere("selective_state_update", selective_state_update(
            torch.zeros(2, h, p, n, device=dev), rr(2, h, p), rr(2, h, p), neg(h, p, n, grad=False), rr(2, g, n),
            rr(2, g, n), D=torch.ones(h, p, device=dev), dt_bias=torch.rand(h, p, device=dev), dt_softplus=True))
    json.dump({k.replace("-", "_"): version(k) for k in ("mamba-ssm", "causal-conv1d")}, open(f"{sys.argv[1]}/versoes.json", "w"))
except Exception as exc:
    traceback.print_exc()
    texto = f"{type(exc).__name__}: {exc}"
    open(f"{sys.argv[1]}/motivo.txt", "w").write(texto.splitlines()[0][:200])
    sys.exit(3 if re.search(r"out of memory|OutOfMemory|cudaErrorMemoryAllocation|busy|unavailable|"
                            r"initialization error|no CUDA-capable device", texto, re.I) else 1)
PY
  if [[ -s "$WORK/motivo.txt" ]]; then V_ERR="$(cat "$WORK/motivo.txt")"; fi
  case "$rc" in
    0) log "verificação: ok"; return 0 ;;
    3) ;;
    124) V_ERR="timeout ${VERIFY_S}s" ;;
    125) V_ERR="morto pelo vigia de memória" ;;
    137 | 247) V_ERR="morto por SIGKILL (provável OOM)" ;;
    *) log "verificação reprovou: ${V_ERR:-código $rc}"; return 1 ;;
  esac
  log "verificação não concluiu: $V_ERR"
  return 3
}

# bench <sem|com>: o --bench do 03 (que já tem vigia) só com timeout, nunca dois vigias.
# B_EST: ok · passageira (GPU ocupada, vigia, "não concluiu", timeout, sem JSON) · quebra (outro erro, saída 1).
bench() {
  local rc=0 out="$REPORTS_DIR/04_bench_$1.json"
  rm -f "$out"
  log "bench $1 kernel em $PREC (até $BENCH_TIMEOUT; log $(rel "$KLOG"))"
  printf '\n=== bench %s kernel (%s) ===\n' "$1" "$(date '+%F %T')" >>"$KLOG"
  (cd "$REPO_ROOT" && notoken timeout --foreground -k 60 "$BENCH_TIMEOUT" "$PY" "$VM_DIR/03_lumi_smoke.py" \
    --bench --precision "$PREC" --out "$out") >>"$KLOG" 2>&1 || rc=$?
  out="$(python3 - "$out" "$rc" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    d = {}
rc, erro = sys.argv[2], " ".join(str(d.get("erro") or "").split())[:200]
tps, e = d.get("tokens_por_s"), erro.lower()
ok = rc == "0" and not erro and type(tps) in (int, float) and tps > 0
# GPU disputada por outra equipe não prova que os kernels quebram a geração
passa = (e.startswith(("gpu ocupada", "não concluiu")) or "vigia" in e or "timeout" in e
         or any(m in e for m in ("busy", "unavailable", "initialization error", "out of memory", "alloc_failed",
                                 "not_initialized", "not initialized", "launch failure")))
est = "ok" if ok else "quebra" if rc == "1" and erro and not passa else "passageira"
rap = {True: "true", False: "false"}.get(d.get("caminho_rapido_mamba"), "null")
print(est, round(tps, 2) if ok else "-", rap, erro or ("timeout" if rc == "124" else f"código {rc}"), sep="\t")
PY
)"
  IFS=$'\t' read -r B_EST B_TPS B_RAPIDO B_ERR <<<"$out"
  log "bench $1 kernel: $B_EST ($B_TPS tokens/s; $B_ERR)"
}

# conclui <nome> <resultado> <rc do pip> <t0> <log> <motivo>: verifica e registra a tentativa.
# Passou → 0. Reprovou → desinstala e 1. Passageira → mantém os kernels, parcial, exit 1.
conclui() {
  local v=0 motivo="$6"
  if [[ "$3" == 0 ]]; then
    verifica "$5" || v=$?
    if [[ "$v" == 0 ]]; then
      tent "$1" 1 0 "$motivo" "$4" "$5"; RESULTADO="$2" DIRTY=0
      printf '%s %s\n' "$2" "${NVCC_V:--}" >"$METODO_F"; return 0
    fi
    if [[ "$v" == 3 ]]; then
      tent "$1" 0 0 "instalou, mas a verificação não concluiu ($V_ERR)" "$4" "$5"
      RESULTADO="" DIRTY=0   # nada verificado: os kernels ficam e a próxima rodada verifica de novo
      erro "verificação não concluiu ($V_ERR): rode de novo"
      fim parcial 1
    fi
    motivo="instalou, mas a verificação reprovou: ${V_ERR:-?}"
  fi
  tent "$1" 0 0 "$motivo" "$4" "$5"
  desinstala || erro "pip uninstall falhou depois da tentativa $1"
  DIRTY=0
  return 1
}

tenta_wheel() {   # o setup.py só procura o wheel pré-compilado do GitHub, sem compilar
  local t0=$SECONDS rc=0 m=""
  : >"$WHEEL_LOG"
  log "tentativa 1 (wheel): log $(rel "$WHEEL_LOG")"
  DIRTY=1
  pip_k "$WHEEL_LOG" 15m setuptools wheel packaging ninja || rc=$?
  if [[ "$rc" != 0 ]]; then aborta_passageiro wheel "$t0" "$WHEEL_LOG" "ferramentas de build não instalaram (código $rc)"; fi
  (unset CUDA_HOME; CAUSAL_CONV1D_SKIP_CUDA_BUILD=TRUE MAMBA_SKIP_CUDA_BUILD=TRUE \
    pip_k "$WHEEL_LOG" 20m --no-build-isolation --no-cache-dir "${PKGS[@]}") || rc=$?
  if [[ "$rc" == 124 ]]; then m="timeout 20m"; elif [[ "$rc" != 0 ]]; then m="pip install falhou (código $rc)"; fi
  if [[ "$rc" != 0 ]] && pip_passageiro "$WHEEL_LOG" "$rc"; then aborta_passageiro wheel "$t0" "$WHEEL_LOG" "$m"; fi
  # O setup.py engole a falha de download do wheel do GitHub (rede e 404 dão a mesma mensagem) e instala sem a
  # extensão CUDA. Sem extensão e sem acesso ao GitHub, não dá para dizer que o wheel não existe.
  if [[ "$rc" == 0 ]] && ! "$PY" -c 'import importlib.util as u, sys
sys.exit(not all(u.find_spec(n) for n in ("causal_conv1d_cuda", "selective_scan_cuda")))' 2>/dev/null &&
     ! notoken run_timeout 60 "$PY" -c 'import urllib.request as r; r.urlopen("https://github.com", timeout=20)' >>"$WHEEL_LOG" 2>&1; then
    aborta_passageiro wheel "$t0" "$WHEEL_LOG" "wheel sem extensão CUDA e github.com inacessível"
  fi
  conclui wheel wheel "$rc" "$t0" "$WHEEL_LOG" "$m"
}

tenta_compilacao() {   # nvcc do pip; CUDA_HOME só com os pacotes nvidia/* da CUDA maior do torch
  local t0=$SECONDS rc=1 prc=1 jobs=2 s site m="" ch="$VM_HOME/cuda-pip-$TORCH_CUDA" nv=()
  : >"$BUILD_LOG"
  if ! command -v gcc >/dev/null 2>&1 || ! command -v g++ >/dev/null 2>&1; then
    tent compilacao 0 1 "gcc/g++ ausente (sem root para instalar)" "$t0"; return 1
  fi
  log "tentativa 2 (compilação): log $(rel "$BUILD_LOG")"
  for s in "" -cu13; do
    if [[ -n "$s" && "$TORCH_CUDA" != 13.* ]]; then continue; fi
    read -r -a nv <<<"$(nvcc_pkgs "$TORCH_CUDA" "$s" || true)"
    if [[ "${#nv[@]}" -gt 0 ]]; then
      prc=0; pip_k "$BUILD_LOG" 15m "${nv[@]}" || prc=$?
      if [[ "$prc" == 0 ]]; then rc=0; break; fi
    fi
  done
  site="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" || rc=1
  if [[ "$rc" != 0 ]]; then
    if pip_passageiro "$BUILD_LOG" "$prc"; then aborta_passageiro compilacao "$t0" "$BUILD_LOG" "pip do nvcc $TORCH_CUDA"; fi
    tent compilacao 0 0 "nvcc $TORCH_CUDA não instalou pelo pip" "$t0" "$BUILD_LOG"; return 1
  fi
  if ! python3 - "$site" "$TORCH_CUDA" "$ch" >>"$BUILD_LOG" 2>&1 <<'PY'; then
import importlib.metadata as md, os, re, shutil, subprocess, sys
from pathlib import Path
site, cuda, home = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
major = cuda.split(".")[0]
# 12.x → pacotes nvidia-*-cu12; 13.x → -cu13 ou sem sufixo (o venv pode ter sobras de outra CUDA)
pastas = {site / "nvidia" / f"cu{major}"}
for dist in md.distributions(path=[str(site)]):
    nome = re.sub(r"[-_.]+", "-", dist.metadata["Name"] or "").lower()
    suf = re.search(r"-cu(\d+)$", nome)
    if nome.startswith("nvidia-") and (suf.group(1) == major if suf else major != "12"):
        pastas |= {site / Path(f).parts[0] / Path(f).parts[1] for f in dist.files or []
                   if len(Path(f).parts) > 2 and Path(f).parts[0] == "nvidia"}
pastas = sorted(d for d in pastas if d.is_dir())
print("pastas usadas:", *pastas)
nv = [d / "bin/nvcc" for d in pastas if (d / "bin/nvcc").is_file() and f"release {cuda}," in
      subprocess.run([d / "bin/nvcc", "--version"], capture_output=True, text=True).stdout]
if not nv:
    sys.exit(f"nvcc {cuda} não encontrado")
raiz = nv[0].parent.parent
shutil.rmtree(home, ignore_errors=True)
(home / "lib64").mkdir(parents=True)
for sub in ("bin", "nvvm"):
    if (raiz / sub).is_dir():
        (home / sub).symlink_to(raiz / sub)
def liga(alvo, link):
    link.unlink(missing_ok=True)
    link.symlink_to(alvo)
for d in [*(x for x in pastas if x != raiz), raiz]:  # o include do nvcc por último prevalece
    for top, _, arqs in os.walk(d / "include"):
        dest = home / "include" / Path(top).relative_to(d / "include")
        dest.mkdir(parents=True, exist_ok=True)
        for a in arqs:
            liga(Path(top) / a, dest / a)
    for so in [*(d / "lib").glob("*.so*"), *(d / "lib64").glob("*.so*")]:
        liga(so, home / "lib64" / so.name)
for so in sorted((home / "lib64").glob("*.so.*")):  # libX.so → libX.so.N
    if not (plain := home / "lib64" / (so.name.split(".so.")[0] + ".so")).exists():
        liga(so.name, plain)
if falta := [f for f in ("include/cuda_runtime.h", "lib64/libcudart.so") if not (home / f).exists()]:
    sys.exit(f"faltam no CUDA_HOME: {falta}")
print(f"CUDA_HOME={home} (nvcc de {raiz})")
PY
    tent compilacao 0 0 "não montei o CUDA_HOME com o nvcc $TORCH_CUDA do pip" "$t0" "$BUILD_LOG"; return 1
  fi
  NVCC_V="$("$ch/bin/nvcc" --version 2>&1 | tee -a "$BUILD_LOG" | sed -n 's/.*, V\([0-9.]*\).*/\1/p' | tail -n 1)" || true
  DIRTY=1
  while :; do
    log "compilando com MAX_JOBS=$jobs, nvcc ${NVCC_V:-?} (vigia, até ${BUILD_S}s)"
    rc=0
    # shellcheck disable=SC2016 # $0 e $@ são do bash -c
    CUDA_HOME="$ch" PATH="$ch/bin:$PATH" MAX_JOBS="$jobs" NVCC_THREADS=1 TORCH_CUDA_ARCH_LIST="12.1" CAUSAL_CONV1D_FORCE_BUILD=TRUE \
      MAMBA_FORCE_BUILD=TRUE notoken python3 "$VM_DIR/vmlib.py" watch --timeout "$BUILD_S" -- \
      bash -c 'source "$0/lib.sh"; pip_venv "$@"' "$VM_DIR" "$BUILD_LOG" 50m install --no-input --progress-bar off \
      --no-build-isolation --no-cache-dir -c "$CONS" "${PKGS[@]}" >>"$BUILD_LOG" 2>&1 || rc=$?
    if [[ "$rc" != 125 || "$jobs" == 1 ]]; then break; fi
    log "vigia de memória matou a compilação com MAX_JOBS=2: repetindo uma vez com 1"
    jobs=1
  done
  case "$rc" in
    0) if [[ "$jobs" == 1 ]]; then m="compilou com MAX_JOBS=1 (com 2 o vigia de memória matou)"; fi ;;
    124) m="timeout 45m" ;;
    125) m="morto pelo vigia de memória também com MAX_JOBS=1" ;;
    *) m="compilação falhou (código $rc)" ;;
  esac
  if [[ "$rc" != 0 && "$rc" != 124 && "$rc" != 125 ]] && pip_passageiro "$BUILD_LOG" "$rc"; then
    aborta_passageiro compilacao "$t0" "$BUILD_LOG" "$m"
  fi
  if [[ "$rc" == 124 || "$rc" == 125 ]]; then   # limite de tempo ou memória não prova que não compila
    tent compilacao 0 0 "$m: limite de recurso, não incompatibilidade" "$t0" "$BUILD_LOG"
    desinstala || erro "pip uninstall falhou depois da compilação"
    DIRTY=0; erro "compilação não concluiu ($m): rode de novo com o servidor livre"; fim parcial 1
  fi
  conclui compilacao compilado "$rc" "$t0" "$BUILD_LOG" "$m"
}

# 1. torch e a CUDA dele (major.minor); constraints prendem torch, triton e transformers
OUT="$(notoken run_timeout 300 "$PY" -c 'import torch; c = torch.version.cuda or ""
print(torch.__version__, ".".join(c.split(".")[:2]) or "-")' 2>>"$KLOG" | tail -n 1)" || OUT=""
TORCH_V="" C=""
read -r TORCH_V C <<<"$OUT" || true
if [[ -z "$TORCH_V" ]]; then erro "torch ausente ou quebrado no venv (rode 01_torch.sh)"; fim pulado 2; fi
if [[ ! "$C" =~ ^[0-9]+\.[0-9]+$ ]]; then erro "torch $TORCH_V sem CUDA (rode 01_torch.sh)"; fim pulado 2; fi
TORCH_CUDA="$C"
log "torch $TORCH_V, CUDA $TORCH_CUDA"
"$PY" -c 'import importlib.metadata as m
print(*(f"{d.name}=={d.version}" for n in ("torch", "triton", "transformers") for d in m.distributions(name=n)), sep="\n")' >"$CONS"

# 2. precisão do bench: a primeira com ok no 03 (bf16, depois 4bit)
OUT="$(python3 - "$REPORTS_DIR/03_lumi.json" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    sys.exit(print("passageiro 03_lumi.json ausente ou ilegível"))
b = {p: d.get(p) if isinstance(d.get(p), dict) else {} for p in ("bf16", "4bit")}
ok = [p for p in b if b[p].get("status") == "ok"]
falta = [p for p in b if b[p].get("status") not in ("falhou", "pulado") or b[p].get("conclusivo") is False]
print(f"ok {ok[0]}" if ok else f"passageiro {' e '.join(falta)} sem resposta conclusiva" if falta else "conclusivo -")
PY
)"
read -r P_EST P_DET <<<"$OUT"
case "$P_EST" in
  ok) PREC="$P_DET" ;;
  conclusivo) erro "nenhuma precisão gerou no 03 (as duas conclusivas): sem bench" ;;
  *) erro "03 sem precisão ok ($P_DET): rode o 03 e depois o 04 de novo (nada foi instalado)"; fim parcial 1 ;;
esac

# 3. já instalados (rodada anterior)? Senão: bench sem kernel e as tentativas
V=0
verifica "$KLOG" || V=$?
if [[ "$V" == 0 ]]; then
  # método da rodada anterior; instalados fora do kit = ja_instalado (o relatório não afirma wheel nem compilação)
  read -r RESULTADO NVCC_V <"$METODO_F" 2>/dev/null || true
  [[ "$RESULTADO" == wheel || "$RESULTADO" == compilado ]] || RESULTADO=ja_instalado
  [[ "$NVCC_V" == - ]] && NVCC_V=""
  tent "$([[ "$RESULTADO" == compilado ]] && echo compilacao || echo wheel)" 1 1 \
    "kernels já instalados e funcionando no início (método: $RESULTADO)" "$SECONDS"
  if [[ -n "$PREC" ]]; then   # o bench sem kernel da rodada anterior vale se mediu a mesma precisão
    SEM_TPS="$(python3 - "$REPORTS_DIR/04_bench_sem.json" "$PREC" <<'PY' 2>/dev/null || true
import json, sys
d = json.load(open(sys.argv[1])); t = d.get("tokens_por_s")
if d.get("precisao") == sys.argv[2] and not d.get("erro") and type(t) in (int, float) and t > 0: print(round(t, 2))
PY
)"
    if [[ -z "$SEM_TPS" ]]; then erro "sem_kernel_tps null: kernels já instalados; para medir, pip uninstall -y ${PKGS[*]} e rode o 04 de novo"; fi
  fi
elif [[ "$V" == 3 ]]; then
  erro "verificação inicial não concluiu ($V_ERR): rode de novo"
  fim parcial 1
else
  desinstala || erro "pip uninstall de sobras falhou (ver $(rel "$KLOG"))"
  if [[ -n "$PREC" ]]; then
    bench sem
    if [[ "$B_EST" != ok ]]; then erro "bench sem kernel não concluiu ($B_ERR): rode de novo (nada foi instalado)"; fim parcial 1; fi
    SEM_TPS="$B_TPS"
  fi
  tenta_wheel || tenta_compilacao || { RESULTADO=fallback; log "nenhuma tentativa passou: fica o PyTorch puro"; }
fi

# 4. bench com kernel
if [[ "$RESULTADO" != fallback && -n "$PREC" ]]; then
  bench com
  case "$B_EST" in
    ok)
      COM_TPS="$B_TPS" RAPIDO="$B_RAPIDO"
      if [[ "$RAPIDO" == false ]]; then erro "bench com kernel rodou com caminho_rapido_mamba=false: o transformers não usou os kernels"; fi ;;
    quebra)
      if [[ -z "$SEM_TPS" ]]; then
        erro "bench com kernel falhou ($B_ERR) sem bench sem kernel para comparar: pip uninstall -y ${PKGS[*]} e rode o 04 de novo"
        fim parcial 1
      fi
      QUEBRA="kernels passam na verificação, mas quebram a geração do Lumi ($B_ERR)"
      erro "$QUEBRA"
      desinstala || erro "pip uninstall falhou ao voltar ao PyTorch puro (ver $(rel "$KLOG"))"
      RESULTADO=fallback ;;
    *) erro "bench com kernel não concluiu ($B_ERR): rode de novo (os kernels ficam)"; fim parcial 1 ;;
  esac
fi

# 5. já instalados no início: sem medida sem kernel → parcial, mas com .done
if [[ "$RESULTADO" != fallback && -n "$PREC" && -z "$SEM_TPS" ]]; then fim parcial 0; fi
fim ok 0
