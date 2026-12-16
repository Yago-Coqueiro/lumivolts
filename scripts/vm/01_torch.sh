#!/usr/bin/env bash
# 01_torch.sh: instala o PyTorch aarch64 com CUDA no venv e testa se ele roda na GB10 (sm_121).
# Índices cu130 → cu129 → cu128; para no primeiro build aceito. Contrato: scripts/vm/CONTRATOS.md.
set -euo pipefail
# shellcheck source=lib.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib.sh"

ETAPA="01_torch"
INDICES="cu130 cu129 cu128"
INDEX_BASE="https://download.pytorch.org/whl"
PIP_INSTALL=(install --no-input --progress-bar off --only-binary=:all:)
usage() { echo "Uso: bash scripts/vm/01_torch.sh [--dry-run] [-h]  (0 build aceito, 1 falha, 2 sem venv)"; }
DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h | --help) usage; exit 0 ;;
    *) usage >&2; die "argumento desconhecido: $arg" ;;
  esac
done
load_env

if [[ "$DRY_RUN" -eq 1 ]]; then
  log "[dry-run] venv $VENV ($([[ -x "$VENV/bin/python" ]] && echo existe || echo 'ausente: sairia com 2'))"
  log "[dry-run] torch do venv que passa fica; senão $INDICES de $INDEX_BASE/<idx>; gravaria $REPORTS_DIR/$ETAPA.json"
  exit 0
fi

require_venv
ensure_dirs
PY="$VENV/bin/python"
START="$(date +%s)"
TENT="" ERROS="" RESULT="" USADO="" CLASSE="" MOTIVO=""
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN   # o 01 não usa token
has_torch() { "$PY" -I -c 'import importlib.util as u, sys; sys.exit(u.find_spec("torch") is None)' 2>/dev/null; }

# Teste de aceite: define RESULT (JSON), MOTIVO e CLASSE: ok · aviso (cálculo certo com aviso de
# arquitetura) · conclusivo (o build não serve) · passageiro · nao_importa (torch pela metade).
accept() {
  local logf="$1" out rc=0
  out="$(run_timeout 600 "$PY" -I - 2>"$logf" <<'PY'
import json, math, time, warnings
ARQ = ("not compatible", "not supported", "sm_121", "capability")
PASSAGEIRO = ("out of memory", "alloc_failed", "not_initialized", "not initialized", "launch failure", "busy", "unavailable", "initialization", "timeout", "timed out")
mm = {"ok": False, "tflops": None, "erro_relativo": None, "avisos": []}
r = {"torch_versao": None, "cuda_runtime": None, "cuda_disponivel": False, "gpu_nome": None, "capability": None,
     "matmul_bf16": mm}
erro, reprovado = "", False
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    try:
        import torch
        cuda = torch.cuda
        r.update(torch_versao=torch.__version__, cuda_runtime=torch.version.cuda, cuda_disponivel=cuda.is_available())
        if not r["cuda_disponivel"]:
            raise RuntimeError("torch.cuda.is_available() == False")
        r.update(gpu_nome=cuda.get_device_name(0), capability="%d.%d" % tuple(cuda.get_device_capability(0)))
        n = 4096
        a, b = (torch.randn(n, n, device="cuda", dtype=torch.bfloat16) for _ in range(2))
        for _ in range(3): c = a @ b
        cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(10): c = a @ b
        cuda.synchronize(); s = (time.perf_counter() - t0) / 10
        # bloco 256x256 contra a CPU em fp32: kernel errado para sm_121 aparece aqui
        ref = a[:256].float().cpu() @ b[:, :256].float().cpu()
        rel = float((c[:256, :256].float().cpu() - ref).abs().max() / ref.abs().max().clamp_min(1e-6))
        fin = bool(torch.isfinite(c).all().item()) and math.isfinite(rel)
        mm.update(ok=fin and rel < 0.02, tflops=round(2 * n**3 / s / 1e12, 2), erro_relativo=round(rel, 4) if fin else None)
        reprovado = not mm["ok"]
        if reprovado:
            erro = f"matmul bf16 diverge da CPU (erro relativo {rel:.3f})" if fin else "matmul bf16 gerou NaN/Inf"
    except Exception as exc:
        erro = f"{type(exc).__name__}: {exc}"
mm["avisos"] = list(dict.fromkeys(" ".join(str(w.message).split())[:300] for w in caught))[:10]
arq = [a for a in mm["avisos"] if any(k in a.lower() for k in ARQ)]
low = erro.lower()
if r["torch_versao"] is None: classe = "nao_importa"
elif mm["ok"]: classe = "aviso" if arq else "ok"
elif reprovado or "no kernel image" in low or "invalid device function" in low: classe = "conclusivo"
elif r["torch_versao"] and not r["cuda_runtime"]: classe, erro = "conclusivo", f"build sem CUDA ({erro})"
# o aviso aparece em todo build na GB10: só conta se o próprio erro fala da arquitetura
elif any(k in low for k in ("sm_121", "not compatible")) and r["cuda_disponivel"] and not any(k in low for k in PASSAGEIRO):
    classe, erro = "conclusivo", f"sm_121 sem suporte no build: {arq[0]} ({erro})"
else: classe = "passageiro"
motivo = erro or (f"aviso de arquitetura: {arq[0]}" if arq else "")
print(f"RESULTADO_JSON={json.dumps(r, ensure_ascii=False)}\nCLASSE={classe}\nMOTIVO={' '.join(motivo.split())[:300]}")
PY
)" || rc=$?
  printf '%s\n' "$out" >>"$logf"
  RESULT="$(sed -n 's/^RESULTADO_JSON=//p' <<<"$out")"
  CLASSE="$(sed -n 's/^CLASSE=//p' <<<"$out")"
  MOTIVO="$(sed -n 's/^MOTIVO=//p' <<<"$out")"
  if [[ -n "$CLASSE" ]]; then return 0; fi
  CLASSE=passageiro MOTIVO="teste sem resultado (código $rc): $(tail -n 3 "$logf" | tr '\n' ' ' | cut -c1-200)"
  if [[ "$rc" -eq 124 ]]; then MOTIVO="timeout do teste de aceite"; fi
  if grep -qiE 'no kernel image|invalid device function' "$logf"; then CLASSE=conclusivo; fi
}

# add_try <indice> <instalou> <teste_ok> <conclusivo> <inicio_epoch> <motivo>  (booleanos 0/1)
add_try() {
  TENT+="$1"$'\t'"$2"$'\t'"$3"$'\t'"$4"$'\t'"$(($(date +%s) - $5))"$'\t'"$(printf '%s' "$6" | tr '\t\n' '  ' | cut -c1-300)"$'\n'
}

report() {
  if [[ "$1" == falhou ]]; then rm -f "$REPORTS_DIR/.done_$ETAPA"; fi
  python3 -I - "$TENT" "$RESULT" "$USADO" "$ERROS" <<'PY' | json_write "$ETAPA" "$1" "$START" /dev/stdin >/dev/null
import json, sys
tent, res, usado, erros = sys.argv[1:]
res = json.loads(res) if res.strip() else {}
out = {"indice_usado": usado or None, **{k: res.get(k) for k in ("torch_versao", "cuda_runtime", "cuda_disponivel",
       "gpu_nome", "capability", "matmul_bf16")}, "erros": [e for e in erros.splitlines() if e]}
out["tentativas"] = [{"indice": i, "instalou": a == "1", "teste_ok": t == "1", "conclusivo": c == "1",
                      "motivo": m or None, "duracao_s": int(d)}
                     for i, a, t, c, d, m in (x.split("\t") for x in tent.splitlines())]
print(json.dumps(out, ensure_ascii=False))
PY
  log "gravado $REPORTS_DIR/$ETAPA.json (status: $1)"
}

# finish <indice> <instalou> <inicio_epoch> <indice_usado>: aceito sai com 0; passageiro sai com 1
# sem desinstalar; conclusivo volta para quem chamou.
finish() {
  case "$CLASSE" in
    ok | aviso)
      USADO="$4"
      add_try "$1" "$2" 1 0 "$3" "$MOTIVO"
      if [[ "$CLASSE" == ok ]]; then report ok; else ERROS+="torch $4 calcula certo, mas com $MOTIVO"$'\n'; report parcial; fi
      mark_done "$ETAPA"
      exit 0 ;;
    passageiro | nao_importa)
      add_try "$1" "$2" 0 0 "$3" "$MOTIVO"
      ERROS+="falha passageira no teste ($MOTIVO): o torch ficou no venv, rode de novo"$'\n'
      report falhou
      exit 1 ;;
  esac
}

# 1. torch já no venv: passa = fica; não importa = reinstala; reprovado = desinstala no laço.
if has_torch; then
  t0="$(date +%s)"
  log "torch já no venv: rodando o teste de aceite"
  accept "$LOGS_DIR/01_torch_pre_teste.log"
  if [[ "$CLASSE" == nao_importa ]]; then
    ERROS+="torch pré-existente não importa ($MOTIVO): reinstalado"$'\n' RESULT=""
  else
    v="$(sed -n 's/.*"torch_versao": "\([^"]*\)".*/\1/p' <<<"$RESULT")"
    tag="${v##*+}"
    [[ "$tag" == cu* ]] || tag=pre_existente
    finish pre_existente 0 "$t0" "$tag"
    add_try pre_existente 0 0 1 "$t0" "$MOTIVO"
    warn "torch pré-existente ($v) reprovado: $MOTIVO"
  fi
fi

# 2. Índices em ordem; pip que falha não conclui nada e segue para o próximo.
for idx in $INDICES; do
  logf="$LOGS_DIR/01_torch_$idx.log"
  t0="$(date +%s)"
  log "[$idx] instalando torch de $INDEX_BASE/$idx (log: $logf)"
  : >"$logf"
  if has_torch; then pip_venv "$logf" 600 uninstall -y torch || true; fi
  if ! pip_venv "$logf" 3600 "${PIP_INSTALL[@]}" --no-cache-dir --index-url "$INDEX_BASE/$idx" torch; then
    add_try "$idx" 0 0 0 "$t0" "pip falhou: $(tail -n 2 "$logf" | tr '\n' ' ')"
    warn "[$idx] pip falhou (ver $logf)"
    continue
  fi
  "$PY" -I -c 'import numpy' 2>/dev/null || pip_venv "$logf" 900 "${PIP_INSTALL[@]}" numpy ||
    ERROS+="[$idx] numpy não instalou (ver $logf)"$'\n'
  log "[$idx] rodando o teste de aceite"
  accept "$LOGS_DIR/01_torch_${idx}_teste.log"
  finish "$idx" 1 "$t0" "$idx"
  add_try "$idx" 1 0 1 "$t0" "$MOTIVO"
  warn "[$idx] build reprovado: $MOTIVO"
done

ERROS+="nenhum índice ($INDICES) passou no teste de aceite; ver $LOGS_DIR/01_torch_*.log"$'\n'
report falhou
exit 1
