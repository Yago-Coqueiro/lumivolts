#!/usr/bin/env python3
"""02_mem_test.py: a memória da GPU conta no cgroup? Quanto dá para usar? (CONTRATOS.md, 02_mem.json)

O pai (sem torch) roda sob vmlib.run_watched um filho que aloca 1 GB por passo na GPU e imprime
um ponto JSON por linha. Saída: 0 conclusão · 1 inconclusivo · 2 sem torch/CUDA.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vmlib  # noqa: E402

ETAPA = "02_mem"
GB = vmlib.GB
PASSO_GB = 1
LIMITE_PCT = 0.8
VIGIA_PCT = 0.85  # o vigia (run_watched) mata em 85% do memory.max
TIMEOUT_S = 300.0
MOTIVOS = ("cgroup_80pct", "teto_gb", "livre_minimo", "ambiguo", "oom_cuda", "morto_sinal", "erro")


# Lógica pura (sem torch)

def stop_reason(gb_alocados: float, working_set: int | None, memory_max: int | None,
                livre: int | None, teto_gb: float, min_livre_gb: float) -> str | None:
    """Regras antes de cada alocação, na ordem do contrato (bytes)."""
    passo = PASSO_GB * GB
    if memory_max and working_set is not None and working_set + passo > LIMITE_PCT * memory_max:
        return "cgroup_80pct"
    # alocar além de 1,3× o memory.max sem o contêiner cair já prova que não conta: não ocupe a GB10 à toa
    teto = min(teto_gb, 1.3 * memory_max / GB) if memory_max else teto_gb
    if gb_alocados + PASSO_GB > teto + 1e-9:
        return "teto_gb"
    if livre is not None and livre - passo < min_livre_gb * GB:
        return "livre_minimo"
    return None


def ambiguous(pts: list[tuple[float, float | None, float | None]]) -> bool:
    """(gb, memory_current, working_set) com ≥ 3 pontos: memory.current sobe com a GPU e o working set não.
    O vigia só olha o working set; continuar alocando poderia levar o memory.current ao OOM do cgroup."""
    ok = [p for p in pts if p[1] is not None and p[2] is not None]
    if len(ok) < 3:
        return False
    xs = [p[0] for p in ok]
    s_mc, s_ws = linear_slope(xs, [p[1] for p in ok]), linear_slope(xs, [p[2] for p in ok])
    return s_mc is not None and s_ws is not None and s_mc >= 0.5 and s_ws < 0.5


def linear_slope(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else None


def conclude(curva: list[dict[str, Any]], motivo: str | None, memory_max_gb: float | None) -> dict[str, Any]:
    """Inclinações, conta_no_cgroup e gb_utilizaveis; "aviso" explica um null."""
    def slope_of(campo: str) -> tuple[float | None, int]:
        pts = [(p["gb_alocados"], p[campo]) for p in curva if p.get(campo) is not None]
        return linear_slope([x for x, _ in pts], [y for _, y in pts]), len(pts)

    ws = "working_set_gb" if curva and all(p.get("working_set_gb") is not None for p in curva) else "memory_current_gb"
    slope, n = slope_of(ws)
    slope_mc, _ = slope_of("memory_current_gb")
    conta: bool | None = None
    aviso = None
    if slope is not None and slope >= 0.5:
        if n >= 3:
            conta = True
        else:
            aviso = f"inconclusivo: só {n} pontos (inclinação {slope:.2f}, parada {motivo}); rode de novo"
    elif slope is not None and n >= 3:
        conta = False
    if slope is not None and slope < 0.5 and (slope_mc or 0) >= 0.5:
        conta, aviso = None, "memory.current sobe com a GPU, mas o working set não: contabilidade ambígua"
    ws0 = curva[0].get(ws) if curva and curva[0]["gb_alocados"] == 0 else None
    if ws0 is not None and ws0 > vmlib.WS_BASE_MAX_GB:
        conta, aviso = None, (f"working set inicial de {ws0:.1f} GB (> {vmlib.WS_BASE_MAX_GB:.0f} GB): há outros "
                              "processos no servidor; feche os notebooks e rode de novo")
    if memory_max_gb is None:
        conta, aviso = None, "memory.max ilegível: não dá para saber se a GPU conta no cgroup"
    incl = None if slope is None else round(slope, 2)
    gb_max = max((float(p["gb_alocados"]) for p in curva), default=None)
    util = gb_max
    if conta and ws0 is not None and incl is not None:
        util = max(round((VIGIA_PCT * memory_max_gb - ws0) / max(incl, 1.0) - 0.5, 2), 0.0)
    return {"inclinacao": incl, "inclinacao_memory_current": None if slope_mc is None else round(slope_mc, 2),
            "conta_no_cgroup": conta, "gb_utilizaveis": util, "gb_alocados_max": gb_max,
            "gb_utilizaveis_limite_inferior": motivo in ("teto_gb", "livre_minimo"), "aviso": aviso}


def final_reason(fim_motivo: str | None, rc: int, morto_por: str | None) -> str:
    """Motivo do filho; senão morte pelo vigia de memória ou por sinal; senão erro (inclui timeout)."""
    if fim_motivo in MOTIVOS:
        return fim_motivo
    return "morto_sinal" if morto_por == "memoria" or rc < 0 else "erro"


# Filho: único processo com torch

def _emit(**msg: Any) -> None:
    print(json.dumps(msg, ensure_ascii=False), flush=True)


def child(teto_gb: float, min_livre_gb: float) -> int:
    try:
        import torch
        if not torch.cuda.is_available():
            raise ImportError("torch.cuda.is_available() == False")
    except ImportError as exc:
        _emit(fim=True, motivo_parada=None, erro=f"sem torch/CUDA: {exc}")
        return 2
    memory_max = vmlib.read_cgroup()["memory_max"]
    blocks: list[Any] = []
    pts: list[tuple[float, float | None, float | None]] = []
    motivo = erro = None
    try:
        torch.cuda.init()
        while True:  # um ponto por estado; o ponto 0 vem com o contexto CUDA criado
            mem = vmlib.memoria_livre_gpu(*torch.cuda.mem_get_info())
            ws, mc = vmlib.cgroup_working_set(), vmlib.cgroup_memory_current()
            pts.append((len(blocks) * PASSO_GB, vmlib.to_gb(mc), vmlib.to_gb(ws)))
            _emit(gb_alocados=len(blocks) * PASSO_GB, memory_current_gb=vmlib.to_gb(vmlib.cgroup_memory_current()),
                  working_set_gb=vmlib.to_gb(ws), cuda_livre_gb=mem["cuda_livre_gb"], livre_gb=mem["livre_gb"],
                  memoria_unificada=mem["memoria_unificada"], fonte=mem["fonte"])
            motivo = stop_reason(len(blocks) * PASSO_GB, ws, memory_max, mem["livre"], teto_gb, min_livre_gb)
            motivo = motivo or ("ambiguo" if ambiguous(pts) else None)
            if motivo:
                break
            try:
                blocks.append(torch.empty(PASSO_GB * GB, dtype=torch.uint8, device="cuda").fill_(1))
                torch.cuda.synchronize()  # fill_ + synchronize: as páginas existem de fato
            except torch.cuda.OutOfMemoryError:
                motivo = "oom_cuda"
                break
    except Exception as exc:
        motivo = "oom_cuda" if "out of memory" in str(exc).lower() else "erro"
        erro = f"{type(exc).__name__}: {exc}"[:400]
    finally:
        blocks.clear()
        with contextlib.suppress(Exception):
            torch.cuda.empty_cache()
    _emit(fim=True, motivo_parada=motivo, erro=erro)
    return 0


# Pai: sem torch

def parent(teto_gb: float, min_livre_gb: float, dry_run: bool) -> int:
    log = vmlib.setup_logging(ETAPA)
    inicio = time.time()
    cg = vmlib.read_cgroup()
    if cg["memory_max"] is None:
        teto_gb = min(teto_gb, 3.0)  # sem memory.max legível não há vigia de memória
    tem_torch = importlib.util.find_spec("torch") is not None  # procura sem importar
    if dry_run:
        log.info("[dry-run] passos de %s GB; para em working set + passo > %.0f%% do memory.max (%s GB), teto %s GB, "
                 "livre < %s GB ou OOM; vigia %.0f%% e %.0f s; torch: %s; nada gravado em %s", PASSO_GB,
                 LIMITE_PCT * 100, vmlib.to_gb(cg["memory_max"]), teto_gb, min_livre_gb, VIGIA_PCT * 100,
                 TIMEOUT_S, tem_torch, vmlib.REPORTS_DIR)
        return 0
    data: dict[str, Any] = {
        "memory_max_gb": vmlib.to_gb(cg["memory_max"]), "memory_current_inicial_gb": vmlib.to_gb(cg["memory_current"]),
        "working_set_inicial_gb": vmlib.to_gb(vmlib.cgroup_working_set()), "passo_gb": PASSO_GB,
        "limite_pct": LIMITE_PCT, "teto_gb": teto_gb, "min_livre_gb": min_livre_gb, "memoria_unificada": None,
        "fonte_memoria_livre": None, "curva": [], "motivo_parada": None, **conclude([], None, None)}
    data.pop("aviso")
    (vmlib.REPORTS_DIR / f".done_{ETAPA}").unlink(missing_ok=True)
    if not tem_torch:
        vmlib.write_json(ETAPA, data, "pulado", inicio, ["torch ausente (rode 01_torch.sh)"])
        return 2

    cmd = [sys.executable, str(Path(__file__).resolve()), "--filho",
           "--teto-gb", str(teto_gb), "--min-livre-gb", str(min_livre_gb)]
    res = vmlib.run_watched(cmd, timeout_s=TIMEOUT_S, capture=True, env=vmlib.env_sem_token())
    fim: dict[str, Any] = {}
    for line in (res.stdout or "").splitlines():  # inclui o que saiu antes de o vigia matar
        with contextlib.suppress(ValueError):
            msg = json.loads(line)
            if isinstance(msg, dict) and msg.get("fim"):
                fim = msg
            elif isinstance(msg, dict) and "gb_alocados" in msg:
                unif, fonte = msg.pop("memoria_unificada", None), msg.pop("fonte", None)
                if not data["curva"]:
                    data["memoria_unificada"], data["fonte_memoria_livre"] = unif, fonte
                data["curva"].append(msg)
    erros = [e for e in (fim.get("erro"), res.detalhe) if e]
    if res.returncode != 0 and res.stderr:
        erros.append("stderr do filho: " + " | ".join(res.stderr.strip().splitlines()[-3:])[-400:])
    if res.returncode == 2:
        vmlib.write_json(ETAPA, data, "pulado", inicio, erros)
        log.error("sem torch/CUDA: %s", "; ".join(erros))
        return 2

    data["motivo_parada"] = final_reason(fim.get("motivo_parada"), res.returncode, res.morto_por)
    data.update(conclude(data["curva"], data["motivo_parada"], data["memory_max_gb"]))
    aviso, conta = data.pop("aviso"), data["conta_no_cgroup"]
    if conta is None:
        erros.append(aviso or "inconclusivo: pontos insuficientes para dizer se a GPU conta no cgroup")
    vmlib.write_json(ETAPA, data, "parcial" if conta is None else "ok", inicio, erros)
    log.info("%d pontos | parada %s | inclinação %s | conta no cgroup %s | GB utilizáveis %s",
             len(data["curva"]), data["motivo_parada"], data["inclinacao"], conta, data["gb_utilizaveis"])
    if conta is None:
        return 1
    vmlib.mark_done(ETAPA)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Memória da GPU contra o cgroup (seguro para o Jupyter).")
    p.add_argument("--dry-run", action="store_true", help="mostra o plano; não importa torch nem grava nada")
    p.add_argument("--teto-gb", type=float, default=60.0, help="máximo de GB alocados (padrão 60; sem memory.max, 3)")
    p.add_argument("--min-livre-gb", type=float, default=16.0, help="livre mínimo na GPU (padrão 16)")
    p.add_argument("--filho", action="store_true", help=argparse.SUPPRESS)
    try:
        a = p.parse_args(argv)
    except SystemExit as exc:  # erro de uso sai com 1: o 2 é "pré-requisito ausente"
        return 1 if exc.code == 2 else int(exc.code or 0)
    if a.filho:
        return child(a.teto_gb, a.min_livre_gb)
    return parent(a.teto_gb, a.min_livre_gb, a.dry_run)


if __name__ == "__main__":
    sys.exit(main())
