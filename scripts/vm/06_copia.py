#!/usr/bin/env python3
"""06_copia.py (MVP 1.5, Etapa D.2): que jeito de pôr dados na GPU conta no limite de RAM do contêiner?

O 05 mostrou que copiar os pesos do Lumi da CPU para a GPU aumenta a RAM anônima do processo na mesma medida
e que o modelo criado direto na GPU quase não pesa (o 02 também: memória escrita pela GPU não conta). Este
micro-teste, sem modelo, enche GB na GPU de seis jeitos, cada um num filho vigiado (85% do memory.max):
  gpu             gerado na própria GPU (fill_), o controle;
  pageavel        um tensor de CPU inteiro copiado com copy_;
  pinned          um tensor de CPU criado já em memória pinned, copiado com copy_(non_blocking=True);
  pedacos         blocos de 64 MB de um buffer de CPU reaproveitado;
  pedacos_pinned  blocos de 64 MB de um buffer pinned reaproveitado (o jeito de um carregador por tensor);
  gpu_antes       a GPU escreve zeros primeiro (páginas já criadas por ela) e só depois vem a cópia pageável.
Em cada filho mede o working set do cgroup (o que o vigia e o OOM olham) e a RAM do processo em 5 pontos:
antes, com o buffer de CPU, depois da cópia, depois de soltar a CPU e depois de soltar a GPU. Responde:
a cópia fica cobrada depois de soltar a CPU? E volta quando a memória da GPU é liberada?
Contrato: CONTRATOS.md (06_copia). Não entra no run_all.

Uso na VM:  ~/venvs/lumi/bin/python scripts/vm/06_copia.py [--gb 2] [--dry-run]
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vmlib  # noqa: E402

ETAPA = "06_copia"
METODOS = ("gpu", "pageavel", "pinned", "pedacos", "pedacos_pinned", "gpu_antes")
INTEIROS = ("pageavel", "pinned", "gpu_antes")  # buffer de CPU do tamanho todo: pico = buffer + cópia cobrada
PONTOS = ("antes", "cpu_pronta", "copiado", "cpu_solta", "gpu_solta")
PROC_CAMPOS = {"RssAnon": "rss_anon_gb", "RssFile": "rss_file_gb", "RssShmem": "rss_shmem_gb",
               "VmLck": "vm_lck_gb", "VmPin": "vm_pin_gb"}
BLOCO = 64 * 1024**2
GB_PADRAO, GB_MIN, GB_MAX = 2.0, 0.25, 2.0
CONTEXTO_GB, MARGEM_GB = 0.5, 0.5  # contexto CUDA + torch no filho; folga abaixo do vigia
ASSENTAR_S, CHILD_TIMEOUT_S = 2.0, 600
PID_FILE = vmlib.REPORTS_DIR / "06_copia.pid"
log = vmlib.setup_logging(ETAPA)


# Lógica pura (sem torch, testável num Mac)
def ler_proc() -> dict[str, float | None]:
    vals: dict[str, float | None] = dict.fromkeys(PROC_CAMPOS.values())
    for linha in (vmlib._read_text(Path("/proc/self/status")) or "").splitlines():
        chave = linha.split(":", 1)[0]
        if chave in PROC_CAMPOS:
            with contextlib.suppress(ValueError, IndexError):
                vals[PROC_CAMPOS[chave]] = vmlib.to_gb(int(linha.split()[1]) * 1024)
    return vals


def pico_estimado_gb(metodo: str, gb: float, ws_antes_gb: float) -> float:
    """Pior caso do filho: base + contexto + buffer de CPU (inteiro ou um bloco) + a cópia inteira cobrada."""
    return ws_antes_gb + CONTEXTO_GB + (2 * gb if metodo in INTEIROS else gb + BLOCO / vmlib.GB)


def concluir(metodo: str, r: dict[str, Any], gb: float) -> dict[str, Any]:
    """Pela diferença do working set do cgroup (o que conta para o vigia e o OOM), com a RssAnon ao lado.
    Cobrado = seguiu ≥ 50% do volume acima do início depois de soltar a CPU; volta = depois de soltar a GPU
    ficou < 25% acima. None (nunca um chute) sem as medidas, sem a cópia conferida (soma_ok) ou, num buffer
    pageável inteiro, se o próprio buffer não apareceu no working set (a medida não enxergaria a cobrança)."""
    pts = r.get("pontos") or {}

    def delta(p: str, campo: str = "ws_gb") -> float | None:
        a, b = (pts.get("antes") or {}).get(campo), (pts.get(p) or {}).get(campo)
        return None if a is None or b is None else round(b - a, 2)

    c: dict[str, Any] = {"cobrado_gb": delta("cpu_solta"), "sobra_depois_de_liberar_gb": delta("gpu_solta"),
                         "rss_anon_cobrado_gb": delta("cpu_solta", "rss_anon_gb"),
                         "buffer_visivel_gb": delta("cpu_pronta"), "conta_no_limite": None, "volta_ao_liberar": None}
    if "copiado" in pts and r.get("soma_ok") is not True:
        c["motivo_sem_conclusao"] = "a cópia não foi conferida na GPU"
        return c
    if r.get("cache_pinned_esvaziado") is False:
        c["motivo_sem_conclusao"] = "o cache pinned do PyTorch não foi esvaziado: o buffer ainda contaria"
        return c
    if metodo in ("pageavel", "gpu_antes") and "cpu_pronta" in pts and (c["buffer_visivel_gb"] or 0) < 0.8 * gb:
        c["motivo_sem_conclusao"] = "o buffer de CPU não apareceu no working set"
        return c
    if c["cobrado_gb"] is not None:
        c["conta_no_limite"] = c["cobrado_gb"] >= 0.5 * gb
    if c["conta_no_limite"] and c["sobra_depois_de_liberar_gb"] is not None:
        c["volta_ao_liberar"] = c["sobra_depois_de_liberar_gb"] < 0.25 * gb
    return c


def resumo(metodos: dict[str, dict[str, Any]]) -> list[str]:
    linhas = []
    for nome, r in metodos.items():
        c = r.get("conclusao") or {}
        if r.get("status") != "ok" and c.get("conta_no_limite") is None:
            linhas.append(f"{nome}: não concluiu ({r.get('motivo')})")
        elif c.get("conta_no_limite") is None:
            linhas.append(f"{nome}: sem conclusão ({c.get('motivo_sem_conclusao') or 'faltam medidas'})")
        elif not c["conta_no_limite"]:
            linhas.append(f"{nome}: NÃO conta no limite (working set +{c['cobrado_gb']} GB depois de soltar a CPU)")
        else:
            volta = ("volta" if c["volta_ao_liberar"] else "sem medida" if c["volta_ao_liberar"] is None
                     else f"NÃO volta (sobram {c['sobra_depois_de_liberar_gb']} GB)")
            extra = "" if r.get("status") == "ok" else f" [morreu depois: {r.get('motivo')}]"
            linhas.append(f"{nome}: conta no limite (+{c['cobrado_gb']} GB ficaram cobrados); "
                          f"ao liberar a GPU {volta}{extra}")
    return linhas


def processo_vivo(pid_file: Path, marca: str) -> int | None:
    """PID do arquivo, se ainda vivo e rodando `marca`: duas cargas no mesmo cgroup derrubam o Jupyter."""
    with contextlib.suppress(OSError, ValueError):
        pid = int((vmlib._read_text(pid_file) or "").strip())
        if pid != os.getpid() and marca in (vmlib._read_text(Path(f"/proc/{pid}/cmdline")) or "").replace("\0", " "):
            return pid
    return None


def cabe_agora(extra_gb: float) -> bool:
    """No filho, antes de cada passo grande: o working set de agora + o que vem cabe abaixo do vigia com folga?
    Uma cópia de 2 GB cabe numa amostra de 0,1 s do vigia; sem essa conta ela iria direto ao OOM do cgroup."""
    ws, mm = vmlib.cgroup_working_set(), vmlib.read_cgroup()["memory_max"]
    return ws is not None and mm is not None and ws / vmlib.GB + extra_gb <= 0.85 * mm / vmlib.GB - MARGEM_GB


def _gravar_atomico(out: Path, res: dict[str, Any]) -> None:
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    tmp.replace(out)  # um SIGKILL do vigia no meio da escrita não trunca o que já foi medido


def _morre_com_o_pai() -> None:
    """Se o pai (o vigia) levar SIGKILL, o filho não pode seguir alocando sem vigia."""
    with contextlib.suppress(Exception):
        import ctypes
        import signal
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(signal.SIGKILL))  # PR_SET_PDEATHSIG
        if os.getppid() == 1:
            os._exit(1)


# Filho: um método, um processo (a cobrança de um não se mistura com a do outro)
def child(metodo: str, gb: float, out: Path) -> int:
    _morre_com_o_pai()
    pontos: dict[str, dict[str, Any]] = {}
    res: dict[str, Any] = {"status": "falhou", "pontos": pontos}

    def medir(nome: str) -> None:
        gc.collect()
        time.sleep(ASSENTAR_S)
        pontos[nome] = {"ws_gb": vmlib.to_gb(vmlib.cgroup_working_set()),
                        "current_gb": vmlib.to_gb(vmlib.cgroup_memory_current()), **ler_proc()}
        _gravar_atomico(out, res)

    try:
        import torch
        torch.cuda.init()
        torch.zeros(1, device="cuda")  # contexto criado antes da primeira medida
        torch.cuda.synchronize()
        n = int(gb * vmlib.GB) // BLOCO * BLOCO
        pinned = metodo in ("pinned", "pedacos_pinned")
        medir("antes")
        cpu = None
        tam = 0 if metodo == "gpu" else n if metodo in INTEIROS else BLOCO
        if not cabe_agora((tam + n) / vmlib.GB):
            raise RuntimeError(f"não cabe: working set {pontos['antes']['ws_gb']} GB + {round((tam + n) / vmlib.GB, 2)} GB "
                               "passaria do teto abaixo do vigia")
        if tam:
            cpu = torch.empty(tam, dtype=torch.uint8, pin_memory=pinned).fill_(1)  # pinned direto: sem cópia dupla
        medir("cpu_pronta")
        gpu = torch.empty(n, dtype=torch.uint8, device="cuda")
        if metodo == "gpu":
            gpu.fill_(1)
        elif metodo == "gpu_antes":
            gpu.zero_()
            torch.cuda.synchronize()
            gpu.copy_(cpu)
        elif metodo in ("pageavel", "pinned"):
            gpu.copy_(cpu, non_blocking=pinned)
        else:
            for i in range(0, n, BLOCO):
                gpu[i:i + BLOCO].copy_(cpu, non_blocking=pinned)
                if pinned:
                    torch.cuda.synchronize()  # o buffer pinned é reaproveitado: espera a cópia anterior
        torch.cuda.synchronize()
        res["soma_ok"] = int(gpu[::BLOCO].sum().item()) == n // BLOCO  # a cópia aconteceu de fato
        medir("copiado")
        del cpu
        if pinned:  # o PyTorch guarda a memória pinned num cache próprio que o empty_cache não limpa
            res["cache_pinned_esvaziado"] = False
            with contextlib.suppress(Exception):
                torch._C._host_emptyCache()
                res["cache_pinned_esvaziado"] = True
        medir("cpu_solta")
        del gpu
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        medir("gpu_solta")
        res["status"] = "ok"
    except Exception as exc:
        res["motivo"] = f"{type(exc).__name__}: {exc}"[:400]
    _gravar_atomico(out, res)
    return 0


# Pai: sem torch
def rodar(metodo: str, gb: float, memory_max: int) -> dict[str, Any]:
    ws_antes = vmlib.to_gb(vmlib.cgroup_working_set()) or 0.0
    teto = round(0.85 * memory_max / vmlib.GB - MARGEM_GB, 2)
    pico = round(pico_estimado_gb(metodo, gb, ws_antes), 2)
    if ws_antes > vmlib.WS_BASE_MAX_GB or pico > teto:
        r: dict[str, Any] = {"status": "pulado", "ws_antes_gb": ws_antes, "pico_estimado_gb": pico,
                             "motivo": f"working set de {ws_antes} GB antes (pico estimado {pico} GB, teto {teto} GB): "
                                       "feche os notebooks"}
        r["conclusao"] = concluir(metodo, r, gb)
        log.warning("%s: %s", metodo, r["motivo"])
        return r
    with tempfile.TemporaryDirectory(prefix="copia06_") as tmp:
        out = Path(tmp) / "r.json"
        cmd = [sys.executable, str(Path(__file__).resolve()), "--filho", metodo, "--gb", str(gb), "--resultado", str(out)]
        w = vmlib.run_watched(cmd, timeout_s=CHILD_TIMEOUT_S, env=vmlib.env_sem_token(PYTHONUNBUFFERED="1"))
        r = {}
        with contextlib.suppress(OSError, ValueError):
            r = json.loads(out.read_text())
    if w.morto_por:
        r.update(status="falhou", motivo=f"morto pelo vigia ({w.morto_por}): {w.detalhe}")
    elif not r:
        r = {"status": "falhou", "motivo": f"filho saiu com código {w.returncode} sem resultado"}
    elif r.get("status") != "ok" and not r.get("motivo"):
        r["motivo"] = f"filho saiu com código {w.returncode} no meio"
    r["ws_antes_gb"], r["pico_estimado_gb"] = ws_antes, pico
    r["conclusao"] = concluir(metodo, r, gb)
    log.info("%s: %s %s", metodo, r["status"], json.dumps(r["conclusao"]))
    return r


def gravar(metodos: dict[str, dict[str, Any]], gb: float, inicio: float) -> str:
    status = "ok" if all(r.get("status") == "ok" for r in metodos.values()) else (
        "parcial" if any(r.get("status") == "ok" for r in metodos.values()) else "falhou")
    vmlib.write_json(ETAPA, {"gb_por_metodo": gb, "metodos": metodos, "resumo": resumo(metodos)}, status, inicio,
                     [f"{m}: {r.get('motivo')}" for m, r in metodos.items() if r.get("status") != "ok"])
    return status


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Que cópia para a GPU conta no limite de RAM do contêiner (D.2).")
    p.add_argument("--gb", type=float, default=GB_PADRAO, help=f"volume por método ({GB_MIN} a {GB_MAX}; padrão {GB_PADRAO})")
    p.add_argument("--dry-run", action="store_true", help="mostra o plano; sem torch nem gravação")
    for flag in ("--filho", "--resultado"):
        p.add_argument(flag, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    gb = max(GB_MIN, min(a.gb, GB_MAX))
    if a.filho:
        return child(a.filho, gb, Path(a.resultado))
    for k in vmlib.TOKENS:
        os.environ.pop(k, None)
    memory_max = vmlib.read_cgroup()["memory_max"]
    if a.dry_run:
        log.info("[dry-run] %s GB por método (%s), um filho vigiado cada; memory.max %s GB; nada gravado",
                 gb, ", ".join(METODOS), vmlib.to_gb(memory_max))
        return 0
    vivos = ((vmlib.REPORTS_DIR / "run.pid", "run_all.sh"), (vmlib.REPORTS_DIR / "05_carga.pid", "05_carga.py"),
             (PID_FILE, "06_copia.py"))
    falta = ("sem memory.max ou memory.current legível: sem vigia de memória, o teste não roda"
             if memory_max is None or vmlib.cgroup_working_set() is None else next(
        (f"{marca} está rodando (PID {pid}): espere o fim" for arq, marca in vivos
         if (pid := processo_vivo(arq, marca))), None))
    if falta:
        log.error(falta)
        return 2
    vmlib.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(f"{os.getpid()}\n")
    inicio, metodos, status = time.time(), {}, "falhou"
    try:
        for m in METODOS:
            metodos[m] = rodar(m, gb, memory_max)
            status = gravar(metodos, gb, inicio)  # a cada método: um Ctrl+C não perde os anteriores
    except KeyboardInterrupt:
        log.error("interrompido: gravando o que já foi medido")
        if metodos:
            gravar(metodos, gb, inicio)
        return 130
    finally:
        PID_FILE.unlink(missing_ok=True)
    for linha in resumo(metodos):
        log.info("RESUMO: %s", linha)
    log.info("gravado %s (status: %s)", vmlib.REPORTS_DIR / f"{ETAPA}.json", status)
    log.info("===== fim =====")
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
