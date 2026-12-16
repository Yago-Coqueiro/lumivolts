"""Utilidades comuns do kit de validação da VM (só biblioteca padrão).

Importado pelos scripts Python de scripts/vm/ e usado pelo bash via CLI:
    python3 vmlib.py write-json <etapa> <status> <inicio_epoch> < campos.json
    python3 vmlib.py cgroup
    python3 vmlib.py watch [--kill-pct 0.85] [--timeout S] -- comando args...
Contratos: scripts/vm/CONTRATOS.md
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

VM_DIR = Path(__file__).resolve().parent
REPO_ROOT = VM_DIR.parent.parent
VM_HOME = Path(os.environ.get("VM_HOME", "/home/jovyan"))
VENV_DIR = Path(os.environ.get("VENV", str(VM_HOME / "venvs" / "lumi")))
REPORTS_DIR = Path(os.environ.get("VM_REPORTS_DIR", str(REPO_ROOT / "reports" / "vm")))
LOGS_DIR = REPORTS_DIR / "logs"
MODEL_ID = "ceia-br/lumi-4b"
GB = 1024**3
STATUS_VALIDOS = {"ok", "parcial", "falhou", "pulado"}
TOKENS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
# Working set acima disto antes de uma medida = outros processos no servidor da equipe (notebooks):
# a medida não é conclusiva. O Jupyter sozinho fica bem abaixo.
WS_BASE_MAX_GB = float(os.environ.get("WS_BASE_MAX_GB", "3"))
TIMEOUT_RC = 124          # como o coreutils timeout
VIGIA_MEMORIA_RC = 125
CARENCIA_TIMEOUT_S = 5.0  # SIGTERM → SIGKILL no timeout
CARENCIA_SAIDA_S = 3.0    # SIGTERM → SIGKILL quando o próprio vigia morre

_CG2 = Path("/sys/fs/cgroup")
_CG1 = Path("/sys/fs/cgroup/memory")


def setup_logging(name: str) -> logging.Logger:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s: %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S", stream=sys.stdout)
    return logging.getLogger(name)


def now_iso(epoch: float | None = None) -> str:
    return dt.datetime.fromtimestamp(epoch or time.time()).astimezone().isoformat(timespec="seconds")


def to_gb(value: int | float | None) -> float | None:
    return None if value is None else round(value / GB, 2)


def env_sem_token(**extra: str) -> dict[str, str]:
    """Ambiente para filhos (pip, cargas): o kit não usa token do HF e não o repassa."""
    segredo = ("TOKEN", "KEY", "SECRET", "PASSWORD")  # HF, JupyterHub, Kaggle, W&B: nada disso vai a terceiros
    env = {k: v for k, v in os.environ.items() if k not in TOKENS and not any(s in k.upper() for s in segredo)}
    env.update(extra)
    return env


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _read_int(path: Path) -> int | None:
    raw = _read_text(path)
    try:
        return None if raw in (None, "max") else int(raw)
    except ValueError:
        return None


def read_cgroup() -> dict[str, Any]:
    """Limites e uso do cgroup do contêiner, em bytes (v2, senão v1)."""
    if (_CG2 / "memory.max").exists():
        cpu_max = _read_text(_CG2 / "cpu.max")
        cpus = None
        if cpu_max and not cpu_max.startswith("max"):
            quota, period = cpu_max.split()[:2]
            cpus = round(int(quota) / int(period), 2)
        return {"versao": 2, "memory_max": _read_int(_CG2 / "memory.max"),
                "memory_current": _read_int(_CG2 / "memory.current"), "cpu_max": cpu_max, "cpus": cpus,
                "oom_group": _read_int(_CG2 / "memory.oom.group")}  # 1 = um OOM mata o contêiner inteiro
    limite = _read_int(_CG1 / "memory.limit_in_bytes")
    if limite is not None and limite >= 2**62:  # o v1 usa um número enorme para "sem limite"
        limite = None
    versao = 1 if (_CG1 / "memory.limit_in_bytes").exists() else None
    return {"versao": versao, "memory_max": limite, "memory_current": _read_int(_CG1 / "memory.usage_in_bytes"),
            "cpu_max": None, "cpus": None, "oom_group": None}


def cgroup_memory_current() -> int | None:
    v2 = _read_int(_CG2 / "memory.current")
    return v2 if v2 is not None else _read_int(_CG1 / "memory.usage_in_bytes")


def cgroup_working_set() -> int | None:
    """memory.current menos o cache de arquivos (active_file + inactive_file), em bytes.

    O cache (pip, safetensors lidos por mmap) é limpo e o kernel o devolve antes do OOM.
    Depois da segunda leitura os pesos vão para active_file: contar só o inactive_file
    faria o vigia matar uma carga que cabe.
    """
    current = cgroup_memory_current()
    if current is None:
        return None
    stat = _read_text(_CG2 / "memory.stat") or _read_text(_CG1 / "memory.stat") or ""
    campos = dict(line.split(" ", 1) for line in stat.splitlines() if " " in line)
    try:
        cache = sum(int(campos.get(f"total_{k}") or campos.get(k) or 0) for k in ("active_file", "inactive_file"))
    except ValueError:
        return current
    return max(current - cache, 0)


def _meminfo_bytes() -> dict[str, int]:
    campos: dict[str, int] = {}
    for linha in (_read_text(Path("/proc/meminfo")) or "").splitlines():
        partes = linha.replace(":", " ").split()
        if len(partes) >= 2 and partes[1].isdigit():
            campos[partes[0]] = int(partes[1]) * 1024  # kB
    return campos


def memoria_livre_gpu(cuda_livre: int, cuda_total: int) -> dict[str, Any]:
    """Memória alocável na GPU, em bytes, e a fonte do número.

    Na GB10 (memória unificada) o cudaMemGetInfo não conta o page cache recuperável; o
    MemAvailable conta. Unificada = total do CUDA a até 15% do MemTotal; senão vale o CUDA.
    """
    info = _meminfo_bytes()
    total, disponivel = info.get("MemTotal"), info.get("MemAvailable")
    unificada = bool(total) and abs(cuda_total - total) <= 0.15 * total
    livre = max(cuda_livre, disponivel or 0) if unificada else cuda_livre
    return {"livre": livre, "livre_gb": to_gb(livre), "cuda_livre_gb": to_gb(cuda_livre),
            "mem_available_gb": to_gb(disponivel), "memoria_unificada": unificada,
            "fonte": "MemAvailable" if livre != cuda_livre else "cudaMemGetInfo"}


class PeakSampler:
    """Pico do working set do cgroup (bytes) enquanto o bloco roda: `with PeakSampler() as s: ...`."""

    def __init__(self, interval_s: float = 0.1) -> None:
        self.interval_s = interval_s
        self.peak_bytes: int | None = cgroup_working_set()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            atual = cgroup_working_set()
            if atual is not None and (self.peak_bytes is None or atual > self.peak_bytes):
                self.peak_bytes = atual
            self._stop.wait(self.interval_s)

    def __enter__(self) -> PeakSampler:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=2)


@dataclass
class Vigiado:
    returncode: int
    morto_por: str | None  # None, "timeout" ou "memoria"
    detalhe: str | None
    stdout: str | None = None
    stderr: str | None = None


def run_watched(cmd: list[str], *, kill_pct: float | None = 0.85, timeout_s: float | None = None,
                interval_s: float = 0.1, capture: bool = False, **popen_kwargs: Any) -> Vigiado:
    """Roda cmd numa sessão própria e mata o grupo inteiro se o working set do cgroup passar
    de kill_pct × memory.max (SIGKILL na hora) ou se estourar timeout_s (SIGTERM, carência, SIGKILL).

    Cai antes do OOM do cgroup, que com memory.oom.group=1 derrubaria o Jupyter. Sem
    memory.max legível, vigia só o tempo. Nunca aninhe dois vigias de memória.
    Códigos: o do comando; 124 timeout; 125 morto pelo vigia de memória.
    """
    memory_max = read_cgroup()["memory_max"]
    limite = None if kill_pct is None or memory_max is None else kill_pct * memory_max
    if capture:
        popen_kwargs.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    with _sinais_viram_excecao():
        proc = subprocess.Popen(cmd, start_new_session=True, **popen_kwargs)
        return _vigiar(proc, limite, timeout_s, interval_s)


@contextlib.contextmanager
def _sinais_viram_excecao() -> Iterator[None]:
    """SIGTERM (e SIGHUP, se não ignorado) viram SystemExit enquanto o vigia roda.

    O filho está noutra sessão: se o vigia morresse pelo sinal padrão, o filho seguiria solto.
    Com a exceção, o vigia mata o grupo do filho antes de sair. O SIGHUP ignorado pelo nohup
    continua ignorado.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def _sair(signum: int, _frame: Any) -> None:
        raise SystemExit(128 + signum)

    antigos = {}
    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if sig is not None and signal.getsignal(sig) is not signal.SIG_IGN:
            antigos[sig] = signal.signal(sig, _sair)
    try:
        yield
    finally:
        for sig, antigo in antigos.items():
            signal.signal(sig, antigo)


def _vigiar(proc: subprocess.Popen, limite: float | None, timeout_s: float | None, interval_s: float) -> Vigiado:
    estado: dict[str, str | None] = {"morto_por": None, "detalhe": None}
    fim = threading.Event()

    def matar_grupo(carencia_s: float = 0.0) -> None:
        # a carência deixa um filho que também vigia alguém (o pai do 03) matar o neto antes
        if carencia_s > 0:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                return
            prazo = time.monotonic() + carencia_s
            while proc.poll() is None and time.monotonic() < prazo:
                time.sleep(0.1)
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # o grupo pode ter netos mesmo com o filho morto
        except ProcessLookupError:
            pass

    def vigia() -> None:
        inicio = time.monotonic()
        while not fim.is_set() and proc.poll() is None:
            atual = cgroup_working_set() if limite is not None else None
            if atual is not None and atual > limite:
                estado.update(morto_por="memoria",
                              detalhe=f"working set {to_gb(atual)} GB passou de {to_gb(limite)} GB")
                matar_grupo()
                return
            if timeout_s is not None and time.monotonic() - inicio > timeout_s:
                estado.update(morto_por="timeout", detalhe=f"timeout de {timeout_s:.0f} s")
                matar_grupo(CARENCIA_TIMEOUT_S)
                return
            fim.wait(interval_s)

    t = threading.Thread(target=vigia, daemon=True)
    t.start()
    try:
        out, err = proc.communicate()
    except BaseException:  # Ctrl+C, SIGTERM, SIGHUP: o filho não pode ficar sem vigia
        matar_grupo(CARENCIA_SAIDA_S)
        with contextlib.suppress(Exception):
            proc.wait(timeout=5)
        raise
    finally:
        fim.set()
        t.join(timeout=2)
    rc = {"timeout": TIMEOUT_RC, "memoria": VIGIA_MEMORIA_RC}.get(estado["morto_por"] or "", proc.returncode)
    return Vigiado(rc, estado["morto_por"], estado["detalhe"], out, err)


def write_json(etapa: str, data: dict[str, Any], status: str, inicio: float, erros: list[str] | None = None) -> Path:
    """Grava reports/vm/<etapa>.json com o envelope padrão (gravação atômica)."""
    if status not in STATUS_VALIDOS:
        raise ValueError(f"status inválido: {status}")
    fim = time.time()
    data = dict(data)
    payload = {"etapa": etapa, "status": status, "inicio": now_iso(inicio), "fim": now_iso(fim),
               "duracao_s": round(fim - inicio, 1), "erros": list(erros or []) + list(data.pop("erros", None) or []),
               "fixture": False, **data}
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    alvo = REPORTS_DIR / f"{etapa}.json"
    tmp = alvo.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(alvo)
    return alvo


def read_json(etapa: str) -> dict[str, Any] | None:
    try:
        return json.loads((REPORTS_DIR / f"{etapa}.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None


def mark_done(etapa: str) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / f".done_{etapa}").touch()


def is_done(etapa: str) -> bool:
    return (REPORTS_DIR / f".done_{etapa}").exists()


def _cli(argv: list[str]) -> int:
    cmd = argv[0] if argv else ""
    if cmd in ("--dry-run", "-h", "--help"):
        print(__doc__)
        print(f"[dry-run] relatórios em {REPORTS_DIR}; venv em {VENV_DIR}; nada foi gravado nem executado")
        return 0
    if cmd == "cgroup":
        cg = read_cgroup()
        print(json.dumps({"versao": cg["versao"], "memory_max_gb": to_gb(cg["memory_max"]),
                          "memory_current_gb": to_gb(cg["memory_current"]), "cpu_max": cg["cpu_max"],
                          "cpus": cg["cpus"], "oom_group": cg["oom_group"]}))
        return 0
    if cmd == "watch" and "--" in argv:
        opts, alvo = argv[1:argv.index("--")], argv[argv.index("--") + 1:]
        params = dict(zip(opts[::2], opts[1::2]))
        res = run_watched(alvo, kill_pct=float(params.get("--kill-pct", 0.85)),
                          timeout_s=float(params["--timeout"]) if "--timeout" in params else None, interval_s=0.2)
        if res.morto_por:
            print(f"VIGIA: processo morto ({res.morto_por}): {res.detalhe}", file=sys.stderr, flush=True)
        return res.returncode
    if cmd == "write-json" and len(argv) == 4:
        print(write_json(argv[1], json.load(sys.stdin), argv[2], float(argv[3])))
        return 0
    print(__doc__, file=sys.stderr)
    return 64


if __name__ == "__main__":
    sys.exit(_cli(sys.argv[1:]))
