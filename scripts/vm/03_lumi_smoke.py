#!/usr/bin/env python3
"""03_lumi_smoke.py: o Lumi gera em bf16 e em 4-bit, com que tok/s e pico? Contrato: CONTRATOS.md (03_lumi).
O pai (sem torch) instala, baixa o snapshot sem token e roda um filho por precisão sob vmlib.run_watched."""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata as md
import importlib.util
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vmlib  # noqa: E402

ETAPA = "03_lumi"
PRECISOES = ("bf16", "4bit")
# Perguntas genéricas fixas no código: nunca vêm do test.csv (regra 3 do CLAUDE.md).
QUESTIONS = ("O que faz a ANEEL? Responda em uma frase.",
             "O que é a tarifa de energia elétrica? Responda em uma frase.",
             "Qual a diferença entre geração e distribuição de energia elétrica? Responda em uma frase.")
BENCH_PROMPT = "Explique como funciona o sistema elétrico brasileiro, da geração até o consumidor final."
NEW_TOKENS, WARMUP_TOKENS = 128, 8
PIP_LOG = vmlib.LOGS_DIR / "03_pip.log"
PIP_TIMEOUT_S, CHILD_TIMEOUT_S = 1800, 3600
SEM_LIMITE_GB, FOLGA_BF16_GB = 3.0, 3.0
# Bench só vale com a GB10 parada para os outros e medidas estáveis: o ganho dos kernels é uma razão de duas medidas
GPU_UTIL_MAX_PCT, BENCH_REPETICOES, BENCH_VARIACAO_MAX = 10, 3, 0.15
MIN_LIVRE_GB = float(os.environ.get("MEM_MIN_LIVRE_GB", "16"))
SNAPSHOT_PATTERNS = ["*.json", "*.safetensors", "*.py", "*.txt", "*.model", "*.jinja", "*.tiktoken"]
NO_WHEEL_BNB = "bitsandbytes sem wheel para aarch64 (No matching distribution)"
NET_MARKERS = ("newconnectionerror", "connectionerror", "readtimeout", "max retries", "name resolution",
               "proxyerror", "sslerror", "retrying (retry(")
HTTP_5XX = re.compile(r"http[^\n]{0,40}\b5\d\d\b|\b5\d\d\b[^\n]{0,12}(server error|unavailable|bad gateway)")
HTTP_4XX = re.compile(r"http[^\n]{0,40}\b4\d\d\b|\b4\d\d\b[^\n]{0,12}client error|could not fetch url")
OOM_MARKERS = ("out of memory", "outofmemoryerror", "cudaerrormemoryallocation")
KERNEL_MARKERS = ("no kernel image", "invalid device function")
BNB_GPU_MARKERS = ("compiled without gpu", "not compiled with cuda", "cuda setup failed", "no gpu support",
                   "libbitsandbytes")
BLOCK_KEYS = (("mamba", ("mamba", "ssm")), ("atencao", ("attention", "attn")),
              ("mlp", ("mlp", "moe", "expert", "ffn")))
CAMPOS = ("status", "motivo", "conclusivo", "estimativa_gb", "livre_antes_gb", "working_set_antes_gb",
          "tempo_carga_s", "tokens_por_s", "pico_cuda_gb", "pico_cgroup_gb", "gpu_util_antes_pct", "exemplos")
log = vmlib.setup_logging(ETAPA)

# Lógica pura (sem torch, testável num Mac)
def estimate_gb(safetensors_bytes: int, precision: str) -> float | None:
    fator = 1.2 if precision == "bf16" else 0.4 * 1.2
    return round(safetensors_bytes * fator / vmlib.GB, 2) if safetensors_bytes else None

def decide_skip(precision: str, est_gb: float | None, mem02: dict[str, Any] | None,
                memory_max: int | None) -> tuple[str, bool] | None:
    """(motivo, conclusivo) para não carregar, ou None."""
    if est_gb is None:
        return "nenhum *.safetensors no snapshot: sem estimativa de memória", False
    conta, util = (mem02 or {}).get("conta_no_cgroup"), (mem02 or {}).get("gb_utilizaveis")
    if precision == "bf16" and conta is True and isinstance(util, (int, float)):
        if est_gb + FOLGA_BF16_GB > util:
            return (f"regra (a): estimativa bf16 {est_gb:.2f} GB + {FOLGA_BF16_GB:.0f} GB > {util:.2f} GB "
                    "utilizáveis (02_mem: a GPU conta no cgroup)"), True
    elif precision == "bf16" and conta is not False:
        return "regra (b): 02_mem ausente ou inconclusivo; refaça o 02 e depois o 03", False
    if memory_max is None and est_gb > SEM_LIMITE_GB:
        return f"sem memory.max legível: carga de {est_gb:.2f} GB > {SEM_LIMITE_GB:.0f} GB sem vigia", False
    return None

def gpu_busy(livre_gb: float | None, est_gb: float | None, min_livre_gb: float = MIN_LIVRE_GB) -> str | None:
    if livre_gb is None or livre_gb - (est_gb or 0.0) >= min_livre_gb:
        return None
    return f"GPU ocupada: {livre_gb:.2f} GB livres, {est_gb or 0:.2f} GB estimados, mínimo {min_livre_gb:.0f} GB livre"

def is_oom(motivo: str | None) -> bool:
    return any(m in (motivo or "").lower() for m in OOM_MARKERS)

def classify(motivo: str | None, bench: bool = False) -> bool:
    """A falha responde "não roda"? OOM do CUDA nunca (na GB10 não prova que não cabe)."""
    t = (motivo or "").lower()
    if t.startswith("gpu ocupada") or is_oom(t):
        return False
    if t.startswith("morto pelo vigia de memória"):
        return not bench
    if t.startswith(NO_WHEEL_BNB.lower()) or any(m in t for m in KERNEL_MARKERS):
        return True
    return "bitsandbytes" in t and any(m in t for m in BNB_GPU_MARKERS)

def pip_no_wheel(output: str) -> bool:
    t = output.lower()
    return ("no matching distribution" in t and not any(m in t for m in NET_MARKERS)
            and not HTTP_5XX.search(t) and not HTTP_4XX.search(t))  # 403/429 do índice imprimem o mesmo

def layer_types(cfg: dict[str, Any]) -> dict[str, int] | None:
    pat = cfg.get("hybrid_override_pattern")
    seq = [c for c in pat if c not in " |,"] if isinstance(pat, str) else (
        cfg.get("layers_block_type") or cfg.get("layer_types") or [])
    if not seq:
        return None
    tipos = {"mamba": 0, "atencao": 0, "mlp": 0, "outro": 0}
    for x in (str(v).lower() for v in seq):
        tipos["mamba" if x in ("m", "mamba", "mamba2") else "atencao" if x in ("*", "attention", "full_attention")
              else "mlp" if x in ("-", "e", "mlp", "moe") else "outro"] += 1
    return tipos

def block_kind(ancestors: list[str]) -> str:
    """Tipo do bloco pai mais próximo de uma nn.Linear (classes do mais próximo ao mais distante)."""
    for cls in (c.lower() for c in ancestors if not c.lower().endswith(("model", "forcausallm", "modulelist"))):
        for kind, keys in BLOCK_KEYS:
            if any(k in cls for k in keys):
                return kind
    return "outros"

def group_target_modules(entries: list[tuple[str, list[str]]]) -> dict[str, list[str]]:
    grupos: dict[str, set[str]] = {"atencao": set(), "mamba": set(), "mlp": set(), "outros": set()}
    for name, ancestors in entries:
        grupos[block_kind(ancestors)].add(name.rsplit(".", 1)[-1])
    return {k: sorted(v) for k, v in grupos.items()}

def bloco(status: str, motivo: str | None = None, conclusivo: bool = True,
          medidas: dict[str, Any] | None = None) -> dict[str, Any]:
    b: dict[str, Any] = {**dict.fromkeys(CAMPOS), "exemplos": []}
    b.update({k: v for k, v in (medidas or {}).items() if k in CAMPOS and v is not None})
    b.update(status=status, motivo=motivo, conclusivo=conclusivo)
    return b

def overall(blocos: list[dict[str, Any]]) -> str:
    return ("ok" if all(b["conclusivo"] for b in blocos)
            else "parcial" if any(b["status"] == "ok" for b in blocos) else "falhou")

# Filho: único processo com torch/CUDA
def _load(precision: str, rev: str) -> tuple[Any, Any, bool]:
    import torch
    import transformers
    from huggingface_hub import hf_hub_download
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

    cfg = json.loads(Path(hf_hub_download(vmlib.MODEL_ID, "config.json", revision=rev, token=False)).read_text())
    # código remoto só se o transformers não conhece o model_type, e sempre na revisão fixada
    trust = bool(cfg.get("auto_map")) and cfg.get("model_type") not in CONFIG_MAPPING_NAMES
    ver = tuple(int(x) for x in re.findall(r"\d+", transformers.__version__)[:2])
    kw: dict[str, Any] = {"revision": rev, "trust_remote_code": trust, "token": False, "device_map": "cuda",
                          ("dtype" if ver >= (4, 56) else "torch_dtype"): torch.bfloat16,
                          **({"low_cpu_mem_usage": True} if ver < (5, 0) else {})}
    if precision == "4bit":
        try:
            import bitsandbytes  # noqa: F401
        except Exception as exc:
            raise RuntimeError(f"bitsandbytes não importa: {type(exc).__name__}: {exc}") from exc
        kw["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    tok = transformers.AutoTokenizer.from_pretrained(vmlib.MODEL_ID, revision=rev, trust_remote_code=trust, token=False)
    model, info = transformers.AutoModelForCausalLM.from_pretrained(vmlib.MODEL_ID, output_loading_info=True, **kw)
    faltam = [k for k in info.get("missing_keys") or [] if "lm_head" not in k]  # lm_head amarrado aos embeddings
    if faltam:  # pesos não inicializados geram lixo com status ok
        raise RuntimeError(f"pesos não carregados ({len(faltam)} missing_keys, ex.: {faltam[0]})")
    return model.eval(), tok, trust

def _generate(model: Any, tok: Any, prompt: str, n: int, fixed: bool = False) -> tuple[str, int, float]:
    import torch
    enc = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True, enable_thinking=False)
    enc = {k: v.to("cuda") for k, v in enc.items() if k != "token_type_ids"}
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=n, do_sample=False, pad_token_id=pad,
                             **({"min_new_tokens": n} if fixed else {}))
    torch.cuda.synchronize()
    novos = out[0, enc["input_ids"].shape[1]:]
    return tok.decode(novos, skip_special_tokens=True).strip(), int(novos.numel()), time.perf_counter() - t0

def _inspect(model: Any) -> dict[str, Any]:
    import torch
    classes = {n: type(m).__name__ for n, m in model.named_modules()}
    entries = [(n, [classes.get(".".join(n.split(".")[:i]), "") for i in range(n.count("."), 0, -1)])
               for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]  # Linear4bit é subclasse
    total = 0
    for p in model.parameters():  # Params4bit guarda 2 valores por byte: vale o shape do quant_state
        shape = getattr(getattr(p, "quant_state", None), "shape", None)
        total += torch.Size(shape).numel() if shape is not None else p.numel()
    return {"target_modules": group_target_modules(entries), "num_parametros_b": round(total / 1e9, 2)}

KERNEL_FNS = ("mamba_chunk_scan_combined", "mamba_split_conv1d_scan_combined", "causal_conv1d_fn",
              "selective_state_update", "causal_conv1d_update", "mamba2_chunk_scan", "mamba2_selective_state_update",
              "mamba2_split_conv1d_scan_combined")

def _do_kernel(fn: Any) -> bool:
    """A função (ou o que um decorador do transformers 5.2x guarda na closure) vem do mamba_ssm/causal_conv1d?
    O functools.wraps copia o __module__ do fallback em PyTorch puro: só a closure diz o que roda de fato."""
    alvos = [fn]
    with contextlib.suppress(Exception):
        alvos += [v for v in inspect.getclosurevars(fn).nonlocals.values() if callable(v)]
    return any(str(getattr(a, "__module__", "")).startswith(("mamba_ssm", "causal_conv1d")) for a in alvos)

def _fast_path(model: Any) -> bool | None:
    """True com evidência de kernel em uso; False só quando o transformers diz que não há caminho rápido;
    None quando não dá para saber (nunca afirma "não usou" sem evidência)."""
    mods = {type(m).__module__ for m in model.modules() if "mamba" in type(m).__name__.lower()}
    mods |= {type(model).__module__}
    flags = []
    for name in mods:
        mod = sys.modules.get(name)
        if any(_do_kernel(fn) for n in KERNEL_FNS if (fn := getattr(mod, n, None)) is not None):
            return True
        flag = getattr(mod, "is_fast_path_available", None)
        with contextlib.suppress(Exception):
            flag = flag() if callable(flag) else flag
        if isinstance(flag, bool):
            flags.append(flag)
    return False if flags and not any(flags) else None

def gpu_util_pct(amostras: int = 3) -> int | None:
    """Maior utilização da GB10 inteira (todas as equipes) em ~amostras segundos; None sem nvidia-smi."""
    vals = []
    for i in range(amostras):
        with contextlib.suppress(Exception):
            out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10).stdout
            vals += [int(x) for x in re.findall(r"\d+", out)]
        if i < amostras - 1:
            time.sleep(1)
    return max(vals) if vals else None

def bench_tps(medidas: list[float], util_antes: int | None) -> tuple[float, str | None]:
    """Mediana das repetições e o motivo para não confiar nela (GPU disputada), ou None."""
    med = sorted(medidas)[len(medidas) // 2]
    if util_antes is not None and util_antes > GPU_UTIL_MAX_PCT:
        return med, f"GPU ocupada: GB10 em {util_antes}% de uso por outros antes da medida"
    if med > 0 and (max(medidas) - min(medidas)) / med > BENCH_VARIACAO_MAX:
        return med, (f"GPU ocupada: as {len(medidas)} medidas de tokens/s variaram "
                     f"{(max(medidas) - min(medidas)) / med:.0%} (outra equipe usando a GB10?)")
    return med, None

def child(precision: str, rev: str, est_gb: float | None, out: Path, bench: bool, limit: int) -> int:
    try:
        import torch
        if not torch.cuda.is_available():
            raise ImportError("torch.cuda.is_available() == False")
    except ImportError as exc:
        out.write_text(json.dumps({"status": "falhou", "motivo": f"sem torch/CUDA: {exc}"}))
        return 2
    res: dict[str, Any] = {"status": "falhou"}
    sampler = None
    try:
        util = gpu_util_pct()  # antes de carregar: o utilization.gpu é a média da janela anterior
        res["gpu_util_antes_pct"] = util
        mem = vmlib.memoria_livre_gpu(*torch.cuda.mem_get_info())
        res["livre_antes_gb"] = mem["livre_gb"]
        if busy := gpu_busy(mem["livre_gb"], est_gb):
            raise RuntimeError(busy)
        with vmlib.PeakSampler() as sampler:
            t0 = time.perf_counter()
            model, tok, res["trust_remote_code"] = _load(precision, rev)
            res["tempo_carga_s"] = round(time.perf_counter() - t0, 1)
            if bench:  # aquecimento com o mesmo prompt e tamanho: compila o que o Triton precisar fora da medida
                _generate(model, tok, BENCH_PROMPT, NEW_TOKENS, fixed=True)
            else:
                _generate(model, tok, QUESTIONS[0], WARMUP_TOKENS)
            if bench:
                medidas, n, dt = [], 0, 0.0
                for _ in range(BENCH_REPETICOES):
                    _, n, dt = _generate(model, tok, BENCH_PROMPT, NEW_TOKENS, fixed=True)
                    medidas.append(n / dt if dt else 0.0)
                tps, instavel = bench_tps(medidas, util)
                res.update(tokens_gerados=n, tempo_s=round(dt, 2), caminho_rapido_mamba=_fast_path(model),
                           tokens_por_s_repeticoes=[round(x, 2) for x in medidas])
                if instavel:
                    raise RuntimeError(instavel)
                tot_n, tot_t = tps, 1.0  # tokens_por_s = mediana
            else:
                res.update(_inspect(model), exemplos=[])
                tot_n, tot_t = 0, 0.0
                for q in QUESTIONS[:limit]:
                    txt, n, dt = _generate(model, tok, q, NEW_TOKENS)
                    log.info("%d tokens em %.1f s: %s → %s", n, dt, q, txt[:160])
                    res["exemplos"].append(dict(pergunta=q, resposta=txt, tokens_gerados=n, tempo_s=round(dt, 2)))
                    tot_n, tot_t = tot_n + n, tot_t + dt
            res.update(status="ok", tokens_por_s=round(tot_n / tot_t, 2) if tot_t else None)
    except Exception as exc:
        res["motivo"] = (str(exc) if str(exc).startswith("GPU ocupada") else f"{type(exc).__name__}: {exc}")[:600]
        log.error("%s falhou: %s", precision, res["motivo"])
    finally:
        res["pico_cgroup_gb"] = vmlib.to_gb(sampler.peak_bytes) if sampler else None
        with contextlib.suppress(Exception):
            res["pico_cuda_gb"] = vmlib.to_gb(torch.cuda.max_memory_allocated())
        out.write_text(json.dumps(res, ensure_ascii=False))
    return 0

# Pai: sem torch
def run_child(precision: str, rev: str, est_gb: float | None, bench: bool, limit: int = 3) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="lumi03_") as tmp:
        out = Path(tmp) / "r.json"
        cmd = [sys.executable, str(Path(__file__).resolve()), "--filho", precision, "--rev", rev,
               "--est", str(est_gb or 0), "--resultado", str(out), "--limit", str(limit)] + ["--bench"] * bench
        log.info("filho %s: vigia em 85%% do memory.max e %d s", precision, CHILD_TIMEOUT_S)
        w = vmlib.run_watched(cmd, timeout_s=CHILD_TIMEOUT_S,
                              env=vmlib.env_sem_token(HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1"))
        r: dict[str, Any] = {}
        with contextlib.suppress(OSError, ValueError):
            r = json.loads(out.read_text())
    if w.morto_por:
        r.update(status="falhou", motivo=f"morto pelo vigia {'de memória' if w.morto_por == 'memoria' else 'de tempo'}"
                                         f": {w.detalhe}")
    elif not r:  # morreu sem gravar ou resultado ilegível
        r = {"status": "falhou", "motivo": f"filho saiu com código {w.returncode} sem resultado", "sem_resultado": 1}
    return {**r, "rc": w.returncode}

def pip(args: list[str]) -> tuple[bool, str]:
    """pip install sem token, só binários, com o torch do 01 preso por constraint."""
    with tempfile.NamedTemporaryFile("w", suffix=".txt", prefix="lumi03_") as cons:
        cons.write(f"torch=={v}\n" if (v := versao("torch")) else "")
        cons.flush()
        cmd = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-input",
               "--only-binary=:all:", "-c", cons.name, *args]
        log.info("pip install %s (log: %s)", " ".join(args), PIP_LOG)
        w = vmlib.run_watched(cmd, kill_pct=None, timeout_s=PIP_TIMEOUT_S, env=vmlib.env_sem_token(),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    PIP_LOG.parent.mkdir(parents=True, exist_ok=True)
    with PIP_LOG.open("a") as fh:
        fh.write(f"\n$ pip install {' '.join(args)}\n{w.stdout or ''}{w.detalhe or ''}\n")
    importlib.invalidate_caches()
    return w.returncode == 0, w.stdout or ""

def versao(pkg: str) -> str | None:
    return next((d.version for d in md.distributions(name=pkg)), None)

def snapshot(rev: str | None = None) -> tuple[str, int, dict[str, Any]]:
    """(SHA, bytes dos *.safetensors, config.json). Sem rev, fixa o SHA do main; sem rede, usa o cache."""
    from huggingface_hub import HfApi, snapshot_download
    sha = rev or HfApi().model_info(vmlib.MODEL_ID, revision="main", token=False).sha
    snap = Path(snapshot_download(vmlib.MODEL_ID, revision=sha, allow_patterns=SNAPSHOT_PATTERNS, token=False))
    total = sum(f.stat().st_size for f in snap.rglob("*.safetensors"))
    return sha, total, json.loads((snap / "config.json").read_text())

def install(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Instala o necessário e baixa o snapshot; devolve os blocos já decididos por falha de pip."""
    falha_pip = {p: bloco("falhou", f"pip falhou (ver {PIP_LOG})", False) for p in PRECISOES}
    if importlib.util.find_spec("huggingface_hub") is None and not pip(["huggingface_hub"])[0]:
        return falha_pip
    data["revisao"], _, cfg = snapshot()
    log.info("REVISÃO FIXADA: %s@%s", vmlib.MODEL_ID, data["revisao"])
    m = re.match(r"\d+(\.\d+)*", str(cfg.get("transformers_version") or ""))
    if not pip([f"transformers>={m.group(0)}" if m else "transformers", "accelerate"])[0]:
        return falha_pip
    ok, out = pip(["bitsandbytes"])
    return {} if ok else {"4bit": bloco("falhou", NO_WHEEL_BNB, True) if pip_no_wheel(out)
                          else bloco("falhou", f"pip bitsandbytes falhou (ver {PIP_LOG})", False)}

def run_precisions(data: dict[str, Any], limit: int, prontos: dict[str, Any]) -> dict[str, dict[str, Any]]:
    _, total, cfg = snapshot(data["revisao"])
    arq = data["arquitetura"]
    arq.update(model_type=cfg.get("model_type"), tipos_camada=layer_types(cfg),
               kernels_mamba_instalados=all(importlib.util.find_spec(n) for n in ("mamba_ssm", "causal_conv1d")))
    mem02, memory_max = vmlib.read_json("02_mem"), vmlib.read_cgroup()["memory_max"]
    blocos = dict(prontos)
    for p in (p for p in PRECISOES if p not in prontos):
        ws, est = vmlib.to_gb(vmlib.cgroup_working_set()), estimate_gb(total, p)
        if skip := decide_skip(p, est, mem02, memory_max):
            b = bloco("pulado", *skip)
        else:
            r = run_child(p, data["revisao"], est, bench=False, limit=limit)
            conclusivo = r["status"] == "ok" or classify(r.get("motivo"))
            if conclusivo and r["status"] != "ok" and str(r.get("motivo")).startswith("morto pelo vigia de memória"):
                time.sleep(2)  # o filho já morreu: o que sobrou no cgroup é de outros processos
                cresceu = (vmlib.to_gb(vmlib.cgroup_working_set()) or 0) - (ws or 0)
                if cresceu > 1.0:
                    conclusivo = False
                    r["motivo"] = (f"{r.get('motivo')} (outros processos cresceram {cresceu:.1f} GB durante a carga: "
                                   "feche os notebooks e rode de novo)")
            if conclusivo and r["status"] != "ok" and (ws or 0) > vmlib.WS_BASE_MAX_GB:
                # o vigia mede o cgroup inteiro: com notebooks abertos, a morte não prova que não cabe
                conclusivo = False
                r["motivo"] = (f"{r.get('motivo')} (working set de {ws:.1f} GB antes da carga: feche os "
                               "notebooks e rode de novo)")
            b = {**bloco(r["status"], r.get("motivo"), conclusivo, r), "rc": r["rc"]}
            arq.update({k: arq[k] or r.get(k) for k in ("target_modules", "num_parametros_b")})
            data["trust_remote_code"] = r.get("trust_remote_code", data["trust_remote_code"])
        blocos[p] = {**b, "estimativa_gb": est, "working_set_antes_gb": ws}
        log.info("%s: %s (conclusivo=%s) %s", p, b["status"], b["conclusivo"], b["motivo"] or "")
    return blocos

def run_smoke(limit: int) -> int:
    inicio = time.time()
    (vmlib.REPORTS_DIR / f".done_{ETAPA}").unlink(missing_ok=True)
    data: dict[str, Any] = {"modelo": vmlib.MODEL_ID, "revisao": None, "trust_remote_code": None,
                            "transformers_versao": None, "bitsandbytes_versao": None,
                            "arquitetura": dict.fromkeys(("model_type", "num_parametros_b", "tipos_camada",
                                                          "target_modules", "kernels_mamba_instalados"))}
    if importlib.util.find_spec("torch") is None:
        vmlib.write_json(ETAPA, data, "pulado", inicio, ["torch ausente (rode 01_torch.sh)"])
        return 2
    try:
        blocos = install(data)
        data.update(transformers_versao=versao("transformers"), bitsandbytes_versao=versao("bitsandbytes"))
        if len(blocos) < len(PRECISOES):
            blocos = run_precisions(data, limit, blocos)
    except Exception as exc:
        log.error(msg := f"erro inesperado: {type(exc).__name__}: {exc}"[:600])
        blocos = {p: bloco("falhou", msg, False) for p in PRECISOES}
    sem_cuda = [b.pop("rc", None) for b in blocos.values()].count(2) > 0
    data.update(blocos)
    status = "pulado" if sem_cuda else overall(list(blocos.values()))
    erros = [f"{p}: {b['motivo']}" for p, b in blocos.items() if not b["conclusivo"]]
    vmlib.write_json(ETAPA, data, status, inicio, erros)
    log.info("bf16 %s · 4bit %s → %s", blocos["bf16"]["status"], blocos["4bit"]["status"], status)
    if status != "ok":
        return 2 if sem_cuda else 1
    vmlib.mark_done(ETAPA)
    return 0

def run_bench(precision: str, out: Path) -> int:
    res: dict[str, Any] = {"precisao": precision, "tokens_por_s": None, "tokens_gerados": None, "tempo_s": None,
                           "caminho_rapido_mamba": None, "erro": None, "conclusivo": False}
    rc = 1
    try:
        rev, total, _ = snapshot((vmlib.read_json(ETAPA) or {}).get("revisao"))
        r = run_child(precision, rev, estimate_gb(total, precision), bench=True)
        rc = 2 if r["rc"] == 2 else 0 if r["status"] == "ok" else 1
        res.update({k: r.get(k) for k in ("tokens_por_s", "tokens_gerados", "tempo_s", "caminho_rapido_mamba",
                                          "gpu_util_antes_pct", "tokens_por_s_repeticoes")})
        m = r.get("motivo")
        if r["status"] != "ok":  # só o erro da geração no filho prova que os kernels quebram
            gerou = r["rc"] != 2 and not r.get("sem_resultado")
            res["erro"] = (f"GPU ocupada (OOM do CUDA): {m}" if is_oom(m) else m) if gerou else f"não concluiu: {m}"
        res["conclusivo"] = r["status"] == "ok" or classify(res["erro"], bench=True)
    except Exception as exc:
        rc, res["erro"] = 1, f"não concluiu: erro no pai: {type(exc).__name__}: {exc}"[:600]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False) + "\n")
    log.info("bench %s: %s → %s", precision, json.dumps(res, ensure_ascii=False), out)
    return rc

def dry_run(a: argparse.Namespace) -> int:
    mem02, cg = vmlib.read_json("02_mem") or {}, vmlib.read_cgroup()
    log.info("[dry-run] %s; 02_mem conta=%s utilizáveis=%s GB; memory.max=%s GB; MEM_MIN_LIVRE_GB=%s; nada gravado",
             f"--bench {a.precision}: {NEW_TOKENS} tokens fixos → {a.out}" if a.bench else
             f"pip transformers/accelerate/bitsandbytes (sem token, torch preso), snapshot de {vmlib.MODEL_ID}@main, "
             f"um filho por precisão ({a.limit} perguntas, greedy, {NEW_TOKENS} tokens, sem thinking)",
             mem02.get("conta_no_cgroup"), mem02.get("gb_utilizaveis"), vmlib.to_gb(cg["memory_max"]), MIN_LIVRE_GB)
    return 0

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Smoke test do ceia-br/lumi-4b em bf16 e 4-bit.")
    p.add_argument("--dry-run", action="store_true", help="mostra o plano; sem torch, rede nem gravação")
    p.add_argument("--limit", type=int, default=3, help="perguntas de exemplo (1 a 3, padrão 3)")
    p.add_argument("--bench", action="store_true", help="mede tokens/s numa precisão (usado pelo 04)")
    p.add_argument("--precision", choices=PRECISOES, default="bf16")
    p.add_argument("--out", type=Path, help="JSON do --bench")
    for flag in ("--filho", "--rev", "--est", "--resultado"):
        p.add_argument(flag, help=argparse.SUPPRESS)
    try:
        a = p.parse_args(argv)
        if a.bench and a.out is None and not a.filho:  # o filho grava em --resultado
            p.error("--bench pede --out")
    except SystemExit as exc:  # erro de uso sai com 1: o 2 é "pré-requisito ausente"
        return 1 if exc.code == 2 else int(exc.code or 0)
    if a.filho:
        return child(a.filho, a.rev, float(a.est) or None, Path(a.resultado), a.bench, a.limit)
    for k in vmlib.TOKENS:  # o kit não usa token do HF
        os.environ.pop(k, None)
    if a.dry_run:
        return dry_run(a)
    return run_bench(a.precision, a.out) if a.bench else run_smoke(max(1, min(a.limit, len(QUESTIONS))))

if __name__ == "__main__":
    sys.exit(main())
