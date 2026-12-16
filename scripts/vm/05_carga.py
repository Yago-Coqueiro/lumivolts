#!/usr/bin/env python3
"""05_carga.py (MVP 1.5, Etapa D.2): por que a carga do Lumi passa de 7,9 GB de RAM, e se outra carga cabe.

O 03 morreu no vigia durante o from_pretrained, mesmo com a memória da GPU fora do cgroup (02_mem).
Este diagnóstico roda, cada um num filho vigiado (85% do memory.max, como no 03):
  pread   (padrão) modelo criado direto na GPU e cada tensor lido do arquivo para um buffer reaproveitado;
  tensor  modelo criado direto na GPU e pesos copiados do safetensors (safe_open, mmap) um tensor por vez;
  hf      o mesmo from_pretrained(device_map="cuda") do 03, para o raio-x.
O raio-x (anon, shmem, unevictable, VmLck/VmPin...) é amostrado pelo pai, sem torch, a cada 0,1 s e
gravado linha a linha em logs/05_<modo>_curva.jsonl (sobrevive ao SIGKILL do vigia). Com a carga pronta,
gera texto (perguntas fixas, greedy, sem thinking) e lista os módulos para o LoRA.
Contrato: CONTRATOS.md (05_carga). Não entra no run_all.

Uso na VM:  ~/venvs/lumi/bin/python scripts/vm/05_carga.py [--modos pread] [--limit 2] [--dry-run]
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vmlib  # noqa: E402

ETAPA = "05_carga"
MODOS = ("pread", "tensor", "hf")  # pread: lê cada tensor do arquivo para um buffer reaproveitado, sem o mmap do
# safetensors (o 06 descartou a cópia para a GPU; hipótese em teste: o mmap privado do safetensors). tensor e hf
# morreram no vigia em 16/12: ficam para comparação, fora do padrão
MODOS_PADRAO = ("pread",)
DTYPES_ST = {"BF16": "bfloat16", "F16": "float16", "F32": "float32", "F64": "float64", "I64": "int64",
             "I32": "int32", "I16": "int16", "I8": "int8", "U8": "uint8", "BOOL": "bool", "U16": "uint16",
             "U32": "uint32", "U64": "uint64", "F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2"}
BYTES_ST = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
            "U16": 2, "U32": 4, "U64": 8, "F8_E4M3": 1, "F8_E5M2": 1}
N_VERIFICAR = 3  # tensores conferidos byte a byte contra o safe_open depois da carga por pread
CABECALHO_MAX = 100 * 1024**2  # o formato limita o cabeçalho a 100 MB
CHILD_TIMEOUT_S, AMOSTRA_S, NEW_TOKENS, FOLGA_GB = 1800, 0.1, 64, 1.5
BUSY_TENTATIVAS, BUSY_ESPERA_S = 3, 5
RENOMEAR = ((r"backbone\.", "model."),)  # se o transformers não expuser as regras (5.27.1: só esta, mais MoE)
STAT_CAMPOS = ("anon", "shmem", "unevictable", "kernel", "file", "file_mapped", "active_file", "inactive_file")
PROC_CAMPOS = {"RssAnon": "rss_anon", "RssFile": "rss_file", "RssShmem": "rss_shmem", "VmLck": "vm_lck",
               "VmPin": "vm_pin"}
PASSAGEIRO = ("busy or unavailable", "gpu ocupada", "out of memory", "cudaerrormemoryallocation")
PID_FILE = vmlib.REPORTS_DIR / "05_carga.pid"
HF_HOME_KIT = vmlib.VM_HOME / ".cache" / "huggingface"  # o mesmo do env.sh gerado pelo 00_env (o 03 baixou aqui)
log = vmlib.setup_logging(ETAPA)


def _lumi03() -> Any:
    """Reaproveita _load, _generate, _inspect, estimate_gb, gpu_busy e as perguntas do 03."""
    spec = importlib.util.spec_from_file_location("lumi03", Path(__file__).resolve().parent / "03_lumi_smoke.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Lógica pura (sem torch, testável num Mac)
def ler_memory_stat(texto: str) -> dict[str, int]:
    campos: dict[str, int] = {}
    for linha in texto.splitlines():
        nome, _, valor = linha.partition(" ")
        with contextlib.suppress(ValueError):
            campos[nome] = int(valor)
    return campos


def ler_proc_status(texto: str) -> dict[str, int]:
    """Campos de /proc/<pid>/status em bytes (o arquivo usa kB)."""
    out: dict[str, int] = {}
    for linha in texto.splitlines():
        nome, _, resto = linha.partition(":")
        if nome in PROC_CAMPOS and resto.split():
            with contextlib.suppress(ValueError):
                out[PROC_CAMPOS[nome]] = int(resto.split()[0]) * 1024
    return out


def casar_chaves(ckpt: dict[str, tuple], modelo: dict[str, tuple], ignorar: list[str] | None = None,
                 renomear: list[tuple[str, str]] | tuple = RENOMEAR) -> tuple[dict[str, str], list[str], list[str], int]:
    """Casa chave do safetensors com a do modelo só por nome igual (depois das renomeações do transformers,
    aplicadas em sequência) e mesmo shape: nunca por sufixo ou shape. Chaves que o próprio modelo manda ignorar
    (ex.: mtp.*) saem da conta. Devolve (mapa ckpt→modelo, sobrando no ckpt, faltando no modelo, ignoradas)."""
    pats = [re.compile(p) for p in ignorar or []]
    mapa: dict[str, str] = {}
    sobrando, ignoradas = [], 0
    for k, shp in ckpt.items():
        nome = k
        for velho, novo in renomear:
            nome = re.sub(velho, novo, nome)
        if modelo.get(nome) == shp and nome not in mapa.values():
            mapa[k] = nome
        elif any(p.search(k) for p in pats):
            ignoradas += 1
        else:
            sobrando.append(k)
    return mapa, sorted(sobrando), sorted(set(modelo) - set(mapa.values())), ignoradas


def ler_cabecalho(caminho: Path) -> dict[str, tuple[str, tuple, int, int]]:
    """Cabeçalho de um .safetensors sem o pacote safetensors (sem mmap): chave → (dtype, shape, início, fim),
    com início/fim em bytes absolutos no arquivo. Formato: u64 little-endian com o tamanho do JSON, o JSON,
    e os dados com data_offsets relativos ao fim do JSON."""
    tamanho = caminho.stat().st_size
    with caminho.open("rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        if not 0 < n <= min(CABECALHO_MAX, tamanho - 8):
            raise ValueError(f"{caminho.name}: cabeçalho de {n} bytes, não parece safetensors")
        meta = json.loads(fh.read(n))
    base, out = 8 + n, {}
    for k, v in meta.items():
        if k == "__metadata__":
            continue
        ini, fim = v["data_offsets"]
        if not 0 <= ini <= fim <= tamanho - base:
            raise ValueError(f"{caminho.name}: offsets {ini}..{fim} de {k} fora do arquivo")
        if v["dtype"] in BYTES_ST and fim - ini != math.prod(v["shape"]) * BYTES_ST[v["dtype"]]:
            raise ValueError(f"{caminho.name}: {k} tem {fim - ini} bytes, o shape {v['shape']} pede outro tamanho")
        out[k] = (v["dtype"], tuple(v["shape"]), base + ini, base + fim)  # dtype desconhecido: só erra se for usado
    return out


def arquivos_de_pesos(snap: Path) -> dict[str, list[str] | None]:
    """{arquivo: chaves (None = todas)} pelo index do safetensors; sem index, exige um único *.safetensors."""
    index = snap / "model.safetensors.index.json"
    if index.exists():
        wm: dict[str, str] = json.loads(index.read_text())["weight_map"]
        por_arq: dict[str, list[str]] = {}
        for k, arq in wm.items():
            por_arq.setdefault(arq, []).append(k)
        return por_arq
    arqs = sorted(p.name for p in snap.glob("*.safetensors"))
    if len(arqs) != 1:
        raise RuntimeError(f"{len(arqs)} *.safetensors sem model.safetensors.index.json: não sei quais valem")
    return {arqs[0]: None}


def resumir_curva(linhas: list[dict[str, Any]]) -> dict[str, Any]:
    """Pico do working set, a fase, a composição naquele instante e quanto cada parte cresceu desde o início."""
    validas = [x for x in linhas if isinstance(x.get("ws"), (int, float))]
    if not validas:
        return {"pontos": 0}
    pico, base = max(validas, key=lambda x: x["ws"]), validas[0]
    campos = ("current", *STAT_CAMPOS, *PROC_CAMPOS.values())
    return {"pontos": len(validas), "pico_working_set_gb": vmlib.to_gb(pico["ws"]),
            "fase_no_pico": pico.get("fase"), "ultima_fase": validas[-1].get("fase"),
            "composicao_no_pico": {k: vmlib.to_gb(pico[k]) for k in campos if pico.get(k) is not None},
            "crescimento_no_pico": {k: vmlib.to_gb(pico[k] - (base.get(k) or 0)) for k in ("ws", *campos)
                                    if pico.get(k) is not None}}


def passageiro(motivo: str | None) -> bool:
    return any(m in (motivo or "").lower() for m in PASSAGEIRO)


def diagnostico(modos: dict[str, dict[str, Any]], limite_gb: float | None) -> list[str]:
    linhas = []
    for nome, b in modos.items():
        if b.get("passageiro"):
            linhas.append(f"{nome}: falha passageira ({b.get('motivo')}), nada concluído; rode de novo")
            continue
        cres, ws = b.get("crescimento_no_pico") or {}, b.get("pico_working_set_gb")
        if ws is None:
            continue
        dom = max(("anon", "shmem", "kernel"), key=lambda k: cres.get(k) or 0)
        maioria = (cres.get(dom) or 0) >= 0.5 * (cres.get("ws") or 0) > 0
        travada, mapeada, pin = (cres.get(k) or 0 for k in ("unevictable", "file_mapped", "vm_pin"))
        # file_mapped (mmap dos safetensors) fica no cache de arquivo, que o vigia desconta; VmPin é contagem à
        # parte (anon ou arquivo): nenhum dos dois é somado ao working set
        linhas.append(f"{nome}: pico de {ws} GB de RAM (vigia em {limite_gb} GB) na fase '{b.get('fase_no_pico')}';"
                      f" cresceu {cres.get('ws')} GB, "
                      + (f"a maior parte {dom} ({cres.get(dom)} GB)" if maioria else
                         "sem fatia dominante entre anon/shmem/kernel")
                      + (f"; {travada} GB unevictable (travada) entram no working set" if travada >= 0.5 else "")
                      + ((f"; fora do working set do vigia: {mapeada} GB mapeada de arquivo" if (cres.get("shmem") or 0)
                          < 0.5 else f"; {mapeada} GB em file_mapped (inclui shmem mapeado, que conta no working set)")
                         if mapeada >= 0.5 else "")
                      + (f"; à parte (pode ou não estar no working set): {pin} GB em VmPin" if pin >= 0.5 else "")
                      + (f"; memory.current no pico {b['composicao_no_pico']['current']} GB (OOM do cgroup em "
                         f"{round(limite_gb / 0.85, 2)} GB)" if limite_gb and (b.get("composicao_no_pico") or {})
                         .get("current") is not None else ""))
    for modo, nome in (("pread", "a carga por pread"), ("tensor", "a carga tensor a tensor")):
        t = modos.get(modo) or {}
        if t.get("status") == "ok" and t.get("pico_working_set_gb") is None:
            linhas.append(f"{nome} gerou texto, mas sem raio-x da memória: nada concluído sobre caber")
        elif t.get("status") == "ok":
            pico = t["pico_working_set_gb"]
            folga = limite_gb is not None and pico <= limite_gb - FOLGA_GB
            linhas.append((f"{nome} cabe com folga ({pico} de {limite_gb} GB)" if folga else
                           f"{nome} coube no limite ({pico} de {limite_gb} GB), sem folga para treino")
                          + f" e gerou texto a {t.get('tokens_por_s')} tok/s"
                          + (": o 03 falhou pelo jeito de carregar, não pelo tamanho do modelo" if folga else ""))
        elif str(t.get("motivo", "")).startswith("morto pelo vigia de memória") and not t.get("passageiro"):
            linhas.append(f"{nome} passou do vigia: ver a fase no pico antes de concluir")
        elif t and t.get("status") != "pulado" and not t.get("passageiro"):
            linhas.append(f"{nome} falhou antes de concluir: {t.get('motivo')}")
    hf = modos.get("hf") or {}
    if hf.get("status") == "ok":
        linhas.append("o from_pretrained coube desta vez: comparar com o 03 (outros processos no servidor?)")
    return linhas


# Filho: único processo com torch/CUDA
_FASE_ARQ: Path | None = None


def fase(nome: str) -> None:
    """Fase atual para o amostrador do pai: uma linha "pid fase" num arquivo pequeno."""
    if _FASE_ARQ is not None:
        with contextlib.suppress(OSError):
            _FASE_ARQ.write_text(f"{os.getpid()} {nome}\n")


def _morre_com_o_pai() -> None:
    """Se o pai (o vigia) levar SIGKILL, o filho não pode seguir sem vigia até o OOM do cgroup."""
    with contextlib.suppress(Exception):
        import ctypes
        import signal
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(signal.SIGKILL))  # PR_SET_PDEATHSIG
        if os.getppid() == 1:
            os._exit(1)


def _shapes_do_modelo(model: Any) -> dict[str, tuple]:
    """Parâmetros (sem os amarrados repetidos) e buffers persistentes: o que o checkpoint precisa preencher."""
    persistentes = set(model.state_dict().keys())
    out = {n: tuple(p.shape) for n, p in model.named_parameters()}
    out.update({n: tuple(b.shape) for n, b in model.named_buffers() if n in persistentes and n not in out})
    return out


def regras_de_renomear(model_type: str | None) -> list[tuple[str, str]]:
    """As renomeações simples (WeightRenaming) que o próprio from_pretrained aplica a este model_type."""
    with contextlib.suppress(Exception):
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping
        from transformers.core_model_loading import WeightRenaming
        regras = [(src, dst) for c in get_checkpoint_conversion_mapping(model_type) or []
                  if isinstance(c, WeightRenaming) for src, dst in zip(c.source_patterns, c.target_patterns)]
        if regras:
            return regras
    return list(RENOMEAR)


def carga_tensor(snap: Path, device: str = "cuda", info: dict[str, Any] | None = None,
                 leitura: str = "safetensors") -> tuple[Any, Any, dict[str, Any]]:
    """Cria o modelo no device (a GPU fica fora do cgroup) e copia cada tensor do checkpoint. Falha se algum
    peso do modelo ficar sem valor (geraria lixo com status ok). leitura="safetensors" usa safe_open (mmap do
    arquivo); leitura="pread" lê cada tensor com readinto para um buffer de CPU reaproveitado, do tamanho do
    maior tensor, e pede ao kernel para soltar o cache do trecho lido (posix_fadvise DONTNEED)."""
    import torch
    import transformers
    from safetensors import safe_open
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

    cfg_json = json.loads((snap / "config.json").read_text())
    trust = bool(cfg_json.get("auto_map")) and cfg_json.get("model_type") not in CONFIG_MAPPING_NAMES
    ver = tuple(int(x) for x in transformers.__version__.split(".")[:2] if x.isdigit())
    fase("modelo_vazio")
    cfg = transformers.AutoConfig.from_pretrained(snap, trust_remote_code=trust)
    with torch.device(device):
        model = transformers.AutoModelForCausalLM.from_config(
            cfg, trust_remote_code=trust, **{("dtype" if ver >= (4, 56) else "torch_dtype"): torch.bfloat16})
    with contextlib.suppress(OSError):  # eos de fim de turno do repositório, como no from_pretrained
        model.generation_config = transformers.GenerationConfig.from_pretrained(snap)
    por_arq = arquivos_de_pesos(snap)
    ckpt: dict[str, tuple] = {}
    cabs: dict[str, dict[str, tuple[str, tuple, int, int]]] = {}
    for arq, chaves_arq in por_arq.items():
        if leitura == "pread":
            cabs[arq] = ler_cabecalho(snap / arq)
            ckpt.update({k: cabs[arq][k][1] for k in (chaves_arq or cabs[arq])})
        else:
            with safe_open(str(snap / arq), framework="pt") as f:
                ckpt.update({k: tuple(f.get_slice(k).get_shape()) for k in (chaves_arq or f.keys())})
    ignorar = list(getattr(model, "_keys_to_ignore_on_load_unexpected", None) or [])
    regras = regras_de_renomear(cfg_json.get("model_type"))
    mapa, sobrando, faltando, ignoradas = casar_chaves(ckpt, _shapes_do_modelo(model), ignorar, regras)
    pode_faltar = [re.compile(x) for x in getattr(model, "_keys_to_ignore_on_load_missing", None) or []]
    faltando = [k for k in faltando if not any(x.search(k) for x in pode_faltar)]  # o from_pretrained também tolera
    chaves = {"casadas": len(mapa), "renomeadas": sum(k != v for k, v in mapa.items()), "ignoradas": ignoradas,
              "sobrando": sobrando[:5], "n_sobrando": len(sobrando), "faltando": faltando[:5],
              "n_faltando": len(faltando), "renomeacoes": [list(r) for r in regras]}
    if info is not None:
        info["chaves"] = chaves  # vai ao JSON mesmo se a carga parar aqui
    if faltando:
        raise RuntimeError(f"{len(faltando)} pesos do modelo sem chave no checkpoint (ex.: {faltando[0]})")
    destinos = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    feitos = 0
    if leitura == "pread":
        _copiar_por_pread(torch, snap, por_arq, cabs, mapa, destinos, info)
        feitos = len(mapa)
        fase("verificando")
        verif = _verificar_pread(torch, safe_open, snap, cabs, mapa, destinos)
        if info is not None:
            info["verificacao_pread"] = verif
        if verif != "ok":
            raise RuntimeError(f"pesos lidos por pread diferentes do safe_open: {verif}")
    with torch.no_grad():
        for arq, chaves_arq in (por_arq.items() if leitura != "pread" else ()):
            with safe_open(str(snap / arq), framework="pt") as f:
                for k in chaves_arq or list(f.keys()):
                    if k not in mapa:
                        continue
                    feitos += 1
                    fase(f"pesos {feitos}/{len(mapa)}")
                    t = f.get_tensor(k)
                    destinos[mapa[k]].copy_(t)
                    del t
    fase("tokenizer")
    tok = transformers.AutoTokenizer.from_pretrained(snap, trust_remote_code=trust)
    return model.eval(), tok, chaves


def _copiar_por_pread(torch: Any, snap: Path, por_arq: dict[str, list[str] | None],
                      cabs: dict[str, dict[str, tuple[str, tuple, int, int]]], mapa: dict[str, str],
                      destinos: dict[str, Any], info: dict[str, Any] | None) -> None:
    """Um buffer uint8 de CPU do tamanho do maior tensor, reaproveitado: readinto, view no dtype, copy_ na GPU."""
    todos = [(arq, k) for arq, chaves_arq in por_arq.items() for k in (chaves_arq or cabs[arq]) if k in mapa]
    todos.sort(key=lambda ak: (ak[0], cabs[ak[0]][ak[1]][2]))  # na ordem dos bytes: leitura sequencial
    if ruins := sorted({cabs[a][k][0] for a, k in todos} - set(DTYPES_ST)):
        raise ValueError(f"dtype não suportado no pread: {', '.join(ruins)}")
    maior = max(cabs[a][k][3] - cabs[a][k][2] for a, k in todos)
    buf = torch.empty(maior, dtype=torch.uint8)
    mv = memoryview(buf.numpy())
    if info is not None:
        info["buffer_pread_gb"] = vmlib.to_gb(maior)
    feitos = 0
    with torch.no_grad():
        for arq in por_arq:
            with (snap / arq).open("rb", buffering=0) as fh:
                for a, k in todos:
                    if a != arq:
                        continue
                    dtype, shape, ini, fim = cabs[arq][k]
                    n = fim - ini
                    feitos += 1
                    fase(f"pesos {feitos}/{len(todos)}")
                    fh.seek(ini)
                    lidos = 0
                    while lidos < n:  # readinto pode devolver menos que o pedido
                        r = fh.readinto(mv[lidos:n])
                        if not r:
                            raise OSError(f"{arq}: fim do arquivo lendo {k} ({lidos}/{n} bytes)")
                        lidos += r
                    t = buf[:n].view(getattr(torch, DTYPES_ST[dtype])).reshape(shape)
                    destinos[mapa[k]].copy_(t)
                    if destinos[mapa[k]].is_cuda:
                        torch.cuda.synchronize()  # o buffer é reaproveitado no próximo tensor
                    with contextlib.suppress(AttributeError, OSError):
                        os.posix_fadvise(fh.fileno(), ini, n, os.POSIX_FADV_DONTNEED)


def _verificar_pread(torch: Any, safe_open: Any, snap: Path, cabs: dict[str, dict[str, tuple[str, tuple, int, int]]],
                     mapa: dict[str, str], destinos: dict[str, Any]) -> str:
    """Os N_VERIFICAR menores tensores casados, lidos de novo pelo safe_open (mmap por instantes, arquivo fechado
    logo depois), têm de ser iguais byte a byte aos copiados: texto com status ok não prova pesos certos."""
    casados = sorted(((a, k) for a in cabs for k in cabs[a] if k in mapa), key=lambda ak: cabs[ak[0]][ak[1]][3]
                     - cabs[ak[0]][ak[1]][2])[:N_VERIFICAR]
    for arq, k in casados:
        with safe_open(str(snap / arq), framework="pt") as f:
            ref = f.get_tensor(k)
        if not torch.equal(ref, destinos[mapa[k]].detach().to("cpu", dtype=ref.dtype)):
            return f"divergiu em {k}"
    return "ok"


def _cuda_init(torch: Any) -> None:
    """Na GB10 em Exclusive_Process, o contexto de um filho recém-morto pode demorar a sair: tenta de novo."""
    for i in range(BUSY_TENTATIVAS):
        try:
            torch.cuda.init()
            torch.cuda.mem_get_info()
            return
        except Exception as exc:
            if i == BUSY_TENTATIVAS - 1 or not passageiro(str(exc)):
                raise
            log.info("GPU ocupada (%s); tentando de novo em %d s", str(exc)[:80], BUSY_ESPERA_S)
            time.sleep(BUSY_ESPERA_S)


def child(modo: str, rev: str, limit: int, out: Path, fase_arq: Path) -> int:
    global _FASE_ARQ
    _FASE_ARQ = fase_arq
    _morre_com_o_pai()
    res: dict[str, Any] = {"status": "falhou"}
    try:
        fase("import")
        import torch
        from huggingface_hub import snapshot_download

        lumi03 = _lumi03()
        fase("cuda_init")
        _cuda_init(torch)
        snap = Path(snapshot_download(vmlib.MODEL_ID, revision=rev, allow_patterns=lumi03.SNAPSHOT_PATTERNS,
                                      token=False))
        est = lumi03.estimate_gb(sum(p.stat().st_size for p in snap.glob("*.safetensors")), "bf16")
        res["livre_antes_gb"] = vmlib.memoria_livre_gpu(*torch.cuda.mem_get_info())["livre_gb"]
        if busy := lumi03.gpu_busy(res["livre_antes_gb"], est):  # a GPU fora do cgroup: o vigia não a vê
            raise RuntimeError(busy)
        t0 = time.perf_counter()
        if modo == "hf":
            fase("from_pretrained")
            model, tok, _ = lumi03._load("bf16", rev)
        else:
            model, tok, _ = carga_tensor(snap, info=res, leitura="pread" if modo == "pread" else "safetensors")
        torch.cuda.synchronize()
        res["tempo_carga_s"] = round(time.perf_counter() - t0, 1)
        fase("gerando")
        res.update(lumi03._inspect(model), exemplos=[])
        lumi03._generate(model, tok, lumi03.QUESTIONS[0], 8)  # aquecimento, fora da medida
        tot_n, tot_t = 0, 0.0
        for q in lumi03.QUESTIONS[:limit]:
            txt, n, dt = lumi03._generate(model, tok, q, NEW_TOKENS)
            log.info("%s: %d tokens em %.1f s: %s → %s", modo, n, dt, q, txt[:160])
            res["exemplos"].append(dict(pergunta=q, resposta=txt, tokens_gerados=n, tempo_s=round(dt, 2)))
            tot_n, tot_t = tot_n + n, tot_t + dt
        res.update(status="ok", tokens_por_s=round(tot_n / tot_t, 2) if tot_t else None)
    except Exception as exc:
        res["motivo"] = (str(exc) if str(exc).startswith("GPU ocupada") else f"{type(exc).__name__}: {exc}")[:600]
        log.error("%s falhou: %s", modo, res["motivo"])
    finally:
        fase("fim")
        with contextlib.suppress(Exception):
            res["pico_cuda_gb"] = vmlib.to_gb(torch.cuda.max_memory_allocated())
        out.write_text(json.dumps(res, ensure_ascii=False))
    return 0


# Pai: sem torch
def _amostrar(curva: Path, fase_arq: Path, parar: threading.Event) -> None:
    """Raio-x no pai: o GIL do filho (Rust do safetensors, laço do loader) não atrasa a amostra."""
    with curva.open("a") as fh:
        while not parar.is_set():
            pid, _, nome = (vmlib._read_text(fase_arq) or "").partition(" ")
            stat = ler_memory_stat(vmlib._read_text(Path("/sys/fs/cgroup/memory.stat")) or "")
            proc = ler_proc_status(vmlib._read_text(Path(f"/proc/{pid}/status")) or "") if pid.isdigit() else {}
            fh.write(json.dumps({"t": round(time.time(), 2), "fase": nome or "inicio", "ws": vmlib.cgroup_working_set(),
                                 "current": vmlib.cgroup_memory_current(),
                                 **{k: stat[k] for k in STAT_CAMPOS if k in stat}, **proc}) + "\n")
            fh.flush()
            parar.wait(AMOSTRA_S)


def rodar_modo(modo: str, rev: str, limit: int) -> dict[str, Any]:
    """Um filho novo a cada "busy": o erro do contexto primário pode não sair dentro do mesmo processo."""
    for i in range(BUSY_TENTATIVAS):
        r = _rodar_modo_uma_vez(modo, rev, limit)
        if not (r.get("passageiro") and "busy" in str(r.get("motivo")).lower()) or i == BUSY_TENTATIVAS - 1:
            return {**r, "tentativas": i + 1}
        log.info("modo %s: GPU ocupada; filho novo em %d s", modo, BUSY_ESPERA_S)
        time.sleep(BUSY_ESPERA_S)
    return r


def _rodar_modo_uma_vez(modo: str, rev: str, limit: int) -> dict[str, Any]:
    curva = vmlib.LOGS_DIR / f"05_{modo}_curva.jsonl"
    curva.unlink(missing_ok=True)
    ws_antes = vmlib.cgroup_working_set()
    if vmlib.to_gb(ws_antes) and vmlib.to_gb(ws_antes) > vmlib.WS_BASE_MAX_GB:
        return {"status": "pulado", "passageiro": True, "working_set_antes_gb": vmlib.to_gb(ws_antes),
                "motivo": f"working set de {vmlib.to_gb(ws_antes)} GB antes do modo: feche os notebooks e rode de novo"}
    shmem_antes = ler_memory_stat(vmlib._read_text(Path("/sys/fs/cgroup/memory.stat")) or "").get("shmem", 0)
    parar = threading.Event()
    with tempfile.TemporaryDirectory(prefix="carga05_") as tmp:
        out, fase_arq = Path(tmp) / "r.json", Path(tmp) / "fase"
        amostrador = threading.Thread(target=_amostrar, args=(curva, fase_arq, parar), daemon=True)
        cmd = [sys.executable, str(Path(__file__).resolve()), "--filho", modo, "--rev", rev, "--limit", str(limit),
               "--resultado", str(out), "--fase", str(fase_arq)]
        log.info("modo %s: filho com vigia em 85%% do memory.max e %d s; curva em %s", modo, CHILD_TIMEOUT_S, curva)
        amostrador.start()
        try:
            w = vmlib.run_watched(cmd, timeout_s=CHILD_TIMEOUT_S,
                                  env=vmlib.env_sem_token(HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1",
                                                          HF_HOME=str(HF_HOME_KIT), TMPDIR=str(vmlib.VM_HOME / ".tmp")))
        finally:
            parar.set()
            amostrador.join(timeout=2)
        r: dict[str, Any] = {}
        with contextlib.suppress(OSError, ValueError):
            r = json.loads(out.read_text())
    if w.morto_por:
        r.update(status="falhou", motivo=f"morto pelo vigia {'de memória' if w.morto_por == 'memoria' else 'de tempo'}"
                                         f": {w.detalhe}")
    elif not r:
        r = {"status": "falhou", "motivo": f"filho saiu com código {w.returncode} sem resultado"}
    r["passageiro"] = passageiro(r.get("motivo")) or w.morto_por == "timeout"
    if w.morto_por == "memoria":
        time.sleep(2)  # o filho já morreu: o que ficou no cgroup não é dele, salvo shmem (sobrevive ao SIGKILL)
        sobra_shmem = ler_memory_stat(vmlib._read_text(Path("/sys/fs/cgroup/memory.stat")) or "").get("shmem", 0)
        sobra_shmem -= shmem_antes
        if sobra_shmem > vmlib.GB // 2:
            r["motivo"] += f" (o filho deixou {vmlib.to_gb(sobra_shmem)} GB em shmem, ex.: /dev/shm)"
        elif (vmlib.cgroup_working_set() or 0) - (ws_antes or 0) > vmlib.GB:
            r.update(passageiro=True, motivo=f"{r['motivo']} (outros processos cresceram mais de 1 GB: feche os "
                                             "notebooks e rode de novo)")
    linhas = []
    with contextlib.suppress(OSError):
        for linha in curva.read_text().splitlines():
            with contextlib.suppress(ValueError):
                linhas.append(json.loads(linha))
    return {**r, "working_set_antes_gb": vmlib.to_gb(ws_antes), **resumir_curva(linhas), "curva": str(curva)}


def token_salvo() -> Path | None:
    """Mesma regra do run_all.sh: com token do HF em disco o kit não roda (o código do modelo poderia lê-lo)."""
    bases = {HF_HOME_KIT, Path.home() / ".cache" / "huggingface", Path(os.environ.get("HF_HOME") or HF_HOME_KIT)}
    cands = [b / n for b in bases for n in ("token", "stored_tokens")]
    cands += [Path(os.environ["HF_TOKEN_PATH"])] if os.environ.get("HF_TOKEN_PATH") else []
    return next((c for c in cands if c.exists()), None)


def processo_vivo(pid_file: Path, marca: str) -> int | None:
    """PID do arquivo, se ainda vivo e rodando `marca` (o run_all ou outro 05)."""
    with contextlib.suppress(OSError, ValueError):
        pid = int((vmlib._read_text(pid_file) or "").strip())
        if pid != os.getpid() and marca in (vmlib._read_text(Path(f"/proc/{pid}/cmdline")) or "").replace("\0", " "):
            return pid
    return None


def gravar(resultados: dict[str, dict[str, Any]], rev: str, limite_gb: float | None, ws0: float | None,
           inicio: float) -> str:
    diag = diagnostico(resultados, limite_gb)
    status = ("ok" if any(r.get("status") == "ok" for r in resultados.values())
              else "parcial" if any(r.get("pontos") for r in resultados.values()) else "falhou")
    erros = [f"{m}: {r.get('motivo')}" for m, r in resultados.items() if r.get("status") != "ok"]
    vmlib.write_json(ETAPA, {"modelo": vmlib.MODEL_ID, "revisao": rev, "limite_vigia_gb": limite_gb,
                             "working_set_inicial_gb": ws0, "modos": resultados, "diagnostico": diag},
                     status, inicio, erros)
    return status


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Diagnóstico da carga do ceia-br/lumi-4b (MVP 1.5, Etapa D.2).")
    p.add_argument("--modos", default=",".join(MODOS_PADRAO),
                   help=f"modos separados por vírgula: {', '.join(MODOS)} (padrão {','.join(MODOS_PADRAO)})")
    p.add_argument("--limit", type=int, default=2, help="perguntas de exemplo depois da carga (1 a 3, padrão 2)")
    p.add_argument("--dry-run", action="store_true", help="mostra o plano; sem torch, rede nem gravação")
    for flag in ("--filho", "--rev", "--resultado", "--fase"):
        p.add_argument(flag, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.filho:
        return child(a.filho, a.rev, a.limit, Path(a.resultado), Path(a.fase))
    for k in vmlib.TOKENS:
        os.environ.pop(k, None)
    modos = [m.strip() for m in a.modos.split(",") if m.strip()]
    if not modos or any(m not in MODOS for m in modos):
        p.error(f"--modos aceita {', '.join(MODOS)}")
    limit = max(1, min(a.limit, 3))
    rev = (vmlib.read_json("03_lumi") or {}).get("revisao")
    memory_max = vmlib.read_cgroup()["memory_max"]
    limite_gb = vmlib.to_gb(0.85 * memory_max) if memory_max else None
    ws0 = vmlib.to_gb(vmlib.cgroup_working_set())
    if a.dry_run:
        log.info("[dry-run] modos %s, %d perguntas, %d tokens; revisão do 03: %s; vigia em %s GB; working set agora "
                 "%s GB; nada gravado", ",".join(modos), limit, NEW_TOKENS, rev, limite_gb, ws0)
        return 0
    falta = (f"token do Hugging Face salvo em {tok}: rode 'hf auth logout' e rode de novo" if (tok := token_salvo())
             else "sem a revisão fixada do Lumi: rode o 03 antes (bash scripts/vm/run_all.sh)" if not rev
             else "sem memory.max legível: sem vigia de memória, o diagnóstico não roda" if memory_max is None
             else f"o kit está rodando (PID {pid}): espere o fim" if (pid := processo_vivo(
                 vmlib.REPORTS_DIR / "run.pid", "run_all.sh"))
             else f"outro 05_carga já está rodando (PID {pid})" if (pid := processo_vivo(PID_FILE, "05_carga.py"))
             else f"o 06_copia está rodando (PID {pid}): espere o fim" if (pid := processo_vivo(
                 vmlib.REPORTS_DIR / "06_copia.pid", "06_copia.py"))
             else None)
    if falta:
        log.error(falta)
        return 2
    vmlib.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(f"{os.getpid()}\n")
    inicio, resultados, status = time.time(), {}, "falhou"
    try:
        for m in modos:
            resultados[m] = rodar_modo(m, rev, limit)
            status = gravar(resultados, rev, limite_gb, ws0, inicio)  # a cada modo: um Ctrl+C não perde o anterior
    except KeyboardInterrupt:
        log.error("interrompido: gravando o que já foi medido")
        if resultados:
            gravar(resultados, rev, limite_gb, ws0, inicio)
        return 130
    finally:
        PID_FILE.unlink(missing_ok=True)
    for linha in diagnostico(resultados, limite_gb):
        log.info("DIAGNÓSTICO: %s", linha)
    log.info("gravado %s (status: %s)", vmlib.REPORTS_DIR / f"{ETAPA}.json", status)
    log.info("===== fim =====")
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
