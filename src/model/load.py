"""Carga do Lumi lendo cada tensor do arquivo para um buffer reaproveitado (pread), sem o mmap do safetensors.

Na VM do CEIA (memória unificada, limite de 9,3 GB de RAM por contêiner), o from_pretrained e o safe_open
morrem no vigia com +7,7 GB de RAM: as páginas do arquivo mapeado viram memória do processo durante a cópia
para a GPU. Lendo cada tensor com readinto para um buffer do tamanho do maior tensor, o pico ficou em 2,33 GB
(scripts/vm/05_carga.py, modo pread, 16/12). Mesma lógica do 05, validada lá: casamento só por nome e shape,
cabeçalho validado e os menores tensores conferidos byte a byte contra o safe_open.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import logging
import math
import os
import re
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

DTYPES = {"BF16": "bfloat16", "F16": "float16", "F32": "float32", "F64": "float64", "I64": "int64", "I32": "int32",
          "I16": "int16", "I8": "int8", "U8": "uint8", "BOOL": "bool", "U16": "uint16", "U32": "uint32",
          "U64": "uint64", "F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2"}
BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
         "U16": 2, "U32": 4, "U64": 8, "F8_E4M3": 1, "F8_E5M2": 1}
CABECALHO_MAX = 100 * 1024**2
RENOMEAR = ((r"backbone\.", "model."),)
N_VERIFICAR = 3


def ler_cabecalho(caminho: Path) -> dict[str, tuple[str, tuple, int, int]]:
    """chave → (dtype, shape, início, fim) em bytes absolutos, validando offsets e tamanho."""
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
        if v["dtype"] in BYTES and fim - ini != math.prod(v["shape"]) * BYTES[v["dtype"]]:
            raise ValueError(f"{caminho.name}: {k} tem {fim - ini} bytes, o shape {v['shape']} pede outro tamanho")
        out[k] = (v["dtype"], tuple(v["shape"]), base + ini, base + fim)
    return out


def arquivos_de_pesos(snap: Path) -> dict[str, list[str] | None]:
    """{arquivo: chaves (None = todas)} pelo index; sem index, exige um único *.safetensors."""
    index = snap / "model.safetensors.index.json"
    if index.exists():
        por_arq: dict[str, list[str]] = {}
        for k, arq in json.loads(index.read_text())["weight_map"].items():
            por_arq.setdefault(arq, []).append(k)
        return por_arq
    arqs = sorted(p.name for p in snap.glob("*.safetensors"))
    if len(arqs) != 1:
        raise RuntimeError(f"{len(arqs)} *.safetensors sem model.safetensors.index.json: não sei quais valem")
    return {arqs[0]: None}


def casar_chaves(ckpt: dict[str, tuple], modelo: dict[str, tuple], ignorar: list[str] | None = None,
                 renomear: list[tuple[str, str]] | tuple = RENOMEAR) -> tuple[dict[str, str], list[str], list[str], int]:
    """Só por nome igual (depois das renomeações, em sequência) e mesmo shape; nunca por sufixo ou shape."""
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


def regras_de_renomear(model_type: str | None) -> list[tuple[str, str]]:
    with contextlib.suppress(Exception):
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping
        from transformers.core_model_loading import WeightRenaming
        regras = [(src, dst) for c in get_checkpoint_conversion_mapping(model_type) or []
                  if isinstance(c, WeightRenaming) for src, dst in zip(c.source_patterns, c.target_patterns)]
        if regras:
            return regras
    return list(RENOMEAR)


def _shapes(model: Any) -> dict[str, tuple]:
    persistentes = set(model.state_dict().keys())
    out = {n: tuple(p.shape) for n, p in model.named_parameters()}
    out.update({n: tuple(b.shape) for n, b in model.named_buffers() if n in persistentes and n not in out})
    return out


def _ler_trecho(fh: Any, mv: memoryview, ini: int, n: int, nome: str) -> None:
    fh.seek(ini)
    lidos = 0
    while lidos < n:  # readinto pode devolver menos que o pedido
        r = fh.readinto(mv[lidos:n])
        if not r:
            raise OSError(f"fim do arquivo lendo {nome} ({lidos}/{n} bytes)")
        lidos += r


def mudar_chunk(model: Any, chunk_size: int) -> int:
    """Muda o pedaço em que as camadas Mamba calculam a sequência; devolve quantas camadas mudaram.

    O resultado não depende dele (os pedaços são emendados pelo estado), só o custo: o caminho em PyTorch puro
    completa cada texto até um múltiplo do pedaço e gasta chunk_size² por pedaço. Com textos curtos, o 256 do
    Lumi desperdiça quase tudo. A config do modelo fica como está, para o modelo salvo continuar igual ao base.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size {chunk_size} inválido")
    camadas = [m for m in model.modules() if isinstance(getattr(m, "chunk_size", None), int)]
    for m in camadas:
        m.chunk_size = chunk_size
    return len(camadas)


def carregar(snap: Path, device: str = "cuda", dtype: str = "bfloat16",
             chunk_size: int | None = None, expansao: list[int] | None = None) -> tuple[Any, Any, dict[str, Any]]:
    """(modelo em eval, tokenizer, info). Falha se algum peso ficar sem valor ou divergir do safe_open.

    `expansao`: blocos MLP da base depois dos quais entra um bloco novo (src/model/expandir.py). Os pesos da base
    vão para as posições novas, e cada bloco novo começa como cópia do anterior, com o down_proj zerado."""
    import torch
    import transformers
    from safetensors import safe_open

    cfg_json = json.loads((snap / "config.json").read_text())
    cfg = transformers.AutoConfig.from_pretrained(snap)
    novos: dict[int, int] = {}
    regras_extra: list[tuple[str, Any]] = []
    if expansao:
        from src.model.expandir import expandir_tipos, regra_de_camadas
        tipos, posicao, novos = expandir_tipos(list(cfg.layers_block_type), list(expansao))
        cfg.layers_block_type = tipos
        regras_extra = [regra_de_camadas(posicao)]
    with torch.device(device):
        model = transformers.AutoModelForCausalLM.from_config(cfg, dtype=getattr(torch, dtype))
    with contextlib.suppress(OSError):
        model.generation_config = transformers.GenerationConfig.from_pretrained(snap)
    por_arq = arquivos_de_pesos(snap)
    cabs = {arq: ler_cabecalho(snap / arq) for arq in por_arq}
    ckpt = {k: cabs[a][k][1] for a, ks in por_arq.items() for k in (ks or cabs[a])}
    regras = regras_de_renomear(cfg_json.get("model_type")) + regras_extra
    ignorar = list(getattr(model, "_keys_to_ignore_on_load_unexpected", None) or [])
    mapa, sobrando, faltando, ignoradas = casar_chaves(ckpt, _shapes(model), ignorar, regras)
    pode_faltar = [re.compile(x) for x in getattr(model, "_keys_to_ignore_on_load_missing", None) or []]
    faltando = [k for k in faltando if not any(x.search(k) for x in pode_faltar)]
    if novos:  # os blocos novos não estão no checkpoint: são copiados do vizinho depois da carga
        bloco_novo = re.compile(r"layers\.(" + "|".join(map(str, novos)) + r")\.")
        faltando = [k for k in faltando if not bloco_novo.search(k)]
    if faltando:
        raise RuntimeError(f"{len(faltando)} pesos do modelo sem chave no checkpoint (ex.: {faltando[0]})")
    destinos = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    todos = sorted(((a, k) for a, ks in por_arq.items() for k in (ks or cabs[a]) if k in mapa),
                   key=lambda ak: (ak[0], cabs[ak[0]][ak[1]][2]))
    if ruins := sorted({cabs[a][k][0] for a, k in todos} - set(DTYPES)):
        raise ValueError(f"dtype não suportado: {', '.join(ruins)}")
    maior = max(cabs[a][k][3] - cabs[a][k][2] for a, k in todos)
    buf = torch.empty(maior, dtype=torch.uint8)
    mv = memoryview(buf.numpy())
    with torch.no_grad():
        for arq in por_arq:
            with (snap / arq).open("rb", buffering=0) as fh:
                for a, k in todos:
                    if a != arq:
                        continue
                    dt, shape, ini, fim = cabs[arq][k]
                    _ler_trecho(fh, mv, ini, fim - ini, k)
                    alvo = destinos[mapa[k]]
                    alvo.copy_(buf[:fim - ini].view(getattr(torch, DTYPES[dt])).reshape(shape))
                    if alvo.is_cuda:
                        torch.cuda.synchronize()  # o buffer é reaproveitado no próximo tensor
                    with contextlib.suppress(AttributeError, OSError):
                        os.posix_fadvise(fh.fileno(), ini, fim - ini, os.POSIX_FADV_DONTNEED)
    del buf, mv
    menores = sorted(todos, key=lambda ak: cabs[ak[0]][ak[1]][3] - cabs[ak[0]][ak[1]][2])[:N_VERIFICAR]
    for arq, k in menores:
        with safe_open(str(snap / arq), framework="pt") as f:
            ref = f.get_tensor(k)
        if not torch.equal(ref, destinos[mapa[k]].detach().to("cpu", dtype=ref.dtype)):
            raise RuntimeError(f"peso {k} lido por pread diferente do safe_open")
    if novos:
        from src.model.expandir import iniciar_novos
        iniciar_novos(model, novos)
    tok = transformers.AutoTokenizer.from_pretrained(snap)
    info = {"casadas": len(mapa), "ignoradas": ignoradas, "sobrando": len(sobrando), "buffer_gb": round(maior / 2**30, 2),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "kernels_mamba": importlib.util.find_spec("mamba_ssm") is not None}
    if novos:
        info["blocos_novos"] = sorted(novos)
    if chunk_size:
        info["chunk_size"] = f"{chunk_size} em {mudar_chunk(model, chunk_size)} camadas"
    log.info("Lumi carregado por pread: %s", info)
    return model.eval(), tok, info
