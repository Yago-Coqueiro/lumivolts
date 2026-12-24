"""Blocos MLP novos no Lumi (MVP 7.6, EXP-012), como no LLaMA Pro: cópia do vizinho com a saída zerada.

O regulamento (item 1.3) permite acrescentar blocos e pede que 30 dos 42 da base continuem com equivalente. Aqui os 42
ficam, na mesma ordem e com os mesmos pesos, e N blocos MLP entram logo depois de N blocos MLP da base, espalhados pela
profundidade. Cada bloco novo começa como cópia do bloco que vem antes dele, com o `down_proj` zerado: a saída do MLP é
zero, o resíduo passa direto, e o modelo expandido responde exatamente como o base. O treino ajusta o bloco novo por
inteiro (posto cheio), não só por LoRA.

A expansão é feita na carga (`src.model.load.carregar(..., expansao=[...])`), sem gravar outro checkpoint de 8 GB. A
pasta do adapter guarda `expansao.json` com as posições, para a inferência montar o mesmo modelo.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

ARQUIVO = "expansao.json"
SIMBOLOS = {"mamba": "M", "linear_attention": "M", "mlp": "-", "attention": "*", "full_attention": "*"}


def posicoes(tipos: list[str], n: int) -> list[int]:
    """N blocos MLP da base espalhados pela profundidade (nem o primeiro nem o último sozinhos)."""
    mlps = [i for i, t in enumerate(tipos) if t == "mlp"]
    if not 0 < n <= len(mlps):
        raise ValueError(f"pedi {n} blocos novos, mas a base tem {len(mlps)} blocos MLP")
    return [mlps[round((k + 1) * len(mlps) / (n + 1)) - 1] for k in range(n)]


def expandir_tipos(tipos: list[str], depois_de: list[int]) -> tuple[list[str], dict[int, int], dict[int, int]]:
    """(tipos novos, posição antiga → nova, bloco novo → bloco de onde ele é copiado, já nas posições novas)."""
    if sorted(set(depois_de)) != sorted(depois_de):
        raise ValueError(f"posição repetida em {depois_de}")
    for i in depois_de:
        if not 0 <= i < len(tipos) or tipos[i] != "mlp":
            raise ValueError(f"o bloco {i} não é MLP ({tipos[i] if 0 <= i < len(tipos) else 'fora do modelo'})")
    novos_tipos, mapa, novos = [], {}, {}
    for i, t in enumerate(tipos):
        mapa[i] = len(novos_tipos)
        novos_tipos.append(t)
        if i in depois_de:
            novos[len(novos_tipos)] = mapa[i]
            novos_tipos.append("mlp")
    return novos_tipos, mapa, novos


def regra_de_camadas(mapa: dict[int, int]) -> tuple[str, Callable[[re.Match], str]]:
    """Regra para casar_chaves: `layers.<antigo>.` do checkpoint vira `layers.<novo>.` do modelo expandido."""
    return r"(?<![\w])layers\.(\d+)\.", lambda m: f"layers.{mapa[int(m.group(1))]}."


def iniciar_novos(model: Any, novos: dict[int, int]) -> int:
    """Copia norm, up_proj e down_proj do bloco de origem e zera o down_proj. Devolve quantos tensores mudou."""
    import torch
    camadas = model.model.layers if hasattr(model, "model") else model.backbone.layers
    n = 0
    with torch.no_grad():
        for novo, origem in novos.items():
            de, para = dict(camadas[origem].named_parameters()), dict(camadas[novo].named_parameters())
            if set(de) != set(para):
                raise RuntimeError(f"bloco {novo} não tem os mesmos pesos do bloco {origem}: {sorted(set(de) ^ set(para))}")
            for nome, p in para.items():
                p.copy_(de[nome])
                n += 1
            para["mixer.down_proj.weight"].zero_()
    return n


def padrao(tipos: list[str]) -> str:
    """O `hybrid_override_pattern` do config.json publicado (o código do Lumi lê a sequência por ele)."""
    return "".join(SIMBOLOS[t] for t in tipos)


def gravar(pasta: Path, depois_de: list[int], tipos_base: list[str]) -> None:
    novos_tipos, _, novos = expandir_tipos(tipos_base, depois_de)
    pasta.mkdir(parents=True, exist_ok=True)
    (pasta / ARQUIVO).write_text(json.dumps({"depois_de": depois_de, "blocos_novos": sorted(novos), "blocos": len(novos_tipos),
                                             "padrao": padrao(novos_tipos), "retencao_base": f"{len(tipos_base)}/{len(tipos_base)}"},
                                            ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def arquivo_do_adapter(adapter: str | Path | None) -> Path | None:
    """O expansao.json da pasta do adapter ou da pasta de cima (o `epoca-N` fica dentro do output_dir)."""
    if not adapter:
        return None
    for pasta in (Path(adapter), Path(adapter).parent):
        if (pasta / ARQUIVO).exists():
            return pasta / ARQUIVO
    return None


def do_adapter(adapter: str | Path | None) -> list[int] | None:
    """As posições dos blocos novos do adapter, ou None se ele é do Lumi de 42 blocos."""
    arq = arquivo_do_adapter(adapter)
    return json.loads(arq.read_text(encoding="utf-8"))["depois_de"] if arq else None


def nomes_dos_novos(novos: list[int], prefixo: str = "model.layers") -> list[str]:
    """Os up_proj e down_proj dos blocos novos: treinados por inteiro (modules_to_save) e fora do LoRA."""
    return [f"{prefixo}.{j}.mixer.{p}" for j in novos for p in ("up_proj", "down_proj")]
