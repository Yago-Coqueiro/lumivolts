"""Perguntas com outras palavras (do reescrever.py do Kauã) para o pré-teste e o treino do MVP 7.6.

Cada fato do `reescrever` traz perguntas novas, com a mesma resposta do treino. Aqui elas viram pares com o trecho do
documento de onde o fato saiu (o professor da destilação lê o trecho). Os fatos se dividem em dois grupos que nunca se
misturam: `folga` (300 fatos, uma pergunta cada, só para o pré-teste) e `treino` (o resto, todas as perguntas, para o
reforço e a destilação). Pergunta quase igual a uma do test.csv ou de uma validação sai antes, como no montar.py.

  python -m src.data.outras_palavras --config configs/outras_palavras.yaml --limit 5   # mostra, não grava
  python -m src.data.outras_palavras --config configs/outras_palavras.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

from src.data.contaminacao import tirar_parecidas
from src.data.extract import gravar_atomico, gravar_jsonl, ler_parcial
from src.data.montar import perguntas_de

log = logging.getLogger("outras_palavras")
Par = dict[str, Any]


def pares_do_reescrito(fatos: Iterable[dict[str, Any]], alvos: dict[str, dict[str, Any]]) -> list[Par]:
    """Um par por pergunta nova, com o trecho e o nome do documento. Fato sem alvo conhecido é erro de dados."""
    pares = []
    for f in fatos:
        alvo = alvos.get(f["alvo"])
        if alvo is None:
            raise KeyError(f"fato {f['id']} aponta para o alvo {f['alvo']!r}, que não está nos alvos da config")
        for k, pergunta in f["perguntas"].items():
            pares.append({"id": f"{f['id']}~{k}", "pergunta": pergunta, "resposta": f["resposta"], "doc_id": f["doc_id"],
                          "fonte": f["fonte"], "fato": f["id"], "nome": alvo.get("nome", ""), "trecho": alvo["texto"]})
    return pares


def separar(pares: list[Par], n_folga: int, rng: random.Random) -> tuple[list[Par], list[Par]]:
    """(folga, treino) por fato: os n_folga primeiros fatos sorteados dão uma pergunta cada ao pré-teste."""
    fatos = sorted({p["fato"] for p in pares})
    rng.shuffle(fatos)
    da_folga = set(fatos[:n_folga])
    folga, vistos, treino = [], set(), []
    for p in pares:
        if p["fato"] not in da_folga:
            treino.append(p)
        elif p["fato"] not in vistos:
            vistos.add(p["fato"])
            folga.append(p)
    return folga, treino


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=Path("configs/outras_palavras.yaml"))
    p.add_argument("--limit", type=int, help="mostra N pares e não grava")
    a = p.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    alvos = {x["id"]: x for arq in cfg["alvos"] for x in ler_parcial(Path(arq))}
    pares = pares_do_reescrito(ler_parcial(Path(cfg["reescrito"])), alvos)
    tiradas, cont = {}, cfg["contaminacao"]
    for ref in cont["referencias"]:
        perguntas, docs = perguntas_de(Path(ref))
        pares, tiradas[ref] = tirar_parecidas(pares, perguntas, cont["limite"], docs if cont.get("so_mesmo_documento") else None)
    folga, treino = separar(pares, cfg["folga_fatos"], random.Random(cfg["seed"]))
    if a.limit:
        for x in folga[: a.limit]:
            log.info("%s → %s  [%s]", x["pergunta"], x["resposta"], x["nome"])
        return 0
    rng = random.Random(cfg["seed"])
    rng.shuffle(treino)
    gravar_jsonl(Path(cfg["saida_folga"]), folga)
    gravar_jsonl(Path(cfg["saida_treino"]), treino)
    st = {"pares": len(pares), "folga": len(folga), "treino": len(treino),
          "fatos_treino": len({x["fato"] for x in treino}), "parecidas_tiradas": tiradas,
          "por_fonte": {f: sum(x["fonte"] == f for x in treino) for f in sorted({x["fonte"] for x in treino})}}
    gravar_atomico(Path(cfg["saida_treino"]).with_suffix(".stats.json"), json.dumps(st, ensure_ascii=False, indent=2) + "\n")
    log.info("%s", json.dumps(st, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
