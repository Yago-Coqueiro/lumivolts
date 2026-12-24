"""Monta um arquivo de treino a partir dos fatos conferidos (MVP 6.5).

  python -m src.data.montar --config configs/montar/exp005.yaml
  python -m src.data.montar --config configs/montar/exp005.yaml --limit 5       # mostra 5 fatos prontos, não grava

Junta os fatos de src/data/fatos.py com os pares por construção de src/data/variar.py e, para cada fato:
1. escreve `copias` perguntas por época, alternando as redações e trocando às vezes o nome do documento por um apelido;
2. tira pergunta repetida e pergunta quase igual a uma da prova pública ou de uma validação (src/data/contaminacao.py).
O fato continua no treino pelas outras redações: a validação mede se ele é lembrado com palavras novas.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import logging
import random
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

from src.data.contaminacao import tirar_parecidas
from src.data.extract import gravar_atomico, gravar_jsonl, ler_parcial
from src.data.variar import fatos_por_construcao, redigir
from src.eval.token_f1 import normalize

log = logging.getLogger("montar")


def trocar_nome(pergunta: str, nome: str, novo: str) -> str:
    """O nome do documento por um apelido; no começo da frase, o apelido ganha maiúscula."""
    def troca(m: re.Match) -> str:
        return novo[:1].upper() + novo[1:] if m.start() == 0 else novo

    return re.sub(re.escape(nome), troca, pergunta, count=1, flags=re.IGNORECASE)


def perguntas_do_fato(fato: dict[str, Any], doc: dict[str, Any], copias: int, peso_nome: float, rng: random.Random) -> list[str]:
    """Até `copias` perguntas diferentes: as redações em rodízio, com o nome da prova em ~peso_nome delas."""
    redacoes = list(fato["perguntas"].values())
    apelidos = [x for x in doc["apelidos"] if fato["resposta"].lower() not in x.lower()]  # apelido com a data entregaria a data
    saida: list[str] = []
    for i in range(6 * copias):
        if len(saida) == copias:
            break
        p = redacoes[i % len(redacoes)]
        if apelidos and rng.random() > peso_nome:
            p = trocar_nome(p, doc["nome"], rng.choice(apelidos))
        if p not in saida:
            saida.append(p)
    return saida


def montar(blocos: list[tuple[list[dict[str, Any]], int]], catalogo: dict[str, dict[str, Any]], peso_nome: float,
           rng: random.Random) -> tuple[list[dict[str, Any]], collections.Counter]:
    """blocos = [(fatos, copias)]. Pergunta que já apareceu sai, seja a resposta igual (repetida) ou outra (conflito)."""
    vistas: dict[str, str] = {}
    pares, fora = [], collections.Counter()
    for fatos, copias in blocos:
        for x in fatos:
            for i, pergunta in enumerate(perguntas_do_fato(x, catalogo[x["doc_id"]], copias, peso_nome, rng)):
                chave, resposta = " ".join(normalize(pergunta)), " ".join(normalize(x["resposta"]))
                if chave in vistas:
                    fora["repetida" if vistas[chave] == resposta else "mesma pergunta, outra resposta"] += 1
                    continue
                vistas[chave] = resposta
                pares.append({"id": f"{x['id']}~m{i}", "pergunta": pergunta, "resposta": x["resposta"], "doc_id": x["doc_id"],
                              "chunk_id": x["alvo"], "fonte": x["fonte"], "prioridade": x["prioridade"], "fato": x["id"],
                              "origem": x["gerador"]})
    return pares, fora


def separar_memoria(fatos: list[dict[str, Any]], por_fonte: int, rng: random.Random) -> list[dict[str, Any]]:
    """Tira do treino a última redação de alguns fatos (`por_fonte` de cada). O fato continua no treino pelas outras
    redações: quem acerta a que ficou de fora guardou o fato, não a frase."""
    memoria = []
    for fonte in ("aneel", "cemig"):
        candidatos = [x for x in fatos if x["fonte"] == fonte and len(x["perguntas"]) >= 3]
        for x in rng.sample(candidatos, min(por_fonte, len(candidatos))):
            _, pergunta = x["perguntas"].popitem()
            memoria.append({"id": f"{x['id']}~memoria", "pergunta": pergunta, "resposta": x["resposta"], "doc_id": x["doc_id"],
                            "chunk_id": x["alvo"], "fonte": x["fonte"], "fato": x["id"], "origem": x["gerador"]})
    return memoria


def construcao(cfg: dict[str, Any], catalogo: dict[str, dict[str, Any]], copias: int, rng: random.Random) -> list[dict[str, Any]]:
    """Os pares certos por construção (assunto, datas), no mesmo formato dos outros. Com sem_docs_de, ficam de fora os
    documentos desse arquivo (a qa_val mede documentos que o treino não viu, como no EXP-004). `tabelas` é opcional e fica
    aqui, não no variar.yaml, para não mudar o treino do EXP-005."""
    cv = yaml.safe_load(Path(cfg["config"]).read_text(encoding="utf-8"))
    fora = {x["doc_id"] for x in ler_parcial(Path(cfg["sem_docs_de"]))} if cfg.get("sem_docs_de") else set()
    pares = []
    regras = {**cv["construcao"], "tabelas": cfg.get("tabelas", ())}
    for f in fatos_por_construcao(ler_parcial(Path(cv["docs"])), catalogo, regras):
        if f["doc_id"] in fora:
            continue
        doc = catalogo[f["doc_id"]]
        pares += [{**p, "prioridade": doc["prioridade"], "origem": "construcao"} for p in redigir(f, doc, copias, cv, rng)]
    return pares


def perguntas_de(caminho: Path) -> tuple[list[str], list[str | None]]:
    """As perguntas de uma referência e o documento de cada uma: CSV do Kaggle (question, sem documento) ou JSONL nosso
    (pergunta e doc_id)."""
    if caminho.suffix == ".csv":
        with caminho.open(encoding="utf-8", newline="") as fh:
            perguntas = [linha["question"] for linha in csv.DictReader(fh)]
        return perguntas, [None] * len(perguntas)
    linhas = list(ler_parcial(caminho))
    return [r["pergunta"] for r in linhas], [r.get("doc_id") for r in linhas]


def contar(pares: Iterable[dict[str, Any]], campo: str) -> dict[str, int]:
    return dict(collections.Counter(str(p[campo]) for p in pares).most_common())


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--limit", type=int, help="mostra N fatos e não grava")
    a = p.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    rng = random.Random(cfg["seed"])
    catalogo = {d["doc_id"]: d for d in ler_parcial(Path(cfg["catalogo"]))}
    blocos = [(list(ler_parcial(Path(b["arquivo"]))), b["copias"]) for b in cfg["fatos"]]
    m = cfg.get("memoria", {"por_fonte": 0})
    # as perguntas de reescrever.py (reescrito: true) ficam fora do sorteio: a régua da memória é a mesma do treino sem elas
    memoria = separar_memoria([x for b, (fatos, _) in zip(cfg["fatos"], blocos, strict=True) if not b.get("reescrito") for x in fatos],
                              m["por_fonte"], random.Random(cfg["seed"]))
    pares, fora = montar(blocos, catalogo, cfg["peso_nome_principal"], rng)
    if a.limit:
        for x in pares[: a.limit * cfg["fatos"][0]["copias"]]:
            log.info("%s → %s", x["pergunta"], x["resposta"])
        return 0
    if c := cfg.get("construcao"):
        pares += construcao(c, catalogo, c["copias"], rng)
    tiradas, cont = {}, cfg["contaminacao"]
    for ref in cont["referencias"]:
        perguntas, docs = perguntas_de(Path(ref))
        pares, tiradas[ref] = tirar_parecidas(pares, perguntas, cont["limite"], docs if cont.get("so_mesmo_documento") else None)
    rng.shuffle(pares)
    saida = Path(cfg["saida"])
    gravar_jsonl(saida, pares)
    if memoria:
        no_treino = {x["fato"] for x in pares}  # o fato pode ter saído inteiro na contaminação
        gravar_jsonl(Path(m["saida"]), [x for x in memoria if x["fato"] in no_treino])
    palavras = sorted(len(x["resposta"].split()) for x in pares)
    st = {"pares": len(pares), "fatos": len({x["fato"] for x in pares}), "documentos": len({x["doc_id"] for x in pares}),
          "por_fonte": contar(pares, "fonte"), "por_prioridade": contar(pares, "prioridade"), "por_origem": contar(pares, "origem"),
          "palavras_resposta_mediana": palavras[len(palavras) // 2], "fora": dict(fora), "parecidas_tiradas": tiradas}
    gravar_atomico(saida.with_suffix(".stats.json"), json.dumps(st, ensure_ascii=False, indent=2) + "\n")
    log.info("%s: %s", saida, json.dumps(st, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
