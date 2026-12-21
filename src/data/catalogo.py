"""Catálogo dos documentos: nome usado na prova, apelidos, assunto e prioridade de cada um dos 899.

  python -m src.data.catalogo --config configs/catalogo.yaml
  python -m src.data.catalogo --config configs/catalogo.yaml --limit 20      # só os 20 primeiros, mostrados no log

O modelo responde sem ver o documento, então só liga a pergunta ao fato se já viu o documento com aquele nome.
A prova escreve "REN ANEEL nº 1.170/2026" e "ND-5.31"; os arquivos se chamam "Resolução Normativa nº 1170" e
"ND.5.31", e 38 dos 100 da CEMIG vêm sem título. Os nomes da ANEEL saem do metadado oficial; os da CEMIG, da tabela
de configs/catalogo.yaml, conferida no texto. Todos os nomes de um documento têm o mesmo artigo (a/o), para um
poder trocar o outro na frase sem quebrar a concordância.
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

from src.data.extract import gravar_jsonl, ler_parcial

log = logging.getLogger("catalogo")

MESES = ("janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro", "outubro",
         "novembro", "dezembro")
SEM_EMENTA = re.compile(r"^(--|\s*$|resolvem?\s*:|aviso de licita[çc][ãa]o|extrato de contrato|o superintendente)", re.IGNORECASE)
OBJETO = re.compile(r"\bOBJETO:\s*(.+?)(?:\.\s+(?=[A-Z0-9])|\s*$)", re.IGNORECASE | re.DOTALL)
CONTRACOES = {("de", "a"): "da", ("de", "o"): "do", ("em", "a"): "na", ("em", "o"): "no",
              ("por", "a"): "pela", ("por", "o"): "pelo", ("a", "a"): "à", ("a", "o"): "ao"}


def milhar(numero: str | int) -> str:
    """1170 → "1.170" (o DOU e a prova usam o ponto)."""
    return f"{int(str(numero).replace('.', '')):,}".replace(",", ".")


def data_extenso(iso: str | None) -> str | None:
    """ "2026-10-06" → "6 de outubro de 2026"; dia 1 vira "1º"."""
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", iso or "")
    if not m:
        return None
    ano, mes, dia = (int(x) for x in m.groups())
    return f"{'1º' if dia == 1 else dia} de {MESES[mes - 1]} de {ano}"


def contrair(preposicao: str, artigo: str, nome: str) -> str:
    """("de", "a", "ND-5.31") → "da ND-5.31"."""
    return f"{CONTRACOES[(preposicao, artigo)]} {nome}"


def assunto_do_ato(ementa: str | None, texto: str) -> str | None:
    """A ementa, quando diz algo; senão o OBJETO escrito no texto (avisos de tomada de subsídios, contratos)."""
    limpa = " ".join((ementa or "").split()).rstrip(" .")
    if not SEM_EMENTA.match(limpa) and not limpa.endswith("..."):
        return limpa
    m = OBJETO.search(texto)
    return " ".join(m.group(1).split()).rstrip(" .") if m else None


def entrada_do_ato(doc: dict[str, Any], tipos: dict[str, Any]) -> dict[str, Any]:
    meta = doc["meta"]
    regra = tipos.get(doc["tipo"])
    if regra is None:
        raise KeyError(f"{doc['id']}: tipo {doc['tipo']!r} sem regra em configs/catalogo.yaml")
    campos = {"n": milhar(meta["numero"]), "n0": meta["numero"], "ano": meta["ano"], "data": data_extenso(meta.get("data_documento"))}
    nomes = [n.format(**campos) for n in regra["nomes"] if "{data}" not in n or campos["data"]]
    return {"doc_id": doc["id"], "fonte": "aneel", "tipo": doc["tipo"], "parte": "principal", "ato": doc["id"],
            "nome": nomes[0], "artigo": regra["artigo"], "apelidos": nomes[1:],
            "assunto": assunto_do_ato(meta.get("ementa"), doc["texto"]), "prioridade": regra["prioridade"]}


def entrada_do_anexo(doc: dict[str, Any], ato: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """O anexo é chamado pelo rótulo e pelo ato ("voto da REN ANEEL nº 1.170/2026"); resumo e retificação, só pelo ato."""
    rotulo = (doc["titulo"] or "").split(" · ", 1)[-1].strip()
    principal = any(re.search(p, rotulo, re.IGNORECASE) for p in cfg["principais"])
    for regra in cfg["regras"]:
        m = re.search(regra["se"], rotulo, re.IGNORECASE)
        if m:
            break
    else:
        raise ValueError(f"{doc['id']}: rótulo {rotulo!r} sem regra em configs/catalogo.yaml")
    nomes = [
        regra["nome"].format(rotulo=rotulo, mesmo=n, ato=contrair("de", ato["artigo"], n),
                             ato_no_anexo=f"anexa {contrair('a', ato['artigo'], n)}", **m.groupdict())
        for n in (ato["nome"], *ato["apelidos"])
    ]
    return {"doc_id": doc["id"], "fonte": "aneel", "tipo": doc["tipo"], "parte": "anexo", "ato": doc["ato"],
            "nome": nomes[0], "artigo": regra.get("artigo", ato["artigo"]), "apelidos": nomes[1:], "assunto": ato["assunto"],
            "prioridade": 1 if principal else cfg["prioridade"]}


def entrada_da_cemig(doc: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    curto = doc["id"].split(":", 1)[1]
    chaves = [k for k in cfg["documentos"] if curto.startswith(k)]
    if not chaves:
        raise KeyError(f"{doc['id']}: sem entrada em configs/catalogo.yaml (cemig.documentos)")
    d = cfg["documentos"][max(chaves, key=len)]  # "Cartilha Técnica – Modelo" ganha de "Cartilha Técnica –"
    familia = cfg["familias"].get(d.get("familia"), {})
    nomes = d.get("nomes") or [n.format(c=d["codigo"]) for n in familia["nomes"]]
    return {"doc_id": doc["id"], "fonte": "cemig", "tipo": doc["tipo"], "parte": "principal", "ato": doc["id"],
            "nome": nomes[0], "artigo": d.get("artigo") or familia["artigo"], "apelidos": nomes[1:], "assunto": d["assunto"],
            "prioridade": cfg["prioridade_por_tipo"][doc["tipo"]]}


def montar(docs: Iterable[dict[str, Any]], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    docs = [d for d in docs if d["texto"]]  # um PDF da ANEEL não tem texto nem por OCR
    atos = {d["id"]: entrada_do_ato(d, cfg["aneel"]) for d in docs if d["fonte"] == "aneel" and not d["ato"]}
    saida = []
    for d in docs:
        if d["fonte"] == "cemig":
            saida.append(entrada_da_cemig(d, cfg["cemig"]))
        elif d["id"] in atos:
            saida.append(atos[d["id"]])
        else:
            saida.append(entrada_do_anexo(d, atos[d["ato"]], cfg["anexos"]))
    return saida


def nomes_repetidos(catalogo: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Nome → atos, quando o mesmo nome aponta para atos diferentes (o resumo tem o nome do próprio ato)."""
    donos: dict[str, set[str]] = collections.defaultdict(set)
    for e in catalogo:
        for n in {e["nome"], *e["apelidos"]}:
            donos[n].add(e["ato"])
    return {n: sorted(ids) for n, ids in donos.items() if len(ids) > 1}


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=Path("configs/catalogo.yaml"))
    p.add_argument("--limit", type=int, help="só os N primeiros documentos, mostrados no log (não grava)")
    a = p.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    docs = list(ler_parcial(Path(cfg["docs"])))
    catalogo = montar(docs, cfg)
    if a.limit:
        for e in catalogo[: a.limit]:
            log.info("%s", json.dumps(e, ensure_ascii=False))
        return 0
    gravar_jsonl(Path(cfg["saida"]), catalogo)
    repetidos = nomes_repetidos(catalogo)
    log.info("%d de %d documentos no catálogo → %s", len(catalogo), len(docs), cfg["saida"])
    log.info("por prioridade: %s", dict(sorted(collections.Counter((e["prioridade"], e["fonte"]) for e in catalogo).items())))
    log.info("sem assunto: %d; nomes que servem a mais de um ato: %d", sum(not e["assunto"] for e in catalogo), len(repetidos))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
