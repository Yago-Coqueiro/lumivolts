"""Várias redações por fato, no formato da prova, e pares certos por construção. Sem modelo: só regras e o catálogo.

  python -m src.data.variar --config configs/variar.yaml
  python -m src.data.variar --config configs/variar.yaml --limit 5      # mostra 5 fatos variados, não grava

1. Os pares do gerador começam todos com "Segundo o <documento>, ...". Aqui cada fato vira N perguntas com o nome
   que a prova usa (configs/catalogo.yaml), em posições diferentes da frase. Fato repetido com redações variadas é o
   que faz um modelo guardar e recuperar o fato (docs/02-dados.md, "Redações").
2. Dos metadados oficiais da ANEEL (ementa, datas) e da tabela da CEMIG saem pares que não dependem de gerador.
As validações passam pela mesma troca de nome, com uma redação só por pergunta.
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import random
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

from src.data.catalogo import data_extenso
from src.data.contaminacao import tirar_parecidas
from src.data.extract import gravar_atomico, gravar_jsonl, ler_parcial
from src.data.make_qa import referencia

log = logging.getLogger("variar")
Fato = dict[str, Any]


def nucleo(pergunta: str, prefixo: str) -> str:
    """ "Segundo a ND.5.31, qual é o prazo?" → "qual é o prazo"."""
    if not pergunta.startswith(prefixo):
        raise ValueError(f"a pergunta não começa com {prefixo!r}: {pergunta!r}")
    return pergunta[len(prefixo):].strip().rstrip("?").strip()


def maiuscula(texto: str) -> str:
    return texto[:1].upper() + texto[1:]


def preencher(molde: str, q: str, nome: str, artigo: str) -> str:
    """{Q}/{q}: a pergunta com maiúscula ou como está; {o_nome}, {no_nome}, {do_nome}: o nome com artigo ou
    contração; {No_nome} para abrir a frase."""
    contracao = {"o_nome": artigo, "no_nome": f"n{artigo}", "No_nome": f"N{artigo}", "do_nome": f"d{artigo}"}
    campos = {k: f"{v} {nome}" for k, v in contracao.items()}
    return molde.format(Q=maiuscula(q), q=q, nome=nome, **campos)


def variar(q: str, doc: dict[str, Any], n: int, cfg: dict[str, Any], rng: random.Random) -> list[str]:
    """Até `n` redações diferentes: molde sorteado pelo peso; nome principal em ~metade delas."""
    moldes = cfg["moldes"]
    if "?" in q:  # duas perguntas numa frase: só os moldes que põem o nome na frente continuam corretos
        moldes = {m: p for m, p in moldes.items() if m.endswith("{q}?")}
    saida: list[str] = []
    for _ in range(20 * n):
        if len(saida) == n:
            break
        molde = rng.choices(list(moldes), weights=list(moldes.values()))[0]
        usar_principal = not doc["apelidos"] or rng.random() < cfg["peso_nome_principal"]
        texto = preencher(molde, q, doc["nome"] if usar_principal else rng.choice(doc["apelidos"]), doc["artigo"])
        if texto not in saida:
            saida.append(texto)
    return saida


def fatos_do_gerador(pares: Iterable[dict[str, Any]], titulos: dict[str, str], cfg_ref: dict[str, Any]) -> list[Fato]:
    """Os pares aprovados do gerador, com a pergunta sem o nome do documento."""
    fatos = []
    for p in pares:
        prefixo = f"{cfg_ref['prefixo']} {referencia(titulos[p['chunk_id']], cfg_ref)}, "
        fatos.append({"id": p["id"], "q": nucleo(p["pergunta"], prefixo), "resposta": p["resposta"], "doc_id": p["doc_id"],
                      "chunk_id": p["chunk_id"], "fonte": p["fonte"], "origem": "gerador"})
    return fatos


TABELA = re.compile(r"^tabela\s+(\d+)\s*[-–:]\s*(.+?)\s*(?:\([^()]*\))?\.?\s*$", re.IGNORECASE | re.MULTILINE)  # sem o "(EDP SP)" do fim
PERIODO = re.compile(r"per[íi]odo para envio de contribui[çc](?:[ãa]o|[õo]es) (de \d{2}/\d{2}/\d{4} a \d{2}/\d{2}/\d{4})", re.IGNORECASE)


def fatos_por_construcao(docs: Iterable[dict[str, Any]], catalogo: dict[str, dict[str, Any]], cfg: dict[str, Any]) -> list[Fato]:
    """Pares que saem do metadado: assunto, data do ato, publicação, período de contribuição; e o caminho inverso
    (do assunto para o nome). `q` já com {do_nome}/{o_nome} quando o nome faz parte da frase.
    `tabelas` na cfg: tipos de ato em que o título de cada tabela também vira par (a prova cita a tabela pelo número)."""
    fatos = []
    for d in docs:
        c = catalogo.get(d["id"])
        if c is None or c["parte"] != "principal" or c["prioridade"] > cfg["prioridade_max"]:
            continue
        itens: list[tuple[str, str, str | None]] = []
        if c["assunto"] and len(c["assunto"].split()) <= cfg["max_palavras_assunto"]:
            modelo = cfg["assunto"].get(d["tipo"], cfg["assunto"]["padrao"][d["fonte"]])
            itens.append(("assunto", modelo, c["assunto"]))
        if d["fonte"] == "aneel":
            m = d["meta"]
            itens.append(("data", "qual é a data {do_nome}", data_extenso(m.get("data_documento"))))
            itens.append(("publicacao", "em que data {o_nome} foi publicad" + c["artigo"] + " no Diário Oficial da União",
                          data_extenso(m.get("data_publicacao"))))
            if periodo := PERIODO.search(d["texto"]):
                itens.append(("periodo", "qual é o período para envio de contribuições {do_nome}", periodo.group(1)))
            if d["tipo"] in cfg.get("tabelas", ()):
                itens += [(f"tabela{n}", f"de que trata a Tabela {n} {{do_nome}}", titulo) for n, titulo in TABELA.findall(d["texto"])]
        elif c["assunto"] and re.match(r"N?D-", c["nome"]):
            itens.append(("inverso", f"qual norma de distribuição da Cemig trata de \"{c['assunto']}\"", c["nome"]))
        for nome, q, resposta in itens:
            if resposta:
                fatos.append({"id": f"{d['id']}~{nome}", "q": q, "resposta": resposta, "doc_id": d["id"], "chunk_id": d["id"],
                              "fonte": d["fonte"], "origem": f"construcao/{nome}"})
    return fatos


def redigir(fato: Fato, doc: dict[str, Any], n: int, cfg: dict[str, Any], rng: random.Random) -> list[dict[str, Any]]:
    if fato["origem"].startswith("construcao/") and "_nome}" in fato["q"]:  # o nome já tem lugar na frase
        apelidos = [x for x in doc["apelidos"] if fato["resposta"] not in x]  # "REN nº 3, de 6 de outubro" entregaria a data
        nomes = [doc["nome"], *rng.sample(apelidos, min(n - 1, len(apelidos)))]
        perguntas = [preencher("{Q}?", preencher(fato["q"], "", nome, doc["artigo"]), nome, doc["artigo"]) for nome in nomes]
    elif fato["origem"] == "construcao/inverso":
        perguntas = [f"{maiuscula(fato['q'])}?"]
    else:
        perguntas = variar(fato["q"], doc, n, cfg, rng)
    return [
        {"id": f"{fato['id']}~v{i}", "pergunta": p, "resposta": fato["resposta"], "doc_id": fato["doc_id"],
         "chunk_id": fato["chunk_id"], "fonte": fato["fonte"], "fato": fato["id"], "origem": fato["origem"]}
        for i, p in enumerate(perguntas)
    ]


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=Path("configs/variar.yaml"))
    p.add_argument("--limit", type=int, help="mostra N fatos variados e não grava")
    a = p.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    catalogo = {c["doc_id"]: c for c in ler_parcial(Path(cfg["catalogo"]))}
    docs = list(ler_parcial(Path(cfg["docs"])))
    titulos = {c["id"]: c["titulo"] for c in ler_parcial(Path(cfg["chunks"]))}
    cfg_ref = yaml.safe_load(Path(cfg["qa_config"]).read_text(encoding="utf-8"))["referencia"]
    publicas = [linha["question"] for linha in _ler_csv(Path(cfg["contaminacao"]["publicas"]))]

    for alvo in cfg["conjuntos"]:
        rng = random.Random(cfg["seed"])
        fatos = fatos_do_gerador(ler_parcial(Path(alvo["entrada"])), titulos, cfg_ref)
        if n := alvo.get("amostra"):  # n fatos de cada fonte
            fatos = [f for fonte in ("aneel", "cemig") for f in rng.sample([f for f in fatos if f["fonte"] == fonte], n)]
        if alvo.get("por_construcao"):
            fora = {x["doc_id"] for x in ler_parcial(Path(alvo["sem_docs_de"]))} if alvo.get("sem_docs_de") else set()
            fatos += [f for f in fatos_por_construcao(docs, catalogo, cfg["construcao"]) if f["doc_id"] not in fora]
        moldes = {**cfg, "moldes": alvo.get("moldes", cfg["moldes"])}
        pares = [r for f in fatos for r in redigir(f, catalogo[f["doc_id"]], alvo["redacoes"], moldes, rng)]
        if a.limit:
            for r in pares[: a.limit * alvo["redacoes"]]:
                log.info("%s → %s", r["pergunta"], r["resposta"])
            continue
        pares, tiradas = tirar_parecidas(pares, publicas, cfg["contaminacao"]["limite"])
        rng.shuffle(pares)
        gravar_jsonl(Path(alvo["saida"]), pares)
        st = estatisticas(pares, fatos, tiradas)
        gravar_atomico(Path(alvo["saida"]).with_suffix(".stats.json"), json.dumps(st, ensure_ascii=False, indent=2) + "\n")
        log.info("%s: %s", alvo["saida"], json.dumps(st, ensure_ascii=False))
    return 0


def _ler_csv(caminho: Path) -> list[dict[str, str]]:
    import csv

    with caminho.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def estatisticas(pares: list[dict[str, Any]], fatos: list[Fato], tiradas: int) -> dict[str, Any]:
    inicio = collections.Counter(p["pergunta"].split()[0] for p in pares)
    return {
        "fatos": len(fatos), "pares": len(pares), "parecidas_com_a_prova_tiradas": tiradas,
        "documentos": len({p["doc_id"] for p in pares}),
        "por_fonte": dict(collections.Counter(p["fonte"] for p in pares)),
        "por_origem": dict(collections.Counter(p["origem"].split("/")[0] for p in pares)),
        "comecam_com_segundo": round(inicio["Segundo"] / len(pares), 3) if pares else 0.0,
        "primeira_palavra": dict(inicio.most_common(8)),
    }


if __name__ == "__main__":
    raise SystemExit(main())
