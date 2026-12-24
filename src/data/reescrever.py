"""Perguntas novas, com outras palavras, para fatos que já estão no treino (hipótese 1 do MVP 7.5).

  python -m src.data.reescrever --config configs/reescrever.yaml escolher             # sem GPU: quais fatos e os parecidos
  python -m src.data.reescrever --config configs/reescrever.yaml prompt  --limit 2    # sem GPU
  python -m src.data.reescrever --config configs/reescrever.yaml rodar  [--limit 20]  # na VM: gera, filtra e confere

O modelo guarda o fato na redação do treino e troca de fato quando a pergunta usa outras palavras: dentro do mesmo ato
quando ele é grande (CEMIG), por outro ato da mesma forma quando é pequeno (ANEEL). Por isso o Gemma recebe, com cada
fato, os que mais se parecem com ele e têm outra resposta, e a pergunta nova não pode servir para eles. A saída tem o
formato de fatos.py, com id próprio (sufixo ~r), e entra no montar.py como mais um arquivo, com `reescrito: true`.
"""

from __future__ import annotations

import argparse
import collections
import heapq
import json
import logging
import random
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

from src.data.cobertura import conteudo
from src.data.extract import gravar_jsonl, ler_parcial
from src.data.fatos import (
    _gravar_stats,
    _lista,
    _objeto,
    abrir_servidor,
    ajeitar_pergunta,
    aprovar,
    citacao,
    conferir,
    lotes_do_juiz,
    motivo_da_pergunta,
    preencher,
    rodar_em_lote,
)
from src.eval.token_f1 import normalize, token_f1

log = logging.getLogger("reescrever")
Fato = dict[str, Any]


def fracos(medidas: Iterable[dict[str, Any]]) -> dict[str, float]:
    """fato → fração das redações do treino que o modelo não reproduz (saída de src.eval.memoria)."""
    erros: dict[str, list[bool]] = collections.defaultdict(list)
    for m in medidas:
        erros[m["fato"]].append(not m["decorada"])
    return {f: sum(v) / len(v) for f, v in erros.items()}


def no_nucleo(alvos: Iterable[dict[str, Any]], catalogo: dict[str, dict[str, Any]], tipos: dict[str, str | None]) -> set[str]:
    """Os alvos dos tipos de documento e das seções que a prova mais cobra (ADR-0008, conjunto `nucleo` do fatos.yaml)."""
    return {a["id"] for a in alvos if (t := catalogo[a["doc_id"]]["tipo"]) in tipos and re.search(tipos[t] or "", a["secao"], re.IGNORECASE)}


def escolher(fatos: list[Fato], fraqueza: dict[str, float], nucleo: set[str], catalogo: dict[str, dict[str, Any]],
             cfg: dict[str, Any]) -> list[Fato]:
    """Os fatos a reescrever, com seus parecidos. Em cada fonte, primeiro os do núcleo da prova, os de atos cheios e os
    esquecidos. A saída é embaralhada: se o tempo de GPU acabar no meio, o que ficou pronto não é de um documento só."""
    ato = {x["id"]: catalogo[x["doc_id"]]["ato"] for x in fatos}
    tamanho = collections.Counter(ato.values())
    cheio = {i for i, a in ato.items() if tamanho[a] >= cfg["fatos_do_ato_cheio"]}
    sorteio = random.Random(cfg["seed"])
    candidatos = [x for x in fatos if x["tipo"] not in cfg["tipos_fora"] and "|" not in x["evidencia"]]  # "|": linha de tabela
    sorteio.shuffle(candidatos)
    candidatos.sort(key=lambda x: -((x["alvo"] in nucleo) + (x["id"] in cheio) + fraqueza.get(x["id"], 0.0)))
    escolhidos = [x for fonte, n in cfg["max_fatos"].items() for x in [c for c in candidatos if c["fonte"] == fonte][:n]]
    sorteio.shuffle(escolhidos)
    palavras = {x["id"]: set(conteudo(" ".join(x["perguntas"].values()), catalogo[x["doc_id"]]).split()) for x in fatos}
    respostas = {x["id"]: normalize(x["resposta"]) for x in fatos}
    grupos: dict[str, list[Fato]] = collections.defaultdict(list)
    for x in fatos:
        grupos[x["fonte"]].append(x)
        grupos[ato[x["id"]]].append(x)

    def parecidos(x: Fato) -> list[str]:
        """Ato cheio: a confusão é dentro dele. Ato pequeno: é com outro ato que tem a mesma forma."""
        i, minhas = x["id"], palavras[x["id"]]
        notas = ((len(minhas & palavras[y["id"]]) / len(minhas | palavras[y["id"]]), y["id"], y)
                 for y in grupos[ato[i] if i in cheio else x["fonte"]] if respostas[y["id"]] != respostas[i] and minhas & palavras[y["id"]])
        return [f"{next(iter(y['perguntas'].values()))} → {y['resposta']}" for _, _, y in heapq.nlargest(cfg["parecidos"], notas)]

    return [{**x, "nucleo": x["alvo"] in nucleo, "cheio": x["id"] in cheio, "fraco": round(fraqueza.get(x["id"], 0.0), 2),
             "parecidos": parecidos(x)} for x in escolhidos]


def mensagens(fato: Fato, alvo: dict[str, Any], cfg: dict[str, Any]) -> list[dict[str, str]]:
    campos = {"evidencia": fato["evidencia"], "resposta": fato["resposta"], "n": cfg["perguntas"],
              "usadas": "\n".join(f"- {p}" for p in fato["perguntas"].values()),
              "parecidos": "\n".join(f"- {p}" for p in fato["parecidos"]) or "- nenhum"}
    return [{"role": "system", "content": cfg["prompt"]["system"].replace("{n}", str(cfg["perguntas"]))},
            {"role": "user", "content": preencher(cfg["prompt"]["user"], alvo, **campos)}]


def filtrar(brutos: Iterable[dict[str, Any]], fatos: dict[str, Fato], alvos: dict[str, dict[str, Any]], cfg: dict[str, Any],
            filtros: dict[str, Any]) -> tuple[list[Fato], dict[str, Any]]:
    """Fica a pergunta que passa nas regras de fatos.py e não repete a redação que já existe nem outra nova."""
    aprovados, motivos, brutas = [], collections.Counter(), 0
    for b in brutos:
        fato = fatos[b["id"]]
        alvo = alvos[fato["alvo"]]
        try:
            novas = json.loads(b["saida"])["perguntas"]
        except (json.JSONDecodeError, KeyError, TypeError):
            motivos["sem_json"] += 1
            continue
        ficam: list[str] = []
        for p in novas:
            brutas += 1
            pergunta = ajeitar_pergunta(p, alvo)
            motivo = ("documento_com_outro_ano" if citacao(p, alvo) == "outro_ano" else None) or motivo_da_pergunta(
                pergunta, fato["resposta"], filtros)
            if not motivo and max(token_f1(pergunta, q) for q in (*fato["perguntas"].values(), *ficam)) > cfg["max_igual"]:
                motivo = "parecida_com_a_que_ja_existe"
            if motivo:
                motivos[motivo] += 1
            else:
                ficam.append(pergunta)
        if ficam:
            campos = {k: v for k, v in fato.items() if k not in ("parecidos", "nucleo", "cheio", "fraco", "f1_volta")}
            aprovados.append({**campos, "id": f"{fato['id']}~r", "perguntas": {f"n{i}": p for i, p in enumerate(ficam)}})
    return aprovados, {"brutas": brutas, "perguntas": sum(len(x["perguntas"]) for x in aprovados), "fatos": len(aprovados),
                       "rejeitadas": dict(motivos.most_common())}


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("etapa", choices=["escolher", "prompt", "rodar"])
    p.add_argument("--config", type=Path, default=Path("configs/reescrever.yaml"))
    p.add_argument("--limit", type=int, help="só os N primeiros fatos (teste pequeno, em pasta própria)")
    a = p.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    cf = yaml.safe_load(Path(cfg["fatos_config"]).read_text(encoding="utf-8"))
    pasta = Path(cfg["saida_dir"])
    lista = pasta / "fatos.jsonl"
    if a.etapa == "escolher":
        catalogo = {d["doc_id"]: d for d in ler_parcial(Path(cf["catalogo"]))}
        fatos = [x for f in cfg["fatos"] for x in ler_parcial(Path(f))]
        nucleo = no_nucleo((x for f in cfg["alvos"] for x in ler_parcial(Path(f))), catalogo, cf["conjuntos"]["nucleo"]["tipos"])
        escolhidos = escolher(fatos, fracos(ler_parcial(Path(cfg["memoria"]))), nucleo, catalogo, cfg)
        gravar_jsonl(lista, escolhidos)
        log.info("%d de %d fatos: %s", len(escolhidos), len(fatos), dict(collections.Counter(
            " ".join([x["fonte"], *(k for k in ("nucleo", "cheio", "fraco") if x[k])]) for x in escolhidos)))
        return 0
    fatos = list(ler_parcial(lista))[: a.limit]
    if a.limit:
        pasta = pasta / f"limit{a.limit}"
    usados = {x["alvo"] for x in fatos}
    alvos = {x["id"]: x for f in cfg["alvos"] for x in ler_parcial(Path(f)) if x["id"] in usados}
    if a.etapa == "prompt":
        for x in fatos:
            for m in mensagens(x, alvos[x["alvo"]], cfg):
                print(f"--- {m['role']} ---\n{m['content']}")
        return 0
    g = cfg["gerador"]
    esquema = _objeto(perguntas=_lista({"type": "string"}, cfg["perguntas"], cfg["perguntas"]))
    with abrir_servidor(cf, g) as servidor:
        def pedir(x: Fato) -> Any:
            return servidor.chat(mensagens(x, alvos[x["alvo"]], cfg), max_tokens=cfg["max_tokens"], seed=cf["seed"], esquema=esquema)

        rodar_em_lote(fatos, pasta / f"{g}_bruto.jsonl", lambda x: x["id"], pedir, servidor, "reescrever")
        novos, st = filtrar(ler_parcial(pasta / f"{g}_bruto.jsonl"), {x["id"]: x for x in fatos}, alvos, cfg, cf["filtros"])
        gravar_jsonl(pasta / f"{g}_filtrado.jsonl", novos)
        _gravar_stats(pasta / f"{g}_filtrado.stats.json", st)
        # A resposta não mudou e o juiz já a aprovou: valem os votos do fato original, e a GPU só faz a releitura.
        votos = {x["id"]: x["juiz"] for x in novos}
        gravar_jsonl(pasta / f"{g}_juiz.jsonl", [{"id": k["id"], "saida": json.dumps({"votos": [votos[i] for i, _, _ in k["itens"]]})}
                                                 for k in lotes_do_juiz(novos)])
        conferir(novos, alvos, pasta, g, servidor, cf)
    aprovados, st = aprovar(novos, pasta, g, cf)
    gravar_jsonl(pasta / f"{g}.jsonl", aprovados)
    _gravar_stats(pasta / f"{g}.stats.json", st)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
