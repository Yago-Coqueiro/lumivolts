"""Textos de leitura: os documentos em passagens curtas, com o nome do documento na frente (EXP-006).

  python -m src.data.leitura --config configs/leitura.yaml
  python -m src.data.leitura --config configs/leitura.yaml --limit 3      # mostra 3 passagens, não grava

As perguntas cobrem só os fatos que o gerador escolheu; aqui o modelo lê o resto dos documentos prioritários. Cada item
tem `cabecalho` (nome do documento e seção) e `texto`. No treino (src/train/sft.py) ele entra como texto corrido, sem o
formato de conversa, e a perda conta só no `texto`: o modelo aprende o conteúdo a partir do nome, sem aprender a responder
comprido. Ler e responder no mesmo treino é o que funciona na literatura (docs/02-dados.md, "Leitura").
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import random
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

from src.data.chunk import blocos, eh_tabela, secao_de
from src.data.extract import gravar_atomico, gravar_jsonl, ler_parcial
from src.data.fatos import PONTILHADO
from src.eval.token_f1 import normalize

log = logging.getLogger("leitura")
MARCADOR = re.compile(r"^#{1,6}\s*|\*\*|^\|\s*", re.MULTILINE)  # marcas do Markdown que a extração deixou
ARTIGO = re.compile(r"Art\.\s*\d+\S*")
ARTIGO_COLADO = re.compile(r"[ \t]+(?=Art\.\s*\d+\s*[º°o]?\.?\s+[A-ZÀ-Ý])")  # artigo novo no meio do parágrafo ("... Art. 2º Declarar")
NUMERO = re.compile(r"\d+(?:\.\d+)+")


def legivel(texto: str, cfg: dict[str, Any]) -> bool:
    """Prosa de verdade: tamanho mínimo, quase tudo letra e nada de assinatura eletrônica."""
    letras = sum(c.isalpha() or c.isspace() for c in texto)
    return (len(texto) >= cfg["min_chars"] and letras / len(texto) >= cfg["min_letras"]
            and not any(x in texto for x in cfg["pular_se_contem"]))


def secao_nova(bloco: str, limpo: str, atual: str | None) -> str | None:
    """A seção a partir deste bloco: o título dele, "Art. N" ou, se o parágrafo numerado já é de outro item, nenhuma."""
    if m := ARTIGO.match(limpo):
        return m.group()
    if titulo := secao_de(bloco):
        return titulo
    m, da_secao = NUMERO.match(limpo), NUMERO.match(atual or "")
    if m and da_secao and not m.group().startswith(da_secao.group()):
        return None
    return atual


def passagens(texto: str, cfg: dict[str, Any]) -> Iterator[tuple[str | None, str]]:
    """(seção, passagem): parágrafos seguidos da mesma seção, até max_chars. Tabela, sumário e revisões ficam de fora."""
    secao: str | None = None
    atual: list[str] = []

    def fechar() -> Iterator[tuple[str | None, str]]:
        pular = secao and any(x in secao.lower() for x in cfg["pular_secao"])
        if atual and not pular and legivel(junto := "\n".join(atual), cfg):
            yield secao, junto
        atual.clear()

    for b in blocos(ARTIGO_COLADO.sub("\n\n", texto), cfg["max_chars"]):
        limpo = MARCADOR.sub("", b).strip()
        if eh_tabela(b) or PONTILHADO.search(b) or sum(c.isalpha() for c in limpo) < 4:  # o último é número de página
            continue
        nova = secao_nova(b, limpo, secao)
        if nova != secao or sum(map(len, atual)) + len(limpo) > cfg["max_chars"]:
            yield from fechar()
        if nova != secao:
            secao = nova
            if limpo == nova:  # o parágrafo é só o título, que já vai no cabeçalho
                continue
        atual.append(limpo)
    yield from fechar()


def nomes(doc: dict[str, Any], n: int, rng: random.Random) -> list[str]:
    """O nome usado na prova e, nas cópias seguintes, apelidos sorteados."""
    apelidos = [x for x in doc["apelidos"] if x != doc["nome"]]
    return [doc["nome"], *rng.sample(apelidos, min(n - 1, len(apelidos)))]


def itens(docs: Iterator[dict[str, Any]], catalogo: dict[str, dict[str, Any]], cfg: dict[str, Any],
          rng: random.Random) -> Iterator[dict[str, Any]]:
    for d in docs:
        doc = catalogo[d["id"]]
        if doc["prioridade"] not in cfg["prioridades"]:
            continue
        vistas: set[str] = set()  # cabeçalho e rodapé de página se repetem no mesmo documento
        for i, (secao, texto) in enumerate(passagens(d["texto"], cfg)):
            chave = " ".join(normalize(texto))
            if chave in vistas:
                continue
            vistas.add(chave)
            for k, nome in enumerate(nomes(doc, cfg["copias"][doc["fonte"]], rng)):
                yield {"id": f"{d['id']}@{i}~{k}", "cabecalho": f"{nome} — {secao}\n" if secao else f"{nome}\n", "texto": texto,
                       "doc_id": d["id"], "fonte": doc["fonte"], "prioridade": doc["prioridade"], "origem": "leitura"}


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=Path("configs/leitura.yaml"))
    p.add_argument("--limit", type=int, help="mostra N passagens e não grava")
    a = p.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    rng = random.Random(cfg["seed"])
    catalogo = {d["doc_id"]: d for d in ler_parcial(Path(cfg["catalogo"]))}
    lista = list(itens(ler_parcial(Path(cfg["docs"])), catalogo, cfg, rng))
    rng.shuffle(lista)
    if a.limit:
        for x in lista[: a.limit]:
            log.info("%s%s\n", x["cabecalho"], x["texto"])
        return 0
    saida = Path(cfg["saida"])
    gravar_jsonl(saida, lista)
    chars = collections.Counter()
    for x in lista:
        chars[x["fonte"]] += len(x["texto"])
    st = {"itens": len(lista), "documentos": len({x["doc_id"] for x in lista}),
          "por_fonte": dict(collections.Counter(x["fonte"] for x in lista)), "caracteres_por_fonte": dict(chars)}
    gravar_atomico(saida.with_suffix(".stats.json"), json.dumps(st, ensure_ascii=False, indent=2) + "\n")
    log.info("%s: %s", saida, json.dumps(st, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
