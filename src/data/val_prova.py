"""val_prova: perguntas no estilo da prova escritas pelo gerador que NÃO escreve o treino (MVP 6.5 Etapa B, ADR-0006).

  python -m src.data.val_prova --config configs/val_prova.yaml [--limit 20]     # sem GPU

Lê os fatos aprovados do conjunto `val` (gerados e conferidos na VM por `scripts/qa/fatos_vm.sh`), sorteia `por_fonte`
fatos de cada fonte, uma pergunta por fato, e grava no formato que `src.eval.run` lê. Grava também uma folha de
conferência à mão por pessoa, sem repetir par entre as folhas. Depois de conferida, a val_prova fica congelada: o sha256
que este script mostra vai para docs/03-avaliacao.md, e `src.data.montar` tira do treino as perguntas quase iguais.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import random
from pathlib import Path
from typing import Any

import yaml

from src.data.extract import gravar_atomico, gravar_jsonl, ler_parcial

log = logging.getLogger("val_prova")
FONTES = ("aneel", "cemig")


def escolher(fatos: list[dict[str, Any]], por_fonte: int, rng: random.Random) -> list[dict[str, Any]]:
    """`por_fonte` fatos sorteados de cada fonte (todos, se houver menos), em ordem de id."""
    escolhidos = []
    for fonte in FONTES:
        da_fonte = sorted((x for x in fatos if x["fonte"] == fonte), key=lambda x: x["id"])
        escolhidos += rng.sample(da_fonte, min(por_fonte, len(da_fonte)))
    return sorted(escolhidos, key=lambda x: x["id"])


def linha(fato: dict[str, Any]) -> dict[str, Any]:
    """Uma pergunta por fato (a primeira que sobrou da conferência), no formato das outras validações."""
    pergunta = next(iter(fato["perguntas"].values()))
    return {"id": fato["id"], "pergunta": pergunta, "resposta": fato["resposta"], "doc_id": fato["doc_id"],
            "chunk_id": fato["alvo"], "fonte": fato["fonte"], "fato": fato["id"], "tipo": fato["tipo"],
            "evidencia": fato["evidencia"]}


def folhas(linhas: list[dict[str, Any]], pessoas: list[str], por_pessoa: int, rng: random.Random
           ) -> dict[str, list[dict[str, Any]]]:
    """Pares para cada pessoa conferir, metade de cada fonte, sem repetir par entre as pessoas."""
    resto = {f: rng.sample([x for x in linhas if x["fonte"] == f], sum(x["fonte"] == f for x in linhas)) for f in FONTES}
    saida = {}
    for pessoa in pessoas:
        pares = []
        for k, fonte in enumerate(FONTES):
            n = por_pessoa // 2 + (por_pessoa % 2 if k == 0 else 0)
            pares += [resto[fonte].pop() for _ in range(min(n, len(resto[fonte])))]
        saida[pessoa] = sorted(pares, key=lambda x: x["id"])
    return saida


def folha_md(pessoa: str, pares: list[dict[str, Any]], alvos: dict[str, dict[str, Any]], sha: str) -> str:
    md = [f"# Conferência da val_prova: {pessoa}", "",
          f"{len(pares)} pares sorteados da `val_prova` (sha256 `{sha[:16]}`). Para cada um, leia o trecho e marque:",
          "", "- **certo**: a resposta está no trecho e responde à pergunta;",
          "- **ambíguo**: a pergunta, sem o trecho, admite outra resposta (falta dizer de qual item, tabela ou caso);",
          "- **errado**: a resposta não bate com o trecho.", "",
          "Troque `[ ]` por `[x]` e, se não for certo, escreva o motivo. Devolva o arquivo no PR ou no grupo.", ""]
    for k, x in enumerate(pares, 1):
        alvo = alvos.get(x["chunk_id"], {})
        md += [f"## {k}. {alvo.get('nome', x['doc_id'])}", "", f"**Pergunta:** {x['pergunta']}", "",
               f"**Resposta:** {x['resposta']}", "", f"**Evidência:** {x['evidencia']}", "",
               "<details><summary>Trecho</summary>", "", "```", alvo.get("texto", "(trecho não encontrado)"), "```", "",
               "</details>", "", "- [ ] certo  - [ ] ambíguo  - [ ] errado  · motivo: ", ""]
    return "\n".join(md)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/val_prova.yaml")
    p.add_argument("--limit", type=int, help="lê só os N primeiros fatos (teste)")
    a = p.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    fatos = list(ler_parcial(Path(cfg["fatos"])))[: a.limit]
    alvos = {x["id"]: x for x in ler_parcial(Path(cfg["alvos"]))}
    rng = random.Random(cfg["seed"])
    linhas = [linha(x) for x in escolher(fatos, cfg["por_fonte"], rng)]
    saida = Path(cfg["saida"])
    gravar_jsonl(saida, linhas)
    sha = hashlib.sha256(saida.read_bytes()).hexdigest()
    conf = cfg["conferencia"]
    for pessoa, pares in folhas(linhas, conf["pessoas"], conf["por_pessoa"], rng).items():
        gravar_atomico(Path(conf["pasta"]) / f"conferir_{pessoa}.md", folha_md(pessoa, pares, alvos, sha))
    por_fonte = {f: sum(x["fonte"] == f for x in linhas) for f in FONTES}
    log.info("%d perguntas de %d fatos aprovados (%s) em %s · sha256 %s", len(linhas), len(fatos), por_fonte, saida, sha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
