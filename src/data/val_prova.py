"""val_prova: perguntas no estilo da prova escritas pelo gerador que NÃO escreve o treino (MVP 6.5 Etapa B, ADR-0006).

  python -m src.data.val_prova --config configs/val_prova.yaml [--limit 20]     # sem GPU

Lê os fatos aprovados do conjunto `val` (gerados e conferidos na VM por `scripts/qa/fatos_vm.sh`), sorteia `por_fonte`
fatos de cada fonte, uma pergunta por fato, e grava no formato que `src.eval.run` lê. Grava também uma folha de
conferência à mão por pessoa, sem repetir par entre as folhas. Depois de conferida, a val_prova fica congelada: o sha256
que este script mostra vai para docs/03-avaliacao.md, e `src.data.montar` tira do treino as perguntas quase iguais.

O que a conferência reprovar vai para `excluir` na config e sai do arquivo; o sorteio e as folhas não mudam com isso, e
uma folha que já existe não é reescrita (ela pode ter as marcas de quem conferiu).
"""

from __future__ import annotations

import argparse
import hashlib
import json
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


def primeira_pergunta(texto: str) -> str:
    """Com `redacoes: 1`, o Qwen escreveu as três redações numa string só ("P1? P2? P3?"): fica a primeira.

    A prova faz uma pergunta por vez, e o filtro de gêmeas do `montar` compara pergunta com pergunta."""
    corte = texto.find("?")
    return texto[: corte + 1] if 0 <= corte < len(texto.rstrip()) - 1 else texto


def linha(fato: dict[str, Any]) -> dict[str, Any]:
    """Uma pergunta por fato (a primeira que sobrou da conferência), no formato das outras validações."""
    pergunta = primeira_pergunta(next(iter(fato["perguntas"].values())))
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
          f"{len(pares)} pares sorteados da `val_prova` (sorteio `{sha[:16]}`). Para cada um, leia o trecho e marque:",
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
    excluir = set(cfg.get("excluir") or [])
    if fora := excluir - {x["id"] for x in linhas}:
        log.warning("%d ids de excluir não estão no sorteio: %s", len(fora), sorted(fora)[:5])
    val = [x for x in linhas if x["id"] not in excluir]
    saida = Path(cfg["saida"])
    gravar_jsonl(saida, val)
    sha = hashlib.sha256(saida.read_bytes()).hexdigest()
    sorteio = hashlib.sha256("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in linhas).encode()).hexdigest()
    conf = cfg["conferencia"]
    for pessoa, pares in folhas(linhas, conf["pessoas"], conf["por_pessoa"], rng).items():  # do sorteio inteiro
        arquivo = Path(conf["pasta"]) / f"conferir_{pessoa}.md"
        if arquivo.exists():
            log.info("%s já existe: não reescrevo", arquivo)
            continue
        gravar_atomico(arquivo, folha_md(pessoa, pares, alvos, sorteio))
    por_fonte = {f: sum(x["fonte"] == f for x in val) for f in FONTES}
    log.info("%d perguntas de %d fatos aprovados (%s; %d excluídas na conferência) em %s · sha256 %s", len(val), len(fatos),
             por_fonte, len(linhas) - len(val), saida, sha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
