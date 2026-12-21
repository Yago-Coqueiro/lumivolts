"""Compara modelos na mesma validação: a diferença de Token F1 é real ou sorte do sorteio de perguntas?

Uso (sem GPU):
  python -m src.eval.comparar --val data/processed/qa_val_vistos_prova.jsonl \
      --preds exp002=outputs/eval-oficial/<a>/preds.jsonl exp004=outputs/eval-oficial/<b>/preds.jsonl
  python -m src.eval.comparar --preds base=a.jsonl novo=b.jsonl --limit 50 --reamostras 1000    # teste pequeno
O primeiro preds é a referência e cada um dos outros é comparado com ele, pergunta a pergunta: bootstrap pareado,
que refaz a média milhares de vezes sorteando as perguntas com reposição. Com --val, o sorteio é por documento
(perguntas do mesmo documento acertam e erram juntas) e sai também uma linha por fonte.
Regra de decisão (docs/03-avaliacao.md): "ganha" só quando o intervalo de 95% inteiro fica acima de zero.
Com --out grava <out>.md e <out>.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any

from src.data.extract import ler_parcial
from src.eval.token_f1 import score

log = logging.getLogger("comparar")


def intervalo(grupos: list[list[float]], reamostras: int, seed: int) -> tuple[float, float]:
    """Intervalo de 95% da média das diferenças, sorteando grupos inteiros com reposição."""
    rng = random.Random(seed)
    somas = [(sum(g), len(g)) for g in grupos]
    medias = []
    for _ in range(reamostras):
        sorteio = rng.choices(somas, k=len(somas))
        medias.append(sum(s for s, _ in sorteio) / sum(n for _, n in sorteio))
    medias.sort()
    return medias[int(0.025 * reamostras)], medias[min(int(0.975 * reamostras), reamostras - 1)]


def veredito(baixo: float, alto: float) -> str:
    if baixo > 0:
        return "ganha"
    return "perde" if alto < 0 else "empate"


def comparar(
    a: dict[str, dict], b: dict[str, dict], ids: list[str], grupo_de: dict[str, str], reamostras: int, seed: int
) -> dict[str, Any]:
    """b contra a nas perguntas `ids`. O F1 é recalculado com o gabarito, pela métrica da competição."""
    dif, f1a, f1b = {}, 0.0, 0.0
    for i in ids:
        if a[i]["gold"] != b[i]["gold"]:
            raise ValueError(f"{i} tem gabaritos diferentes nos dois preds: não é a mesma validação")
        fa, fb = score(a[i]["pred"], a[i]["gold"]).f1, score(b[i]["pred"], b[i]["gold"]).f1
        f1a, f1b, dif[i] = f1a + fa, f1b + fb, fb - fa
    grupos: dict[str, list[float]] = {}
    for i, d in dif.items():
        grupos.setdefault(grupo_de.get(i, i), []).append(d)
    baixo, alto = intervalo(list(grupos.values()), reamostras, seed)
    n = len(ids)
    return {
        "n": n, "grupos": len(grupos), "f1_a": round(f1a / n, 4), "f1_b": round(f1b / n, 4),
        "dif": round(sum(dif.values()) / n, 4), "ic95": [round(baixo, 4), round(alto, 4)],
        "melhora": sum(d > 0 for d in dif.values()), "piora": sum(d < 0 for d in dif.values()),
        "veredito": veredito(baixo, alto),
    }


def em_markdown(linhas: list[dict[str, Any]]) -> str:
    md = ["| De → para | Perguntas | n | F1 antes | F1 depois | Diferença | Intervalo de 95% | Melhora / piora | Veredito |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for x in linhas:
        md.append(f"| {x['a']} → {x['b']} | {x['recorte']} | {x['n']} | {x['f1_a']:.4f} | {x['f1_b']:.4f} | "
                  f"{x['dif']:+.4f} | [{x['ic95'][0]:+.4f}, {x['ic95'][1]:+.4f}] | {x['melhora']} / {x['piora']} | "
                  f"{x['veredito']} |")
    return "\n".join(md) + "\n"


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--preds", nargs="+", required=True, help="nome=caminho do preds.jsonl; o primeiro é a referência")
    p.add_argument("--val", help="arquivo da validação: sorteia por documento e separa por fonte")
    p.add_argument("--out", help="prefixo de saída (.md e .json)")
    p.add_argument("--reamostras", type=int, default=10_000)
    p.add_argument("--limit", type=int, help="só as N primeiras perguntas em comum")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    preds: dict[str, dict[str, dict]] = {}
    for item in a.preds:
        nome, _, caminho = item.partition("=")
        if not caminho:
            p.error(f"--preds {item}: use nome=caminho")
        preds[nome] = {r["id"]: r for r in ler_parcial(Path(caminho))}
    if len(preds) < 2:
        p.error("são necessários dois preds com nomes diferentes")
    val = {r["id"]: r for r in ler_parcial(Path(a.val))} if a.val else {}
    grupo_de = {i: r["doc_id"] for i, r in val.items() if r.get("doc_id")}
    referencia, *outros = preds
    linhas = []
    for nome in outros:
        comuns = [i for i in preds[referencia] if i in preds[nome]][: a.limit]
        faltam = len(preds[referencia].keys() | preds[nome].keys()) - len(comuns)
        if not comuns:
            p.error(f"{referencia} e {nome} não têm perguntas em comum")
        if faltam:
            log.warning("%s e %s: %d perguntas fora da comparação", referencia, nome, faltam)
        recortes = {"todas": comuns}
        for i in comuns:
            if val.get(i, {}).get("fonte"):
                recortes.setdefault(val[i]["fonte"], []).append(i)
        for recorte, ids in recortes.items():
            r = comparar(preds[referencia], preds[nome], ids, grupo_de, a.reamostras, a.seed)
            linhas.append({"a": referencia, "b": nome, "recorte": recorte, **r})
            log.info("%s → %s (%s, n=%d): %+.4f, IC95 [%+.4f, %+.4f]: %s", referencia, nome, recorte, r["n"],
                     r["dif"], *r["ic95"], r["veredito"])
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".md").write_text(em_markdown(linhas), encoding="utf-8")
        out.with_suffix(".json").write_text(json.dumps(linhas, ensure_ascii=False, indent=1), encoding="utf-8")
        log.info("gravado %s.md e .json", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
