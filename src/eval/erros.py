"""Erros por tipo (MVP 6, Etapa A): Token F1 da validação quebrado por tipo de gabarito, tipo de erro e fonte.

Uso (sem GPU; na VM, onde estão os preds):
  python -m src.eval.erros --preds base=outputs/eval/base_curto/preds.jsonl \
      exp001=outputs/eval/exp-001_curto/preds.jsonl --out reports/eval/erros --exemplos 20
  python -m src.eval.erros --preds exp001=... --limit 50          # teste pequeno
Grava <out>.md (tabela + exemplos de erro do último preds) e <out>.json. O F1 é recalculado com o gabarito
da qa_val, pelo mesmo src.eval.token_f1 da avaliação.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from src.data.extract import ler_parcial
from src.eval.token_f1 import normalize, score

log = logging.getLogger("erros")

TIPOS = ("data", "norma", "lista", "valor", "nome", "texto")
ERROS = ("certo", "longo", "curto", "parcial", "errado", "vazio")
F1_CERTO = 0.8  # a partir daqui a resposta conta como certa; abaixo, o tipo de erro diz o que faltou ou sobrou

_MESES = (
    "janeiro|fevereiro|março|marco|abril|maio|junho|julho|agosto|setembro|outubro|novembro|dezembro"
)
_DATA = re.compile(rf"\b\d{{1,2}}º?\s*(de\s+)?({_MESES})\b|\b\d{{1,2}}º?/\d{{1,2}}/\d{{2,4}}\b", re.IGNORECASE)
_NORMA = re.compile(
    r"\b(REN|REH|Resolução|Despacho|Portaria|Lei|Decreto|NBR|PRODIST|Submódulo|Módulo)\b|\bND[-\s.]?\d", re.IGNORECASE
)


def tipo_do_gabarito(gold: str) -> str:
    """Tipo pela forma do gabarito, na ordem em que o tipo mais específico ganha."""
    palavras = gold.split()
    if _DATA.search(gold):
        return "data"
    if _NORMA.search(gold) and len(palavras) <= 10:
        return "norma"
    if gold.count(", ") >= 2 or ";" in gold:
        return "lista"
    if re.search(r"\d", gold) and len(palavras) <= 6:
        return "valor"
    letras = re.sub(r"[^A-Za-zÀ-ÿ]", "", gold)
    if len(palavras) <= 4 or (letras and letras.isupper()):
        return "nome"
    return "texto"


def classificar_erro(pred: str, gold: str) -> str:
    if not normalize(pred):
        return "vazio"
    s = score(pred, gold)
    if s.f1 >= F1_CERTO:
        return "certo"
    if s.f1 == 0:
        return "errado"
    if s.recall >= F1_CERTO:
        return "longo"  # tem o gabarito, mas sobra texto
    if s.precision >= F1_CERTO:
        return "curto"  # o que disse está certo, mas falta parte
    return "parcial"


def tabela(preds: dict[str, dict[str, dict]], val: dict[str, dict]) -> list[dict[str, Any]]:
    """Uma linha por grupo (geral, cada tipo, cada fonte): n, F1 médio de cada preds e contagem de erros."""
    grupos: dict[tuple[str, str], list[str]] = {("geral", "todas"): list(val)}
    for i, r in val.items():
        grupos.setdefault(("tipo", tipo_do_gabarito(r["resposta"])), []).append(i)
        grupos.setdefault(("fonte", r.get("fonte", "?")), []).append(i)
    ordem = {("geral", "todas"): 0} | {("tipo", t): 1 + k for k, t in enumerate(TIPOS)}
    linhas = []
    for (por, grupo), ids in sorted(grupos.items(), key=lambda kv: (ordem.get(kv[0], 99), kv[0])):
        linha: dict[str, Any] = {"por": por, "grupo": grupo, "n": len(ids), "erros": {}}
        for nome, ps in preds.items():
            f1s = [score(ps[i]["pred"], val[i]["resposta"]).f1 for i in ids]
            linha[nome] = round(sum(f1s) / len(f1s), 4)
            linha["erros"][nome] = dict(Counter(classificar_erro(ps[i]["pred"], val[i]["resposta"]) for i in ids))
        linhas.append(linha)
    return linhas


def exemplos(preds: dict[str, dict[str, dict]], val: dict[str, dict], n: int, seed: int) -> list[dict]:
    """n erros sorteados do último preds (o experimento em análise), com a resposta de cada preds ao lado."""
    ultimo = list(preds)[-1]
    erros = [i for i in val if classificar_erro(preds[ultimo][i]["pred"], val[i]["resposta"]) != "certo"]
    sorteio = random.Random(seed).sample(erros, min(n, len(erros)))
    return [
        {
            "id": i,
            "fonte": val[i].get("fonte", "?"),
            "tipo": tipo_do_gabarito(val[i]["resposta"]),
            "erro": classificar_erro(preds[ultimo][i]["pred"], val[i]["resposta"]),
            "pergunta": val[i]["pergunta"],
            "gold": val[i]["resposta"],
            **{nome: ps[i]["pred"] for nome, ps in preds.items()},
        }
        for i in sorteio
    ]


def em_markdown(linhas: list[dict], exs: list[dict], nomes: list[str]) -> str:
    ultimo = nomes[-1]
    cab = ["Por", "Grupo", "n", *[f"F1 {n}" for n in nomes], *[f"{e} ({ultimo})" for e in ERROS]]
    md = ["| " + " | ".join(cab) + " |", "|" + " --- |" * len(cab)]
    for x in linhas:
        cont = x["erros"][ultimo]
        pct = [f"{100 * cont.get(e, 0) / x['n']:.0f}%" for e in ERROS]
        md.append(f"| {x['por']} | {x['grupo']} | {x['n']} | " + " | ".join(
            [f"{x[n]:.3f}" for n in nomes] + pct) + " |")
    md += ["", f"## Exemplos de erro ({ultimo}, sorteio com seed fixa)", ""]
    for e in exs:
        md.append(f"- `{e['id']}` {e['fonte']} · {e['tipo']} · **{e['erro']}**: {e['pergunta']}")
        md.append(f"  - gabarito: {e['gold']}")
        md += [f"  - {n}: {e[n]}" for n in nomes]
    return "\n".join(md) + "\n"


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/eval.yaml", help="de onde vem a qa_val quando falta --val")
    p.add_argument("--val", help="sobrepõe a qa_val da config")
    p.add_argument("--preds", nargs="+", required=True, help="nome=caminho do preds.jsonl, na ordem da tabela")
    p.add_argument("--out", default="reports/eval/erros", help="prefixo de saída (.md e .json)")
    p.add_argument("--limit", type=int, help="só os N primeiros pares da qa_val")
    p.add_argument("--exemplos", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)

    if a.val:
        val_path = Path(a.val)
    else:
        import yaml

        val_path = Path(yaml.safe_load(Path(a.config).read_text())["val"])
    val_lista = [json.loads(x) for x in val_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    val_lista = val_lista[: a.limit] if a.limit else val_lista
    preds: dict[str, dict[str, dict]] = {}
    for item in a.preds:
        nome, _, caminho = item.partition("=")
        if not caminho:
            p.error(f"--preds {item}: use nome=caminho")
        preds[nome] = {r["id"]: r for r in ler_parcial(Path(caminho))}
    val = {r["id"]: r for r in val_lista if all(r["id"] in ps for ps in preds.values())}
    if len(val) < len(val_lista):
        log.warning("%d pares da qa_val sem resposta em algum preds: ficam de fora", len(val_lista) - len(val))
    if not val:
        p.error("nenhum par da qa_val tem resposta em todos os preds")

    linhas = tabela(preds, val)
    exs = exemplos(preds, val, a.exemplos, a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text(em_markdown(linhas, exs, list(preds)), encoding="utf-8")
    out.with_suffix(".json").write_text(
        json.dumps({"n": len(val), "val": str(val_path), "linhas": linhas, "exemplos": exs},
                   ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    for x in linhas:
        log.info("%s %s n=%d %s", x["por"], x["grupo"], x["n"], " ".join(f"{n}={x[n]:.3f}" for n in preds))
    log.info("gravado %s.md e .json", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
