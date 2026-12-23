"""Por que cada pergunta da validação foi errada: o fato não estava no treino, estava e foi esquecido, ou foi trocado.

  python -m src.data.cobertura --config configs/cobertura.yaml [--limit 20]                   # só a cobertura, antes de treinar
  python -m src.data.cobertura --config configs/cobertura.yaml --preds outputs/.../preds.jsonl --out reports/eval/cobertura-exp005

nota ≈ C × M + (1 − C) × chute: C é a fração das perguntas cujo fato foi treinado. `src.eval.memoria` mede M; aqui se mede
C e se separa o F1 das cobertas e das não cobertas. Sem GPU: compara a validação com o arquivo de treino, por regras.
- coberta: há no treino, para o mesmo ato, um par com resposta parecida (números e meses iguais) e com as palavras da
  pergunta na pergunta ou na evidência da validação;
- trocada: coberta, mas a resposta do modelo é a de um fato parecido de outro ato do mesmo tipo ("documento irmão").
Os limites estão na config e ainda não foram calibrados: o par do treino que decidiu cada caso sai em <out>.jsonl, para
conferir à mão. Grava também <out>.json, com o resumo por fonte e por tipo de documento e a média com os pesos da prova
pública.
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

from src.data.catalogo import MESES
from src.data.contaminacao import Comparador
from src.data.extract import gravar_atomico, gravar_jsonl, ler_parcial
from src.data.make_qa import recall, tokens
from src.eval.erros import F1_CERTO
from src.eval.token_f1 import token_f1

log = logging.getLogger("cobertura")
CLASSES = ("certa", "trocada", "esquecida", "não coberta")
VAZIAS = set(tokens("""a à as às o os ao aos e é ou um uma de do da dos das em no na nos nas por pelo pela pelos pelas para com que qual quais
quem quando quanto quantos onde como se são foi ser deve devem segundo conforme acordo"""))
_MESES = set(tokens(" ".join(MESES)))
Indice = dict[str, dict[str, list[dict[str, Any]]]]  # ato → resposta → pares do treino


def conteudo(pergunta: str, doc: dict[str, Any]) -> str:
    """As palavras da pergunta que dizem o que ela pede: sem as palavras vazias e sem o nome do documento."""
    nome = set(tokens(" ".join([doc["nome"], *doc["apelidos"]])))
    return " ".join(t for t in tokens(pergunta) if t not in VAZIAS and t not in nome)


def exatos(resposta: str) -> set[str]:
    """Números e meses. "13 de novembro de 2026" e "6 de outubro de 2026" têm Token F1 de 0,6 e são fatos diferentes."""
    return {t for t in tokens(resposta) if t in _MESES or any(c.isdigit() for c in t)}


def indexar(treino: Iterable[dict[str, Any]], catalogo: dict[str, dict[str, Any]]) -> Indice:
    """Por ato, e não por documento: a pergunta cita o ato, e o fato pode ter vindo do resumo ou de um anexo dele."""
    indice: Indice = collections.defaultdict(lambda: collections.defaultdict(list))
    for p in treino:
        indice[catalogo[p["doc_id"]]["ato"]][p["resposta"]].append(p)
    return indice


def achar(q: dict[str, Any], resposta: str, min_f1: float, por_resposta: dict[str, list[dict[str, Any]]],
          catalogo: dict[str, dict[str, Any]], min_recall: float) -> tuple[dict[str, Any] | None, bool]:
    """O par do treino mais próximo da pergunta `q` com essa resposta, e se ele passa nos dois limites."""
    texto = f"{q['pergunta']} {q.get('evidencia', '')}"
    melhor, chave = None, (False, -1.0)
    for r, pares in por_resposta.items():
        f1 = token_f1(r, resposta)
        if f1 < min_f1 or not exatos(resposta) <= exatos(r):
            continue
        for p in pares:
            comum = recall(conteudo(p["pergunta"], catalogo[p["doc_id"]]), texto)
            if (nova := (comum >= min_recall, f1 * comum)) > chave:
                melhor, chave = p, nova
    return melhor, chave[0]


def classificar(q: dict[str, Any], pred: str | None, indice: Indice, catalogo: dict[str, dict[str, Any]], cfg: dict[str, Any]
                ) -> dict[str, Any]:
    """Uma linha por pergunta. Sem `pred`, só diz se está coberta."""
    doc, minimo = catalogo[q["doc_id"]], cfg["min_recall_pergunta"]
    ato, tipo = doc["ato"], catalogo[doc["ato"]]["tipo"]
    par, coberta = achar(q, q["resposta"], cfg["min_f1_resposta"], indice.get(ato, {}), catalogo, minimo)
    linha = {"id": q["id"], "fonte": q["fonte"], "tipo": tipo, "coberta": coberta, "pergunta": q["pergunta"], "resposta": q["resposta"]}
    if pred is not None:
        f1 = token_f1(pred, q["resposta"])
        classe = "certa" if f1 >= F1_CERTO else "esquecida" if coberta else "não coberta"
        if classe == "esquecida":
            for outro, por_resposta in indice.items():
                if outro != ato and catalogo[outro]["tipo"] == tipo:
                    irmao, igual = achar(q, pred, F1_CERTO, por_resposta, catalogo, minimo)
                    if igual:
                        par, classe = irmao, "trocada"
                        break
        linha |= {"classe": classe, "f1": round(f1, 4), "pred": pred}
    return {**linha, "treino": {k: par[k] for k in ("doc_id", "pergunta", "resposta")} if par else None}


def media(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def bloco(linhas: list[dict[str, Any]]) -> dict[str, Any]:
    b: dict[str, Any] = {"n": len(linhas), "cobertura": media([float(x["coberta"]) for x in linhas])}
    if "f1" in linhas[0]:
        classes = collections.Counter(x["classe"] for x in linhas)
        b |= {"f1": media([x["f1"] for x in linhas]), "f1_cobertas": media([x["f1"] for x in linhas if x["coberta"]]),
              "f1_nao_cobertas": media([x["f1"] for x in linhas if not x["coberta"]]), "classes": {c: classes[c] for c in CLASSES}}
    return b


def resumir(linhas: list[dict[str, Any]], pesos: dict[str, float]) -> dict[str, Any]:
    """`ampla`: todas as perguntas valem igual. `como_a_publica`: cada tipo de documento pesa o que pesa nas 40 públicas."""
    grupos: dict[str, dict[str, list[dict[str, Any]]]] = {c: collections.defaultdict(list) for c in ("fonte", "tipo")}
    for x in linhas:
        for campo, g in grupos.items():
            g[x[campo]].append(x)
    por = {f"por_{campo}": {k: bloco(v) for k, v in sorted(g.items())} for campo, g in grupos.items()}
    tipos = {t: b for t, b in por["por_tipo"].items() if t in pesos}
    total = sum(pesos[t] for t in tipos)
    publica = {m: round(sum(pesos[t] * b[m] for t, b in tipos.items()) / total, 4)
               for m in ("cobertura", "f1") if tipos and m in next(iter(tipos.values()))}
    return {"ampla": bloco(linhas), "como_a_publica": {**publica, "tipos_sem_pergunta": sorted(set(pesos) - set(tipos))}, **por}


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=Path("configs/cobertura.yaml"))
    p.add_argument("--preds", type=Path, help="preds.jsonl da validação; sem ele, sai só a cobertura")
    p.add_argument("--val", type=Path, help="sobrepõe a validação da config")
    p.add_argument("--treino", type=Path, help="sobrepõe o treino da config")
    p.add_argument("--out", type=Path, help="prefixo de saída (.json e .jsonl); sobrepõe o da config")
    p.add_argument("--limit", type=int, help="só as N primeiras perguntas da validação")
    a = p.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    catalogo = {d["doc_id"]: d for d in ler_parcial(Path(cfg["catalogo"]))}
    treino = list(ler_parcial(a.treino or Path(cfg["treino"])))
    val = list(ler_parcial(a.val or Path(cfg["val"])))[: a.limit]
    preds = {r["id"]: r["pred"] for r in ler_parcial(a.preds)} if a.preds else None
    if preds is not None and (faltam := [q["id"] for q in val if q["id"] not in preds]):
        log.warning("%d perguntas da validação sem resposta em %s: ficam de fora", len(faltam), a.preds)
        val = [q for q in val if q["id"] in preds]
    if not val:
        p.error("nenhuma pergunta da validação para medir")

    indice = indexar(treino, catalogo)
    linhas = [classificar(q, preds[q["id"]] if preds else None, indice, catalogo, cfg) for q in val]
    gemeas = Comparador((t["pergunta"] for t in treino), (t["doc_id"] for t in treino))
    resumo = resumir(linhas, cfg["pesos_publica"])
    resumo["gemeas_no_treino"] = sum(gemeas.maior_f1(q["pergunta"], q["doc_id"]) >= cfg["limite_gemea"] for q in val)
    if resumo["gemeas_no_treino"]:
        log.warning("%d perguntas da validação têm uma quase igual no treino: a nota nelas está inflada", resumo["gemeas_no_treino"])
    out = a.out or Path(cfg["out"])
    gravar_jsonl(out.with_suffix(".jsonl"), linhas)
    gravar_atomico(out.with_suffix(".json"), json.dumps(resumo, ensure_ascii=False, indent=1) + "\n")
    for nome in ("ampla", "como_a_publica"):
        log.info("%s: %s", nome, json.dumps(resumo[nome], ensure_ascii=False))
    log.info("gravado %s.json e .jsonl", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
