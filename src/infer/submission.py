"""Leitura do test.csv e validação do submission.csv (regras da página de avaliação do Kaggle)."""

from __future__ import annotations

import csv
from pathlib import Path


def ler_test(caminho: Path) -> list[tuple[str, str]]:
    with caminho.open(newline="", encoding="utf-8-sig") as fh:
        linhas = [(r["id"], r["question"]) for r in csv.DictReader(fh)]
    if not linhas:
        raise ValueError(f"{caminho}: sem perguntas")
    ids = [i for i, _ in linhas]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{caminho}: IDs duplicados no próprio test.csv")
    return linhas


def escrever(caminho: Path, respostas: list[tuple[str, str]]) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, quoting=csv.QUOTE_MINIMAL)
        w.writerow(["id", "answer"])
        w.writerows(respostas)
    tmp.replace(caminho)


def validar(caminho: Path, ids_test: list[str]) -> tuple[list[str], list[str]]:
    """(erros que invalidam a submissão, avisos). Erros: colunas, IDs ausentes, duplicados ou desconhecidos."""
    erros, avisos = [], []
    with caminho.open(newline="", encoding="utf-8-sig") as fh:
        r = csv.DictReader(fh)
        if r.fieldnames != ["id", "answer"]:
            return [f"colunas {r.fieldnames}, esperado ['id', 'answer']"], []
        linhas = list(r)
    ids = [x["id"] for x in linhas]
    if dup := sorted({i for i in ids if ids.count(i) > 1}):
        erros.append(f"{len(dup)} IDs duplicados (ex.: {dup[0]})")
    if falta := sorted(set(ids_test) - set(ids)):
        erros.append(f"{len(falta)} IDs ausentes (ex.: {falta[0]})")
    if extra := sorted(set(ids) - set(ids_test)):
        erros.append(f"{len(extra)} IDs desconhecidos (ex.: {extra[0]})")
    if vazias := [x["id"] for x in linhas if not (x["answer"] or "").strip()]:
        avisos.append(f"{len(vazias)} respostas vazias (valem 0; ex.: {vazias[0]})")
    return erros, avisos
