"""Token F1 como o Kaggle da competição descreve (docs/03-avaliacao.md).

Normaliza maiúsculas e acentos, usa pontuação como separador (fica só [a-z0-9]+), conta cada token repetido
até o menor número de ocorrências entre resposta e gabarito; resposta ou gabarito sem tokens vale 0.
A nota é a média do F1 por pergunta.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

_TOKEN = re.compile(r"[a-z0-9]+")


def normalize(text: str | None) -> list[str]:
    text = unicodedata.normalize("NFKD", (text or "").lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return _TOKEN.findall(text)


@dataclass(frozen=True)
class Score:
    f1: float
    precision: float
    recall: float


def score(pred: str | None, gold: str | None) -> Score:
    p, g = normalize(pred), normalize(gold)
    common = sum((Counter(p) & Counter(g)).values()) if p and g else 0
    if common == 0:
        return Score(0.0, 0.0, 0.0)
    precision, recall = common / len(p), common / len(g)
    return Score(2 * precision * recall / (precision + recall), precision, recall)


def token_f1(pred: str | None, gold: str | None) -> float:
    return score(pred, gold).f1


def mean_scores(preds: list[str], golds: list[str]) -> dict[str, float]:
    """Média por pergunta de F1, precisão, revocação e tamanho da resposta (protocolo de 03-avaliacao.md)."""
    if len(preds) != len(golds):
        raise ValueError(f"{len(preds)} respostas para {len(golds)} gabaritos")
    if not preds:
        raise ValueError("nada para avaliar")
    s = [score(p, g) for p, g in zip(preds, golds)]
    n = len(s)
    return {"token_f1": sum(x.f1 for x in s) / n, "precision": sum(x.precision for x in s) / n,
            "recall": sum(x.recall for x in s) / n, "tokens_resposta": sum(len(normalize(p)) for p in preds) / n,
            "n": n}
