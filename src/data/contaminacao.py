"""Tira do treino perguntas quase iguais às da prova pública ou às de uma validação (docs/03-avaliacao.md).

O treino é feito só dos documentos, mas um gerador pode escrever por acaso a mesma pergunta que a prova. Treinar nela
inflaria a nota no Kaggle e na validação sem o modelo ter ficado melhor. A comparação é por palavras (Token F1 entre
as duas perguntas), sem olhar resposta nenhuma.

Quando a referência diz de que documento é cada pergunta (as validações dizem; o test.csv não), dá para comparar só
com as do mesmo documento: "qual é o objeto da TS nº 40/2026?" fica no treino mesmo que a validação pergunte o mesmo
da TS nº 37/2026, porque o molde igual não entrega fato nenhum. Sem documento, vale a comparação com todas.
"""

from __future__ import annotations

import collections
from collections.abc import Iterable
from typing import Any

from src.eval.token_f1 import normalize


class Comparador:
    """Índice por palavra, para comparar milhares de perguntas com as de referência em segundos."""

    def __init__(self, referencias: Iterable[str], docs: Iterable[str | None] | None = None) -> None:
        self.refs = [collections.Counter(normalize(r)) for r in referencias]
        self.docs = list(docs) if docs is not None else [None] * len(self.refs)
        self.tamanhos = [sum(r.values()) for r in self.refs]
        self.donos: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
        for i, r in enumerate(self.refs):
            for palavra, n in r.items():
                self.donos[palavra].append((i, n))

    def maior_f1(self, pergunta: str, doc_id: str | None = None) -> float:
        """O maior Token F1 contra as referências; com doc_id, só contra as do mesmo documento ou sem documento."""
        p = collections.Counter(normalize(pergunta))
        comuns: collections.Counter[int] = collections.Counter()
        for palavra, n in p.items():
            for i, m in self.donos.get(palavra, ()):
                comuns[i] += min(n, m)
        total = sum(p.values())
        return max((2 * c / (total + self.tamanhos[i]) for i, c in comuns.items()
                    if doc_id is None or self.docs[i] is None or self.docs[i] == doc_id), default=0.0)


def tirar_parecidas(pares: list[dict[str, Any]], referencias: Iterable[str], limite: float,
                    docs: Iterable[str | None] | None = None) -> tuple[list[dict[str, Any]], int]:
    """Os pares cuja pergunta tem Token F1 < limite contra todas as referências, e quantos saíram.

    Com docs (o documento de cada referência, na mesma ordem), cada par só é comparado com as referências do seu doc_id.
    """
    comparador = Comparador(referencias, docs)
    por_doc = docs is not None
    mantidos = [p for p in pares if comparador.maior_f1(p["pergunta"], p.get("doc_id") if por_doc else None) < limite]
    return mantidos, len(pares) - len(mantidos)
