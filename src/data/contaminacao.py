"""Tira do treino perguntas quase iguais às da prova pública ou às de uma validação (docs/03-avaliacao.md).

O treino é feito só dos documentos, mas um gerador pode escrever por acaso a mesma pergunta que a prova. Treinar nela
inflaria a nota no Kaggle e na validação sem o modelo ter ficado melhor. A comparação é por palavras (Token F1 entre
as duas perguntas), sem olhar resposta nenhuma.
"""

from __future__ import annotations

import collections
from collections.abc import Iterable
from typing import Any

from src.eval.token_f1 import normalize


class Comparador:
    """Índice por palavra, para comparar milhares de perguntas com as de referência em segundos."""

    def __init__(self, referencias: Iterable[str]) -> None:
        self.refs = [collections.Counter(normalize(r)) for r in referencias]
        self.tamanhos = [sum(r.values()) for r in self.refs]
        self.donos: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
        for i, r in enumerate(self.refs):
            for palavra, n in r.items():
                self.donos[palavra].append((i, n))

    def maior_f1(self, pergunta: str) -> float:
        p = collections.Counter(normalize(pergunta))
        comuns: collections.Counter[int] = collections.Counter()
        for palavra, n in p.items():
            for i, m in self.donos.get(palavra, ()):
                comuns[i] += min(n, m)
        total = sum(p.values())
        return max((2 * c / (total + self.tamanhos[i]) for i, c in comuns.items()), default=0.0)


def tirar_parecidas(pares: list[dict[str, Any]], referencias: Iterable[str], limite: float) -> tuple[list[dict[str, Any]], int]:
    """Os pares cuja pergunta tem Token F1 < limite contra todas as referências, e quantos saíram."""
    comparador = Comparador(referencias)
    mantidos = [p for p in pares if comparador.maior_f1(p["pergunta"]) < limite]
    return mantidos, len(pares) - len(mantidos)
