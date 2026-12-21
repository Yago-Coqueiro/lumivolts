"""Mensagens de chat a partir do prompt nomeado na config (o mesmo será usado no treino)."""

from __future__ import annotations

import re
from typing import Any

_SOBRAS = re.compile(r"</?think>|<\|im_(start|end)\|>")


def mensagens(prompt: dict[str, str], question: str) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": prompt["system"]}] if prompt.get("system") else []
    return msgs + [{"role": "user", "content": prompt["user"].format(question=question.strip())}]


def limpar(resposta: str) -> str:
    """Tira sobras de tags do template e espaços extras; o resto do texto fica como o modelo gerou."""
    return " ".join(_SOBRAS.sub(" ", resposta).split())


def escolher(cfg: dict[str, Any], nome: str) -> dict[str, str]:
    if nome not in cfg["prompts"]:
        raise KeyError(f"prompt {nome!r} não está em configs/infer.yaml (tem: {', '.join(cfg['prompts'])})")
    return cfg["prompts"][nome]
