"""Soma adapters LoRA sem aproximação: alvo + Σ c · (mais − menos) (MVP 7.7, transplante do reforço).

O reforço mexe nos pesos numa direção quase ortogonal à do SFT (PaST, ACL 2026). Então o que o reforço do EXP-010 mudou,
EXP-010 − EXP-005, pode ser somado a outro modelo de SFT sem treinar de novo. Com c > 1 e alvo = o ponto de partida, a
soma estica o reforço além de onde ele parou (ExPO, ICML 2024).

Cada LoRA vale ΔW = s·B·A, com s = lora_alpha / r. Empilhar os A nas linhas e pôr os B lado a lado dá exatamente a soma
dos ΔW: o posto cresce (16 + 16 + 16 = 48), e a escala e o coeficiente de cada parte vão para dentro do B. O adapter sai
com lora_alpha = r, ou seja, escala 1 no peft. Módulo que falta numa parte entra com zeros.

Se o alvo tem blocos novos (`expansao.json`, EXP-012), as camadas dos adapters de 42 blocos são renumeradas para as
posições do modelo expandido; os blocos novos (`modules_to_save`) e o `expansao.json` vêm do alvo.

Uso (sem GPU; os adapters são lidos do disco):
  python -m src.model.somar --alvo outputs/exp-012/epoca-4 --delta outputs/exp-010 outputs/exp-005/epoca-4 1 --out outputs/exp-015-transplante
  python -m src.model.somar --alvo outputs/exp-005/epoca-4 --delta outputs/exp-010 outputs/exp-005/epoca-4 1.5 --out outputs/exp-015
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import shutil
from pathlib import Path
from typing import Any

from src.model.expandir import arquivo_do_adapter, do_adapter

log = logging.getLogger("somar")

PESOS = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
_LORA = re.compile(r"^(?P<mod>.+)\.lora_(?P<ab>[AB])\.weight$")
_CAMADA = re.compile(r"(?<![\w])layers\.(\d+)\.")


def escala(cfg: dict[str, Any]) -> float:
    """s do peft: lora_alpha / r (ou / √r com rslora). Posto ou alpha por módulo não são aceitos."""
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        raise ValueError("adapter com rank_pattern ou alpha_pattern: a soma exata não trata posto por módulo")
    r = cfg["r"]
    return cfg["lora_alpha"] / (math.sqrt(r) if cfg.get("use_rslora") else r)


def nova_camada(i: int, depois_de: list[int]) -> int:
    """Camada do Lumi de 42 blocos → camada do modelo expandido: cada bloco novo entra logo depois de `depois_de`."""
    return i + sum(d < i for d in depois_de)


def renumerar(chave: str, depois_de: list[int] | None) -> str:
    return _CAMADA.sub(lambda m: f"layers.{nova_camada(int(m.group(1)), depois_de)}.", chave) if depois_de else chave


def modulos(tensores: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """{módulo: {"A": tensor, "B": tensor}} dos pesos do LoRA; o resto (modules_to_save) fica de fora."""
    out: dict[str, dict[str, Any]] = {}
    for k, v in tensores.items():
        if m := _LORA.match(k):
            out.setdefault(m["mod"], {})[m["ab"]] = v
    return out


def somar(alvo: tuple[dict, dict], deltas: list[tuple[tuple[dict, dict], tuple[dict, dict], float, list[int] | None]],
          ) -> tuple[dict[str, Any], dict[str, Any]]:
    """(config, tensores) do adapter alvo + Σ c·(mais − menos). Cada adapter é (config, tensores do safetensors); o
    4º item de cada delta são as posições dos blocos novos do alvo quando o delta é de 42 blocos (None: sem renumerar)."""
    import torch

    partes = [(alvo, 1.0, None)]  # (adapter, coeficiente, posições para renumerar)
    for mais, menos, c, depois_de in deltas:
        partes += [(mais, c, depois_de), (menos, -c, depois_de)]
    mods = [({renumerar(k, dd): v for k, v in modulos(t).items()}, c * escala(cfg), cfg["r"]) for (cfg, t), c, dd in partes]
    nomes = sorted(set().union(*(m for m, _, _ in mods)))
    faltam = sorted(set().union(*(m for m, _, _ in mods[1:])) - set(mods[0][0]))
    if faltam:
        raise ValueError(f"módulos que o alvo não tem (o peft não carregaria): {faltam[:3]}")
    r_total = sum(r for _, _, r in mods)
    novos: dict[str, Any] = {}
    for nome in nomes:
        ref = mods[0][0][nome]
        n_out, n_in = ref["B"].shape[0], ref["A"].shape[1]
        As, Bs = [], []
        for m, s, r in mods:
            if nome in m:
                As.append(m[nome]["A"].float())
                Bs.append(m[nome]["B"].float() * s)
            else:
                As.append(torch.zeros(r, n_in))
                Bs.append(torch.zeros(n_out, r))
        novos[f"{nome}.lora_A.weight"] = torch.cat(As, dim=0).contiguous()
        novos[f"{nome}.lora_B.weight"] = torch.cat(Bs, dim=1).contiguous()
    cfg_alvo, t_alvo = alvo
    novos.update({k: v for k, v in t_alvo.items() if not _LORA.match(k)})  # blocos novos inteiros (EXP-012)
    cfg = {**cfg_alvo, "r": r_total, "lora_alpha": r_total, "use_rslora": False, "inference_mode": True}
    return cfg, novos


def ler(pasta: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    from safetensors.torch import load_file
    pasta = Path(pasta)
    return json.loads((pasta / CONFIG).read_text(encoding="utf-8")), load_file(str(pasta / PESOS))


def _sha(pasta: str | Path) -> str:
    return hashlib.sha256((Path(pasta) / PESOS).read_bytes()).hexdigest()[:16]


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--alvo", required=True, help="pasta do adapter que recebe a soma")
    p.add_argument("--delta", nargs=3, action="append", required=True, metavar=("MAIS", "MENOS", "COEF"),
                   help="soma COEF × (MAIS − MENOS); pode repetir")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    from safetensors.torch import save_file

    exp_alvo = do_adapter(a.alvo)
    deltas = []
    for mais, menos, c in a.delta:
        exps = {do_adapter(mais) and tuple(do_adapter(mais)), do_adapter(menos) and tuple(do_adapter(menos))}
        if len(exps) > 1 or (exps != {None} and exps != {tuple(exp_alvo or ())}):
            raise ValueError(f"{mais} e {menos} precisam ter os mesmos blocos que o alvo, ou nenhum bloco novo")
        # delta de 42 blocos somado a alvo expandido: renumera; delta já expandido como o alvo: não
        deltas.append((ler(mais), ler(menos), float(c), exp_alvo if exps == {None} else None))
    cfg, tensores = somar(ler(a.alvo), deltas)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensores, str(out / PESOS), metadata={"format": "pt"})
    (out / CONFIG).write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if exp_alvo:
        shutil.copy(arquivo_do_adapter(a.alvo), out / "expansao.json")
    resumo = {"alvo": a.alvo, "sha_alvo": _sha(a.alvo), "posto": cfg["r"], "depois_de": exp_alvo,
              "deltas": [{"mais": m, "sha_mais": _sha(m), "menos": n, "sha_menos": _sha(n), "coef": float(c)} for m, n, c in a.delta]}
    (out / "somar.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    log.info("adapter em %s: posto %d, %d tensores, %s", out, cfg["r"], len(tensores), json.dumps(resumo, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
