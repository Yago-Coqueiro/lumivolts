"""Mede na nota o defeito de carga do código publicado do Lumi (trust_remote_code no transformers 5.5.0/5.8.1).

Usa a avaliação do time sem mudar nada nela; em `defeito`, aplica depois da carga a mesma conta que o defeito faz:
out_proj da Mamba dividido pela raiz do número de blocos e dt_bias sorteado de novo.
  python scripts/eval/diag_carga.py {normal|defeito} --config configs/eval_diag_carga.yaml --adapter <adapter> --limit 60
"""
import logging
import math
import sys

sys.path.insert(0, ".")
import torch

from src.eval.run import main
from src.model import load

modo = sys.argv.pop(1)
if modo not in ("normal", "defeito"):
    raise SystemExit("primeiro argumento: normal ou defeito")
carregar = load.carregar


def com_defeito(*a, **k):
    model, tok, info = carregar(*a, **k)
    c, n = model.config, {"out_proj": 0, "dt_bias": 0}
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for nome, p in model.named_parameters():
            if nome.endswith("mixer.out_proj.weight"):
                p.div_(math.sqrt(c.num_hidden_layers))
                n["out_proj"] += 1
            elif nome.endswith("mixer.dt_bias"):
                lo, hi = math.log(c.time_step_min), math.log(c.time_step_max)
                dt = torch.exp(torch.rand(p.shape, generator=g) * (hi - lo) + lo).clamp(min=c.time_step_floor)
                p.copy_(dt + torch.log(-torch.expm1(-dt)))
                n["dt_bias"] += 1
    if set(n.values()) != {21}:
        raise RuntimeError(f"esperava 21 out_proj e 21 dt_bias, mudei {n}")
    logging.getLogger("diag").info("defeito aplicado: %s", n)
    return model, tok, {**info, "defeito": n}


if modo == "defeito":
    load.carregar = com_defeito
sys.exit(main())
