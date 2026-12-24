"""Quanto o modelo decorou, com uma leitura só por pergunta, sem gerar texto.

  python -m src.eval.memoria --config configs/eval_oficial.yaml --adapter outputs/exp-004/epoca-4 --val data/processed/qa_train_prova.jsonl
  python -m src.eval.memoria ... --snapshot outputs/mini --device cpu --limit 8      # teste em CPU

Se, lendo a pergunta e o começo da resposta certa, a escolha mais provável é sempre o próximo token certo, a geração
gulosa escreve exatamente essa resposta. Então `decorada` diz o mesmo que gerar e conferir se saiu igual, a uma fração
do custo: dá para medir todos os fatos do treino e saber quais o modelo precisa rever (src/data/montar.py, `rever`).
Grava <out_dir>/<rodada>.jsonl (perda e acerto de cada pergunta) e <rodada>.json (resumo por fonte).
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

from src.data.extract import gravar_atomico, gravar_jsonl
from src.eval.run import ler_val, nome_da_rodada
from src.infer.prompts import escolher
from src.train.sft import IGNORAR, juntar, tokenizar

log = logging.getLogger("memoria")


def medir(model: Any, lote: list[dict[str, list[int]]], pad_id: int, device: str) -> list[dict[str, Any]]:
    """Por exemplo: perda média da resposta, se todos os tokens dela seriam escolhidos e quantos são."""
    import torch

    x = {k: v.to(device) for k, v in juntar(lote, pad_id).items()}
    with torch.inference_mode():
        logits = model(input_ids=x["input_ids"], attention_mask=x["attention_mask"]).logits[:, :-1]
    alvo = x["labels"][:, 1:]
    onde = alvo != IGNORAR
    escolhas = logits[onde].float()
    perdas = torch.nn.functional.cross_entropy(escolhas, alvo[onde], reduction="none").tolist()
    certos = (escolhas.argmax(-1) == alvo[onde]).tolist()
    saida = [{"perda": 0.0, "decorada": True, "tokens": 0} for _ in lote]
    for i, perda, certo in zip(onde.nonzero()[:, 0].tolist(), perdas, certos, strict=True):
        saida[i]["perda"] += perda
        saida[i]["decorada"] &= certo
        saida[i]["tokens"] += 1
    return [{**r, "perda": round(r["perda"] / max(1, r["tokens"]), 4)} for r in saida]


def resumir(linhas: list[dict[str, Any]]) -> dict[str, Any]:
    def bloco(xs: list[dict[str, Any]]) -> dict[str, Any]:
        return {"n": len(xs), "decoradas": round(sum(x["decorada"] for x in xs) / len(xs), 4),
                "perda": round(sum(x["perda"] for x in xs) / len(xs), 4)}

    grupos = collections.defaultdict(list)
    for x in linhas:
        grupos[x.get("fonte", "?")].append(x)
    return {**bloco(linhas), "por_fonte": {k: bloco(v) for k, v in sorted(grupos.items())}}


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/eval_oficial.yaml")
    p.add_argument("--val", required=True, help="perguntas e respostas: um arquivo de treino ou de validação")
    p.add_argument("--adapter", help="pasta do adapter LoRA (sem: Lumi base)")
    p.add_argument("--lote", type=int, default=16)
    p.add_argument("--limit", type=int, help="só as N primeiras perguntas")
    p.add_argument("--snapshot", help="pasta local do modelo (padrão: cache do Hugging Face)")
    p.add_argument("--device", help="sobrepõe o device da config")
    p.add_argument("--out-dir", default="outputs/memoria")
    a = p.parse_args(argv)
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        os.environ.pop(k, None)

    import yaml

    from src.model.load import carregar

    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    icfg = yaml.safe_load(Path(cfg["infer_config"]).read_text(encoding="utf-8"))
    device = a.device or icfg["device"]
    perguntas = ler_val(Path(a.val))[: a.limit]
    if a.snapshot:
        snap = Path(a.snapshot)
    else:
        from huggingface_hub import snapshot_download

        snap = Path(snapshot_download(icfg["model"], revision=icfg["revision"], token=False,
                                      allow_patterns=["*.json", "*.safetensors", "*.jinja", "tokenizer*"]))
    model, tok, _ = carregar(snap, device=device, dtype=icfg["dtype"], chunk_size=64)
    if a.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, a.adapter).eval()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    exemplos, fora = tokenizar(tok, perguntas, escolher(icfg, cfg["prompt"]), icfg["stop_tokens"][0], 4096)
    if fora:
        raise RuntimeError(f"{fora} perguntas não cabem em 4.096 tokens")
    ordem = sorted(range(len(exemplos)), key=lambda i: len(exemplos[i]["input_ids"]))  # tamanhos parecidos no mesmo lote
    linhas: list[dict[str, Any]] = [{} for _ in exemplos]
    t0 = time.perf_counter()
    for k in range(0, len(ordem), a.lote):
        parte = ordem[k : k + a.lote]
        for i, r in zip(parte, medir(model, [exemplos[i] for i in parte], pad_id, device), strict=True):
            q = perguntas[i]
            linhas[i] = {"id": q["id"], **{c: q[c] for c in ("fato", "fonte") if c in q}, **r}
        if k // a.lote % 50 == 0:
            log.info("%d/%d", min(k + a.lote, len(ordem)), len(ordem))
    s = time.perf_counter() - t0
    rodada = nome_da_rodada(a.adapter, cfg["prompt"], a.limit, Path(a.val))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gravar_jsonl(out / f"{rodada}.jsonl", linhas)
    resumo = {**resumir(linhas), "adapter": a.adapter, "val": a.val, "perguntas_por_s": round(len(linhas) / s, 1)}
    gravar_atomico(out / f"{rodada}.json", json.dumps(resumo, ensure_ascii=False, indent=1) + "\n")
    log.info("%s: %s", rodada, json.dumps(resumo, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
