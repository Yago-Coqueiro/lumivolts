"""Pré-teste do MVP 7.6: o reforço e a destilação têm de onde tirar? (~15 min de GPU para 300 perguntas)

Para cada pergunta com outras palavras de um fato que está no treino, mede três respostas do mesmo modelo:
- a gulosa, no perfil oficial (é a que a prova vê);
- N sorteadas (temperatura 1, sem top-k): se a melhor delas passa a gulosa, o reforço tem o que puxar para cima;
- a gulosa com o trecho do documento antes da pergunta: se passa a sem trecho, o professor da destilação sabe mais.
Não decide modelo nenhum (quem decide é o Kaggle, ADR-0009): só diz se vale gastar as horas de GPU.

  python scripts/eval/folga.py --config configs/folga.yaml --adapter outputs/exp-005/epoca-4 --limit 5
  python scripts/eval/folga.py --config configs/folga.yaml --snapshot outputs/mini --device cpu --limit 3   # teste em CPU
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, ".")

from src.data.extract import gravar_atomico, ler_parcial
from src.eval.token_f1 import token_f1
from src.infer.prompts import escolher, limpar, mensagens

log = logging.getLogger("folga")


def com_trecho(modelo: str, par: dict[str, Any]) -> list[dict[str, str]]:
    """O prompt do professor: só uma mensagem do usuário, como no perfil oficial, com o trecho antes da pergunta."""
    return [{"role": "user", "content": modelo.format(nome=par.get("nome", ""), trecho=par["trecho"],
                                                      question=par["pergunta"].strip())}]


def resumo(linhas: list[dict[str, Any]], minimo: float) -> dict[str, Any]:
    n = len(linhas)
    media = {k: round(sum(r[k] for r in linhas) / n, 4) for k in ("f1_gulosa", "f1_amostras_media", "f1_melhor", "f1_trecho")}
    folga_rl = round(media["f1_melhor"] - media["f1_gulosa"], 4)
    folga_dest = round(media["f1_trecho"] - media["f1_gulosa"], 4)
    return {"n": n, **media, "folga_reforco": folga_rl, "folga_destilacao": folga_dest, "minimo": minimo,
            "reforco_vale": folga_rl >= minimo, "destilacao_vale": folga_dest >= minimo,
            # perguntas que a gulosa erra (F1 < 0,5) e alguma sorteada acerta (F1 ≥ 0,8): o que o reforço pode virar
            "viraveis": sum(r["f1_gulosa"] < 0.5 and r["f1_melhor"] >= 0.8 for r in linhas),
            "cortadas": sum(not r["parou"] for r in linhas)}


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=Path("configs/folga.yaml"))
    p.add_argument("--adapter", help="pasta do adapter LoRA (sem: Lumi base)")
    p.add_argument("--limit", type=int, help="só as N primeiras perguntas")
    p.add_argument("--snapshot", help="pasta local do modelo (padrão: cache do Hugging Face)")
    p.add_argument("--device", help="sobrepõe o device (cpu para teste)")
    a = p.parse_args(argv)
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        os.environ.pop(k, None)

    import torch
    import yaml

    from src.infer.predict import amostrar, gerar, ids_de_parada
    from src.model.load import carregar

    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    icfg = yaml.safe_load(Path(cfg["infer_config"]).read_text(encoding="utf-8"))
    prompt = escolher(icfg, cfg["prompt"])
    device = a.device or icfg["device"]
    torch.manual_seed(cfg["seed"])
    pares = list(ler_parcial(Path(cfg["dados"])))[: a.limit or None]
    nome = (Path(a.adapter).parent.name + "-" + Path(a.adapter).name) if a.adapter else "base"
    out = Path(cfg["out_dir"]) / (nome + (f"_limit{a.limit}" if a.limit else ""))
    out.mkdir(parents=True, exist_ok=True)
    parcial = out / "preds.parcial.jsonl"
    feitas = {r["id"]: r for r in ler_parcial(parcial)} if parcial.exists() else {}

    if a.snapshot:
        snap = Path(a.snapshot)
    else:
        from huggingface_hub import snapshot_download
        snap = Path(snapshot_download(icfg["model"], revision=icfg["revision"], token=False,
                                      allow_patterns=["*.json", "*.safetensors", "*.jinja", "tokenizer*"]))
    from src.model.expandir import do_adapter
    model, tok, info = carregar(snap, device=device, dtype=icfg["dtype"], expansao=do_adapter(a.adapter))
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter).eval()
    stop_ids = ids_de_parada(tok, icfg["stop_tokens"])

    linhas = []
    with parcial.open("a", encoding="utf-8") as fp:
        for i, par in enumerate(pares, 1):
            r = feitas.get(par["id"])
            if r is None:
                t = time.perf_counter()
                gulosa, n_tok, parou = gerar(model, tok, mensagens(prompt, par["pergunta"]), icfg["max_new_tokens"],
                                             stop_ids, device)
                _, ids = amostrar(model, tok, mensagens(prompt, par["pergunta"]), cfg["amostras"], cfg["temperatura"],
                                  cfg["max_tokens_amostra"], stop_ids, device)
                sorteadas = [limpar(tok.decode(x, skip_special_tokens=True)) for x in ids]
                trecho, _, _ = gerar(model, tok, com_trecho(cfg["prompt_trecho"], par), icfg["max_new_tokens"],
                                     stop_ids, device)
                f1s = [round(token_f1(s, par["resposta"]), 4) for s in sorteadas]
                r = {"id": par["id"], "fonte": par["fonte"], "pergunta": par["pergunta"], "gold": par["resposta"],
                     "gulosa": limpar(gulosa), "f1_gulosa": round(token_f1(limpar(gulosa), par["resposta"]), 4),
                     "tokens": n_tok, "parou": parou, "amostras": sorteadas, "f1_amostras": f1s,
                     "f1_amostras_media": round(sum(f1s) / len(f1s), 4), "f1_melhor": max(f1s),
                     "com_trecho": limpar(trecho), "f1_trecho": round(token_f1(limpar(trecho), par["resposta"]), 4),
                     "s": round(time.perf_counter() - t, 2)}
                fp.write(json.dumps(r, ensure_ascii=False) + "\n")
                fp.flush()
                log.info("%d/%d gulosa %.2f · melhor de %d %.2f · com trecho %.2f", i, len(pares), r["f1_gulosa"],
                         len(f1s), r["f1_melhor"], r["f1_trecho"])
            linhas.append(r)
    m = {**resumo(linhas, cfg["folga_minima"]), "adapter": a.adapter, "dados": cfg["dados"], "amostras": cfg["amostras"],
         "temperatura": cfg["temperatura"], "parcial": bool(a.limit), "carga": info}
    gravar_atomico(out / "preds.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in linhas))
    gravar_atomico(out / "metrics.json", json.dumps(m, ensure_ascii=False, indent=1) + "\n")
    log.info("gulosa %.4f · melhor de %d %.4f (folga do reforço %+.4f) · com trecho %.4f (folga da destilação %+.4f) → %s",
             m["f1_gulosa"], cfg["amostras"], m["f1_melhor"], m["folga_reforco"], m["f1_trecho"], m["folga_destilacao"], out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
