"""Validação local: roda o Lumi (base ou com adapter LoRA) na qa_val e calcula Token F1, precisão, revocação e tamanho.

Uso:
  python -m src.eval.run --config configs/eval.yaml --limit 5
  python -m src.eval.run --config configs/eval.yaml --adapter outputs/exp-001
  python -m src.eval.run --config configs/eval.yaml --snapshot outputs/mini --device cpu --limit 4   # teste em CPU
Mesma geração do src.infer.predict (greedy, thinking desligado, parada em <|im_end|>). Retoma pelo arquivo
parcial: uma queda não perde as respostas já geradas. Nenhum token é lido; na VM rode com HF_HUB_OFFLINE=1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from src.data.extract import ler_parcial
from src.eval.token_f1 import mean_scores, score
from src.infer.prompts import escolher, limpar, mensagens

log = logging.getLogger("eval")


def ler_val(caminho: Path) -> list[dict[str, str]]:
    linhas = [
        json.loads(x)
        for x in caminho.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    for i, r in enumerate(linhas, 1):
        faltam = {"id", "pergunta", "resposta"} - set(r)
        if faltam:
            raise ValueError(f"{caminho}:{i} sem {', '.join(sorted(faltam))}")
    return linhas


def nome_da_rodada(
    adapter: str | None, prompt: str, limit: int | None, val: Path | None = None
) -> str:
    """Pasta da rodada. Um adapter epoca-N ou checkpoint-N leva o nome do experimento na frente (senão o
    epoca-1 de um treino apagaria o de outro); uma validação fora da config leva o nome do arquivo."""
    p = Path(adapter) if adapter else None
    if p is None:
        base = "base"
    elif re.fullmatch(r"(epoca|checkpoint)-\d+", p.name):
        base = f"{p.parent.name}-{p.name}"
    else:
        base = p.name
    extra = f"_{val.stem}" if val else ""
    return f"{base}_{prompt}{extra}" + ("_limit" if limit else "")


def resumir(linhas: list[dict[str, Any]], extras: dict[str, Any]) -> dict[str, Any]:
    """Médias por pergunta (protocolo de 03-avaliacao.md) + o que mais ajuda a ler o resultado."""
    m = mean_scores([r["pred"] for r in linhas], [r["gold"] for r in linhas])
    m["vazias"] = sum(not r["pred"].strip() for r in linhas)
    m["cortadas_no_limite"] = sum(not r["parou"] for r in linhas)
    return {
        **{k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()},
        **extras,
    }


def por_fonte(
    linhas: list[dict[str, Any]], val: list[dict[str, str]]
) -> dict[str, dict[str, float]]:
    """Token F1 de cada fonte (ANEEL e CEMIG têm dificuldades bem diferentes); vazio se a validação não diz a fonte."""
    fonte = {q["id"]: q["fonte"] for q in val if q.get("fonte")}
    grupos: dict[str, list[float]] = {}
    for r in linhas:
        if r["id"] in fonte:
            grupos.setdefault(fonte[r["id"]], []).append(r["f1"])
    return {
        k: {"n": len(v), "token_f1": round(sum(v) / len(v), 4)}
        for k, v in sorted(grupos.items())
    }


def sha256(caminho: Path) -> str:
    return hashlib.sha256(caminho.read_bytes()).hexdigest()[:16]


def assinatura_da_rodada(
    adapter: str | None, val_path: Path, prompt: dict, icfg: dict
) -> dict:
    """O que define as respostas: retomar só faz sentido se tudo isso for igual ao da rodada parcial."""
    pesos = Path(adapter) / "adapter_model.safetensors" if adapter else None
    return {
        "adapter_sha256": sha256(pesos) if pesos and pesos.exists() else None,
        "val_sha256": sha256(val_path),
        "prompt": prompt,
        "max_new_tokens": icfg["max_new_tokens"],
        "revision": icfg["revision"],
        "stop_tokens": icfg["stop_tokens"],
    }


def checar_retomada(out: Path, assinatura: dict) -> None:
    """Grava a assinatura numa rodada nova; numa retomada, recusa se a rodada parcial for outra."""
    arq = out / "assinatura.json"
    if (out / "preds.parcial.jsonl").exists() and arq.exists():
        antiga = json.loads(arq.read_text(encoding="utf-8"))
        if antiga != assinatura:
            difere = sorted(k for k in assinatura if antiga.get(k) != assinatura[k])
            raise SystemExit(
                f"{out} tem respostas de outra rodada ({', '.join(difere)} mudou): use outro "
                "--out-dir ou apague a pasta; retomar daria a nota antiga"
            )
    elif (out / "preds.parcial.jsonl").exists():
        raise SystemExit(
            f"{out} tem respostas sem assinatura de outra rodada: use outro --out-dir"
        )
    arq.write_text(
        json.dumps(assinatura, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/eval.yaml")
    p.add_argument("--adapter", help="pasta do adapter LoRA (sem: Lumi base)")
    p.add_argument("--prompt", help="sobrepõe o prompt da config")
    p.add_argument(
        "--limit", type=int, help="só as N primeiras perguntas (teste pequeno)"
    )
    p.add_argument(
        "--snapshot", help="pasta local do modelo (padrão: cache do Hugging Face)"
    )
    p.add_argument("--device", help="sobrepõe o device da config (cpu para teste)")
    p.add_argument("--val", help="sobrepõe o arquivo de validação da config")
    p.add_argument("--out-dir", help="sobrepõe out_dir da config")
    a = p.parse_args(argv)
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        os.environ.pop(k, None)

    import torch
    import yaml

    from src.infer.predict import gerar, ids_de_parada
    from src.model.load import carregar

    cfg = yaml.safe_load(Path(a.config).read_text())
    icfg = yaml.safe_load(Path(cfg["infer_config"]).read_text())
    nome_prompt = a.prompt or cfg["prompt"]
    prompt = escolher(icfg, nome_prompt)
    device = a.device or icfg["device"]
    torch.manual_seed(icfg["seed"])
    val_path = Path(a.val or cfg["val"])
    val = ler_val(val_path)
    alvo = val[: a.limit] if a.limit else val
    out = Path(a.out_dir or cfg["out_dir"]) / nome_da_rodada(
        a.adapter, nome_prompt, a.limit, val_path if val_path != Path(cfg["val"]) else None
    )
    out.mkdir(parents=True, exist_ok=True)
    parcial = out / "preds.parcial.jsonl"
    checar_retomada(out, assinatura_da_rodada(a.adapter, val_path, prompt, icfg))
    feitas = {}
    if parcial.exists():
        feitas = {r["id"]: r for r in ler_parcial(parcial)}
        log.info("retomando: %d perguntas já em %s", len(feitas), parcial)

    if a.snapshot:
        snap = Path(a.snapshot)
    else:
        from huggingface_hub import snapshot_download

        snap = Path(
            snapshot_download(
                icfg["model"],
                revision=icfg["revision"],
                token=False,
                allow_patterns=["*.json", "*.safetensors", "*.jinja", "tokenizer*"],
            )
        )
    t0 = time.perf_counter()
    from src.model.expandir import do_adapter

    model, tok, info = carregar(snap, device=device, dtype=icfg["dtype"], expansao=do_adapter(a.adapter))
    if a.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, a.adapter).eval()
    carga_s = time.perf_counter() - t0
    stop_ids = ids_de_parada(tok, icfg["stop_tokens"])

    linhas = []
    with parcial.open("a", encoding="utf-8") as fp:
        for i, q in enumerate(alvo, 1):
            r = feitas.get(q["id"])
            if r is None:
                t = time.perf_counter()
                txt, n, parou = gerar(
                    model,
                    tok,
                    mensagens(prompt, q["pergunta"]),
                    icfg["max_new_tokens"],
                    stop_ids,
                    device,
                )
                pred = limpar(txt)
                s = score(pred, q["resposta"])
                r = {
                    "id": q["id"],
                    "pergunta": q["pergunta"],
                    "gold": q["resposta"],
                    "pred": pred,
                    "f1": round(s.f1, 4),
                    "precision": round(s.precision, 4),
                    "recall": round(s.recall, 4),
                    "tokens": n,
                    "parou": parou,
                    "s": round(time.perf_counter() - t, 2),
                }
                fp.write(json.dumps(r, ensure_ascii=False) + "\n")
                fp.flush()
                log.info(
                    "%d/%d F1 %.2f (%d tokens%s): %s",
                    i,
                    len(alvo),
                    r["f1"],
                    n,
                    "" if parou else ", cortada",
                    pred[:100],
                )
            linhas.append(r)

    (out / "preds.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in linhas),
        encoding="utf-8",
    )
    m = resumir(
        linhas,
        {
            "por_fonte": por_fonte(linhas, alvo),
            "prompt": nome_prompt,
            "adapter": a.adapter,
            "val": str(val_path),
            "val_sha256": sha256(val_path),
            "parcial": bool(a.limit),
            "max_new_tokens": icfg["max_new_tokens"],
            "revision": icfg["revision"],
            "carga_s": round(carga_s, 1),
            "s_por_pergunta": round(sum(r["s"] for r in linhas) / len(linhas), 2),
            "carga": info,
        },
    )
    (out / "metrics.json").write_text(
        json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    log.info(
        "Token F1 %.4f · precisão %.4f · revocação %.4f · %.1f tokens/resposta (n=%d) → %s",
        m["token_f1"],
        m["precision"],
        m["recall"],
        m["tokens_resposta"],
        m["n"],
        out,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
