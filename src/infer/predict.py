"""Gera o submission.csv: Lumi carregado por pread, greedy, thinking desligado, parada em <|im_end|>.

Uso:
  python -m src.infer.predict --config configs/infer.yaml --prompt curto --limit 3
  python -m src.infer.predict --config configs/infer.yaml --prompt curto --out submissions/baseline_curto.csv
  python -m src.infer.predict --config configs/infer.yaml --prompt curto --adapter outputs/exp-001   # → submissions/exp-001_curto.csv
Com --limit o CSV é parcial (não valida IDs ausentes). Sem --snapshot, usa o cache do Hugging Face (o
token nunca é lido aqui; na VM rode com HF_HUB_OFFLINE=1).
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

from src.data.extract import ler_parcial
from src.eval.run import assinatura_da_rodada
from src.infer.prompts import escolher, limpar, mensagens
from src.infer.submission import escrever, ler_test, validar

log = logging.getLogger("predict")


def checar_parcial(parcial: Path, assinatura: dict) -> None:
    """Grava a assinatura ao lado do parcial; recusa retomar respostas de outro adapter, prompt ou geração.

    Sem isso, rodar de novo depois de retreinar no mesmo output_dir devolveria o CSV do adapter antigo.
    """
    arq = parcial.with_name(parcial.name.replace(".parcial.jsonl", ".assinatura.json"))
    if parcial.exists():
        antiga = json.loads(arq.read_text(encoding="utf-8")) if arq.exists() else None
        if antiga != assinatura:
            difere = "sem assinatura" if antiga is None else ", ".join(
                sorted(k for k in assinatura if antiga.get(k) != assinatura[k])) + " mudou"
            raise SystemExit(f"{parcial} tem respostas de outra rodada ({difere}): apague o parcial ou use outro --out")
    arq.parent.mkdir(parents=True, exist_ok=True)
    arq.write_text(json.dumps(assinatura, ensure_ascii=False, indent=1), encoding="utf-8")


def gerar(model: Any, tok: Any, msgs: list[dict[str, str]], max_new_tokens: int, stop_ids: list[int],
          device: str) -> tuple[str, int, bool]:
    """(texto, tokens gerados, parou sozinho)."""
    import torch
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True,
                                  enable_thinking=False)
    enc = {k: v.to(device) for k, v in enc.items() if k != "token_type_ids"}
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=stop_ids,
                             pad_token_id=stop_ids[0])
    novos = out[0, enc["input_ids"].shape[1]:]
    parou = bool(novos.numel()) and int(novos[-1]) in stop_ids
    return tok.decode(novos, skip_special_tokens=True), int(novos.numel()), parou


def gerar_lote(model: Any, tok: Any, lista: list[list[dict[str, str]]], max_new_tokens: int,
               stop_ids: list[int], device: str) -> list[tuple[str, int, bool]]:
    """Como `gerar`, para várias conversas de uma vez (padding à esquerda). Greedy em lote pode diferir de
    `gerar` em poucos tokens por causa do arredondamento em bf16; o resto é igual."""
    import torch
    textos = [tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False, enable_thinking=False)
              for m in lista]
    if tok.pad_token is None:  # só para montar o lote; a máscara de atenção ignora o pad
        tok.pad_token = tok.convert_ids_to_tokens(stop_ids[0])
    lado = tok.padding_side
    tok.padding_side = "left"
    try:
        enc = tok(textos, return_tensors="pt", padding=True, add_special_tokens=False)
    finally:
        tok.padding_side = lado
    enc = {k: v.to(device) for k, v in enc.items() if k != "token_type_ids"}
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=stop_ids,
                             pad_token_id=stop_ids[0])
    novos = out[:, enc["input_ids"].shape[1]:].tolist()
    saida = []
    for linha in novos:
        fim = next((i for i, t in enumerate(linha) if t in stop_ids), None)
        corte = linha if fim is None else linha[: fim + 1]  # o resto é pad de quem acabou antes
        saida.append((tok.decode(corte, skip_special_tokens=True), len(corte), fim is not None))
    return saida


def amostrar(model: Any, tok: Any, msgs: list[dict[str, str]], n: int, temperatura: float, max_new_tokens: int,
             stop_ids: list[int], device: str) -> tuple[list[int], list[list[int]]]:
    """(ids do prompt, n respostas sorteadas em ids, cada uma até o primeiro token de parada, inclusive).

    As n cópias do prompt têm o mesmo tamanho, então não há padding à esquerda (que a Mamba trata pior que a atenção).
    Sem top-k e sem top-p: o sorteio é da distribuição inteira do modelo, como o reforço precisa."""
    import torch
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True,
                                  enable_thinking=False)
    enc = {k: v.to(device) for k, v in enc.items() if k != "token_type_ids"}
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperatura, top_k=0,
                             top_p=1.0, num_return_sequences=n, eos_token_id=stop_ids, pad_token_id=stop_ids[0])
    prompt = enc["input_ids"][0].tolist()
    respostas = []
    for linha in out[:, len(prompt):].tolist():
        fim = next((i for i, t in enumerate(linha) if t in stop_ids), None)
        respostas.append(linha if fim is None else linha[: fim + 1])  # depois do fim só há pad
    return prompt, respostas


def ids_de_parada(tok: Any, nomes: list[str]) -> list[int]:
    ids = []
    for n in nomes:
        i = tok.convert_tokens_to_ids(n)
        if i is None or i == tok.unk_token_id:
            raise ValueError(f"token de parada {n!r} não existe no tokenizer")
        ids.append(int(i))
    return ids


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/infer.yaml")
    p.add_argument("--prompt", required=True, help="nome do prompt em configs/infer.yaml")
    p.add_argument("--out", help="CSV de saída (padrão: <out_dir>/baseline_<prompt>.csv ou <adapter>_<prompt>.csv)")
    p.add_argument("--adapter", help="pasta do adapter LoRA (sem: Lumi base)")
    p.add_argument("--limit", type=int, help="só as N primeiras perguntas (teste pequeno)")
    p.add_argument("--snapshot", help="pasta local do modelo (padrão: cache do Hugging Face)")
    p.add_argument("--device", help="sobrepõe o device da config (cpu para teste)")
    a = p.parse_args(argv)
    if a.adapter and not (Path(a.adapter) / "adapter_model.safetensors").exists():
        p.error(f"--adapter {a.adapter}: falta adapter_model.safetensors")  # antes de carregar 8 GB à toa
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        os.environ.pop(k, None)  # o modelo vem do cache; nenhum token precisa chegar ao processo

    import torch
    import yaml
    from huggingface_hub import snapshot_download

    from src.model.load import carregar

    cfg = yaml.safe_load(Path(a.config).read_text())
    prompt = escolher(cfg, a.prompt)
    device = a.device or cfg["device"]
    torch.manual_seed(cfg["seed"])
    perguntas = ler_test(Path(cfg["test_csv"]))
    alvo = perguntas[: a.limit] if a.limit else perguntas
    nome = Path(a.adapter).name if a.adapter else "baseline"
    out = Path(a.out or Path(cfg["out_dir"]) / f"{nome}_{a.prompt}.csv")
    if a.limit:
        out = out.with_name(out.stem + "_limit" + out.suffix)  # um teste pequeno nunca sobrescreve um CSV completo
    parcial = out.with_suffix(".parcial.jsonl")  # uma linha por pergunta: uma queda não perde o que já foi gerado
    assinatura = assinatura_da_rodada(a.adapter, Path(cfg["test_csv"]), prompt, cfg)
    checar_parcial(parcial, assinatura)  # retomar só com o mesmo adapter, prompt e geração
    feitas = {}
    if parcial.exists():
        feitas = {r["id"]: r for r in ler_parcial(parcial)}
        log.info("retomando: %d perguntas já em %s", len(feitas), parcial)
    snap = Path(a.snapshot) if a.snapshot else Path(snapshot_download(
        cfg["model"], revision=cfg["revision"], token=False,
        allow_patterns=["*.json", "*.safetensors", "*.jinja", "tokenizer*"]))

    t0 = time.perf_counter()
    from src.model.expandir import do_adapter
    model, tok, info = carregar(snap, device=device, dtype=cfg["dtype"], expansao=do_adapter(a.adapter))
    if a.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, a.adapter).eval()
    carga_s = time.perf_counter() - t0
    stop_ids = ids_de_parada(tok, cfg["stop_tokens"])
    respostas, tempos, n_tokens, sozinhas, falhas = [], [], [], 0, 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with parcial.open("a", encoding="utf-8") as fp:
        for i, (qid, q) in enumerate(alvo, 1):
            if qid in feitas:
                r = feitas[qid]
            else:
                t = time.perf_counter()
                try:
                    txt, n, parou = gerar(model, tok, mensagens(prompt, q), cfg["max_new_tokens"], stop_ids, device)
                except Exception as exc:  # uma pergunta ruim não derruba as outras; o validar avisa a vazia
                    log.error("%s falhou: %s: %s", qid, type(exc).__name__, exc)
                    txt, n, parou, falhas = "", 0, False, falhas + 1
                r = {"id": qid, "answer": limpar(txt), "tokens": n, "parou": parou,
                     "s": round(time.perf_counter() - t, 2)}
                if n:
                    fp.write(json.dumps(r, ensure_ascii=False) + "\n")
                    fp.flush()
                log.info("%d/%d %s (%d tokens, %.1f s%s): %s", i, len(alvo), qid, n, r["s"],
                         "" if r["parou"] else ", cortada no limite", r["answer"][:120])
            tempos.append(r["s"])
            n_tokens.append(r["tokens"])
            sozinhas += r["parou"]
            respostas.append((qid, r["answer"]))
    escrever(out, respostas)
    stats = {"prompt": a.prompt, "adapter": a.adapter, "adapter_sha256": assinatura["adapter_sha256"], "n": len(alvo), "parcial": bool(a.limit), "carga_s": round(carga_s, 1),
             "s_por_pergunta": round(sum(tempos) / len(tempos), 2), "tokens_medios": round(sum(n_tokens) / len(alvo), 1),
             "pararam_sozinhas": sozinhas, "cortadas_no_limite": len(alvo) - sozinhas, "max_new_tokens":
             cfg["max_new_tokens"], "falhas": falhas, "revision": cfg["revision"], "carga": info}
    out.with_suffix(".json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    log.info("gravado %s: %s", out, json.dumps(stats, ensure_ascii=False))
    if a.limit:
        log.info("CSV parcial (--limit): validação de IDs completa pulada")
        return 0
    erros, avisos = validar(out, [qid for qid, _ in perguntas])
    if stats["cortadas_no_limite"]:
        avisos.append(f"{stats['cortadas_no_limite']} respostas cortadas em max_new_tokens={cfg['max_new_tokens']}")
    for x in avisos:
        log.warning("aviso: %s", x)
    for x in erros:
        log.error("INVÁLIDO: %s", x)
    log.info("submissão %s", "INVÁLIDA" if erros else "válida")
    return 1 if erros else 0


if __name__ == "__main__":
    sys.exit(main())
