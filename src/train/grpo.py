"""Reforço (GRPO) com o Token F1 como recompensa, a partir de um adapter LoRA já treinado (MVP 7.6, EXP-010).

Para cada pergunta, o modelo sorteia G respostas. Cada uma ganha o Token F1 contra o gabarito (a métrica da prova), e a
vantagem é a recompensa menos a média do grupo. A perda empurra para cima as respostas acima da média e para baixo as
abaixo dela, inclusive o fato do documento vizinho, que o SFT nunca mostra como errado.

- On-policy exato: uma atualização por lote de respostas, com o modelo em modo de avaliação (sem dropout). A razão
  entre a política nova e a velha é sempre 1, então não há recorte nem modelo de referência (sem KL).
- Perda por resposta = vantagem × soma dos log-probs dos tokens / max_tokens (constante, como no Dr. GRPO: dividir pelo
  tamanho da própria resposta favoreceria resposta longa errada).
- Uma pergunta por vez, com as G cópias do prompt do mesmo tamanho: sem padding à esquerda, que a Mamba trata pior.
- `fim_ancora` ("</s>"): o EXP-005 aprendeu a escrever <|im_end|></s>. O sorteio para no <|im_end|>, então o </s> é
  acrescentado e treinado com peso fixo (como no SFT), para o modelo continuar parando num avaliador que só conhece </s>.
- `ouro` (MVP 7.7, Golden-GRPO do GRIN): se a melhor das G respostas fica abaixo de `limiar`, a pior vira o gabarito.
  O reforço só ensina onde o modelo às vezes acerta; com o gabarito no grupo, o fato que ele nunca alcança também ganha
  sinal, e as respostas erradas (o documento vizinho) descem. A recompensa registrada continua a das sorteadas.
- `pular_cheios`: grupo com as G respostas certas não faz backward (só o </s> da âncora mudaria).

  python -m src.train.grpo --config configs/train/exp010_grpo.yaml --limit 20          # na VM, teste pequeno
  python -m src.train.grpo --config configs/train/exp010_grpo.yaml --resume            # retoma do último checkpoint
  python -m src.train.grpo --config <cfg> --snapshot outputs/mini --device cpu --limit 4   # teste em CPU
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from src.eval.token_f1 import token_f1
from src.infer.prompts import escolher, limpar, mensagens

log = logging.getLogger("grpo")


def recompensa(texto: str, gold: str, parou: bool, sem_fim_vale: float) -> float:
    """Token F1 da resposta limpa; resposta que não parou vale `sem_fim_vale` (na prova, iria até 2.048 tokens)."""
    return token_f1(limpar(texto), gold) if parou else sem_fim_vale


def vantagens(recs: list[float], normalizar_std: bool = False) -> list[float]:
    """Recompensa menos a média do grupo (e dividida pelo desvio, se pedido). Grupo todo igual: tudo zero."""
    media = sum(recs) / len(recs)
    adv = [r - media for r in recs]
    if normalizar_std:
        dp = (sum(a * a for a in adv) / len(adv)) ** 0.5
        adv = [a / dp for a in adv] if dp > 1e-6 else [0.0] * len(adv)
    return adv


def com_ouro(resp: list[list[int]], recs: list[float], ouro: list[int], rec_ouro: float,
             limiar: float) -> tuple[list[list[int]], list[float], bool]:
    """Troca a pior resposta pelo gabarito quando nenhuma chega ao limiar. Devolve cópias e se trocou."""
    if not resp or max(recs) >= limiar:
        return resp, recs, False
    pior = min(range(len(recs)), key=recs.__getitem__)
    return [*resp[:pior], ouro, *resp[pior + 1:]], [*recs[:pior], rec_ouro, *recs[pior + 1:]], True


def escolher_perguntas(pares: list[dict[str, Any]], maximo: int | None, rng: random.Random) -> list[dict[str, Any]]:
    """Até `maximo` perguntas, uma por fato antes de repetir fato (mais fatos vistos com o mesmo tempo de GPU)."""
    por_fato: dict[str, list[dict[str, Any]]] = {}
    for p in pares:
        por_fato.setdefault(p.get("fato", p["id"]), []).append(p)
    fatos = sorted(por_fato)
    rng.shuffle(fatos)
    rodadas, i = [], 0
    while len(rodadas) < sum(len(v) for v in por_fato.values()):
        rodadas += [por_fato[f][i] for f in fatos if i < len(por_fato[f])]
        i += 1
    return rodadas[:maximo] if maximo else rodadas


def montar_lote(prompt: list[int], respostas: list[list[int]], pad_id: int, ancora_id: int | None,
                stop_ids: list[int]) -> tuple[Any, Any, Any, Any]:
    """(input_ids, attention_mask, peso_rl, peso_ancora) com padding à direita, que não muda as posições anteriores.

    peso_rl marca os tokens sorteados; peso_ancora marca o </s> acrescentado depois de uma resposta que parou."""
    import torch
    seqs, rl, anc = [], [], []
    for r in respostas:
        extra = [ancora_id] if ancora_id is not None and r and r[-1] in stop_ids else []
        seqs.append(prompt + r + extra)
        rl.append([0] * len(prompt) + [1] * len(r) + [0] * len(extra))
        anc.append([0] * (len(prompt) + len(r)) + [1] * len(extra))
    n = max(len(s) for s in seqs)
    ids = torch.tensor([s + [pad_id] * (n - len(s)) for s in seqs])
    mask = torch.tensor([[1] * len(s) + [0] * (n - len(s)) for s in seqs])
    pr = torch.tensor([x + [0] * (n - len(x)) for x in rl], dtype=torch.float32)
    pa = torch.tensor([x + [0] * (n - len(x)) for x in anc], dtype=torch.float32)
    return ids, mask, pr, pa


def perda_do_grupo(model: Any, ids: Any, mask: Any, peso_rl: Any, peso_ancora: Any, adv: list[float],
                   max_tokens: int) -> tuple[Any, Any]:
    """(perda do reforço, perda da âncora) de um grupo. O log-prob do token t sai do logit da posição t-1."""
    import torch
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, :-1].float()
    alvo = ids[:, 1:]
    logp = torch.log_softmax(logits, dim=-1).gather(-1, alvo.unsqueeze(-1)).squeeze(-1)
    a = torch.tensor(adv, dtype=logp.dtype, device=logp.device).unsqueeze(1)
    pr, pa = peso_rl[:, 1:].to(logp.device), peso_ancora[:, 1:].to(logp.device)
    perda_rl = -(a * logp * pr).sum() / (len(adv) * max_tokens)
    perda_anc = -(logp * pa).sum() / pa.sum().clamp(min=1)
    return perda_rl, perda_anc


def _salvar(model: Any, opt: Any, out: Path, passo: int, feitas: int, rng_estado: Any) -> Path:
    import torch
    pasta = out / f"checkpoint-{passo}"
    model.save_pretrained(pasta)
    torch.save({"opt": opt.state_dict(), "passo": passo, "feitas": feitas, "rng": rng_estado,
                "torch_rng": torch.get_rng_state()}, pasta / "estado.pt")
    return pasta


def _ultimo_checkpoint(out: Path) -> Path | None:
    cks = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    return cks[-1] if cks else None


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/train/exp010_grpo.yaml")
    p.add_argument("--limit", type=int, help="só as N primeiras perguntas")
    p.add_argument("--snapshot", help="pasta local do modelo (padrão: cache do Hugging Face)")
    p.add_argument("--device", help="sobrepõe o device da config (cpu para teste)")
    p.add_argument("--output-dir", help="sobrepõe output_dir da config")
    p.add_argument("--resume", action="store_true", help="retoma do último checkpoint em output_dir")
    a = p.parse_args(argv)
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        os.environ.pop(k, None)

    import torch
    import yaml
    from peft import LoraConfig, PeftModel, get_peft_model

    from src.infer.predict import amostrar, ids_de_parada
    from src.model.load import carregar

    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    icfg = yaml.safe_load(Path(cfg["infer_config"]).read_text(encoding="utf-8"))
    g = cfg["grpo"]
    device = a.device or cfg["device"]
    out = Path(a.output_dir or cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    rng = random.Random(cfg["seed"])
    pares = [json.loads(x) for x in Path(cfg["data"]["train"]).read_text(encoding="utf-8").splitlines() if x.strip()]
    perguntas = escolher_perguntas(pares, a.limit or g.get("max_perguntas"), random.Random(cfg["seed"]))

    if a.snapshot:
        snap = Path(a.snapshot)
    else:
        from huggingface_hub import snapshot_download
        snap = Path(snapshot_download(icfg["model"], revision=icfg["revision"], token=False,
                                      allow_patterns=["*.json", "*.safetensors", "*.jinja", "tokenizer*"]))
    from src.model.expandir import arquivo_do_adapter, do_adapter
    expansao = do_adapter(cfg.get("adapter_inicial"))  # o adapter de partida diz se o modelo tem blocos novos (EXP-012)
    model, tok, info = carregar(snap, device=device, dtype=icfg["dtype"], chunk_size=g.get("chunk_size"), expansao=expansao)
    if expansao:  # o predict e o fundir acham as posições na pasta do adapter final
        shutil.copy(arquivo_do_adapter(cfg["adapter_inicial"]), out / "expansao.json")
    model.config.use_cache = True  # o sorteio usa o cache; o passo de treino é um forward inteiro, sem cache
    retomar = _ultimo_checkpoint(out) if a.resume else None
    inicial = str(retomar) if retomar else cfg.get("adapter_inicial")
    if inicial:
        model = PeftModel.from_pretrained(model, inicial, is_trainable=True)
    else:  # só para teste: LoRA novo
        lc = cfg["lora"]
        model = get_peft_model(model, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=0.0,
                                                 target_modules=lc["target_modules"], task_type="CAUSAL_LM"))
    model.eval()  # sem dropout: o log-prob do treino é o mesmo do sorteio
    if expansao:  # os blocos novos ficam como o SFT deixou: em bf16, um passo de lr 1e-5 some no arredondamento
        for n, x in model.named_parameters():
            if "modules_to_save" in n:
                x.requires_grad_(False)
    treinaveis = [x for x in model.parameters() if x.requires_grad]
    opt = torch.optim.AdamW(treinaveis, lr=g["lr"], weight_decay=0.0)
    passo, feitas = 0, 0
    if retomar:
        st = torch.load(retomar / "estado.pt", weights_only=False)
        opt.load_state_dict(st["opt"])
        passo, feitas = st["passo"], st["feitas"]
        rng.setstate(st["rng"])
        torch.set_rng_state(st["torch_rng"])
        log.info("retomando de %s: passo %d, %d perguntas feitas", retomar, passo, feitas)
    log.info("GRPO: %d perguntas, G=%d, %d treináveis, partindo de %s", len(perguntas), g["amostras"],
             sum(x.numel() for x in treinaveis), inicial or "LoRA novo")

    prompt_cfg = escolher(icfg, cfg["prompt"])
    stop_ids = ids_de_parada(tok, icfg["stop_tokens"])
    ancora = tok.convert_tokens_to_ids(g["fim_ancora"]) if g.get("fim_ancora") else None
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else stop_ids[0]
    ouro_cfg = g.get("ouro")
    fim_ouro = tok.convert_tokens_to_ids(ouro_cfg.get("fim", "<|im_end|>")) if ouro_cfg else None
    if ouro_cfg and fim_ouro not in stop_ids:
        raise ValueError(f"o fim do gabarito ({ouro_cfg.get('fim')}) precisa ser um token de parada: {stop_ids}")
    por_passo = g["perguntas_por_passo"]
    hist_csv = out / "grpo.csv"
    novo = not hist_csv.exists() or not retomar
    if not novo:  # linhas depois do checkpoint seriam repetidas pelo treino retomado
        linhas = hist_csv.read_text(encoding="utf-8").splitlines()
        ficam = [linhas[0], *(x for x in linhas[1:] if int(x.split(",")[0]) <= passo)]
        hist_csv.write_text("\n".join(ficam) + "\n", encoding="utf-8")
    t0 = time.perf_counter()
    with hist_csv.open("w" if novo else "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if novo:
            w.writerow(["passo", "perguntas", "recompensa", "melhor", "com_sinal", "tokens", "perda_rl", "perda_ancora", "s", "com_ouro"])
        while feitas < len(perguntas):
            lote = perguntas[feitas: feitas + por_passo]
            t = time.perf_counter()
            recs_todas, melhores, sinal, toks, prl, pan, n_ouro = [], [], 0, [], 0.0, 0.0, 0
            for par in lote:
                prompt, resp = amostrar(model, tok, mensagens(prompt_cfg, par["pergunta"]), g["amostras"],
                                        g["temperatura"], g["max_tokens"], stop_ids, device)
                recs = [recompensa(tok.decode(r, skip_special_tokens=True), par["resposta"],
                                   bool(r) and r[-1] in stop_ids, g["sem_fim_vale"]) for r in resp]
                recs_todas += recs
                melhores.append(max(recs))
                toks += [len(r) for r in resp]
                if ouro_cfg:
                    gab = tok(par["resposta"], add_special_tokens=False)["input_ids"] + [fim_ouro]
                    resp, recs, trocou = com_ouro(resp, recs, gab, recompensa(par["resposta"], par["resposta"], True, 0.0),
                                                  ouro_cfg["limiar"])
                    n_ouro += trocou
                if g.get("pular_cheios") and min(recs) >= 1.0:
                    continue
                adv = vantagens(recs, g.get("normalizar_std", False))
                if not any(adv) and ancora is None:
                    continue
                sinal += any(adv)
                ids, mask, pr, pa = montar_lote(prompt, resp, pad_id, ancora, stop_ids)
                perda_rl, perda_anc = perda_do_grupo(model, ids.to(device), mask.to(device), pr, pa, adv, g["max_tokens"])
                ((perda_rl + g.get("peso_ancora", 1.0) * perda_anc) / len(lote)).backward()
                prl += perda_rl.detach().item() / len(lote)
                pan += perda_anc.detach().item() / len(lote)
            torch.nn.utils.clip_grad_norm_(treinaveis, g["max_grad_norm"])
            opt.step()
            opt.zero_grad(set_to_none=True)
            passo += 1
            feitas += len(lote)
            linha = [passo, feitas, round(sum(recs_todas) / len(recs_todas), 4), round(sum(melhores) / len(melhores), 4),
                     sinal, round(sum(toks) / len(toks), 1), round(prl, 5), round(pan, 5), round(time.perf_counter() - t, 1), n_ouro]
            w.writerow(linha)
            fh.flush()
            log.info("passo %d (%d/%d): recompensa %.3f · melhor %.3f · %d/%d com sinal · %d com o gabarito · %.1f tokens · %.1f s",
                     passo, feitas, len(perguntas), linha[2], linha[3], sinal, len(lote), n_ouro, linha[5], linha[8])
            if passo % g["salvar_cada"] == 0:
                _salvar(model, opt, out, passo, feitas, rng.getstate())
    model.save_pretrained(out)  # adapter final, no lugar que o predict e o fundir esperam
    resumo = {"perguntas": len(perguntas), "passos": passo, "s": round(time.perf_counter() - t0, 1),
              "adapter_inicial": cfg.get("adapter_inicial"), "config": a.config, "parcial": bool(a.limit), "carga": info}
    (out / "train.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info("adapter em %s: %s", out, json.dumps(resumo, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
