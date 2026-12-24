"""Destilação com o trecho (MVP 7.6, EXP-011): o EXP-005 que lê o trecho ensina o EXP-005 que só vê a pergunta.

Prompt distillation (Kujanpää et al., TMLR 2025): o professor recebe o trecho do documento e a pergunta; o aluno recebe
só a pergunta e aprende a distribuição inteira do professor em cada token da resposta (KL), não só o token do gabarito.
A distribuição do professor guarda o que o gabarito não diz: as outras formas de escrever a resposta e o quanto ele tem
certeza. Os dois são o mesmo modelo, com dois adapters no mesmo Lumi: `professor` (congelado) e `default` (o aluno).

- Perda = KL(professor ‖ aluno) nos tokens da resposta + peso_ce × CE do gabarito. Pergunta sem trecho conhecido
  entra só com a CE, como no SFT.
- Padding à direita nos dois lotes, que não muda as posições anteriores. Os tokens da resposta são os mesmos para o
  professor e para o aluno, então o token t de um casa com o token t do outro.

  python -m src.train.destilar --config configs/train/exp011_destilar.yaml --limit 20        # na VM, teste pequeno
  python -m src.train.destilar --config configs/train/exp011_destilar.yaml --resume
  python -m src.train.destilar --config <cfg> --snapshot outputs/mini --device cpu --limit 8   # teste em CPU
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

from src.infer.prompts import escolher, mensagens
from src.train.sft import IGNORAR, fim_da_resposta, juntar, montar_exemplo

log = logging.getLogger("destilar")


def _ids_do_chat(tok: Any, msgs: list[dict[str, str]]) -> list[int]:
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=False)
    return list(ids["input_ids"] if hasattr(ids, "keys") else ids)


def mensagem_com_trecho(modelo: str, par: dict[str, Any], max_chars: int) -> list[dict[str, str]]:
    """O prompt do professor, igual ao do pré-teste (scripts/eval/folga.py), com o trecho cortado em max_chars."""
    return [{"role": "user", "content": modelo.format(nome=par.get("nome", ""), trecho=par["trecho"][:max_chars],
                                                      question=par["pergunta"].strip())}]


def exemplo(tok: Any, par: dict[str, Any], prompt: dict[str, str], modelo_trecho: str, fim: str, max_len: int,
            max_chars: int) -> dict[str, Any] | None:
    """{"aluno": {input_ids, labels}, "professor": {...} ou None}. None se o aluno não couber em max_len."""
    resposta = tok(par["resposta"].strip() + fim, add_special_tokens=False)["input_ids"]
    aluno = montar_exemplo(_ids_do_chat(tok, mensagens(prompt, par["pergunta"])), list(resposta), max_len)
    if aluno is None:
        return None
    prof = None
    if par.get("trecho"):
        prof = montar_exemplo(_ids_do_chat(tok, mensagem_com_trecho(modelo_trecho, par, max_chars)), list(resposta),
                              max_len + max_chars)
    return {"aluno": aluno, "professor": prof}


def com_trechos(pares: list[dict[str, Any]], alvos: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Põe o trecho e o nome do documento nos pares que só têm chunk_id (o treino do montar.py)."""
    saida = []
    for p in pares:
        a = alvos.get(p.get("chunk_id", ""))
        saida.append({**p, "trecho": a["texto"], "nome": a.get("nome", "")} if a and not p.get("trecho") else p)
    return saida


def respostas(logits: Any, labels: Any) -> Any:
    """As linhas de logits que preveem os tokens da resposta (posição t com labels[t+1] != IGNORAR), em ordem."""
    return logits[:, :-1][labels[:, 1:] != IGNORAR]


def perda(logits_aluno: Any, labels_aluno: Any, logits_prof: Any | None, labels_prof: Any | None, tem_prof: Any,
          peso_ce: float, temperatura: float = 1.0, resp_prof: Any | None = None) -> tuple[Any, Any, Any]:
    """(total, kl, ce). tem_prof[b] diz se o exemplo b do lote do aluno tem professor (na mesma ordem do lote dele).
    resp_prof: as linhas do professor já escolhidas por respostas(), no lugar de logits_prof e labels_prof; assim o
    treino não guarda os logits do trecho inteiro (vocabulário de 131 mil × ~1.700 posições por exemplo)."""
    import torch
    la, ya = logits_aluno[:, :-1].float(), labels_aluno[:, 1:]
    m = ya != IGNORAR
    logp_a = torch.log_softmax(la[m], dim=-1)
    ce = -logp_a.gather(-1, ya[m].unsqueeze(-1)).mean()
    kl = torch.zeros((), device=ce.device)
    if resp_prof is None and logits_prof is not None:
        resp_prof = respostas(logits_prof, labels_prof)
    if resp_prof is not None and bool(tem_prof.any()):
        mk = m & tem_prof.to(m.device).unsqueeze(1)
        sel_p = resp_prof.float()
        sel_a = la[mk]
        if sel_p.shape != sel_a.shape:
            raise RuntimeError(f"tokens da resposta não casam: professor {tuple(sel_p.shape)}, aluno {tuple(sel_a.shape)}")
        logq_p = torch.log_softmax(sel_p / temperatura, dim=-1)
        logq_a = torch.log_softmax(sel_a / temperatura, dim=-1)
        kl = (logq_p.exp() * (logq_p - logq_a)).sum(-1).mean() * temperatura**2
    return kl + peso_ce * ce, kl, ce


def taxa(passo: int, total: int, aquecimento: float) -> float:
    """Multiplicador da lr: sobe linear no aquecimento e desce em cosseno até zero."""
    n_aq = max(1, int(total * aquecimento))
    if passo < n_aq:
        return (passo + 1) / n_aq
    return 0.5 * (1 + math.cos(math.pi * (passo - n_aq) / max(1, total - n_aq)))


def _ultimo_checkpoint(out: Path) -> Path | None:
    cks = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    return cks[-1] if cks else None


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/train/exp011_destilar.yaml")
    p.add_argument("--limit", type=int, help="só os N primeiros pares de cada arquivo")
    p.add_argument("--snapshot", help="pasta local do modelo (padrão: cache do Hugging Face)")
    p.add_argument("--device", help="sobrepõe o device da config (cpu para teste)")
    p.add_argument("--output-dir", help="sobrepõe output_dir da config")
    p.add_argument("--resume", action="store_true", help="retoma do último checkpoint em output_dir")
    a = p.parse_args(argv)
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        os.environ.pop(k, None)

    import torch
    import yaml
    from peft import PeftModel

    from src.data.extract import ler_parcial
    from src.model.load import carregar

    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    icfg = yaml.safe_load(Path(cfg["infer_config"]).read_text(encoding="utf-8"))
    d = cfg["destilar"]
    device = a.device or cfg["device"]
    out = Path(a.output_dir or cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    rng = random.Random(cfg["seed"])

    alvos = {x["id"]: x for arq in cfg["data"].get("alvos", []) for x in ler_parcial(Path(arq))}
    pares: list[dict[str, Any]] = []
    for item in cfg["data"]["train"]:
        lidos = list(ler_parcial(Path(item["arquivo"])))
        rng.shuffle(lidos)
        pares += lidos[: a.limit or item.get("maximo")]
    pares = com_trechos(pares, alvos)
    rng.shuffle(pares)

    if a.snapshot:
        snap = Path(a.snapshot)
    else:
        from huggingface_hub import snapshot_download
        snap = Path(snapshot_download(icfg["model"], revision=icfg["revision"], token=False,
                                      allow_patterns=["*.json", "*.safetensors", "*.jinja", "tokenizer*"]))
    model, tok, info = carregar(snap, device=device, dtype=icfg["dtype"], chunk_size=d.get("chunk_size"))
    model.config.use_cache = False
    prompt = escolher(icfg, cfg["prompt"])
    fim = fim_da_resposta(d, icfg)
    exemplos = [e for e in (exemplo(tok, x, prompt, d["prompt_trecho"], fim, d["max_seq_len"], d["max_trecho_chars"])
                            for x in pares) if e is not None]
    com_prof = sum(e["professor"] is not None for e in exemplos)
    log.info("%d exemplos (%d com trecho, %d só com o gabarito; %d não couberam)", len(exemplos), com_prof,
             len(exemplos) - com_prof, len(pares) - len(exemplos))

    retomar = _ultimo_checkpoint(out) if a.resume else None
    model = PeftModel.from_pretrained(model, str(retomar or cfg["adapter_inicial"]), is_trainable=True)
    model.load_adapter(cfg["adapter_inicial"], adapter_name="professor", is_trainable=False)
    model.set_adapter("default")
    model.eval()  # sem dropout no professor nem no aluno
    treinaveis = [x for n, x in model.named_parameters() if x.requires_grad and ".professor." not in n]
    professor_antes = {n: x.detach().clone() for n, x in model.named_parameters() if ".professor." in n}
    opt = torch.optim.AdamW(treinaveis, lr=d["lr"], weight_decay=0.0)
    lote_n = d["batch_size"]
    total = math.ceil(len(exemplos) / lote_n) * d["epocas"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: taxa(s, total, d["warmup_ratio"]))
    passo = 0
    if retomar:
        st = torch.load(retomar / "estado.pt", weights_only=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        passo = st["passo"]
        log.info("retomando de %s: passo %d de %d", retomar, passo, total)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids(icfg["stop_tokens"][0])
    sorteio = random.Random(cfg["seed"])  # uma ordem nova por época, a mesma em toda rodada (a retomada depende disso)
    ordem = [i for _ in range(d["epocas"]) for i in sorteio.sample(range(len(exemplos)), len(exemplos))]
    hist_csv = out / "destilar.csv"
    if retomar and hist_csv.exists():
        linhas = hist_csv.read_text(encoding="utf-8").splitlines()
        hist_csv.write_text("\n".join([linhas[0], *(x for x in linhas[1:] if int(x.split(",")[0]) <= passo)]) + "\n",
                            encoding="utf-8")
    else:
        hist_csv.write_text("passo,perda,kl,ce,lr,s\n", encoding="utf-8")
    t0 = time.perf_counter()
    with hist_csv.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        while passo < total:
            t = time.perf_counter()
            lote = [exemplos[i] for i in ordem[passo * lote_n: (passo + 1) * lote_n]]
            ba = juntar([e["aluno"] for e in lote], pad_id)
            tem = torch.tensor([e["professor"] is not None for e in lote])
            resp_p = None
            if bool(tem.any()):
                # o professor lê o trecho (até ~1.700 tokens) em lotes pequenos, e de cada um fica só a linha de cada
                # token da resposta: os logits do trecho inteiro, em lote de 8, estouraram os 26 GB da GPU (24/12)
                profs = [e["professor"] for e in lote if e["professor"] is not None]
                n_p = d.get("lote_professor", 1)
                partes = []
                model.set_adapter("professor")
                with torch.no_grad():
                    for i in range(0, len(profs), n_p):
                        bp = juntar(profs[i: i + n_p], pad_id)
                        lg = model(input_ids=bp["input_ids"].to(device), attention_mask=bp["attention_mask"].to(device)).logits
                        partes.append(respostas(lg, bp["labels"].to(device)))
                        del lg
                resp_p = torch.cat(partes)
                model.set_adapter("default")
            la = model(input_ids=ba["input_ids"].to(device), attention_mask=ba["attention_mask"].to(device)).logits
            total_p, kl, ce = perda(la, ba["labels"].to(device), None, None, tem, d["peso_ce"], d.get("temperatura", 1.0),
                                    resp_prof=resp_p)
            total_p.backward()
            torch.nn.utils.clip_grad_norm_(treinaveis, d["max_grad_norm"])
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            passo += 1
            linha = [passo, round(total_p.item(), 5), round(kl.item(), 5), round(ce.item(), 5),
                     f"{sched.get_last_lr()[0]:.2e}", round(time.perf_counter() - t, 2)]
            w.writerow(linha)
            fh.flush()
            if passo % d["log_cada"] == 0 or passo == total:
                log.info("passo %d/%d: perda %.4f · KL %.4f · CE %.4f · %.2f s", passo, total, *linha[1:4], linha[5])
            if passo % d["salvar_cada"] == 0:
                pasta = out / f"checkpoint-{passo}"
                model.save_pretrained(pasta, selected_adapters=["default"])
                torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "passo": passo}, pasta / "estado.pt")
    mudou = [n for n, x in model.named_parameters() if ".professor." in n and not torch.equal(x, professor_antes[n])]
    if mudou or not professor_antes:
        raise RuntimeError(f"o professor tinha de ficar congelado: {len(mudou)} pesos mudaram ({len(professor_antes)} no total)")
    model.save_pretrained(out, selected_adapters=["default"])  # só o aluno, no lugar que o predict e o fundir esperam
    resumo = {"exemplos": len(exemplos), "com_trecho": com_prof, "passos": passo, "s": round(time.perf_counter() - t0, 1),
              "adapter_inicial": cfg["adapter_inicial"], "config": a.config, "parcial": bool(a.limit), "fim": fim,
              "carga": info}
    (out / "train.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info("adapter em %s: %s", out, json.dumps(resumo, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
