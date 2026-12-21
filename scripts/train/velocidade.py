"""Mede exemplos por segundo do treino LoRA em várias configurações, com uma carga só do Lumi.

Uso (na VM, com a GPU livre):
  python scripts/train/velocidade.py --config configs/train/exp002_3ep.yaml --out reports/train/velocidade.json
  python scripts/train/velocidade.py ... --grade torch:256:2:4:1,auto:256:8:1:0 --lotes 4      # teste pequeno
Cada item da grade é caminho:chunk_size:lote:acumulação:gradient_checkpointing[:linhas].
- caminho: `torch` calcula a Mamba em PyTorch puro; `auto` usa os kernels (mamba-ssm, causal-conv1d) se o
  ambiente tiver, senão é igual ao `torch`.
- chunk_size é o pedaço em que a Mamba calcula a sequência: o resultado é o mesmo em qualquer tamanho (os pedaços
  são emendados), mas o caminho em PyTorch puro completa cada texto até um múltiplo dele e custa chunk_size² por
  pedaço. Com textos de ~100 tokens, 256 desperdiça quase tudo.
- linhas: emenda os exemplos do lote em N sequências (train.linhas em src/train/sft.py); sem ele, uma por exemplo.
Antes de medir, o script prova a equivalência: logits e gradientes de cada caminho e chunk_size contra o PyTorch
puro com o chunk_size original, nos mesmos exemplos.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

log = logging.getLogger("velocidade")
GRADE = "torch:64:2:4:1,torch:64:8:1:1:2,torch:64:8:1:1:1,torch:64:8:1:0:2"
FUNCOES = ("causal_conv1d_fn", "causal_conv1d_update", "mamba2_selective_state_update", "mamba2_chunk_scan",
           "mamba2_split_conv1d_scan_combined")
Item = tuple[str, int, int, int, bool, int]


def ler_grade(texto: str) -> list[Item]:
    grade = []
    for item in texto.split(","):
        caminho, *numeros = item.split(":")
        if caminho not in ("torch", "auto") or len(numeros) not in (4, 5):
            raise ValueError(f"item da grade inválido: {item}")
        chunk, lote, acumular, ckpt, linhas = (int(x) for x in (*numeros, 0)[:5])
        grade.append((caminho, chunk, lote, acumular, bool(ckpt), linhas))
    return grade


def em_pytorch(f: Any) -> Any:
    """A função em PyTorch puro que está por baixo dos decoradores que escolhem o kernel."""
    while not (inspect.isfunction(f) and f.__code__.co_filename.endswith("modeling_nemotron_h.py")):
        if hasattr(f, "__wrapped__"):
            f = f.__wrapped__
        else:  # com o pacote `kernels` instalado, a função vira um módulo e fica guardada no forward dele
            f = next(c.cell_contents for c in type(f).forward.__closure__ if inspect.isfunction(c.cell_contents))
    return f


def escolher_caminho(caminho: str, originais: dict[str, Any] = {}) -> None:  # noqa: B006 — guarda as funções do ambiente
    """`torch`: Mamba em PyTorch puro; `auto`: o que o transformers escolheu ao importar (kernel, se houver)."""
    from transformers.models.nemotron_h import modeling_nemotron_h as nh

    if not originais:
        originais.update({n: getattr(nh, n) for n in FUNCOES})
    for nome, f in originais.items():
        setattr(nh, nome, em_pytorch(f) if caminho == "torch" else f)


def montar_lotes(exemplos: list[dict], tamanho: int, n: int, pad: int, device: str, linhas: int = 0) -> list[dict[str, Any]]:
    from src.train.sft import juntar

    return [{k: v.to(device) for k, v in juntar(exemplos[i * tamanho:(i + 1) * tamanho], pad, linhas).items()} for i in range(n)]


def gradientes(model: Any, lote: dict[str, Any]) -> Any:
    """Gradiente dos LoRA num vetor só, sem dropout."""
    import torch

    model.zero_grad(set_to_none=True)
    model(**lote).loss.backward()
    g = torch.cat([p.grad.float().flatten() for p in model.parameters() if p.grad is not None])
    model.zero_grad(set_to_none=True)
    return g


def equivalencia(model: Any, lotes: list[dict[str, Any]], pares: list[tuple[str, int]], original: int) -> dict[str, dict[str, float]]:
    """Diferença de cada (caminho, chunk_size) para o PyTorch puro com o chunk original: maior diferença de
    logit, mesma escolha greedy e gradiente. O modelo fica em modo treino, para passar pelo mesmo atalho do treino."""
    import torch

    from src.model.load import mudar_chunk

    def medir(caminho: str, chunk: int) -> tuple[Any, Any]:
        escolher_caminho(caminho)
        mudar_chunk(model, chunk)
        with torch.no_grad():
            # só as posições em que o modelo escreve a resposta (o rótulo do próximo token existe)
            ls = [model(input_ids=x["input_ids"], attention_mask=x["attention_mask"]).logits[:, :-1][x["labels"][:, 1:] != -100].float()
                  for x in lotes]
        return torch.cat(ls), gradientes(model, lotes[0])

    model.train()
    for m in model.modules():  # sem sorteio do dropout: as duas medições têm de ver a mesma conta
        if isinstance(m, torch.nn.Dropout):
            m.eval()
    referencia = ("torch", original)
    base_l, base_g = medir(*referencia)
    saida = {}
    for caminho, chunk in [referencia, *[p for p in pares if p != referencia]]:  # a referência contra ela mesma dá o ruído
        ls, g = medir(caminho, chunk)
        nome = f"{caminho}:{chunk}"
        saida[nome] = {
            "posicoes": len(ls),
            "maior_dif_logit": round(float((ls - base_l).abs().max()), 4),
            "dif_logit_media": round(float((ls - base_l).abs().mean()), 5),
            "mesma_escolha": round(float((ls.argmax(-1) == base_l.argmax(-1)).float().mean()), 4),
            "dif_relativa_gradiente": round(float((g - base_g).norm() / base_g.norm()), 4),
        }
        log.info("equivalência %s: %s", nome, saida[nome])
    return saida


def isolamento(model: Any, exemplos: list[dict], device: str) -> dict[str, float]:
    """O mesmo exemplo sozinho e emendado atrás dos outros. Perda e escolhas parecidas: o </s> separa mesmo."""
    import torch

    from src.train.sft import IGNORAR, em_linhas

    def nas_respostas(x: dict[str, list[int]]) -> tuple[Any, Any]:
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([x["input_ids"]], device=device)).logits[0, :-1].float()
        alvo = torch.tensor(x["labels"][1:], device=device)
        return logits[alvo != IGNORAR], alvo[alvo != IGNORAR]

    model.eval()
    partes = [nas_respostas(x) for x in exemplos]
    sozinho, alvo = torch.cat([lg for lg, _ in partes]), torch.cat([a for _, a in partes])
    emendado, _ = nas_respostas(em_linhas(exemplos, 1)[0])
    perda = torch.nn.functional.cross_entropy
    saida = {"exemplos": len(exemplos), "perda_sozinho": round(float(perda(sozinho, alvo)), 4),
             "perda_emendado": round(float(perda(emendado, alvo)), 4),
             "mesma_escolha": round(float((sozinho.argmax(-1) == emendado.argmax(-1)).float().mean()), 4)}
    log.info("isolamento: %s", saida)
    return saida


def medir(model: Any, base: Any, exemplos: list[dict], item: Item, n: int, pad: int, device: str) -> dict[str, Any]:
    import torch

    from src.model.load import mudar_chunk

    caminho, chunk, tamanho, acumular, ckpt, linhas = item
    escolher_caminho(caminho)
    mudar_chunk(model, chunk)
    base.gradient_checkpointing_enable() if ckpt else base.gradient_checkpointing_disable()
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.0)
    lotes = montar_lotes(exemplos, tamanho, (n + 1) * acumular, pad, device, linhas)
    linha: dict[str, Any] = {"caminho": caminho, "chunk_size": chunk, "lote": tamanho, "acumular": acumular, "checkpointing": ckpt,
                             "linhas": linhas or tamanho}
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        for i, lote in enumerate(lotes):
            if i == acumular:  # o primeiro passo só aquece a memória
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            (model(**lote).loss / acumular).backward()
            if (i + 1) % acumular == 0:
                opt.step()
                opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        s = time.perf_counter() - t0
        linha |= {"s_por_passo": round(s / n, 3), "exemplos_por_s": round(n * acumular * tamanho / s, 2),
                  "vram_pico_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
    except torch.cuda.OutOfMemoryError:
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        linha["erro"] = "não coube na VRAM"
    log.info("%s", linha)
    return linha


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True, help="config de treino: LoRA, prompt e dados")
    p.add_argument("--grade", default=GRADE, help="caminho:chunk:lote:acumulação:checkpointing, separados por vírgula")
    p.add_argument("--lotes", type=int, default=4, help="passos medidos por configuração (mais um de aquecimento)")
    p.add_argument("--out", default="reports/train/velocidade.json")
    a = p.parse_args(argv)

    import torch
    import yaml
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model

    from src.infer.prompts import escolher
    from src.model.load import carregar
    from src.train.sft import fim_da_resposta, ler_pares, tokenizar

    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    icfg = yaml.safe_load(Path(cfg["infer_config"]).read_text(encoding="utf-8"))
    grade, device = ler_grade(a.grade), cfg["device"]
    snap = Path(snapshot_download(icfg["model"], revision=icfg["revision"], token=False,
                                  allow_patterns=["*.json", "*.safetensors", "*.jinja", "tokenizer*"]))
    base, tok, _ = carregar(snap, device=device, dtype=icfg["dtype"])
    base.config.use_cache = False
    base.enable_input_require_grads()
    lc = cfg["lora"]
    torch.manual_seed(cfg["seed"])
    model = get_peft_model(base, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                                            target_modules=lc["target_modules"], task_type="CAUSAL_LM"))
    pares = ler_pares(cfg["data"]["train"], None)
    random.Random(cfg["seed"]).shuffle(pares)
    precisa = max((a.lotes + 1) * lote * acumular for _, _, lote, acumular, _, _ in grade)
    exemplos, _ = tokenizar(tok, pares[: 2 * precisa], escolher(icfg, cfg["prompt"]), fim_da_resposta(cfg["train"], icfg),
                            cfg["train"]["max_seq_len"])
    tamanhos = sorted(len(x["input_ids"]) for x in exemplos)
    log.info("tokens por exemplo: mediana %d, máximo %d", tamanhos[len(tamanhos) // 2], tamanhos[-1])
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    # os LoRA nascem com B = 0 e gradiente nulo em A: um valor pequeno em B deixa a comparação valer para os dois
    with torch.no_grad():
        for nome, x in model.named_parameters():
            if "lora_B" in nome:
                x.normal_(std=1e-3)
    resultado = {
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "tokens_mediana": tamanhos[len(tamanhos) // 2],
        # lotes de 2: com o chunk de 256, o gradiente de 8 exemplos sem checkpointing não cabe nos 26 GiB
        "equivalencia": equivalencia(model, montar_lotes(exemplos, 2, 12, pad, device),
                                     sorted({(caminho, chunk) for caminho, chunk, *_ in grade}), int(base.config.chunk_size)),
        "isolamento": isolamento(model, exemplos[:16], device),
        "velocidade": [medir(model, base, exemplos, item, a.lotes, pad, device) for item in grade],
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(resultado, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info("gravado %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
