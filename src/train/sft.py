"""SFT com LoRA bf16 no Lumi: loss só na resposta, carga por pread, mesmo prompt da inferência.

Uso:
  python -m src.train.sft --config configs/train/lora_bf16.yaml --limit 50            # na VM, teste pequeno
  python -m src.train.sft --config configs/train/lora_bf16.yaml --resume              # retoma do último checkpoint
  python -m src.train.sft --config configs/train/lora_bf16.yaml --snapshot outputs/mini --device cpu --limit 8
Grava em output_dir: o adapter (adapter_config.json + adapter_model.safetensors), loss.csv e train.json.
Nenhum token é lido; na VM rode com HF_HUB_OFFLINE=1.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

from src.infer.prompts import escolher, mensagens

log = logging.getLogger("sft")
IGNORAR = -100  # rótulo que a CrossEntropy do transformers ignora
FIM_DO_TEXTO = "</s>"  # separa documentos no pré-treino do Lumi (eos_token_id da config do modelo)


def montar_exemplo(
    prompt_ids: list[int], resposta_ids: list[int], max_len: int
) -> dict[str, list[int]] | None:
    """input_ids = prompt + resposta; labels = -100 no prompt (loss só na resposta). None se não couber."""
    if not resposta_ids or len(prompt_ids) + len(resposta_ids) > max_len:
        return None
    return {
        "input_ids": prompt_ids + resposta_ids,
        "labels": [IGNORAR] * len(prompt_ids) + resposta_ids,
    }


def ler_pares(caminhos: str | Path | list[str], limit: int | None) -> list[dict[str, str]]:
    """Um arquivo ou vários (perguntas e textos de leitura no mesmo treino); o limite vale por arquivo."""
    pares: list[dict[str, str]] = []
    for caminho in caminhos if isinstance(caminhos, list) else [caminhos]:
        linhas = Path(caminho).read_text(encoding="utf-8").splitlines()
        pares += [json.loads(x) for x in linhas if x.strip()][:limit]
    return pares


def tokenizar(
    tok: Any,
    pares: list[dict[str, str]],
    prompt: dict[str, str],
    fim: str,
    max_len: int,
) -> tuple[list[dict[str, list[int]]], int]:
    """Prompt pelo chat template (igual ao gerar da inferência) + resposta + token de fim de turno.

    Item com `texto` é leitura (src/data/leitura.py): texto corrido, sem chat, com loss no texto e não no cabeçalho."""
    exemplos, descartados = [], 0
    for p in pares:
        if "texto" in p:
            prompt_ids = tok(p["cabecalho"], add_special_tokens=False)["input_ids"]
            resposta = p["texto"].strip() + FIM_DO_TEXTO
        else:
            prompt_ids = tok.apply_chat_template(
                mensagens(prompt, p["pergunta"]),
                add_generation_prompt=True,
                enable_thinking=False,
                tokenize=True,
                return_dict=False,
            )
            resposta = p["resposta"].strip() + fim
        if hasattr(
            prompt_ids, "keys"
        ):  # BatchEncoding (é UserDict, não dict) em algumas versões
            prompt_ids = prompt_ids["input_ids"]
        resposta_ids = tok(resposta, add_special_tokens=False)["input_ids"]
        ex = montar_exemplo(list(prompt_ids), list(resposta_ids), max_len)
        if ex is None:
            descartados += 1
        else:
            exemplos.append(ex)
    return exemplos, descartados


def em_linhas(lote: list[dict[str, list[int]]], linhas: int) -> list[dict[str, list[int]]]:
    """Emenda os exemplos do lote em `linhas` sequências de tamanho parecido: quase nenhum padding.

    Cada exemplo termina em </s>, que no pré-treino do Lumi separa um documento do outro: o modelo já sabe que o
    que vem depois não depende do que veio antes. Dentro da linha fica a ordem do sorteio."""
    grupos: list[list[int]] = [[] for _ in range(linhas)]
    tamanhos = [0] * linhas
    for i in sorted(range(len(lote)), key=lambda i: -len(lote[i]["input_ids"])):
        g = tamanhos.index(min(tamanhos))  # o maior que falta vai para a linha mais curta
        grupos[g].append(i)
        tamanhos[g] += len(lote[i]["input_ids"])
    return [
        {k: [t for i in sorted(g) for t in lote[i][k]] for k in ("input_ids", "labels")}
        for g in grupos
        if g
    ]


def juntar(
    lote: list[dict[str, list[int]]], pad_id: int, linhas: int | None = None
) -> dict[str, Any]:
    """Padding à direita: pad_id nos ids, 0 na máscara, -100 nos rótulos. Com `linhas`, emenda os exemplos."""
    import torch

    if linhas:
        lote = em_linhas(lote, linhas)
    n = max(len(x["input_ids"]) for x in lote)
    ids = [x["input_ids"] + [pad_id] * (n - len(x["input_ids"])) for x in lote]
    lab = [x["labels"] + [IGNORAR] * (n - len(x["labels"])) for x in lote]
    mask = [[1] * len(x["input_ids"]) + [0] * (n - len(x["input_ids"])) for x in lote]
    return {
        "input_ids": torch.tensor(ids),
        "labels": torch.tensor(lab),
        "attention_mask": torch.tensor(mask),
    }


def fim_da_resposta(t: dict[str, Any], icfg: dict[str, Any]) -> str:
    """Token(s) que fecham a resposta no treino: `train.fim` ou, sem ele, o primeiro stop token da inferência.

    Os dois juntos (<|im_end|></s>) servem para qualquer avaliador: o tokenizer do Lumi diz que o EOS é
    <|im_end|>, a config do modelo diz </s>. Quem para no primeiro nunca vê o segundo; quem só conhece </s>
    precisa que o modelo o escreva, senão a resposta se repete até o limite de tokens (visto no EXP-002)."""
    return "".join(t.get("fim") or icfg["stop_tokens"][:1])


def passos_de_avaliacao(t: dict[str, Any], n_treino: int) -> int:
    """`eval_steps: epoca` avalia no fim de cada época, qualquer que seja o tamanho dos dados; um número vale como está."""
    v = t.get("eval_steps", t["save_steps"])
    return math.ceil(n_treino / (t["batch_size"] * t["grad_accum"])) if v == "epoca" else int(v)


def salvar_por_epoca(transformers: Any, out: Path) -> Any:
    """Grava o adapter no fim de cada época em out/epoca-N: os checkpoints de passo giram
    (save_total_limit) e não caem na virada da época, e escolher épocas pede um adapter por época."""

    class SalvarPorEpoca(transformers.TrainerCallback):
        def on_epoch_end(self, args, state, control, model=None, **kwargs):
            destino = out / f"epoca-{round(state.epoch)}"
            model.save_pretrained(destino)
            log.info("época %s: adapter em %s", round(state.epoch), destino)

    return SalvarPorEpoca()


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/train/lora_bf16.yaml")
    p.add_argument(
        "--limit", type=int, help="só os N primeiros pares de treino e de validação"
    )
    p.add_argument(
        "--snapshot", help="pasta local do modelo (padrão: cache do Hugging Face)"
    )
    p.add_argument("--device", help="sobrepõe o device da config (cpu para teste)")
    p.add_argument("--output-dir", help="sobrepõe output_dir da config")
    p.add_argument(
        "--resume",
        action="store_true",
        help="retoma do último checkpoint em output_dir",
    )
    a = p.parse_args(argv)
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        os.environ.pop(k, None)

    import torch
    import transformers
    import yaml
    from peft import LoraConfig, get_peft_model

    from src.model.load import carregar

    cfg = yaml.safe_load(Path(a.config).read_text())
    icfg = yaml.safe_load(Path(cfg["infer_config"]).read_text())
    t, lc = cfg["train"], cfg["lora"]
    device = a.device or cfg["device"]
    out = Path(a.output_dir or cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    transformers.set_seed(cfg["seed"])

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
    expansao, tipos_base = None, None
    if bn := cfg.get("blocos_novos"):  # MVP 7.6: blocos MLP novos, treinados por inteiro (src/model/expandir.py)
        from src.model.expandir import gravar, posicoes

        tipos_base = list(transformers.AutoConfig.from_pretrained(snap).layers_block_type)
        expansao = bn.get("depois_de") or posicoes(tipos_base, bn["n"])
        gravar(out, expansao, tipos_base)  # antes do treino: o epoca-N acha as posições na pasta de cima
    model, tok, info = carregar(
        snap, device=device, dtype=icfg["dtype"], chunk_size=t.get("chunk_size"), expansao=expansao
    )
    prompt = escolher(icfg, cfg["prompt"])
    fim = fim_da_resposta(t, icfg)
    treino, desc_t = tokenizar(
        tok,
        ler_pares(cfg["data"]["train"], a.limit),
        prompt,
        fim,
        t["max_seq_len"],
    )
    # sem data.val (modelo final, tudo vira treino) não há eval_loss: medir no próprio treino não diz nada
    val, desc_v = (
        tokenizar(
            tok, ler_pares(cfg["data"]["val"], a.limit), prompt, fim, t["max_seq_len"]
        )
        if cfg["data"].get("val")
        else ([], 0)
    )
    if not treino:
        raise RuntimeError("nenhum exemplo de treino coube em max_seq_len")
    log.info(
        "exemplos: treino %d (%d descartados), validação %d (%d descartados)",
        len(treino),
        desc_t,
        len(val),
        desc_v,
    )
    # conferência manual no teste da VM: a emenda prompt + resposta tem de ser o que o template faria
    p0 = ler_pares(cfg["data"]["train"], 1)[0]
    completo = tok.apply_chat_template(
        mensagens(prompt, p0["pergunta"])
        + [{"role": "assistant", "content": p0["resposta"].strip()}],
        tokenize=False,
        enable_thinking=False,
    )
    log.info("par 1 emendado:  %r", tok.decode(treino[0]["input_ids"])[-160:])
    log.info("par 1 template:  %r", completo[-160:])

    if t["gradient_checkpointing"]:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()  # com o base congelado, o checkpointing precisa de grad na entrada
    model.config.use_cache = False
    extra: dict[str, Any] = {}
    if expansao:
        from src.model.expandir import nomes_dos_novos

        novos = nomes_dos_novos(info["blocos_novos"])
        extra = {"modules_to_save": novos, "exclude_modules": novos}
        log.info("blocos novos %s, depois dos blocos %s da base: up_proj e down_proj treinados por inteiro",
                 info["blocos_novos"], expansao)
    model = get_peft_model(
        model,
        LoraConfig(
            r=lc["r"],
            lora_alpha=lc["alpha"],
            lora_dropout=lc["dropout"],
            target_modules=lc["target_modules"],
            task_type="CAUSAL_LM",
            **extra,
        ),
    )
    if expansao:  # pesos cheios em float32 no treino (o autocast faz a conta em bf16): passo pequeno não some no arredondamento
        from peft.utils import ModulesToSaveWrapper

        for mod in model.modules():
            if isinstance(mod, ModulesToSaveWrapper):
                mod.modules_to_save["default"].float()
    treinaveis, total = model.get_nb_trainable_parameters()
    log.info(
        "LoRA: %d de %d parâmetros treináveis (%.2f%%)",
        treinaveis,
        total,
        100 * treinaveis / total,
    )

    pad_id = (
        tok.pad_token_id
        if tok.pad_token_id is not None
        else tok.convert_tokens_to_ids(icfg["stop_tokens"][0])
    )
    args = transformers.TrainingArguments(
        output_dir=str(out),
        seed=cfg["seed"],
        learning_rate=t["lr"],
        num_train_epochs=t["epochs"],
        max_steps=t["max_steps"],
        per_device_train_batch_size=t["batch_size"],
        per_device_eval_batch_size=t["batch_size"],
        gradient_accumulation_steps=t["grad_accum"],
        warmup_steps=float(
            t["warmup_ratio"]
        ),  # transformers 5: float em [0, 1) = fração dos passos
        lr_scheduler_type=t["scheduler"],
        logging_steps=t["logging_steps"],
        save_strategy="steps",
        save_steps=t["save_steps"],
        save_total_limit=t["save_total_limit"],
        eval_strategy="steps" if val else "no",
        eval_steps=passos_de_avaliacao(t, len(treino)),
        bf16=icfg["dtype"] == "bfloat16",
        use_cpu=device == "cpu",
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        # lote com exemplos de tamanho parecido: menos posições gastas com padding
        train_sampling_strategy="group_by_length" if t.get("agrupar_por_tamanho") else "random",
    )
    trainer = transformers.Trainer(
        model=model,
        args=args,
        train_dataset=treino,
        eval_dataset=val or None,
        data_collator=lambda lote: juntar(lote, pad_id, t.get("linhas")),
    )
    if t.get("salvar_por_epoca"):
        trainer.add_callback(salvar_por_epoca(transformers, out))
    t0 = time.perf_counter()
    retomar = None
    if a.resume:
        from transformers.trainer_utils import get_last_checkpoint

        retomar = get_last_checkpoint(str(out))
        log.info("retomando de %s", retomar or "nenhum checkpoint: começando do zero")
    resultado = trainer.train(resume_from_checkpoint=retomar)
    model.save_pretrained(out)  # PeftModel grava só o adapter

    hist = [h for h in trainer.state.log_history if "loss" in h or "eval_loss" in h]
    with (out / "loss.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["step", "loss", "eval_loss"])
        for h in hist:
            w.writerow([h.get("step"), h.get("loss", ""), h.get("eval_loss", "")])
    resumo = {
        "exemplos_treino": len(treino),
        "exemplos_val": len(val),
        "descartados": desc_t + desc_v,
        "passos": trainer.state.global_step,
        "train_loss": round(resultado.training_loss, 4),
        "s": round(time.perf_counter() - t0, 1),
        "treinaveis": treinaveis,
        "carga": info,
        "parcial": bool(a.limit),
        "config": a.config,
        "prompt": cfg["prompt"],
        "linhas": t.get("linhas"),
        "fim": fim,
        "revision": icfg["revision"],
    }
    (out / "train.json").write_text(
        json.dumps(resumo, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    log.info("adapter em %s: %s", out, json.dumps(resumo, ensure_ascii=False))
    return 0 if torch.isfinite(torch.tensor(resultado.training_loss)) else 1


if __name__ == "__main__":
    sys.exit(main())
