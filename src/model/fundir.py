"""Soma o LoRA ao Lumi e grava o modelo completo que o regulamento pede (MVP 7).

  python -m src.model.fundir --adapter outputs/exp-004/epoca-4 --out outputs/fundido
  python -m src.model.fundir --adapter <adapter do mini> --snapshot outputs/mini --out <pasta>     # teste em CPU

O modelo não é carregado: o safetensors original é copiado tensor a tensor, no mesmo cabeçalho e na mesma ordem, e só
os pesos que o LoRA treinou são recalculados (peso + escala x B·A, em float32, arredondado uma vez para o tipo original).
Assim o arquivo entregue tem a estrutura exata do Lumi, os pesos não treinados ficam idênticos byte a byte, e a RAM usada
é a do maior tensor. Junto vai o manifesto de arquitetura. Tokenizer e template são cópias; o código do modelo ganha só a
proteção da carga (proteger_carga).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from src.model.load import DTYPES, arquivos_de_pesos, ler_cabecalho, regras_de_renomear

log = logging.getLogger("fundir")

PREFIXO_PEFT = "base_model.model."
FAMILIAS = {"M": "mamba2", "-": "mlp", "*": "atencao"}  # hybrid_override_pattern do Lumi, um caractere por bloco
PEDACO = 64 * 1024 * 1024
FORA = {"README.md", ".gitattributes"}  # o model card é nosso
INICIO_PESOS = '    def _init_weights(self, module):\n        """Initialize the weights."""\n'
GUARDA = """        if any(getattr(p, "_is_hf_initialized", False) for p in module.parameters()):
            return  # LumiVolts: peso lido do checkpoint, não reinicializar
"""
SEM_SUPORTE = {"use_dora": False, "use_rslora": False, "fan_in_fan_out": False, "bias": "none", "modules_to_save": None}


def ler_adapter(pasta: Path) -> tuple[dict[str, Any], dict[str, tuple[Any, Any]]]:
    """(adapter_config, {módulo: (A, B)}), com os nomes de módulo do modelo carregado. Só LoRA simples."""
    from safetensors import safe_open

    cfg = json.loads((pasta / "adapter_config.json").read_text(encoding="utf-8"))
    if ruins := [k for k, v in SEM_SUPORTE.items() if cfg.get(k, v) not in (v, [] if v is None else v)]:
        raise ValueError(f"adapter com {', '.join(ruins)}: esta fusão só cobre LoRA simples")
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        raise ValueError("adapter com r ou alpha por módulo: esta fusão usa um só")
    partes: dict[str, dict[str, Any]] = {}
    with safe_open(str(pasta / "adapter_model.safetensors"), framework="pt") as f:
        for chave in f.keys():  # noqa: SIM118 — safe_open não é um dict
            m = re.fullmatch(re.escape(PREFIXO_PEFT) + r"(.+)\.lora_([AB])\.weight", chave)
            if not m:
                raise ValueError(f"peso inesperado no adapter: {chave}")
            partes.setdefault(m.group(1), {})[m.group(2)] = f.get_tensor(chave)
    if faltam := [k for k, v in partes.items() if set(v) != {"A", "B"}]:
        raise ValueError(f"adapter sem o par A/B em {faltam[0]}")
    return cfg, {k: (v["A"], v["B"]) for k, v in partes.items()}


def somar(peso: Any, a: Any, b: Any, escala: float) -> Any:
    """Conta em float32 e arredonda uma vez só para o tipo do peso."""
    return (peso.float() + escala * (b.float() @ a.float())).to(peso.dtype)


def modulo_de(chave: str, regras: list[tuple[str, str]]) -> str:
    """Nome do módulo no modelo carregado para uma chave do checkpoint: backbone.layers.0.x.weight → model.layers.0.x."""
    for velho, novo in regras:
        chave = re.sub(velho, novo, chave)
    return chave.removesuffix(".weight")


def copiar_somando(origem: Path, destino: Path, deltas: dict[str, tuple[Any, Any]], escala: float,
                   regras: list[tuple[str, str]]) -> tuple[list[str], int, str]:
    """Grava `destino` com o cabeçalho de `origem`. Devolve (módulos somados, tensores copiados, sha256 do arquivo)."""
    import torch

    cab = sorted(ler_cabecalho(origem).items(), key=lambda kv: kv[1][2])
    somados, copiados, h = [], 0, hashlib.sha256()
    with origem.open("rb") as fe, destino.open("wb") as fs:
        def escrever(dados: bytes) -> None:
            fs.write(dados)
            h.update(dados)

        def copiar_ate(fim: int) -> None:
            while (falta := fim - fe.tell()) > 0:
                bloco = fe.read(min(PEDACO, falta))
                if not bloco:
                    raise OSError(f"{origem.name} acabou antes do byte {fim}")
                escrever(bloco)

        for chave, (dt, shape, ini, fim) in cab:
            modulo = modulo_de(chave, regras)
            if modulo not in deltas or not chave.endswith(".weight"):
                copiar_ate(fim)
                copiados += 1
                continue
            copiar_ate(ini)  # cabeçalho ou folga antes do tensor
            peso = torch.frombuffer(bytearray(fe.read(fim - ini)), dtype=getattr(torch, DTYPES[dt])).reshape(shape)
            novo = somar(peso, *deltas[modulo], escala)
            escrever(novo.contiguous().view(torch.uint8).numpy().tobytes())
            somados.append(modulo)
        copiar_ate(origem.stat().st_size)
    if destino.stat().st_size != origem.stat().st_size:
        raise RuntimeError(f"{destino} ficou com tamanho diferente do original")
    return somados, copiados, h.hexdigest()


def sha256(caminho: Path) -> str:
    h = hashlib.sha256()
    with caminho.open("rb") as fh:
        while bloco := fh.read(PEDACO):
            h.update(bloco)
    return h.hexdigest()


def proteger_carga(arq: Path) -> None:
    """Em versões como a 5.3.0, a 5.5.0 e a 5.8.1 do transformers, com trust_remote_code, o código do Lumi sorteia de novo pesos que já vieram do arquivo:
    dt_bias vira aleatório e out_proj é dividido por raiz(42), sem aviso. A guarda pula o módulo já carregado."""
    codigo = arq.read_text(encoding="utf-8")
    if codigo.count(INICIO_PESOS) != 1:
        raise RuntimeError(f"{arq.name} mudou: não achei onde proteger a carga dos pesos")
    arq.write_text(codigo.replace(INICIO_PESOS, INICIO_PESOS + GUARDA), encoding="utf-8", newline="\n")


def copiar_o_resto(snap: Path, destino: Path, pesos: set[str], parada: list[int] | None) -> list[str]:
    """Tokenizer, template e config, sem mudar nada. O generation_config ganha os dois tokens de fim, e o código do
    modelo, a proteção da carga."""
    copiados = []
    for arq in sorted(snap.iterdir()):
        if arq.is_dir() or arq.name in pesos or arq.name in FORA:
            continue
        shutil.copyfile(arq, destino / arq.name)
        copiados.append(arq.name)
    if (modelagem := destino / "modeling_nemotron_h.py").exists():
        proteger_carga(modelagem)
    gc = destino / "generation_config.json"
    if parada and gc.exists():
        dados = json.loads(gc.read_text(encoding="utf-8"))
        dados["eos_token_id"] = parada
        gc.write_text(json.dumps(dados, indent=2) + "\n", encoding="utf-8")
    return copiados


def blocos(cfg: dict[str, Any]) -> list[str]:
    return [FAMILIAS[c] for c in cfg.get("hybrid_override_pattern", "")]


def manifesto(base: dict[str, Any], cfg_modelo: dict[str, Any], cfg_adapter: dict[str, Any], somados: list[str], copiados: int,
              adapter_sha: str, pesos_sha: dict[str, str], commit: str | None) -> dict[str, Any]:
    seq = blocos(cfg_modelo)
    return {
        "base": base,
        "arquitetura": {"classe": cfg_modelo.get("architectures"), "blocos": len(seq), "sequencia": seq,
                        "por_familia": {f: seq.count(f) for f in FAMILIAS.values() if f in seq},
                        "blocos_preservados": len(seq), "retencao": "100%", "mudancas_estruturais": [],
                        "codigo": "modeling_nemotron_h.py do Lumi, com duas linhas em _init_weights que impedem o transformers (5.3.0, 5.5.0, 5.8.1) "
                                  "de sortear de novo pesos já lidos do arquivo"},
        "pesos": {"inicializacao": "Todos os pesos partem do Lumi-4B. O treino ajustou só um LoRA, somado aos pesos no fim.",
                  "tensores_ajustados": len(somados), "tensores_identicos_ao_original": copiados, "modulos_ajustados": somados,
                  "sha256": pesos_sha},
        "lora": {"r": cfg_adapter["r"], "alpha": cfg_adapter["lora_alpha"], "modulos_alvo": sorted(cfg_adapter["target_modules"]),
                 "sha256_do_adapter": adapter_sha},
        "commit_do_codigo": commit,
    }


def commit_atual() -> str | None:
    if (arq := Path("COMMIT.txt")).exists():  # na VM não há git: o remoto.py grava o commit enviado
        return arq.read_text(encoding="utf-8").strip()
    r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return r.stdout.strip() or None


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/infer_oficial.yaml", help="de onde vêm o modelo base, a revisão e os tokens de fim")
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--snapshot", type=Path, help="pasta local do modelo base (padrão: cache do Hugging Face)")
    a = p.parse_args(argv)
    import yaml

    icfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    snap = a.snapshot
    if snap is None:
        from huggingface_hub import snapshot_download

        snap = Path(snapshot_download(icfg["model"], revision=icfg["revision"], token=False))
    a.out.mkdir(parents=True, exist_ok=True)
    if any(a.out.iterdir()):
        raise SystemExit(f"{a.out} não está vazia: use outra pasta")
    cfg_adapter, deltas = ler_adapter(a.adapter)
    cfg_modelo = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    regras, escala = regras_de_renomear(cfg_modelo.get("model_type")), cfg_adapter["lora_alpha"] / cfg_adapter["r"]
    somados, copiados, pesos_sha = [], 0, {}
    for arq in arquivos_de_pesos(snap):
        s, c, sha = copiar_somando(snap / arq, a.out / arq, deltas, escala, regras)
        somados, copiados, pesos_sha[arq] = somados + s, copiados + c, sha
    if faltam := sorted(set(deltas) - set(somados)):
        raise RuntimeError(f"{len(faltam)} módulos do adapter não existem no modelo base (ex.: {faltam[0]})")
    copiar_o_resto(snap, a.out, set(pesos_sha), _ids(snap, icfg["stop_tokens"]))
    m = manifesto({"repo": icfg["model"], "revisao": icfg["revision"]}, cfg_modelo, cfg_adapter, somados, copiados,
                  sha256(a.adapter / "adapter_model.safetensors"), pesos_sha, commit_atual())
    (a.out / "manifesto_arquitetura.json").write_text(json.dumps(m, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log.info("modelo completo em %s: %d tensores somados, %d idênticos ao original", a.out, len(somados), copiados)
    return 0


def _ids(snap: Path, tokens: list[str]) -> list[int]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(snap)
    return sorted({tok.convert_tokens_to_ids(t) for t in [*tokens, "</s>"]})


if __name__ == "__main__":
    sys.exit(main())
