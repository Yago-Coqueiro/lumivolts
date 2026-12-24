"""Escreve o model card, confere a pasta do modelo e publica no Hugging Face, devolvendo o SHA completo (MVP 7).

  python -m src.model.publicar --config configs/publicar/modelo.yaml --pasta outputs/fundido --dry-run   # não envia
  python -m src.model.publicar --config configs/publicar/modelo.yaml --pasta outputs/fundido

O repositório é criado antes, à mão, pelo dono da conta: o token só precisa de escrita nele. O token vem de HF_TOKEN ou,
com --token-stdin, da entrada padrão: na VM ele não vira argumento, variável de ambiente nem arquivo.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

import yaml

log = logging.getLogger("publicar")
SEGREDO = re.compile(r"\b(hf_[A-Za-z0-9]{20,}|KGAT_\w{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_\w{20,})")
CAMPO = re.compile(r"\{(\w+)\}")
TEXTO = {".md", ".json", ".py", ".jinja", ".yaml", ".txt"}


def tabela(resultados: list[dict[str, str]]) -> str:
    linhas = ["| Modelo | Perguntas | Token F1 | ANEEL | CEMIG |", "| --- | --- | --- | --- | --- |"]
    for r in resultados:
        m = json.loads(Path(r["metrics"]).read_text(encoding="utf-8"))
        fontes = [m.get("por_fonte", {}).get(f, {}).get("token_f1") for f in ("aneel", "cemig")]
        linhas.append(f"| {r['nome']} | {m['n']} | " + " | ".join(_num(x) for x in (m["token_f1"], *fontes)) + " |")
    return "\n".join(linhas)


def tabela_professores(lista: list[dict[str, str]]) -> str:
    """Os modelos professores com revisão, licença e papel. Lista vazia vira texto vazio, e o cartão recusa."""
    if not lista:
        return ""
    linhas = ["| Modelo | Revisão | Licença | Papel |", "| --- | --- | --- | --- |"]
    linhas += [f"| [{p['nome']}](https://huggingface.co/{p['repo']}) | `{p['revisao'][:8]}` | {p['licenca']} | {p['papel']} |" for p in lista]
    return "\n".join(linhas)


def _num(x: float | None) -> str:
    return "—" if x is None else f"{x:.3f}".replace(".", ",")


def cartao(molde: str, cfg: dict[str, Any], manifesto: dict[str, Any], versoes: dict[str, str]) -> str:
    """O model card com os números do manifesto e das avaliações. Campo sem valor é erro, não um buraco no texto."""
    campos = {
        "repo": cfg["repo"], "nome": cfg["nome"], "codigo": cfg["codigo"], "dados": cfg["dados"],
        "base": manifesto["base"]["modelo"], "revisao": manifesto["base"]["revisao"], "commit": manifesto["commit_do_codigo"],
        "r": manifesto["lora"]["r"], "alpha": manifesto["lora"]["alpha"], "blocos": manifesto["arquitetura"]["blocos"],
        "ajustados": manifesto["pesos"]["tensores_ajustados"], "iguais": manifesto["pesos"]["tensores_identicos_ao_original"],
        "resultados": tabela(cfg["resultados"]), "professores": tabela_professores(cfg.get("professores", [])), **versoes,
    }
    if vazios := [k for k, v in campos.items() if v in (None, "", "a definir")]:
        raise ValueError(f"sem valor para o model card: {', '.join(vazios)}")
    return CAMPO.sub(lambda m: str(campos[m.group(1)]) if m.group(1) in campos else m.group(0), molde)


def problemas(pasta: Path, obrigatorios: list[str]) -> list[str]:
    """O que impede de publicar: arquivo que falta ou sobra, arquivo pela metade, segredo em arquivo de texto."""
    arquivos = {p.relative_to(pasta).as_posix(): p for p in pasta.rglob("*") if p.is_file()}
    saida = [f"falta {x}" for x in obrigatorios if x not in arquivos]
    for nome, p in sorted(arquivos.items()):
        if p.suffix in {".parcial", ".baixando", ".env", ".log"} or p.name.startswith("."):
            saida.append(f"não deveria estar aqui: {nome}")
        elif p.suffix in TEXTO and SEGREDO.search(p.read_text(encoding="utf-8", errors="replace")):
            saida.append(f"parece ter um token: {nome}")
    return saida


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while bloco := fh.read(1 << 22):
            h.update(bloco)
    return h.hexdigest()


def publicar(pasta: Path, repo: str, mensagem: str, token: str) -> str:
    """Envia a pasta e confere, na revisão publicada, o tamanho de tudo e o sha256 dos pesos. Devolve o SHA do commit."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    sha = api.upload_folder(repo_id=repo, folder_path=str(pasta), commit_message=mensagem).oid
    la = {s.rfilename: s for s in api.model_info(repo, revision=sha, files_metadata=True).siblings}
    for p in sorted(x for x in pasta.rglob("*") if x.is_file()):
        nome = p.relative_to(pasta).as_posix()
        if nome not in la or la[nome].size != p.stat().st_size:
            raise RuntimeError(f"{nome} chegou diferente ao Hugging Face")
        if la[nome].lfs and la[nome].lfs.sha256 != sha256(p):
            raise RuntimeError(f"{nome}: sha256 diferente no Hugging Face")
    return sha


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--pasta", type=Path, required=True, help="saída do src.model.fundir")
    p.add_argument("--mensagem", default="Modelo completo, com o LoRA somado")
    p.add_argument("--dry-run", action="store_true", help="escreve o model card e confere a pasta, sem enviar")
    p.add_argument("--token-stdin", action="store_true", help="lê o token da entrada padrão")
    a = p.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    manifesto = json.loads((a.pasta / "manifesto_arquitetura.json").read_text(encoding="utf-8"))
    import torch
    import transformers

    versoes = {"torch": torch.__version__.split("+")[0], "transformers": transformers.__version__}
    texto = cartao(Path(cfg["cartao"]).read_text(encoding="utf-8"), cfg, manifesto, versoes)
    (a.pasta / "README.md").write_text(texto, encoding="utf-8", newline="\n")
    if ruins := problemas(a.pasta, cfg["obrigatorios"]):
        log.error("não publico: %s", "; ".join(ruins))
        return 1
    log.info("pasta conferida: %d arquivos", sum(x.is_file() for x in a.pasta.rglob("*")))
    if a.dry_run:
        return 0
    token = sys.stdin.readline().strip() if a.token_stdin else os.environ.get("HF_TOKEN", "")
    if not token:
        log.error("falta o token: HF_TOKEN no ambiente ou --token-stdin")
        return 1
    sha = publicar(a.pasta, cfg["repo"], a.mensagem, token)
    log.info("publicado: https://huggingface.co/%s/tree/%s", cfg["repo"], sha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
