"""llama-server (llama.cpp) como processo filho: sobe com um GGUF do cache, responde em paralelo e desce.

Quem usa é src/data/fatos.py, para rodar geradores grandes em 4 bits, que não cabem na VM em bf16. O servidor escuta só
em 127.0.0.1, os pesos vêm do cache do Hugging Face (nenhum token é lido) e a saída segue um esquema JSON garantido
pela gramática do llama.cpp: não há JSON quebrado para consertar.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

log = logging.getLogger("servidor")


@dataclass(frozen=True)
class Resposta:
    texto: str
    tokens: int
    parou: bool  # False: bateu no limite de tokens, a saída pode estar cortada


def argumentos(cfg: dict[str, Any], gguf: Path) -> list[str]:
    """Linha de comando do llama-server. `contexto` é por conversa; o servidor recebe o total."""
    return [str(Path(cfg["binario"]).expanduser()), "-m", str(gguf), "--host", "127.0.0.1", "--port", str(cfg["porta"]),
            "-np", str(cfg["paralelo"]), "-c", str(cfg["contexto"] * cfg["paralelo"]), *map(str, cfg.get("args", []))]


def pesos(gerador: dict[str, Any]) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(gerador["repo"], gerador["arquivo"], revision=gerador["revision"], token=False,
                                local_files_only=True))


class Servidor:
    """`with Servidor(cfg, gguf, log_path) as s: s.chat(mensagens, ...)`. Só encerra o processo que ele mesmo abriu."""

    def __init__(self, cfg: dict[str, Any], gguf: Path | None, registro: Path | None = None) -> None:
        self.cfg, self.gguf, self.registro = cfg, gguf, registro
        self.url = f"http://127.0.0.1:{cfg['porta']}"
        self.proc: subprocess.Popen | None = None

    def __enter__(self) -> Self:
        if self.gguf is None:  # servidor já de pé (testes)
            return self
        for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
            os.environ.pop(k, None)
        t0 = time.perf_counter()
        saida = subprocess.DEVNULL
        if self.registro:
            self.registro.parent.mkdir(parents=True, exist_ok=True)
            saida = self.registro.open("ab")
        self.proc = subprocess.Popen(argumentos(self.cfg, self.gguf), stdout=saida, stderr=subprocess.STDOUT)
        while not self.pronto():
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server saiu com código {self.proc.returncode}: veja {self.registro}")
            if time.perf_counter() - t0 > self.cfg["espera_s"]:
                self.__exit__()
                raise TimeoutError(f"llama-server não respondeu em {self.cfg['espera_s']} s: veja {self.registro}")
            time.sleep(1)
        log.info("servidor pronto em %.0f s: %s", time.perf_counter() - t0, self.gguf.name)
        return self

    def __exit__(self, *_: object) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()

    def pronto(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.url}/health", timeout=5) as r:
                return r.status == 200
        except (urllib.error.URLError, OSError):
            return False

    def chat(self, mensagens: list[dict[str, str]], *, max_tokens: int, esquema: dict[str, Any], seed: int) -> Resposta:
        corpo = {
            "messages": mensagens, "max_tokens": max_tokens, "seed": seed, "cache_prompt": True, **self.cfg["amostragem"],
            "response_format": {"type": "json_schema", "json_schema": {"name": "saida", "strict": True, "schema": esquema}},
        }
        pedido = urllib.request.Request(f"{self.url}/v1/chat/completions", data=json.dumps(corpo).encode(),
                                        headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(pedido, timeout=self.cfg["resposta_s"]) as r:
            dados = json.load(r)
        escolha = dados["choices"][0]
        return Resposta(escolha["message"].get("content") or "", int(dados.get("usage", {}).get("completion_tokens", 0)),
                        escolha.get("finish_reason") == "stop")


def em_paralelo(itens: Iterable[Any], funcao: Callable[[Any], Any], paralelo: int) -> Iterator[tuple[Any, Any | None]]:
    """(item, resultado) na ordem em que terminam. Item que falha volta com None e fica para a retomada; servidor fora
    do ar derruba o job, porque nenhum dos seguintes daria certo."""
    itens = list(itens)
    with ThreadPoolExecutor(max_workers=paralelo) as pool:
        futuros = {pool.submit(funcao, x): x for x in itens}
        seguidas = 0
        for f in as_completed(futuros):
            try:
                yield futuros[f], f.result()
                seguidas = 0
            except Exception as exc:
                log.error("falhou: %s: %s", type(exc).__name__, exc)
                seguidas += 1
                if seguidas >= 3 * paralelo:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise RuntimeError("muitas falhas seguidas: o servidor caiu?") from exc
                yield futuros[f], None
