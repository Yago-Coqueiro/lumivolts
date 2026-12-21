"""Opera a VM do CEIA pela API do JupyterHub, sem navegador (docs/infra/vm.md).

Uso (login e senha saem do .env local: JH_URL, JH_USER, JH_PASS; nunca são impressos):
  python scripts/vm/remoto.py codigo                          # manda src/, scripts/ e configs/ do último commit
  python scripts/vm/remoto.py turnos                          # turnos reservados e livres
  python scripts/vm/remoto.py ligar                           # liga o servidor, se o turno atual é nosso
  python scripts/vm/remoto.py ligar --vaga-livre              # ou numa vaga sobrando do turno em andamento
  python scripts/vm/remoto.py reservar "22/12 12:00"          # reserva um turno (o serviço confere os limites)
  python scripts/vm/remoto.py religar "22/12 00:00" --vaga-livre   # espera o fim do turno, religa e recomeça a fila
  python scripts/vm/remoto.py status                          # disco, RAM, GPU e jobs
  python scripts/vm/remoto.py exec "tail -5 reports/fila/fila.log"      # um comando na pasta do projeto
  python scripts/vm/remoto.py exec --arquivo diag.sh          # um script local inteiro
  python scripts/vm/remoto.py subir configs/x.yaml configs/x.yaml
  python scripts/vm/remoto.py baixar outputs/eval/base/preds.jsonl outputs/eval/base/preds.jsonl
Caminhos remotos são relativos à pasta do projeto na VM: JH_PROJETO no .env (padrão: nlp-desafio). O time divide a
mesma conta, então cada pessoa usa a sua pasta e ninguém troca o código embaixo do job do outro. Cópias nos dois
sentidos conferem o sha256. O `exec` abre um terminal próprio e fecha só ele: nada que outra pessoa iniciou é
encerrado. Job longo: use scripts/vm/fila.sh.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import html
import json
import logging
import os
import re
import shlex
import ssl
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

log = logging.getLogger("remoto")

PROJETO = "nlp-desafio"  # padrão; cada pessoa pode ter a sua pasta (JH_PROJETO no .env)
CODIGO = ("src", "scripts", "configs")
PEDACO = 700 * 1024  # o proxy do hub recusa corpo acima de 1 MB (erro 413), e o base64 cresce 4/3
_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07|\x1b[=>]")


def ler_env(caminho: Path) -> dict[str, str]:
    """Pares CHAVE=valor do .env; variáveis já definidas no ambiente ganham."""
    pares: dict[str, str] = {}
    if caminho.exists():
        for linha in caminho.read_text(encoding="utf-8").splitlines():
            chave, sep, valor = linha.strip().partition("=")
            if sep and not chave.startswith("#"):
                pares[chave.strip()] = valor.strip().strip("\"'")
    return {**pares, **{k: v for k, v in os.environ.items() if k.startswith("JH_")}}


def limpar_terminal(texto: str) -> str:
    """Tira cores e controles do terminal; fica só o texto que o comando imprimiu."""
    return _ANSI.sub("", texto).replace("\r\n", "\n").replace("\r", "\n")


def sha256(caminho: Path) -> str:
    h = hashlib.sha256()
    with caminho.open("rb") as fh:
        while bloco := fh.read(1024 * 1024):
            h.update(bloco)
    return h.hexdigest()


class Vm:
    """Sessão autenticada no hub. O login passa pelo Keycloak do CEIA, no mesmo domínio."""

    def __init__(self, url: str, usuario: str, senha: str, projeto: str = PROJETO) -> None:
        import requests
        import truststore

        truststore.inject_into_ssl()  # usa os certificados do sistema: a verificação de TLS continua ligada
        self.base, self.usuario, self.projeto = url.rstrip("/"), usuario, projeto
        self.s = requests.Session()
        self.s.headers["User-Agent"] = "Mozilla/5.0"
        r = self.s.get(f"{self.base}/hub/oauth_login?next=%2Fhub%2Fhome", timeout=60)
        r.raise_for_status()
        achou = re.search(r'<form[^>]+action="([^"]+)"', r.text)
        if not achou:
            raise SystemExit("a página de login mudou: não achei o formulário")
        acao = html.unescape(achou.group(1))
        if urlsplit(acao).scheme != "https" or urlsplit(acao).netloc != urlsplit(self.base).netloc:
            raise SystemExit("o formulário de login aponta para outro domínio: parei sem enviar a senha")
        r = self.s.post(acao, data={"username": usuario, "password": senha, "credentialId": ""}, timeout=60)
        if "/hub/" not in r.url:
            raise SystemExit("login recusado: confira JH_USER e JH_PASS no .env")
        self.raiz = f"{self.base}/user/{usuario}"
        self.ligado = self.abrir()

    def abrir(self) -> bool:
        """Entra no servidor do usuário (cria o cookie dele); False se está desligado."""
        r = self.s.get(f"{self.raiz}/lab", timeout=60)
        return r.ok and r.url.startswith(self.raiz)

    def _xsrf(self, caminho: str = "") -> dict[str, str]:
        """O _xsrf do serviço pedido: o hub, as reservas e o servidor do usuário têm um cookie cada."""
        valores = {c.path: c.value for c in self.s.cookies if c.name == "_xsrf"}
        return {"X-XSRFToken": valores.get(caminho or f"/user/{self.usuario}/", next(iter(valores.values()), ""))}

    def turnos(self) -> list[dict[str, Any]]:
        r = self.s.get(f"{self.base}/services/reservas/api/slots", timeout=60)
        r.raise_for_status()
        return r.json()["slots"]

    def pode_ligar(self, vaga_livre: bool = False) -> bool:
        """No nosso turno; com vaga_livre, também num turno em andamento com vaga sobrando, que o serviço de reservas
        deixa qualquer pessoa usar sem reserva (é o botão "Iniciar servidor" da página dele)."""
        return any(t["em_andamento"] and (t["minha"] or (vaga_livre and t["vagas"] > t["ocupadas"])) for t in self.turnos())

    def reservar(self, inicio: float) -> None:
        """Reserva o turno que começa em `inicio`, como o botão da página de reservas (o serviço confere os limites)."""
        self.s.get(f"{self.base}/services/reservas/", timeout=60)  # cookie _xsrf do serviço
        r = self.s.post(f"{self.base}/services/reservas/api/reserva", json={"inicio": inicio}, timeout=60,
                        headers={**self._xsrf("/services/reservas/"), "X-Requested-With": "fetch"})
        if not r.ok:
            raise SystemExit(f"o serviço recusou a reserva: HTTP {r.status_code} {r.text[:300]}")

    def servidor(self) -> str | float:
        """"desligado", "subindo" ou o instante (timestamp) em que o servidor ligado começou."""
        r = self.s.get(f"{self.base}/hub/api/users/{self.usuario}", headers=self._xsrf("/hub/"), timeout=60)
        r.raise_for_status()
        s = (r.json().get("servers") or {}).get("")
        if not s:
            return "desligado"
        if s.get("pending") or not s.get("ready") or not s.get("started"):
            return "subindo"
        return datetime.fromisoformat(s["started"]).timestamp()  # Python 3.11+ entende o "Z" do hub

    def ligar(self, espera: float = 300, vaga_livre: bool = False) -> None:
        """Liga o servidor pelo hub. Só no nosso turno (ou numa vaga livre, se pedida); não faz nada se já está ligado."""
        if self.ligado:
            return
        if not self.pode_ligar(vaga_livre):
            raise SystemExit("o turno atual não está reservado para o time" + ("" if vaga_livre else " (--vaga-livre usa uma vaga sobrando)")
                             + ": veja `turnos`")
        r = self.s.post(f"{self.base}/hub/api/users/{self.usuario}/server", headers=self._xsrf("/hub/"), json={},
                        timeout=120)
        if r.status_code not in (201, 202):
            raise RuntimeError(f"o hub não ligou o servidor: HTTP {r.status_code} {r.text[:300]}")
        limite = time.monotonic() + espera
        while not (ligou := self.abrir()) and time.monotonic() < limite:
            time.sleep(5)
        self.ligado = ligou
        if not ligou:
            raise TimeoutError(f"o servidor não respondeu em {espera:.0f} s")

    def api(self, metodo: str, caminho: str, **kw: Any) -> Any:
        r = self.s.request(metodo, f"{self.raiz}/api/{caminho}", headers=self._xsrf(), timeout=300, **kw)
        if not r.ok:
            raise RuntimeError(f"{metodo} api/{caminho.split('?')[0]}: HTTP {r.status_code} {r.text[:200]}")
        return r.json() if r.content else None

    def exec(self, comando: str, timeout: float = 120) -> tuple[int, str]:
        """(código de saída, saída) do comando rodado na pasta do projeto, num terminal criado só para isso."""
        import truststore
        import websocket

        marca = uuid.uuid4().hex[:12]
        script = f"/tmp/remoto_{marca}.sh"
        corpo = base64.b64encode(f"mkdir -p ~/{self.projeto} && cd ~/{self.projeto} || exit 97\n{comando}\n".encode()).decode()
        nome = self.api("POST", "terminals")["name"]
        cookies = "; ".join(f"{c.name}={c.value}" for c in self.s.cookies)
        ws = websocket.create_connection(
            f"{self.raiz.replace('https://', 'wss://')}/terminals/websocket/{quote(nome)}",
            cookie=cookies, origin=self.base, timeout=30,
            sslopt={"context": truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)})
        saida, inicio, fim = "", f"__INI_{marca}__", re.compile(rf"__FIM_{marca}_(\d+)__")
        try:
            linhas = [f"stty -echo; : > {script}"]
            linhas += [f"printf %s '{corpo[i:i + 900]}' >> {script}" for i in range(0, len(corpo), 900)]
            linhas += [(f"echo __INI_{marca}_\"_\"; base64 -d < {script} > {script}.x; bash {script}.x < /dev/null; "
                       f"echo __FIM_{marca}_$?__; rm -f {script} {script}.x")]
            for linha in linhas:
                ws.send(json.dumps(["stdin", linha + "\r"]))
            limite = time.monotonic() + timeout
            while not (achou := fim.search(saida)):
                if time.monotonic() > limite:
                    raise TimeoutError(f"sem resposta em {timeout:.0f} s; fim da saída:\n{limpar_terminal(saida)[-800:]}")
                ws.settimeout(max(0.5, min(20.0, limite - time.monotonic())))
                try:
                    tipo, *resto = json.loads(ws.recv())
                except websocket.WebSocketTimeoutException:
                    continue
                if tipo == "stdout":
                    saida += resto[0]
        finally:
            ws.close()
            self.api("DELETE", f"terminals/{quote(nome)}")
        texto = limpar_terminal(saida[: achou.start()])
        return int(achou.group(1)), texto.split(inicio, 1)[-1].strip("\n")

    def _sha_remoto(self, caminhos: list[str]) -> dict[str, str]:
        _, saida = self.exec("sha256sum " + " ".join(shlex.quote(c) for c in caminhos), timeout=600)
        return {nome.strip(): h for h, _, nome in (x.partition("  ") for x in saida.splitlines())}

    def subir(self, pares: list[tuple[Path, str]]) -> dict[str, str]:
        """Envia em pedaços e confere o sha256 de todos na VM. Devolve {remoto: sha256}.

        Arquivo grande que encolhe com gzip (jsonl encolhe 4 vezes) sobe comprimido e é aberto na VM."""
        pastas = sorted({Path(r).parent.as_posix() for _, r in pares})
        self.exec("mkdir -p " + " ".join(shlex.quote(p) for p in pastas))
        comprimidos = []
        for local, remoto in pares:
            dados = local.read_bytes()
            if len(dados) > PEDACO and len(menor := gzip.compress(dados)) < 0.8 * len(dados):
                dados, remoto = menor, f"{remoto}.gz"
                comprimidos.append(remoto)
            pedacos = [dados[i:i + PEDACO] for i in range(0, len(dados), PEDACO)] or [b""]
            for i, bloco in enumerate(pedacos, 1):
                corpo = {"type": "file", "format": "base64", "content": base64.b64encode(bloco).decode()}
                if len(pedacos) > 1:
                    corpo["chunk"] = -1 if i == len(pedacos) else i  # type: ignore[assignment]
                self.api("PUT", f"contents/{self.projeto}/{quote(remoto)}", json=corpo)
        if comprimidos:
            self.exec("gzip -df " + " ".join(shlex.quote(r) for r in comprimidos))
        local_sha, remoto_sha = {r: sha256(x) for x, r in pares}, self._sha_remoto([r for _, r in pares])
        if ruins := [r for r, h in local_sha.items() if remoto_sha.get(r) != h]:
            raise RuntimeError(f"sha256 diferente depois do envio: {', '.join(ruins)}")
        return local_sha

    def baixar(self, pares: list[tuple[str, Path]]) -> dict[str, str]:
        """Baixa em fluxo (serve para adapters e modelos) e confere o sha256 com o da VM."""
        na_vm = self._sha_remoto([r for r, _ in pares])
        if faltam := [r for r, _ in pares if r not in na_vm]:
            raise FileNotFoundError(f"não existe na VM: {', '.join(faltam)}")
        for remoto, local in pares:
            local.parent.mkdir(parents=True, exist_ok=True)
            parcial = local.with_name(local.name + ".baixando")
            with self.s.get(f"{self.raiz}/files/{self.projeto}/{quote(remoto)}", stream=True, timeout=300) as r:
                r.raise_for_status()
                with parcial.open("wb") as fh:
                    for bloco in r.iter_content(1024 * 1024):
                        fh.write(bloco)
            if sha256(parcial) != na_vm[remoto]:
                raise RuntimeError(f"{remoto}: sha256 diferente depois do download")
            parcial.replace(local)
        return na_vm

    def codigo(self, ref: str = "HEAD") -> str:
        """Manda src/, scripts/ e configs/ de um commit: o que roda na VM tem sempre um commit que reproduz.

        O tar cria arquivos novos em vez de escrever por cima, então um script que está rodando continua inteiro."""
        sha = subprocess.run(["git", "rev-parse", "--short", ref], capture_output=True, text=True, check=True).stdout.strip()
        pacote = subprocess.run(["git", "archive", "--format=tar.gz", ref, *CODIGO], capture_output=True, check=True).stdout
        with tempfile.TemporaryDirectory() as pasta:
            local = Path(pasta) / "codigo.tar.gz"
            local.write_bytes(pacote)
            self.subir([(local, "codigo.tar.gz")])
        codigo, saida = self.exec(f"tar xzf codigo.tar.gz && rm codigo.tar.gz && echo {sha} > COMMIT.txt && cat COMMIT.txt")
        if codigo or saida.strip() != sha:
            raise RuntimeError(f"o código não foi extraído na VM: {saida[-300:]}")
        return sha


STATUS = r"""
echo "agora (BRT): $(TZ=America/Sao_Paulo date '+%d/%m %H:%M')"
echo "disco livre: $(df -h /home/jovyan | tail -1 | awk '{print $4}')"
echo "GPU: $(nvidia-smi --query-gpu=name,utilization.gpu --format=csv,noheader 2>/dev/null)"
python3 - <<'PY'
import os, pathlib, time
gb = lambda p: int(pathlib.Path(p).read_text()) / 2**30
stat = dict(x.split() for x in pathlib.Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())
print(f"RAM: {int(stat['anon']) / 2**30:.1f} GB de processos, {gb('/sys/fs/cgroup/memory.current'):.1f} com cache,"
      f" limite {gb('/sys/fs/cgroup/memory.max'):.1f}")
ligado = float(pathlib.Path('/proc/uptime').read_text().split()[0])
print("jobs:")
for d in sorted((x for x in os.listdir('/proc') if x.isdigit()), key=int):  # a imagem da VM não tem ps
    try:
        args = pathlib.Path(f'/proc/{d}/cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace').strip()
        campos = pathlib.Path(f'/proc/{d}/stat').read_text().rsplit(')', 1)[1].split()
        rss = int(campos[21]) * os.sysconf('SC_PAGE_SIZE') / 2**30
        idade = ligado - int(campos[19]) / os.sysconf('SC_CLK_TCK')
    except (OSError, IndexError):
        continue
    if any(x in args for x in ('-m src.', 'scripts/', 'llama-', 'fila.sh')) and 'remoto_' not in args:
        print(f"  pid {d} há {idade / 60:.0f} min, {rss:.1f} GB: {args[:150]}")
PY
"""


def hora(ts: float) -> str:
    return time.strftime("%d/%m %H:%M", time.gmtime(ts - 3 * 3600))  # Brasília, sem horário de verão


ANTECEDENCIA = 600  # o serviço de reservas liga o servidor até 10 min antes do turno
FILA = "nohup setsid bash scripts/vm/fila.sh > /dev/null 2>&1 & sleep 5; tail -n 2 reports/fila/fila.log"


def religar(entrar: Any, depois: float, vaga_livre: bool, prazo: float = 1800, pausa: float = 60) -> str:
    """Depois do fim de um turno: espera o servidor do turno anterior cair, liga outro e recomeça a fila, que retoma
    o job que caiu no meio. `entrar()` devolve uma sessão nova (Vm) a cada tentativa: o login pode ter expirado."""
    while time.time() < depois + pausa:
        time.sleep(min(30.0, max(0.0, depois + pausa - time.time())))
    limite = time.time() + prazo
    while time.time() < limite:
        vm = entrar()
        estado = vm.servidor()
        if isinstance(estado, float) and estado >= depois - ANTECEDENCIA:  # turno reservado liga até 10 min antes
            vm.ligado = vm.abrir()
            return vm.exec(FILA)[1]
        if estado == "desligado":
            try:
                vm.ligar(vaga_livre=vaga_livre)
                continue
            except (SystemExit, RuntimeError, TimeoutError) as erro:  # sem vaga ou hub ocupado: tenta de novo
                log.warning("ainda não liguei: %s", erro)
        time.sleep(pausa)  # subindo, ou o servidor do turno anterior ainda não caiu
    raise SystemExit(f"não consegui religar em {prazo / 60:.0f} min: ligue pelo hub e rode o comando da fila")


def conectar(env: Path, ligado: bool = True) -> Vm:
    cfg = ler_env(env)
    if falta := [k for k in ("JH_URL", "JH_USER", "JH_PASS") if not cfg.get(k)]:
        raise SystemExit(f"falta no {env}: {', '.join(falta)}")
    vm = Vm(cfg["JH_URL"], cfg["JH_USER"], cfg["JH_PASS"], cfg.get("JH_PROJETO") or PROJETO)
    if ligado and not vm.ligado:
        raise SystemExit("o servidor está desligado: rode `remoto.py ligar` (ou ligue em " + cfg["JH_URL"] + ")")
    return vm


def main(argv: list[str] | None = None) -> int:
    for fluxo in (sys.stdout, sys.stderr):
        fluxo.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--env", default=".env", help="arquivo com JH_URL, JH_USER e JH_PASS")
    sub = p.add_subparsers(dest="acao", required=True)
    sub.add_parser("turnos", help="turnos reservados e livres")
    lg = sub.add_parser("ligar", help="liga o servidor, se o turno atual é nosso")
    lg.add_argument("--vaga-livre", action="store_true", help="também numa vaga sobrando do turno em andamento, sem reserva")
    rs = sub.add_parser("reservar", help="reserva um turno: reservar '22/12 12:00'")
    rs.add_argument("inicio", help="dia e hora de início, em Brasília, como `turnos` mostra")
    rl = sub.add_parser("religar", help="depois do fim do turno: liga outro servidor e recomeça a fila")
    rl.add_argument("depois", help="início do turno novo, em Brasília, como `turnos` mostra: '22/12 00:00'")
    rl.add_argument("--vaga-livre", action="store_true", help="o turno novo não é nosso: usa uma vaga sobrando")
    sub.add_parser("status", help="disco, memória, GPU e jobs")
    c = sub.add_parser("codigo", help="manda src/, scripts/ e configs/ de um commit")
    c.add_argument("--ref", default="HEAD")
    e = sub.add_parser("exec", help="roda um comando na pasta do projeto")
    e.add_argument("comando", nargs="?")
    e.add_argument("--arquivo", help="script local com o comando")
    e.add_argument("--timeout", type=float, default=120)
    for nome in ("subir", "baixar"):
        c = sub.add_parser(nome, help=f"{nome} um ou mais arquivos: origem destino [origem destino ...]")
        c.add_argument("pares", nargs="+")
    a = p.parse_args(argv)
    if a.acao == "exec" and bool(a.comando) == bool(a.arquivo):
        p.error("exec precisa do comando ou de --arquivo (um dos dois)")
    if a.acao in ("subir", "baixar") and len(a.pares) % 2:
        p.error("informe origem e destino de cada arquivo")
    vm = conectar(Path(a.env), ligado=a.acao not in ("turnos", "ligar", "reservar", "religar"))
    if a.acao == "religar":
        turno = next((x for x in vm.turnos() if hora(x["inicio"]) == a.depois), None)
        if turno is None:
            raise SystemExit(f"nenhum turno começa em {a.depois}: veja `turnos`")
        log.info("espero %s para religar%s", a.depois, " numa vaga livre" if a.vaga_livre else "")
        saida = religar(lambda: conectar(Path(a.env), ligado=False), turno["inicio"], a.vaga_livre)
        log.info("servidor religado e fila recomeçada:\n%s", saida)
        return 0
    if a.acao == "turnos":
        for x in vm.turnos():
            dono = "NOSSO" if x["minha"] else f"{x['vagas'] - x['ocupadas']} vagas"
            sys.stdout.write(f"{hora(x['inicio'])} a {hora(x['fim'])}: {dono}{' (agora)' if x['em_andamento'] else ''}\n")
        return 0
    if a.acao == "reservar":
        turno = next((x for x in vm.turnos() if hora(x["inicio"]) == a.inicio), None)
        if turno is None:
            raise SystemExit(f"nenhum turno começa em {a.inicio}: veja `turnos`")
        if not turno["minha"]:
            vm.reservar(turno["inicio"])
        log.info("turno de %s reservado para o time", a.inicio)
        return 0
    if a.acao == "ligar":
        vm.ligar(vaga_livre=a.vaga_livre)
        log.info("servidor ligado")
        return 0
    if a.acao == "codigo":
        log.info("código do commit %s em ~/%s", vm.codigo(a.ref), vm.projeto)
        return 0
    if a.acao in ("status", "exec"):
        comando = STATUS if a.acao == "status" else a.comando or Path(a.arquivo).read_text(encoding="utf-8")
        codigo, saida = vm.exec(comando, timeout=getattr(a, "timeout", 120))
        sys.stdout.write(saida + "\n")
        return codigo
    pares = list(zip(a.pares[::2], a.pares[1::2]))
    if a.acao == "subir":
        feitos = vm.subir([(Path(o), d) for o, d in pares])
    else:
        feitos = vm.baixar([(o, Path(d)) for o, d in pares])
    for remoto, h in feitos.items():
        log.info("%s %s (sha256 %s)", a.acao, remoto, h[:16])
    return 0


if __name__ == "__main__":
    sys.exit(main())
