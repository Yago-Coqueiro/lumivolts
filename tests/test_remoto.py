"""Partes do remoto.py que não precisam da VM."""

import base64
import gzip
import hashlib
import importlib.util
import itertools
import os
import subprocess
import time
from pathlib import Path

import pytest

ESPEC = importlib.util.spec_from_file_location("remoto", Path("scripts/vm/remoto.py"))
remoto = importlib.util.module_from_spec(ESPEC)
ESPEC.loader.exec_module(remoto)


def test_env_le_o_arquivo_e_o_ambiente_ganha(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# comentário\nJH_URL=https://hub\nJH_PASS='a=b'\nVAZIA=\n", encoding="utf-8")
    monkeypatch.setenv("JH_URL", "https://outro")
    lido = remoto.ler_env(env)
    assert lido["JH_URL"] == "https://outro" and lido["JH_PASS"] == "a=b" and lido["VAZIA"] == ""


def test_falta_de_credencial_diz_a_chave_e_nao_o_valor(tmp_path, monkeypatch):
    for k in ("JH_URL", "JH_USER", "JH_PASS"):
        monkeypatch.delenv(k, raising=False)
    env = tmp_path / ".env"
    env.write_text("JH_URL=https://hub\nJH_PASS=segredo\n", encoding="utf-8")
    with pytest.raises(SystemExit) as erro:
        remoto.conectar(env)
    assert "JH_USER" in str(erro.value) and "segredo" not in str(erro.value)


def test_limpar_terminal_tira_cor_e_retorno_de_carro():
    assert remoto.limpar_terminal("\x1b[32mok\x1b[0m\r\nfim\x1b[?2004l") == "ok\nfim"


def test_hora_em_brasilia():
    assert remoto.hora(1797951600) == "22/12 12:00"  # 15:00 UTC


def test_sha256_confere_com_o_conteudo(tmp_path):
    arq = tmp_path / "x"
    arq.write_bytes(b"abc")
    assert remoto.sha256(arq) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


@pytest.mark.parametrize("args", [["exec"], ["subir", "so_a_origem"], ["exec", "ls", "--arquivo", "x.sh"]])
def test_argumentos_invalidos_param_antes_do_login(args):
    with pytest.raises(SystemExit):
        remoto.main(args)


@pytest.mark.parametrize("turnos, vaga_livre, pode", [
    ([{"em_andamento": True, "minha": True, "vagas": 9, "ocupadas": 9}], False, True),     # nosso turno, mesmo cheio
    ([{"em_andamento": True, "minha": False, "vagas": 9, "ocupadas": 2}], False, False),   # vaga livre só se pedida
    ([{"em_andamento": True, "minha": False, "vagas": 9, "ocupadas": 2}], True, True),
    ([{"em_andamento": True, "minha": False, "vagas": 9, "ocupadas": 9}], True, False),    # lotado
    ([{"em_andamento": False, "minha": True, "vagas": 9, "ocupadas": 0}], True, False),    # turno que ainda não começou
])
def test_ligar_so_no_nosso_turno_ou_em_vaga_livre_pedida(monkeypatch, turnos, vaga_livre, pode):
    vm = object.__new__(remoto.Vm)
    monkeypatch.setattr(vm, "turnos", lambda: turnos, raising=False)
    assert vm.pode_ligar(vaga_livre) is pode


def _vm_de_mentira(estados, recusas=0):
    feitos = []

    class Falsa:
        ligado = False

        def servidor(self):
            return next(estados)

        def ligar(self, vaga_livre=False):
            feitos.append(("ligar", vaga_livre))
            if sum(f[0] == "ligar" for f in feitos) <= recusas:
                raise SystemExit("sem vaga")

        def abrir(self):
            return True

        def exec(self, comando, timeout=120):
            feitos.append(("exec", comando))
            return 0, "fila começou"

    return Falsa, feitos


def test_religar_espera_o_servidor_velho_cair_liga_outro_e_recomeca_a_fila():
    depois = time.time() - 10
    entrar, feitos = _vm_de_mentira(iter([depois - 3600, "desligado", "subindo", depois + 30]))
    assert remoto.religar(entrar, depois, vaga_livre=True, pausa=0) == "fila começou"
    assert feitos == [("ligar", True), ("exec", remoto.FILA)]  # o servidor velho não ganha fila


def test_religar_tenta_de_novo_quando_falta_vaga_e_desiste_no_prazo():
    depois = time.time() - 10
    entrar, feitos = _vm_de_mentira(iter(["desligado", "desligado", depois + 1]), recusas=1)
    assert remoto.religar(entrar, depois, vaga_livre=True, pausa=0) == "fila começou"
    assert [f[0] for f in feitos] == ["ligar", "ligar", "exec"]
    entrar, _ = _vm_de_mentira(itertools.repeat("desligado"), recusas=10**9)
    with pytest.raises(SystemExit, match="não consegui religar"):
        remoto.religar(entrar, depois, vaga_livre=True, prazo=0.05, pausa=0)


def test_pacote_do_codigo_sai_de_um_commit():
    lista = subprocess.run(["git", "ls-tree", "-r", "--name-only", "HEAD", *remoto.CODIGO], capture_output=True, text=True, check=True)
    nomes = lista.stdout.splitlines()
    assert "src/train/sft.py" in nomes and not any(n.startswith("data/") or n.endswith(".env") for n in nomes)


def test_subir_manda_texto_grande_comprimido_e_confere_o_sha(tmp_path, monkeypatch):
    """Uma VM de mentira: junta os pedaços, abre o gzip quando mandam e devolve o sha256 do que ficou."""
    vm, disco, comandos = object.__new__(remoto.Vm), {}, []
    vm.projeto = "pasta"

    def api(metodo, caminho, json):
        disco[caminho] = disco.get(caminho, b"") + base64.b64decode(json["content"])

    def exec_(comando, timeout=120):
        comandos.append(comando)
        if comando.startswith("gzip -df "):
            for r in comando.split()[2:]:
                disco[f"contents/pasta/{r.removesuffix('.gz')}"] = gzip.decompress(disco.pop(f"contents/pasta/{r}"))
        return 0, ""

    monkeypatch.setattr(vm, "api", api, raising=False)
    monkeypatch.setattr(vm, "exec", exec_, raising=False)
    monkeypatch.setattr(vm, "_sha_remoto", lambda rs: {r: hashlib.sha256(disco[f"contents/pasta/{r}"]).hexdigest() for r in rs},
                        raising=False)
    texto, binario = tmp_path / "a.jsonl", tmp_path / "b.bin"
    texto.write_bytes(b'{"pergunta": "x"}\n' * 90_000)
    binario.write_bytes(os.urandom(remoto.PEDACO + 10))
    vm.subir([(texto, "d/a.jsonl"), (binario, "d/b.bin")])
    assert sorted(disco) == ["contents/pasta/d/a.jsonl", "contents/pasta/d/b.bin"]
    assert comandos == ["mkdir -p d", "gzip -df d/a.jsonl.gz"]  # o binário não encolhe: sobe como está
