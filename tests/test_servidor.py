from pathlib import Path

import pytest
import yaml

from src.data.servidor import Resposta, argumentos, em_paralelo

CFG = yaml.safe_load(Path("configs/fatos.yaml").read_text(encoding="utf-8"))


def test_argumentos_do_servidor():
    args = argumentos(CFG["servidor"], Path("m.gguf"))
    assert args[args.index("-c") + 1] == str(CFG["servidor"]["contexto"] * CFG["servidor"]["paralelo"])
    assert args[args.index("--host") + 1] == "127.0.0.1" and args[args.index("-cram") + 1] == "0"
    assert args[args.index("--reasoning") + 1] == "off"


def test_em_paralelo_guarda_falha_e_desiste_com_servidor_caido():
    def f(x):
        if x == 2:
            raise ValueError("ruim")
        return x * 10

    assert sorted(em_paralelo([1, 2, 3], f, 2), key=lambda t: t[0]) == [(1, 10), (2, None), (3, 30)]
    with pytest.raises(RuntimeError, match="servidor caiu"):
        list(em_paralelo(range(50), lambda x: 1 / 0, 2))


def test_resposta_e_imutavel():
    with pytest.raises(AttributeError):
        Resposta("a", 1, True).texto = "b"
