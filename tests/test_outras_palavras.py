"""src/data/outras_palavras.py: um par por pergunta nova, com o trecho, e pré-teste e treino sem fato em comum."""

import json
import random

import pytest
import yaml

from src.data import outras_palavras as O

ALVOS = {"a1": {"id": "a1", "nome": "ND-5.30", "texto": "A microgeração vai até 75 kW."},
         "a2": {"id": "a2", "nome": "REN ANEEL nº 1.170/2026", "texto": "O prazo é de 90 dias."}}


def _fato(i, alvo, n):
    return {"id": f"f{i}~r", "alvo": alvo, "doc_id": f"d{alvo}", "fonte": "cemig", "resposta": f"r{i}",
            "perguntas": {f"n{k}": f"Pergunta {k} do fato {i}?" for k in range(n)}}


def test_um_par_por_pergunta_com_trecho_e_nome():
    pares = O.pares_do_reescrito([_fato(1, "a1", 2), _fato(2, "a2", 1)], ALVOS)
    assert [p["id"] for p in pares] == ["f1~r~n0", "f1~r~n1", "f2~r~n0"]
    assert pares[0]["trecho"] == ALVOS["a1"]["texto"] and pares[0]["nome"] == "ND-5.30"
    assert {p["fato"] for p in pares} == {"f1~r", "f2~r"} and pares[2]["resposta"] == "r2"


def test_fato_com_alvo_desconhecido_para_com_erro():
    with pytest.raises(KeyError, match="alvo"):
        O.pares_do_reescrito([_fato(1, "nenhum", 1)], ALVOS)


def test_separar_nao_mistura_fatos_e_da_uma_pergunta_por_fato_no_pre_teste():
    pares = O.pares_do_reescrito([_fato(i, "a1", 3) for i in range(20)], ALVOS)
    folga, treino = O.separar(pares, 5, random.Random(42))
    assert len(folga) == 5 and len({p["fato"] for p in folga}) == 5
    assert not {p["fato"] for p in folga} & {p["fato"] for p in treino}
    assert len(treino) == 15 * 3
    # mesma seed, mesma divisão
    assert O.separar(pares, 5, random.Random(42))[0] == folga


def test_main_tira_parecida_com_o_test_csv_e_grava(tmp_path):
    fatos = [_fato(i, "a1", 2) for i in range(6)]
    fatos[0]["perguntas"]["n0"] = "Qual é o limite de potência da microgeração na ND-5.30?"
    (tmp_path / "re.jsonl").write_text("".join(json.dumps(f) + "\n" for f in fatos), encoding="utf-8")
    (tmp_path / "alvos.jsonl").write_text(json.dumps(ALVOS["a1"]) + "\n", encoding="utf-8")
    (tmp_path / "test.csv").write_text("id,question\ndev-1,Qual é o limite de potência da microgeração na ND-5.30?\n",
                                       encoding="utf-8")
    cfg = {"seed": 42, "reescrito": str(tmp_path / "re.jsonl"), "alvos": [str(tmp_path / "alvos.jsonl")], "folga_fatos": 2,
           "saida_folga": str(tmp_path / "folga.jsonl"), "saida_treino": str(tmp_path / "treino.jsonl"),
           "contaminacao": {"limite": 0.8, "so_mesmo_documento": True, "referencias": [str(tmp_path / "test.csv")]}}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert O.main(["--config", str(tmp_path / "cfg.yaml")]) == 0
    st = json.loads((tmp_path / "treino.stats.json").read_text(encoding="utf-8"))
    assert st["pares"] == 11 and st["folga"] == 2 and list(st["parecidas_tiradas"].values()) == [1]
    todas = (tmp_path / "folga.jsonl").read_text(encoding="utf-8") + (tmp_path / "treino.jsonl").read_text(encoding="utf-8")
    assert "limite de potência" not in todas
