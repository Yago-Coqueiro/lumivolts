import json
import random

import yaml

from src.data import montar as M

DOC = {"doc_id": "cemig:1", "fonte": "cemig", "prioridade": 1, "parte": "principal", "nome": "manual do APR Web da Cemig", "artigo": "o",
       "apelidos": ["manual do APR Web", "manual do usuário do sistema APR Web"], "assunto": "acesso"}


def _fato(i=0, resposta="5 dias", perguntas=("Qual é o prazo no manual do APR Web da Cemig?", "Manual do APR Web da Cemig: qual prazo?")):
    return {"id": f"cemig:1#{i}~g~0", "alvo": f"cemig:1#{i}", "doc_id": "cemig:1", "fonte": "cemig", "prioridade": 1, "gerador": "g",
            "resposta": resposta, "perguntas": {str(k): p for k, p in enumerate(perguntas)}}


def test_trocar_nome_respeita_a_maiuscula():
    nome = DOC["nome"]
    assert M.trocar_nome("Qual é o prazo no manual do APR Web da Cemig?", nome, "guia X") == "Qual é o prazo no guia X?"
    assert M.trocar_nome("Manual do APR Web da Cemig: qual prazo?", nome, "guia X") == "Guia X: qual prazo?"
    assert M.trocar_nome("Qual prazo?", nome, "guia X") == "Qual prazo?"


def test_perguntas_do_fato_nao_repetem_e_nao_entregam_a_resposta():
    ps = M.perguntas_do_fato(_fato(), DOC, 5, 0.5, random.Random(1))
    assert len(ps) == len(set(ps)) == 5
    doc = {**DOC, "apelidos": ["manual do APR Web de 5 dias"]}
    assert all("de 5 dias" not in p for p in M.perguntas_do_fato(_fato(), doc, 4, 0.0, random.Random(1)))


def test_montar_tira_repetida_e_conflito():
    pares, fora = M.montar([([_fato(0), _fato(1), _fato(2, "9 dias")], 2)], {"cemig:1": DOC}, 1.0, random.Random(1))
    assert [p["fato"] for p in pares] == ["cemig:1#0~g~0"] * 2
    assert fora == {"repetida": 2, "mesma pergunta, outra resposta": 2}
    assert pares[0]["chunk_id"] == "cemig:1#0" and pares[0]["origem"] == "g"


def test_memoria_guarda_uma_redacao_e_o_fato_continua_no_treino():
    tres = ("Qual é o prazo no manual do APR Web da Cemig?", "Manual do APR Web da Cemig: qual prazo?", "Em quanto tempo, no manual?")
    fatos = [_fato(0, perguntas=tres), _fato(1, "9 dias")]
    memoria = M.separar_memoria(fatos, 5, random.Random(1))
    assert [x["pergunta"] for x in memoria] == [tres[2]] and memoria[0]["fato"] == "cemig:1#0~g~0"  # com 2 redações o fato não cede nenhuma
    assert list(fatos[0]["perguntas"].values()) == list(tres[:2]) and len(fatos[1]["perguntas"]) == 2


def test_cli_tira_as_parecidas_com_a_validacao(tmp_path):
    (tmp_path / "cat.jsonl").write_text(json.dumps(DOC) + "\n", encoding="utf-8")
    outro = _fato(1, "gerente", ("Quem aprova o pedido no manual do APR Web da Cemig?",))
    (tmp_path / "fatos.jsonl").write_text("".join(json.dumps(x) + "\n" for x in (_fato(), outro)), encoding="utf-8")
    (tmp_path / "val.jsonl").write_text(json.dumps({"pergunta": "Quem aprova o pedido, no manual do APR Web da Cemig?"}) + "\n", encoding="utf-8")
    (tmp_path / "prova.csv").write_text("id,question\n1,Outra coisa?\n", encoding="utf-8")
    cfg = {"seed": 42, "catalogo": str(tmp_path / "cat.jsonl"), "fatos": [{"arquivo": str(tmp_path / "fatos.jsonl"), "copias": 2}],
           "peso_nome_principal": 1.0, "saida": str(tmp_path / "treino.jsonl"),
           "contaminacao": {"limite": 0.8, "referencias": [str(tmp_path / "prova.csv"), str(tmp_path / "val.jsonl")]}}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    assert M.main(["--config", str(tmp_path / "cfg.yaml")]) == 0
    pares = [json.loads(x) for x in (tmp_path / "treino.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {p["resposta"] for p in pares} == {"5 dias"} and len(pares) == 2
    st = json.loads((tmp_path / "treino.stats.json").read_text(encoding="utf-8"))
    assert list(st["parecidas_tiradas"].values()) == [0, 1] and st["por_fonte"] == {"cemig": 2}
    assert M.main(["--config", str(tmp_path / "cfg.yaml"), "--limit", "1"]) == 0
