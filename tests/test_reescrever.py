import json
from pathlib import Path

import yaml

from src.data import reescrever as R
from src.data.fatos import aprovar, lotes_do_juiz

CFG = {**yaml.safe_load(Path("configs/reescrever.yaml").read_text(encoding="utf-8")), "fatos_do_ato_cheio": 3, "parecidos": 1, "max_fatos": {"aneel": 4}}
CF = yaml.safe_load(Path("configs/fatos.yaml").read_text(encoding="utf-8"))
NOME = "REN ANEEL nº 1.234/2020"
CATALOGO = {d: {"doc_id": d, "ato": d, "nome": NOME, "artigo": "a", "apelidos": [], "assunto": "vistorias"} for d in ("cheio", "vazio")}
ALVO = {"id": "a", "secao": "—", **CATALOGO["cheio"]}


def _fato(i, pergunta, resposta, doc="cheio"):
    return {"id": str(i), "alvo": "a", "doc_id": doc, "fonte": "aneel", "tipo": "prazo", "resposta": resposta, "evidencia": resposta,
            "perguntas": {"0": pergunta}, "f1_volta": {"0": 1.0}, "juiz": {"certa": True, "completa": True, "clara": True}}


FATOS = [_fato(1, f"Na {NOME}, qual é o prazo da vistoria comum?", "10 dias"),
         _fato(2, f"Na {NOME}, qual é o prazo da vistoria conjunta?", "20 dias"),
         _fato(3, f"Na {NOME}, quem aprova o projeto elétrico?", "a distribuidora"),
         _fato(4, f"Na {NOME}, o que é medidor?", "aparelho de medir", "vazio"),
         _fato(5, f"Na {NOME}, o que é ramal?", "condutor de ligação", "vazio")]


def test_escolhe_atos_cheios_e_fatos_esquecidos():
    medidas = [{"fato": "4", "decorada": False}, {"fato": "4", "decorada": True}, {"fato": "2", "decorada": False}]
    e = R.escolher(FATOS, R.fracos(medidas), set(), CATALOGO, CFG)
    e = {x["id"]: x for x in e}
    assert set(e) == {"1", "2", "3", "4"}  # o 5 está firme e em ato pequeno: é o último da fila
    assert e["2"]["parecidos"] == [f"Na {NOME}, qual é o prazo da vistoria comum? → 10 dias"]
    assert "vistoria comum? → 10 dias" in R.mensagens(e["2"], ALVO, CFG)[1]["content"]


def test_linha_de_tabela_e_valor_ficam_de_fora():
    tabela = [{**FATOS[0], "evidencia": "20 | 820.94"}, {**FATOS[1], "tipo": "valor"}]
    assert R.escolher(tabela, {}, set(), CATALOGO, CFG) == []


def test_nucleo_da_prova_vem_primeiro():
    catalogo = {d: {**CATALOGO[d], "tipo": t} for d, t in (("cheio", "Portaria"), ("vazio", "ND"))}
    alvos = [{"id": "b", "doc_id": "vazio", "secao": "1. Objetivo"}, {"id": "c", "doc_id": "vazio", "secao": "9. Desenhos"},
             {"id": "d", "doc_id": "cheio", "secao": "Objetivo"}]
    nucleo = R.no_nucleo(alvos, catalogo, {"ND": "objetiv"})
    assert nucleo == {"b"}
    fatos = [{**x, "alvo": a} for x, a in zip(FATOS[3:], "cb", strict=True)]
    assert [x["id"] for x in R.escolher(fatos, {}, nucleo, catalogo, {**CFG, "max_fatos": {"aneel": 1}})] == ["5"]


def test_ato_pequeno_e_comparado_com_os_outros_da_fonte():
    outro = _fato(6, f"Na {NOME}, o que é medidor de ramal?", "peça", "cheio")
    e = {x["id"]: x for x in R.escolher([*FATOS, outro], {}, set(), CATALOGO, {**CFG, "max_fatos": {"aneel": 9}})}
    assert e["4"]["parecidos"] == [f"Na {NOME}, o que é medidor de ramal? → peça"]


def test_filtra_repetida_e_a_que_entrega_a_resposta_e_o_juiz_antigo_vale(tmp_path):
    novas = [f"Na {NOME}, qual é o prazo para a vistoria comum?",                       # quase igual à que existe
             f"Em quanto tempo a empresa precisa inspecionar a unidade, segundo a {NOME}?",
             f"Segundo a {NOME}, a inspeção sai em 10 dias?"]                           # entrega a resposta
    brutos = [{"id": "1", "saida": json.dumps({"perguntas": novas})}, {"id": "2", "saida": "cortad"}]
    fatos, st = R.filtrar(brutos, {x["id"]: x for x in FATOS}, {"a": ALVO}, CFG, CF["filtros"])
    assert [(x["id"], list(x["perguntas"].values())) for x in fatos] == [("1~r", [novas[1]])]
    assert st["rejeitadas"]["parecida_com_a_que_ja_existe"] == 1 and st["rejeitadas"]["sem_json"] == 1
    (lote,) = lotes_do_juiz(fatos)
    (tmp_path / "gemma_juiz.jsonl").write_text(json.dumps({"id": lote["id"], "saida": json.dumps({"votos": [fatos[0]["juiz"]]})}) + "\n")
    (tmp_path / "gemma_volta.jsonl").write_text(json.dumps({"id": "a|n0", "saida": json.dumps({"respostas": ["10 dias"]})}) + "\n")
    assert [x["id"] for x in aprovar(fatos, tmp_path, "gemma", CF)[0]] == ["1~r"]
