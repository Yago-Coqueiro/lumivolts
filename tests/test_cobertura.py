"""Cobertura: o que conta como fato treinado, as classes de erro e as duas médias. Exemplos inventados."""

import json
from pathlib import Path

import yaml

from src.data import cobertura as C

CFG = yaml.safe_load(Path("configs/cobertura.yaml").read_text(encoding="utf-8"))


def _doc(id_, nome, tipo="Resolução Normativa", ato=None, fonte="aneel"):
    return {"doc_id": id_, "ato": ato or id_, "tipo": tipo, "nome": nome, "apelidos": [], "fonte": fonte}


CAT = {d["doc_id"]: d for d in (
    _doc("aneel:1", "REN ANEEL nº 1/2026"), _doc("aneel:2", "REN ANEEL nº 2/2026"),
    _doc("aneel:1:resumo.docx", "REN ANEEL nº 1/2026", "anexo (Resolução Normativa)", "aneel:1"),
    _doc("cemig:x", "ND-9.9", "normas_tecnicas", fonte="cemig"))}


def _par(doc, pergunta, resposta):
    return {"doc_id": doc, "pergunta": pergunta, "resposta": resposta}


TREINO = [_par("aneel:1:resumo.docx", "Que prazo a REN ANEEL nº 1/2026 dá para a vistoria?", "10 dias úteis"),
          _par("aneel:2", "Qual é o prazo de vistoria na REN ANEEL nº 2/2026?", "30 dias"),
          _par("cemig:x", "Quem aprova o projeto, segundo a ND-9.9?", "a Cemig D")]


def _q(id_, pergunta, resposta, doc="aneel:1", evidencia=""):
    return {"id": id_, "doc_id": doc, "fonte": CAT[doc]["fonte"], "pergunta": pergunta, "resposta": resposta, "evidencia": evidencia}


PRAZO = _q("q1", "Em quanto tempo sai a vistoria pedida, pela REN ANEEL nº 1/2026?", "10 dias úteis",
           evidencia="o prazo para a vistoria é de 10 dias úteis")
VIGENCIA = _q("q2", "Quando a REN ANEEL nº 1/2026 entra em vigor?", "10 dias úteis após a publicação", evidencia="entra em vigor após 10 dias úteis")


def _classe(q, pred):
    return C.classificar(q, pred, C.indexar(TREINO, CAT), CAT, CFG)


def test_o_nome_do_documento_e_as_palavras_vazias_nao_contam():
    assert C.conteudo("Qual é o prazo de vistoria na REN ANEEL nº 2/2026?", CAT["aneel:2"]) == "prazo vistoria"


def test_coberta_pelo_ato_e_nao_so_pela_resposta():
    assert _classe(PRAZO, None)["coberta"]  # o fato veio do resumo do mesmo ato
    x = _classe(VIGENCIA, None)
    assert not x["coberta"] and x["treino"]["resposta"] == "10 dias úteis"  # resposta parecida, outro fato: fica à vista na conferência
    assert "classe" not in x


def test_data_diferente_nao_conta_como_coberta():
    q = _q("q", "Em que data sai o leilão da REN ANEEL nº 1/2026?", "13 de novembro de 2026")
    treino = [_par("aneel:1", "Qual é a data do leilão, na REN ANEEL nº 1/2026?", r) for r in ("6 de outubro de 2026", "13 de outubro de 2026")]
    assert not C.classificar(q, None, C.indexar(treino, CAT), CAT, CFG)["coberta"]
    certo = [*treino, _par("aneel:1", "Qual é a data do leilão, na REN ANEEL nº 1/2026?", "em 13 de novembro de 2026")]
    assert C.classificar(q, None, C.indexar(certo, CAT), CAT, CFG)["coberta"]


def test_classes_de_erro():
    assert _classe(PRAZO, "10 dias úteis")["classe"] == "certa"
    assert _classe(PRAZO, "5 meses")["classe"] == "esquecida"
    trocada = _classe(PRAZO, "30 dias")
    assert trocada["classe"] == "trocada" and trocada["treino"]["doc_id"] == "aneel:2"
    assert _classe(VIGENCIA, "30 dias")["classe"] == "não coberta"


def test_resumo_pesa_os_tipos_como_a_prova_publica():
    aprova = _q("q3", "Na ND-9.9, quem aprova o projeto?", "a Cemig D", "cemig:x")
    linhas = [_classe(PRAZO, "10 dias úteis"), _classe(VIGENCIA, "nunca"), _classe(aprova, "a Cemig D")]
    r = C.resumir(linhas, {"Resolução Normativa": 3, "normas_tecnicas": 1, "Resolução Homologatória": 6})
    assert r["ampla"]["f1"] == 0.6667 and r["ampla"]["f1_cobertas"] == 1.0 and r["ampla"]["f1_nao_cobertas"] == 0.0
    assert r["como_a_publica"] == {"cobertura": 0.625, "f1": 0.625, "tipos_sem_pergunta": ["Resolução Homologatória"]}
    assert r["ampla"]["classes"] == {"certa": 2, "trocada": 0, "esquecida": 0, "não coberta": 1}


def test_cli_com_e_sem_preds(tmp_path):
    def grava(nome, linhas):
        (tmp_path / nome).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in linhas), encoding="utf-8")
        return str(tmp_path / nome)

    cfg = {**CFG, "catalogo": grava("cat.jsonl", CAT.values()), "treino": grava("treino.jsonl", TREINO),
           "val": grava("val.jsonl", [PRAZO, VIGENCIA, {**PRAZO, "id": "q4", "pergunta": TREINO[0]["pergunta"], "doc_id": "aneel:1:resumo.docx"}]),
           "out": str(tmp_path / "cob")}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    assert C.main(["--config", str(tmp_path / "c.yaml")]) == 0
    r = json.loads((tmp_path / "cob.json").read_text(encoding="utf-8"))
    assert r["ampla"] == {"n": 3, "cobertura": 0.6667} and r["gemeas_no_treino"] == 1
    preds = grava("preds.jsonl", [{"id": "q1", "pred": "30 dias", "gold": "10 dias úteis"}])
    assert C.main(["--config", str(tmp_path / "c.yaml"), "--preds", preds, "--out", str(tmp_path / "b"), "--limit", "2"]) == 0
    assert [json.loads(x)["classe"] for x in (tmp_path / "b.jsonl").read_text(encoding="utf-8").splitlines()] == ["trocada"]
