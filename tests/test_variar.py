"""Redações no formato da prova e pares por construção, sem os dados brutos."""

import random
from pathlib import Path

import pytest
import yaml

from src.data.contaminacao import tirar_parecidas
from src.data.variar import (
    fatos_do_gerador,
    fatos_por_construcao,
    nucleo,
    preencher,
    redigir,
    variar,
)

CFG = yaml.safe_load(Path("configs/variar.yaml").read_text(encoding="utf-8"))
REF = yaml.safe_load(Path("configs/qa.yaml").read_text(encoding="utf-8"))["referencia"]
NORMA = {"nome": "ND-5.31", "artigo": "a", "apelidos": ["ND-5.31 da Cemig D", "ND 5.31"], "assunto": "Conexão de Acessantes",
         "parte": "principal", "prioridade": 1}
DESPACHO = {"nome": "Despacho ANEEL nº 3.673/2026", "artigo": "o", "apelidos": ["Despacho nº 3.673/2026"]}


def test_nucleo_tira_o_documento_e_a_interrogacao():
    assert nucleo("Segundo a ND.5.31, qual é o prazo?", "Segundo a ND.5.31, ") == "qual é o prazo"
    with pytest.raises(ValueError):
        nucleo("Qual é o prazo?", "Segundo a ND.5.31, ")


@pytest.mark.parametrize("molde, esperado", [
    ("{Q} {no_nome}?", "Qual é o prazo na ND-5.31?"),
    ("{No_nome}, {q}?", "Na ND-5.31, qual é o prazo?"),
    ("{Q}, segundo {o_nome}?", "Qual é o prazo, segundo a ND-5.31?"),
])
def test_moldes_com_artigo_feminino(molde, esperado):
    assert preencher(molde, "qual é o prazo", "ND-5.31", "a") == esperado


def test_moldes_com_artigo_masculino():
    assert preencher("{Q} {no_nome}?", "quem assina", "Despacho nº 3.673/2026", "o") == "Quem assina no Despacho nº 3.673/2026?"


def test_pergunta_com_chaves_passa_inteira():
    q = "qual é o valor de $R_{ST}$"
    assert preencher("{Q}, segundo {o_nome}?", q, "ND-5.31", "a") == "Qual é o valor de $R_{ST}$, segundo a ND-5.31?"


def test_variar_da_redacoes_diferentes_e_poucas_com_segundo():
    rng = random.Random(42)
    todas = [variar(f"qual é o item {i}", NORMA, 3, CFG, rng) for i in range(400)]
    assert all(len(set(v)) == 3 for v in todas)
    planas = [p for v in todas for p in v]
    assert all("ND" in p and p.endswith("?") for p in planas)
    assert sum(p.startswith("Segundo") for p in planas) / len(planas) < 0.10
    principal = sum("ND-5.31" in p and "da Cemig" not in p for p in planas) / len(planas)
    assert 0.4 < principal < 0.6


def test_duas_perguntas_na_frase_so_recebem_o_nome_na_frente():
    rng = random.Random(1)
    for p in variar("qual é o prazo? e quem define", NORMA, 3, CFG, rng):
        assert p.split(",")[0].endswith(("ND-5.31", "ND-5.31 da Cemig D", "ND 5.31"))


def test_fatos_do_gerador_guardam_a_origem():
    par = {"id": "x#1~g~0", "pergunta": "Segundo o Despacho nº 3673/2026, quem assina?", "resposta": "A diretora", "doc_id": "x",
           "chunk_id": "x#1", "fonte": "aneel"}
    f = fatos_do_gerador([par], {"x#1": "Despacho nº 3673, 21/09/2026"}, REF)[0]
    assert f["q"] == "quem assina" and f["origem"] == "gerador"
    r = redigir(f, DESPACHO, 2, CFG, random.Random(0))
    assert [x["id"] for x in r] == ["x#1~g~0~v0", "x#1~g~0~v1"] and all(x["resposta"] == "A diretora" for x in r)


def ato(**extra) -> dict:
    return {"id": "aneel:1", "fonte": "aneel", "tipo": "Aviso de Tomada de Subsídios",
            "texto": "aberta, com período para envio de contribuição de 30/09/2026 a 29/10/2026, por intercâmbio.",
            "meta": {"data_documento": "2026-09-30", "data_publicacao": "2026-10-01"}, **extra}


CAT = {"aneel:1": {"nome": "Tomada de Subsídios ANEEL nº 24/2026", "artigo": "a", "assunto": "colher sugestões sobre o plano",
                   "apelidos": ["Tomada de Subsídios nº 24/2026", "Tomada de Subsídios ANEEL nº 24, de 30 de setembro de 2026"],
                   "parte": "principal", "prioridade": 1},
       "cemig:x": NORMA}


def test_pares_por_construcao_da_aneel():
    fatos = {f["origem"]: f for f in fatos_por_construcao([ato()], CAT, CFG["construcao"])}
    assert fatos["construcao/periodo"]["resposta"] == "de 30/09/2026 a 29/10/2026"
    assert fatos["construcao/data"]["resposta"] == "30 de setembro de 2026"
    perguntas = [r["pergunta"] for r in redigir(fatos["construcao/publicacao"], CAT["aneel:1"], 3, CFG, random.Random(0))]
    assert perguntas[0] == "Em que data a Tomada de Subsídios ANEEL nº 24/2026 foi publicada no Diário Oficial da União?"


def test_titulo_de_tabela_vira_par_so_quando_a_config_pede():
    texto = "TABELA 7 - ENCARGO DE CONEXÃO (EDP SP).\nTUSD | 1,0\nTABELA 8 – FATOR (art. 109 da REN nº 1.000/2021) (EDP SP)\nconforme a Tabela 9 - do anexo"
    d = ato(texto=texto)
    com = {f["id"]: f for f in fatos_por_construcao([d], CAT, {**CFG["construcao"], "tabelas": [d["tipo"]]}) if "tabela" in f["id"]}
    assert {k: f["resposta"] for k, f in com.items()} == {
        "aneel:1~tabela7": "ENCARGO DE CONEXÃO", "aneel:1~tabela8": "FATOR (art. 109 da REN nº 1.000/2021)"}
    perguntas = [r["pergunta"] for r in redigir(com["aneel:1~tabela7"], CAT["aneel:1"], 2, CFG, random.Random(0))]
    assert perguntas[0] == "De que trata a Tabela 7 da Tomada de Subsídios ANEEL nº 24/2026?"
    assert not any("tabela" in f["id"] for f in fatos_por_construcao([d], CAT, CFG["construcao"]))  # a config do EXP-004 e do EXP-005


def test_pergunta_da_data_nao_entrega_a_resposta():
    fatos = {f["origem"]: f for f in fatos_por_construcao([ato()], CAT, CFG["construcao"])}
    for r in redigir(fatos["construcao/data"], CAT["aneel:1"], 3, CFG, random.Random(0)):
        assert r["resposta"] not in r["pergunta"]


def test_caminho_inverso_da_cemig_tem_uma_redacao():
    doc = {"id": "cemig:x", "fonte": "cemig", "tipo": "normas_tecnicas", "texto": "", "meta": {}}
    fatos = {f["origem"]: f for f in fatos_por_construcao([doc], CAT, CFG["construcao"])}
    r = redigir(fatos["construcao/inverso"], NORMA, 3, CFG, random.Random(0))
    assert len(r) == 1 and r[0]["resposta"] == "ND-5.31" and "Conexão de Acessantes" in r[0]["pergunta"]


def test_prioridade_baixa_nao_gera_por_construcao():
    cat = {"aneel:1": {**CAT["aneel:1"], "prioridade": 2}}
    assert fatos_por_construcao([ato()], cat, CFG["construcao"]) == []


def test_contaminacao_tira_a_quase_igual_e_mantem_a_outra():
    publicas = ["Qual é o prazo máximo para analisar o cadastro no manual do XYZ?"]
    pares = [{"pergunta": "Qual é o prazo máximo para analisar o cadastro, no manual do XYZ?"},
             {"pergunta": "Qual é o prazo para religação em área rural na ND-5.31?"}]
    mantidos, tiradas = tirar_parecidas(pares, publicas, 0.8)
    assert tiradas == 1 and mantidos == [pares[1]]
