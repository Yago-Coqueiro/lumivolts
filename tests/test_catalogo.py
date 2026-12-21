"""Catálogo de nomes dos documentos: formas da prova, anexos e tabela da CEMIG (sem os dados brutos)."""

from pathlib import Path

import pytest
import yaml

from src.data.catalogo import (
    assunto_do_ato,
    contrair,
    data_extenso,
    milhar,
    montar,
    nomes_repetidos,
)

CFG = yaml.safe_load(Path("configs/catalogo.yaml").read_text(encoding="utf-8"))


def ato(tipo: str = "Resolução Normativa", numero: str = "1170", **meta) -> dict:
    return {"id": "aneel:1", "fonte": "aneel", "tipo": tipo, "ato": None, "titulo": f"{tipo} nº {numero}, 06/10/2026", "texto": "Art. 1º ...",
            "meta": {"numero": numero, "ano": 2026, "data_documento": "2026-10-06", "ementa": "Estabelece critérios.", **meta}}


def anexo(rotulo: str) -> dict:
    return {"id": f"aneel:1:{rotulo}", "fonte": "aneel", "tipo": "anexo (Resolução Normativa)", "ato": "aneel:1",
            "titulo": f"Resolução Normativa nº 1170, 06/10/2026 · {rotulo}", "texto": "x", "meta": {"papel": "anexo"}}


def cemig(nome: str, tipo: str = "normas_tecnicas") -> dict:
    return {"id": f"cemig:{nome}", "fonte": "cemig", "tipo": tipo, "ato": None, "titulo": nome, "texto": "x", "meta": {"area": tipo}}


@pytest.mark.parametrize("numero, esperado", [("1170", "1.170"), ("16792", "16.792"), ("35", "35"), ("1.170", "1.170")])
def test_milhar(numero, esperado):
    assert milhar(numero) == esperado


def test_data_por_extenso():
    assert data_extenso("2026-10-06") == "6 de outubro de 2026"
    assert data_extenso("2026-10-01") == "1º de outubro de 2026"
    assert data_extenso(None) is None


def test_contracao_segue_o_artigo():
    assert contrair("de", "a", "ND-5.31") == "da ND-5.31"
    assert contrair("em", "o", "Despacho nº 3") == "no Despacho nº 3"


def test_ato_tem_o_nome_da_prova_e_apelidos():
    e = montar([ato()], CFG)[0]
    assert e["nome"] == "REN ANEEL nº 1.170/2026" and e["artigo"] == "a" and e["prioridade"] == 1
    assert "Resolução Normativa nº 1.170/2026" in e["apelidos"]
    assert "Resolução Normativa ANEEL nº 1.170, de 6 de outubro de 2026" in e["apelidos"]


def test_ato_sem_data_fica_sem_o_nome_por_extenso():
    e = montar([ato(data_documento=None)], CFG)[0]
    assert all("de outubro" not in n and "None" not in n for n in e["apelidos"])


def test_despacho_vem_depois():
    assert montar([ato("Despacho", "3673")], CFG)[0]["prioridade"] == 2


@pytest.mark.parametrize("rotulo, nome, prioridade", [
    ("VOTO", "voto da REN ANEEL nº 1.170/2026", 3),
    ("Reusmo", "REN ANEEL nº 1.170/2026", 3),
    ("Retificado no D.O.U de 02.10.2026", "REN ANEEL nº 1.170/2026", 3),
    ("Nota Tecnica n 1445-2026-sce-aneel", "Nota Técnica ANEEL nº 1445/2026, anexa à REN ANEEL nº 1.170/2026", 3),
    ("Anexo Técnico II - Subm 1.4 Responsabilidades", 'anexo "Anexo Técnico II - Subm 1.4 Responsabilidades" da REN ANEEL nº 1.170/2026', 1),
])
def test_anexo_herda_o_nome_do_ato(rotulo, nome, prioridade):
    e = montar([ato(), anexo(rotulo)], CFG)[1]
    assert e["nome"] == nome and e["prioridade"] == prioridade and e["ato"] == "aneel:1"
    assert len(e["apelidos"]) == 4


def test_resumo_nao_conta_como_nome_repetido():
    catalogo = montar([ato(), anexo("Resumo")], CFG)
    assert catalogo[1]["artigo"] == "a" and nomes_repetidos(catalogo) == {}


def test_cemig_usa_a_chave_mais_longa():
    a, b, c = montar([cemig("Cartilha Técnica –"), cemig("Cartilha Técnica – Modelo de estudo de coordenograma"), cemig("_ ND.5.3 –")], CFG)
    assert "projeto" in a["nome"] and "coordenograma" in b["nome"]
    assert c["nome"] == "ND-5.3" and c["assunto"].startswith("Fornecimento de Energia Elétrica em Média Tensão")


def test_documento_desconhecido_para_o_processo():
    with pytest.raises(KeyError, match="ND 99"):
        montar([cemig("ND 99")], CFG)


def test_nomes_da_cemig_nao_se_repetem():
    docs = [cemig(k) for k in CFG["cemig"]["documentos"]]
    assert len(docs) == 100
    assert nomes_repetidos(montar(docs, CFG)) == {}


def test_assunto_cai_para_o_objeto_do_texto():
    texto = "COMUNICA que foi aberta. OBJETO: obter subsídios para os limites de DEC e FEC da COCEL. A documentação está disponível."
    assert assunto_do_ato("--", texto) == "obter subsídios para os limites de DEC e FEC da COCEL"
    assert assunto_do_ato("Aprova o PNE 2055.", texto) == "Aprova o PNE 2055"
    assert assunto_do_ato("resolve: Art. 1º Autorizar...", "sem objeto") is None
