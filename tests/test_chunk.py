"""Testes do chunking (MVP 4, Etapa B). Rodar: pytest tests/test_chunk.py"""

import copy
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")
from src.data import chunk as ch

CFG = yaml.safe_load(
    (Path(__file__).parents[1] / "configs/data.yaml").read_text(encoding="utf-8")
)


def _cfg(maximo=200, minimo=30, preferido=0.5):
    cfg = copy.deepcopy(CFG)
    cfg["chunk"].update(max_chars=maximo, min_chars=minimo, corte_preferido=preferido)
    return cfg


def _doc(texto, id_="aneel:1"):
    return {
        "id": id_,
        "fonte": "aneel",
        "formato": "json",
        "tipo": "despacho",
        "titulo": "Despacho nº 1",
        "texto": texto,
    }


def test_doc_pequeno_vira_um_chunk_com_titulo():
    (c,) = ch.chunks_do_doc(_doc("Art. 1º Fica aprovado o reajuste de 3,5%."), _cfg())
    assert (
        c["id"] == "aneel:1#0"
        and c["doc_id"] == "aneel:1"
        and c["titulo"] == "Despacho nº 1"
    )
    assert (
        c["texto"] == "Art. 1º Fica aprovado o reajuste de 3,5%."
        and c["secao"] == "Art. 1º Fica aprovado o reajuste de 3,5%."
    )


def test_nenhum_chunk_passa_do_limite_e_nada_se_perde():
    texto = "\n\n".join(f"Parágrafo {i} " + "palavra " * (i % 40) for i in range(200))
    cfg = _cfg()
    cs = ch.chunks_do_doc(_doc(texto), cfg)
    assert max(c["n_chars"] for c in cs) <= 200 + 30
    assert " ".join(" ".join(c["texto"] for c in cs).split()) == " ".join(texto.split())


def test_corta_antes_de_artigo_quando_ja_tem_meio_chunk():
    texto = (
        "Considerando "
        + "x " * 100
        + "\n\nArt. 2º Prazo de 30 dias.\n\nArt. 3º Vigência imediata."
    )
    cs = ch.chunks_do_doc(_doc(texto), _cfg(maximo=400))
    assert cs[1]["texto"].startswith("Art. 2º") and cs[1]["secao"].startswith("Art. 2º")


def test_secao_markdown_passa_para_os_chunks_seguintes():
    texto = "# 5 REQUISITOS\n\n" + "\n\n".join(
        "Texto da seção com conteúdo. " * 4 for _ in range(6)
    )
    cs = ch.chunks_do_doc(_doc(texto), _cfg())
    assert len(cs) > 2 and all(c["secao"] == "5 REQUISITOS" for c in cs)


def test_linha_de_tabela_nao_e_partida():
    linhas = [f"ITEM {i} | Cabo 4 AWG | {i},5 m | 13,8 kV" for i in range(30)]
    cs = ch.chunks_do_doc(_doc("\n".join(linhas)), _cfg())
    pedacos = [ln for c in cs for ln in _corpo(c).splitlines()]
    assert pedacos == linhas


def test_linha_gigante_quebra_por_frase_e_palavra():
    linha = (
        " ".join(f"A frase número {i} termina aqui." for i in range(80))
        + " "
        + "X" * 500
    )
    cs = ch.chunks_do_doc(_doc(linha), _cfg())
    assert (
        max(c["n_chars"] for c in cs) <= 230
        and "".join(c["texto"] for c in cs).count("X") == 500
    )


def test_resto_pequeno_junta_no_anterior():
    texto = "a " * 95 + "\n\n" + "b " * 95 + "\n\nfim."
    cs = ch.chunks_do_doc(_doc(texto), _cfg())
    assert len(cs) == 2 and cs[-1]["texto"].endswith("fim.")


def test_estatisticas_contam_docs_sem_chunk_e_acima_do_limite():
    docs = [_doc("Art. 1º Texto suficiente."), _doc("   ", id_="aneel:2")]
    cs = [c for d in docs for c in ch.chunks_do_doc(d, _cfg())]
    st = ch.estatisticas(docs, cs, _cfg())
    assert (
        st["docs_sem_chunk"] == 1 and st["acima_do_limite"] == 0 and st["chunks"] == 1
    )


def _corpo(c):
    """Texto do chunk sem o contexto de tabela repetido no começo."""
    return (
        c["texto"][len(c["contexto"]) :].lstrip("\n") if c["contexto"] else c["texto"]
    )


def test_tabela_markdown_longa_repete_titulo_e_cabecalho():
    cab = "| SUBGRUPO | POSTO | TUSD |\n| --- | --- | --- |"
    linhas = [f"| B{i} | P | {i},32 |" for i in range(60)]
    texto = "Tabela 1 - Tarifas\n\n" + cab + "\n" + "\n".join(linhas)
    cs = ch.chunks_do_doc(_doc(texto), _cfg(maximo=400))
    assert len(cs) > 2
    for c in cs[
        1:
    ]:  # todo chunk que começa no meio da tabela sabe de que tabela é e o que é cada coluna
        assert c["contexto"] == "Tabela 1 - Tarifas\n\n" + cab
        assert c["texto"].startswith(c["contexto"] + "\n")
    corpo = [ln for c in cs for ln in _corpo(c).splitlines() if ln.startswith("| B")]
    assert corpo == linhas  # nenhuma linha perdida nem repetida fora do contexto
    assert max(c["n_chars"] for c in cs) <= 400 + 30


def test_tabela_em_paragrafos_leva_titulo_e_cabecalho():
    titulo = "## Tabela 2 - Distâncias verticais"
    cab = "Índice | Natureza do obstáculo | Distância"
    linhas = [f"({i}) | Obstáculo número {i} | {i},80" for i in range(40)]
    texto = "\n\n".join(
        ["Texto antes da tabela.", titulo, cab, *linhas, "Nota depois da tabela."]
    )
    cs = ch.chunks_do_doc(_doc(texto), _cfg(maximo=400))
    meio = [c for c in cs if _corpo(c).startswith("(")]
    assert meio and all(c["contexto"] == f"{titulo}\n\n{cab}" for c in meio)
    assert all(c["contexto"] == "" for c in cs if not _corpo(c).startswith("("))
    assert [
        ln for c in cs for ln in _corpo(c).split("\n\n") if ln.startswith("(")
    ] == linhas


def test_contexto_que_nao_cabe_fica_de_fora():
    cab = (
        "| " + " | ".join(f"COLUNA {i}" for i in range(20)) + " |"
    )  # maior que 20% de 400
    linhas = [f"| B{i} | {i} |" for i in range(80)]
    cs = ch.chunks_do_doc(_doc(cab + "\n" + "\n".join(linhas)), _cfg(maximo=400))
    assert all(c["contexto"] == "" for c in cs) and max(c["n_chars"] for c in cs) <= 430


def test_tabela_seguida_de_outra_tabela_tem_cabecalho_proprio():
    t1 = "| CLASSE | TUSD |\n| --- | --- |\n" + "\n".join(
        f"| B{i} | {i},32 |" for i in range(30)
    )
    t2 = "| PRAZO | DIAS |\n| --- | --- |\n" + "\n".join(
        f"| Etapa {i} | {i} |" for i in range(30)
    )
    cs = ch.chunks_do_doc(_doc(t1 + "\n\n" + t2), _cfg(maximo=400))
    for c in cs:
        if _corpo(c).startswith("| Etapa"):
            assert c["contexto"].startswith("| PRAZO | DIAS |")
        if _corpo(c).startswith("| B"):
            assert c["contexto"].startswith("| CLASSE | TUSD |")
    assert any(_corpo(c).startswith("| Etapa") for c in cs)


def test_cabecalho_de_varias_linhas_vem_inteiro():
    # como sai da extração: rowspan/colspan repetem o texto; a 2ª e a 3ª linha do cabeçalho vêm
    # depois do "| --- |" e dizem o que cada coluna é (TUSD ou TE, R$/kW ou R$/MWh)
    cab = (
        "| SUBGRUPO | POSTO | APLICAÇÃO | APLICAÇÃO | APLICAÇÃO |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| SUBGRUPO | POSTO | TUSD | TUSD | TE |\n"
        "| SUBGRUPO | POSTO | R$/kW | R$/MWh | R$/MWh |"
    )
    corpo = "\n".join(f"| A{i} | P | {i},71 | 122,08 | 278,50 |" for i in range(40))
    fundido = (
        "| SUBGRUPO | POSTO | APLICAÇÃO TUSD R$/kW | APLICAÇÃO TUSD R$/MWh | APLICAÇÃO TE R$/MWh |\n"
        "| --- | --- | --- | --- | --- |"
    )
    assert ch.cabecalho_de(cab + "\n" + corpo) == fundido
    cs = ch.chunks_do_doc(
        _doc("TABELA 1 - TARIFAS\n\n" + cab + "\n" + corpo), _cfg(maximo=700)
    )
    meio = [c for c in cs if _corpo(c).startswith("| A") and "#0" not in c["id"]]
    assert meio and all(fundido in c["contexto"] for c in meio)
    assert all(len(c["texto"]) <= 700 for c in cs)


def test_cabecalho_nao_engole_linha_de_dados():
    cab = "| CLASSE | TUSD |\n| --- | --- |"
    assert ch.cabecalho_de(cab + "\n| B1 | 460,32 |\n| B2 | 300,00 |") == cab
    # 1ª célula vazia e sem número: continuação do cabeçalho (rowspan não repetido)
    cab2 = "| CLASSE | TARIFA | TARIFA |\n| --- | --- | --- |\n|  | TUSD | TE |"
    assert ch.cabecalho_de(cab2 + "\n| B1 | 460,32 | 24,10 |") == (
        "| CLASSE | TARIFA TUSD | TARIFA TE |\n| --- | --- | --- |"
    )
    # sem número, mas a 1ª célula é um dado: não é cabeçalho
    cab3 = "| NOME | FUNÇÃO |\n| --- | --- |"
    assert ch.cabecalho_de(cab3 + "\n| Ana | Relatora |") == cab3


def test_contexto_usa_cabecalho_simples_quando_o_fundido_nao_cabe():
    fundido = "| A | B LONGO DEMAIS PARA O ORÇAMENTO DESTE TESTE |\n| --- | --- |"
    simples = "| A | B |\n| --- | --- |"
    assert (
        ch.contexto_de("Tabela 1", [fundido, simples], 40) == "Tabela 1\n\n" + simples
    )
    assert ch.contexto_de("Tabela 1", [fundido, simples], 10) == ""
    assert ch.contexto_de(None, [fundido, simples], 200) == fundido
