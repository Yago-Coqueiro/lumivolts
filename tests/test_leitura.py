"""src/data/leitura.py: passagens em prosa com a seção certa e o nome do documento variado."""

from __future__ import annotations

import random
from pathlib import Path

import yaml

from src.data import leitura

CFG = {**yaml.safe_load(Path("configs/leitura.yaml").read_text(encoding="utf-8")), "min_chars": 20, "max_chars": 200}
DOC = {"nome": "REN ANEEL nº 9.999/2020", "apelidos": ["Resolução Normativa nº 9.999/2020", "REN nº 9.999/2020"],
       "fonte": "aneel", "prioridade": 1}


def test_artigo_colado_no_paragrafo_vira_passagem_propria():
    texto = "Art. 1º Aprovar as regras de medição. " + "Vale para todas as distribuidoras. " * 6 + "Art. 2º Revogar a norma anterior, nos termos do Art. 5º da Lei."
    saida = list(leitura.passagens(texto, CFG))
    assert saida[0][0] == "Art. 1º" and saida[-1][0] == "Art. 2º"
    assert saida[-1][1] == "Art. 2º Revogar a norma anterior, nos termos do Art. 5º da Lei."  # citação de artigo não quebra


def test_titulo_vai_no_cabecalho_e_tabela_sumario_e_pagina_ficam_de_fora():
    texto = ("# 4.2 Medição\n\nA medição fica no limite da propriedade do consumidor.\n\nTensão | Corrente\n220 | 15\n\n"
             "4.3 Ramal ........ 12\n\n27\n\n5.1 O ramal é aéreo e sai do poste da distribuidora.\n\n"
             "# Controle de Revisões\n\nRevisão geral do texto e das tabelas da norma.")
    assert list(leitura.passagens(texto, CFG)) == [
        ("4.2 Medição", "A medição fica no limite da propriedade do consumidor."),
        (None, "5.1 O ramal é aéreo e sai do poste da distribuidora."),  # item de outra seção: melhor nenhuma que a errada
    ]


def test_copias_trocam_so_o_nome_e_a_repeticao_no_documento_sai():
    docs = iter([{"id": "aneel:1", "texto": "Art. 1º Aprovar as regras de medição.\n\nArt. 1º Aprovar as regras de medição."}])
    saida = list(leitura.itens(docs, {"aneel:1": DOC}, CFG, random.Random(0)))
    assert len(saida) == 3 and len({x["texto"] for x in saida}) == 1
    assert {x["cabecalho"] for x in saida} == {f"{n} — Art. 1º\n" for n in (DOC["nome"], *DOC["apelidos"])}


def test_prioridade_fora_da_config_nao_entra():
    docs = iter([{"id": "aneel:1", "texto": "Art. 1º Aprovar as regras de medição."}])
    assert not list(leitura.itens(docs, {"aneel:1": {**DOC, "prioridade": 3}}, CFG, random.Random(0)))
