"""Prompts, limpeza e validação do submission.csv, sem torch."""

import pytest

from src.infer.prompts import escolher, limpar, mensagens
from src.infer.submission import escrever, ler_test, validar


def test_mensagens_com_e_sem_system():
    assert mensagens({"system": "", "user": "{question}"}, " Q? ") == [{"role": "user", "content": "Q?"}]
    m = mensagens({"system": "S", "user": "P: {question}"}, "Q?")
    assert m == [{"role": "system", "content": "S"}, {"role": "user", "content": "P: Q?"}]


def test_limpar_tira_tags_e_espacos():
    assert limpar("  A ANEEL regula.</think></think>  ") == "A ANEEL regula."
    assert limpar("<think></think>dez\n dias<|im_end|>") == "dez dias"


def test_escolher_prompt_inexistente():
    with pytest.raises(KeyError, match="não está"):
        escolher({"prompts": {"curto": {}}}, "longo")


def _test_csv(tmp_path):
    f = tmp_path / "test.csv"
    f.write_text('id,question\ndev-0001,"O que é, afinal?"\ndev-0002,Outra\n', encoding="utf-8")
    return f


def test_ida_e_volta_valida(tmp_path):
    perguntas = ler_test(_test_csv(tmp_path))
    assert perguntas[0] == ("dev-0001", "O que é, afinal?")
    out = tmp_path / "sub.csv"
    escrever(out, [("dev-0001", 'Resposta com "aspas", vírgula'), ("dev-0002", "dez dias")])
    assert validar(out, [i for i, _ in perguntas]) == ([], [])


def test_validar_pega_ausente_duplicado_desconhecido_e_vazio(tmp_path):
    out = tmp_path / "sub.csv"
    escrever(out, [("dev-0001", "a"), ("dev-0001", "b"), ("dev-9999", ""), ])
    erros, avisos = validar(out, ["dev-0001", "dev-0002"])
    assert any("duplicados" in e for e in erros) and any("ausentes" in e for e in erros)
    assert any("desconhecidos" in e for e in erros) and any("vazias" in a for a in avisos)


def test_validar_colunas(tmp_path):
    out = tmp_path / "sub.csv"
    out.write_text("id,resposta\ndev-0001,a\n")
    assert "colunas" in validar(out, ["dev-0001"])[0][0]


def test_ler_test_com_bom_e_duplicado(tmp_path):
    f = tmp_path / "test.csv"
    f.write_text("﻿id,question\ndev-0001,A\n", encoding="utf-8")
    assert ler_test(f) == [("dev-0001", "A")]
    f.write_text("id,question\ndev-0001,A\ndev-0001,B\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicados"):
        ler_test(f)


def test_gerar_lote_igual_a_um_por_vez(modelo_mini):
    # em float32 o lote com padding à esquerda dá o mesmo texto que uma conversa por vez
    from src.infer.predict import gerar, gerar_lote, ids_de_parada
    from src.model.load import carregar

    model, tok, _ = carregar(modelo_mini, device="cpu", dtype="float32")
    stop = ids_de_parada(tok, ["<|im_end|>"])
    conversas = [
        [{"role": "user", "content": "Qual é o prazo?"}],
        [{"role": "system", "content": "Responda curto."},
         {"role": "user", "content": "Segundo o Despacho nº 3673/2026, qual é a tarifa TUSD do subgrupo B1?"}],
        [{"role": "user", "content": "Oi"}],
    ]
    um_a_um = [gerar(model, tok, m, 12, stop, "cpu") for m in conversas]
    assert gerar_lote(model, tok, conversas, 12, stop, "cpu") == um_a_um


def test_checar_parcial_recusa_retomar_outra_rodada(tmp_path):
    import json

    from src.infer.predict import checar_parcial

    parcial = tmp_path / "exp-001_curto.parcial.jsonl"
    sig = {"adapter_sha256": "aaaa", "prompt": {"user": "{question}"}, "max_new_tokens": 64}
    checar_parcial(parcial, sig)  # rodada nova: só grava a assinatura
    assert json.loads((tmp_path / "exp-001_curto.assinatura.json").read_text()) == sig
    parcial.write_text('{"id": "dev-0001", "answer": "x"}\n')
    checar_parcial(parcial, sig)  # mesma rodada: retoma
    with pytest.raises(SystemExit, match="adapter_sha256 mudou"):
        checar_parcial(parcial, {**sig, "adapter_sha256": "bbbb"})  # adapter retreinado na mesma pasta
    (tmp_path / "exp-001_curto.assinatura.json").unlink()
    with pytest.raises(SystemExit, match="sem assinatura"):
        checar_parcial(parcial, sig)  # parcial antigo, de antes da assinatura
