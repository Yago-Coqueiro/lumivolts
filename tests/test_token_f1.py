"""Uma regra da descrição do Kaggle por teste (docs/03-avaliacao.md)."""

import pytest

from src.eval.token_f1 import mean_scores, normalize, score, token_f1


def test_maiusculas_e_acentos_nao_importam():
    assert normalize("ANEEL Regulação Tarifária") == ["aneel", "regulacao", "tarifaria"]
    assert token_f1("Regulação", "regulacao") == 1.0


def test_pontuacao_separa_tokens():
    assert normalize("art. 5º, §2º; REN-1.000/2021") == ["art", "5o", "2o", "ren", "1", "000", "2021"]


def test_numeros_sao_tokens_e_separados_pela_pontuacao():
    assert normalize("R$ 1.234,56") == ["r", "1", "234", "56"]
    # "1" e "234" ≠ "1234"; só "56" bate: P = 1/3, R = 1/2, F1 = 0,4. O formato do número importa.
    assert token_f1("1.234,56", "1234,56") == pytest.approx(0.4)


def test_numero_parcial_conta_por_token():
    s = score("1.234,56", "1234,56")
    assert s.precision == pytest.approx(1 / 3) and s.recall == pytest.approx(1 / 2)


def test_repeticao_conta_ate_o_minimo():
    s = score("a a a b", "a b b")
    # comuns: min(3,1) de "a" + min(1,2) de "b" = 2
    assert s.precision == pytest.approx(2 / 4) and s.recall == pytest.approx(2 / 3)
    assert s.f1 == pytest.approx(2 * (1 / 2) * (2 / 3) / (1 / 2 + 2 / 3))


def test_vazio_ou_sem_tokens_vale_zero():
    assert token_f1("", "algo") == 0.0
    assert token_f1("...!?", "algo") == 0.0
    assert token_f1(None, "algo") == 0.0
    assert token_f1("algo", "") == 0.0


def test_resposta_prolixa_perde_precisao():
    curta, longa = "dez dias", "o prazo previsto na resolução é de dez dias úteis"
    assert token_f1(curta, "dez dias") == 1.0
    assert token_f1(longa, "dez dias") < 0.5


def test_media_por_pergunta():
    m = mean_scores(["a", "b", ""], ["a", "c", "d"])
    assert m["token_f1"] == pytest.approx(1 / 3) and m["n"] == 3
    with pytest.raises(ValueError):
        mean_scores(["a"], ["a", "b"])
