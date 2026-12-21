import json

import pytest

from src.eval.comparar import comparar, intervalo, main, veredito


def _preds(respostas, gold="30 dias"):
    return {f"q{i}": {"id": f"q{i}", "pred": r, "gold": gold} for i, r in enumerate(respostas)}


def test_veredito_so_ganha_com_o_intervalo_inteiro_acima_de_zero():
    assert veredito(0.001, 0.03) == "ganha"
    assert veredito(-0.001, 0.03) == "empate"
    assert veredito(-0.03, -0.001) == "perde"


def test_respostas_iguais_empatam_e_melhora_consistente_ganha():
    ids = [f"q{i}" for i in range(40)]
    ruim, boa = _preds(["nada"] * 40), _preds(["30 dias"] * 30 + ["nada"] * 10)
    igual = comparar(ruim, ruim, ids, {}, 500, 42)
    assert igual["dif"] == 0 and igual["veredito"] == "empate"
    r = comparar(ruim, boa, ids, {}, 500, 42)
    assert (r["f1_a"], r["f1_b"], r["dif"]) == (0.0, 0.75, 0.75)
    assert r["veredito"] == "ganha" and (r["melhora"], r["piora"]) == (30, 0)
    assert comparar(boa, ruim, ids, {}, 500, 42)["veredito"] == "perde"


def test_sorteio_por_documento_alarga_o_intervalo():
    """10 perguntas do mesmo documento que acertam juntas valem quase uma só observação."""
    difs = [0.5] * 10 + [0.0] * 10 + [-0.4] * 10
    soltas = intervalo([[d] for d in difs], 2000, 42)
    juntas = intervalo([difs[i:i + 10] for i in range(0, 30, 10)], 2000, 42)
    assert juntas[1] - juntas[0] > soltas[1] - soltas[0]
    assert intervalo([[d] for d in difs], 2000, 42) == soltas  # seed fixa: mesmo resultado


def test_validacoes_diferentes_sao_recusadas():
    with pytest.raises(ValueError, match="gabaritos diferentes"):
        comparar(_preds(["a"]), _preds(["a"], gold="60 dias"), ["q0"], {}, 10, 42)


def test_cli_grava_tabela_por_fonte(tmp_path):
    val = [{"id": f"q{i}", "pergunta": "?", "resposta": "30 dias", "doc_id": f"d{i // 2}",
            "fonte": "aneel" if i < 10 else "cemig"} for i in range(20)]
    (tmp_path / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in val), encoding="utf-8")
    for nome, ps in (("a", _preds(["nada"] * 20)), ("b", _preds(["30 dias"] * 10 + ["nada"] * 10))):
        (tmp_path / f"{nome}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ps.values()), encoding="utf-8")
    args = ["--val", str(tmp_path / "val.jsonl"), "--reamostras", "300", "--out", str(tmp_path / "saida"),
            "--preds", f"a={tmp_path / 'a.jsonl'}", f"b={tmp_path / 'b.jsonl'}"]
    assert main(args) == 0
    linhas = json.loads((tmp_path / "saida.json").read_text(encoding="utf-8"))
    assert [(x["recorte"], x["n"], x["grupos"], x["veredito"]) for x in linhas] == [
        ("todas", 20, 10, "ganha"), ("aneel", 10, 5, "ganha"), ("cemig", 10, 5, "empate")]
    assert "| a → b | todas | 20 | 0.0000 | 0.5000 | +0.5000 |" in (tmp_path / "saida.md").read_text(encoding="utf-8")
