import json

import pytest

from src.eval.erros import classificar_erro, main, tabela, tipo_do_gabarito


@pytest.mark.parametrize(
    "gold, tipo",
    [
        ("28 de fevereiro de 2026", "data"),
        ("30 (trinta) dias, de 1º/12/2026 a 30/12/2026", "data"),
        ("REN nº 1.000/2021", "norma"),
        ("eletroduto rígido conforme NBR 5598 ou NBR 5597", "norma"),
        ("R$ 745.936,41", "valor"),
        ("6,0%", "valor"),
        ("512 kbps", "valor"),
        ("SUPORTE L DE TOPO DE POSTE", "nome"),
        ("Produção Independente de Energia - PIE", "texto"),
        ("conectores de cobre, de alumínio, de latão e de bronze", "lista"),
        ("salva os dados informados no banco de dados", "texto"),
    ],
)
def test_tipo_do_gabarito(gold, tipo):
    assert tipo_do_gabarito(gold) == tipo


@pytest.mark.parametrize(
    "pred, gold, erro",
    [
        ("R$ 745.936,41", "R$ 745.936,41", "certo"),
        ("", "4,04", "vazio"),
        ("3,50", "4,04", "errado"),
        ("o valor é de R$ 745.936,41 por mês", "R$ 745.936,41", "longo"),
        ("Despacho", "Despacho nº 3.012 de 2026", "curto"),
        ("Despacho nº 9 de 2025 da SRD", "Despacho nº 3.012 de 2026", "parcial"),
    ],
)
def test_classificar_erro(pred, gold, erro):
    assert classificar_erro(pred, gold) == erro


def test_tabela_e_cli(tmp_path):
    val = tmp_path / "val.jsonl"
    linhas = [
        {"id": "a", "pergunta": "Qual a data?", "resposta": "28 de fevereiro de 2026", "fonte": "aneel"},
        {"id": "b", "pergunta": "Qual o valor?", "resposta": "4,04", "fonte": "cemig"},
        {"id": "c", "pergunta": "Qual a norma?", "resposta": "NBR 5598", "fonte": "cemig"},
    ]
    val.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in linhas), encoding="utf-8")
    preds = tmp_path / "preds.jsonl"
    respostas = {"a": "28 de fevereiro de 2026", "b": "3,50", "c": ""}
    preds.write_text(
        "".join(json.dumps({"id": k, "pred": v}) + "\n" for k, v in respostas.items()), encoding="utf-8"
    )
    linhas_tab = tabela({"exp": {r["id"]: r for r in map(json.loads, preds.read_text().splitlines())}},
                        {r["id"]: r for r in linhas})
    por_tipo = {x["grupo"]: x for x in linhas_tab if x["por"] == "tipo"}
    assert por_tipo["data"]["exp"] == 1.0 and por_tipo["valor"]["exp"] == 0.0
    assert por_tipo["norma"]["erros"]["exp"] == {"vazio": 1}

    out = tmp_path / "erros"
    assert main(["--val", str(val), "--preds", f"exp={preds}", "--out", str(out), "--exemplos", "2"]) == 0
    md = (tmp_path / "erros.md").read_text(encoding="utf-8")
    assert "| data |" in md and "Exemplos" in md
    assert json.loads((tmp_path / "erros.json").read_text())["n"] == 3
    assert main(["--val", str(val), "--preds", f"exp={preds}", "--out", str(out), "--limit", "1"]) == 0
