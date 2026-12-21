"""src/eval/run.py: leitura da validação, resumo das métricas e ponta a ponta com o modelo mini em CPU."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from src.eval import run


def _val(tmp_path, n=3):
    linhas = [
        {"id": f"q{i}", "pergunta": f"Qual é o valor {i}?", "resposta": f"{i} kW"}
        for i in range(n)
    ]
    p = tmp_path / "val.jsonl"
    p.write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in linhas),
        encoding="utf-8",
    )
    return p


def test_ler_val_exige_campos(tmp_path):
    p = tmp_path / "v.jsonl"
    p.write_text('{"id": "a", "pergunta": "x?"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="resposta"):
        run.ler_val(p)


def test_nome_da_rodada():
    assert run.nome_da_rodada(None, "curto", None) == "base_curto"
    assert run.nome_da_rodada("outputs/exp-001", "curto", 5) == "exp-001_curto_limit"
    assert run.nome_da_rodada("outputs/exp-002/epoca-2", "curto", None) == "exp-002-epoca-2_curto"
    assert (
        run.nome_da_rodada("outputs/exp-002", "curto", None, Path("d/qa_val_vistos.jsonl"))
        == "exp-002_curto_qa_val_vistos"
    )


def test_resumir_conta_vazias_e_cortadas():
    linhas = [
        {"pred": "460,32", "gold": "460,32", "parou": True},
        {"pred": "", "gold": "10 dias", "parou": False},
    ]
    m = run.resumir(linhas, {"prompt": "curto"})
    assert (
        m["token_f1"],
        m["n"],
        m["vazias"],
        m["cortadas_no_limite"],
        m["prompt"],
    ) == (0.5, 2, 1, 1, "curto")


def test_ponta_a_ponta_com_modelo_mini_e_retomada(tmp_path, modelo_mini):
    icfg = yaml.safe_load(Path("configs/infer.yaml").read_text())
    icfg["max_new_tokens"] = 4
    (tmp_path / "infer.yaml").write_text(yaml.safe_dump(icfg, allow_unicode=True))
    cfg = {
        "infer_config": str(tmp_path / "infer.yaml"),
        "prompt": "curto",
        "val": str(_val(tmp_path)),
        "out_dir": str(tmp_path / "eval"),
    }
    (tmp_path / "eval.yaml").write_text(yaml.safe_dump(cfg))
    args = [
        "--config",
        str(tmp_path / "eval.yaml"),
        "--snapshot",
        str(modelo_mini),
        "--device",
        "cpu",
        "--limit",
        "2",
    ]
    assert run.main(args) == 0
    out = tmp_path / "eval" / "base_curto_limit"
    m = json.loads((out / "metrics.json").read_text())
    assert m["n"] == 2 and m["parcial"] and 0.0 <= m["token_f1"] <= 1.0
    assert len((out / "preds.jsonl").read_text().splitlines()) == 2
    # segunda rodada retoma do parcial: não gera de novo nem duplica
    assert run.main(args) == 0
    assert len((out / "preds.parcial.jsonl").read_text().splitlines()) == 2


def test_retomada_recusa_rodada_diferente(tmp_path, modelo_mini):
    icfg = yaml.safe_load(Path("configs/infer.yaml").read_text())
    icfg["max_new_tokens"] = 2
    (tmp_path / "infer.yaml").write_text(yaml.safe_dump(icfg, allow_unicode=True))
    val = _val(tmp_path)
    cfg = {
        "infer_config": str(tmp_path / "infer.yaml"),
        "prompt": "curto",
        "val": str(val),
        "out_dir": str(tmp_path / "eval"),
    }
    (tmp_path / "eval.yaml").write_text(yaml.safe_dump(cfg))
    args = [
        "--config",
        str(tmp_path / "eval.yaml"),
        "--snapshot",
        str(modelo_mini),
        "--device",
        "cpu",
        "--limit",
        "2",
    ]
    assert run.main(args) == 0
    # mesma pasta, mesmos ids, gabarito diferente: não pode devolver a nota antiga
    val.write_text(
        val.read_text(encoding="utf-8").replace("kW", "MW"), encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="outra rodada"):
        run.main(args)


def test_por_fonte_separa_as_medias_e_aceita_validacao_sem_fonte():
    linhas = [{"id": "1", "f1": 1.0}, {"id": "2", "f1": 0.5}, {"id": "3", "f1": 0.0}]
    val = [{"id": "1", "fonte": "aneel"}, {"id": "2", "fonte": "cemig"}, {"id": "3", "fonte": "cemig"}]
    assert run.por_fonte(linhas, val) == {"aneel": {"n": 1, "token_f1": 1.0}, "cemig": {"n": 2, "token_f1": 0.25}}
    assert run.por_fonte(linhas, [{"id": "1"}]) == {}
