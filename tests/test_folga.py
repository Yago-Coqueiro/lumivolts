"""scripts/eval/folga.py: a conta das duas folgas e o pré-teste de ponta a ponta com o modelo mini em CPU."""

import importlib.util
import json
from pathlib import Path

import yaml

_spec = importlib.util.spec_from_file_location("folga", Path("scripts/eval/folga.py"))
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)


def _linha(gulosa, melhor, trecho, parou=True):
    return {"f1_gulosa": gulosa, "f1_amostras_media": (gulosa + melhor) / 2, "f1_melhor": melhor, "f1_trecho": trecho,
            "parou": parou}


def test_resumo_mede_as_duas_folgas_e_as_viraveis():
    m = F.resumo([_linha(0.0, 1.0, 0.5), _linha(1.0, 1.0, 1.0, parou=False)], 0.05)
    assert m["f1_gulosa"] == 0.5 and m["f1_melhor"] == 1.0 and m["f1_trecho"] == 0.75
    assert m["folga_reforco"] == 0.5 and m["folga_destilacao"] == 0.25
    assert m["reforco_vale"] and m["destilacao_vale"] and m["viraveis"] == 1 and m["cortadas"] == 1


def test_resumo_sem_folga_nao_vale():
    m = F.resumo([_linha(0.8, 0.82, 0.8)], 0.05)
    assert not m["reforco_vale"] and not m["destilacao_vale"]


def test_trecho_vem_antes_da_pergunta_numa_mensagem_so():
    msgs = F.com_trecho("Trecho de {nome}:\n{trecho}\n\nPergunta: {question}",
                        {"nome": "ND-5.30", "trecho": "texto com {chaves}", "pergunta": " Qual? "})
    assert msgs == [{"role": "user", "content": "Trecho de ND-5.30:\ntexto com {chaves}\n\nPergunta: Qual?"}]


def test_ponta_a_ponta_com_modelo_mini_e_retomada(tmp_path, modelo_mini):
    icfg = yaml.safe_load(Path("configs/infer_oficial.yaml").read_text(encoding="utf-8"))
    icfg["max_new_tokens"] = 4
    (tmp_path / "infer.yaml").write_text(yaml.safe_dump(icfg, allow_unicode=True), encoding="utf-8")
    pares = [{"id": f"p{i}", "fonte": "aneel", "pergunta": f"Qual é o prazo {i}?", "resposta": "90 dias", "nome": "REN",
              "trecho": "O prazo é de 90 dias."} for i in range(3)]
    (tmp_path / "folga.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pares), encoding="utf-8")
    cfg = {**yaml.safe_load(Path("configs/folga.yaml").read_text(encoding="utf-8")), "infer_config": str(tmp_path / "infer.yaml"),
           "dados": str(tmp_path / "folga.jsonl"), "out_dir": str(tmp_path / "out"), "amostras": 3, "max_tokens_amostra": 4}
    (tmp_path / "folga.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    args = ["--config", str(tmp_path / "folga.yaml"), "--snapshot", str(modelo_mini), "--device", "cpu", "--limit", "2"]
    assert F.main(args) == 0
    out = tmp_path / "out" / "base_limit2"
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert m["n"] == 2 and m["parcial"] and m["amostras"] == 3
    linhas = [json.loads(x) for x in (out / "preds.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(len(r["amostras"]) == 3 and len(r["f1_amostras"]) == 3 for r in linhas)
    assert all(r["f1_melhor"] == max(r["f1_amostras"]) for r in linhas)
    # retomada: não gera de novo nem duplica
    assert F.main(args) == 0
    assert len((out / "preds.parcial.jsonl").read_text(encoding="utf-8").splitlines()) == 2
