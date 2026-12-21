"""src/eval/memoria.py: `decorada` tem de dizer o mesmo que gerar a resposta e conferir."""

import json

import yaml

from src.eval import memoria


def test_decorada_equivale_a_gerar_a_mesma_resposta(modelo_mini, tmp_path):
    from src.infer.predict import gerar
    from src.infer.prompts import mensagens
    from src.model.load import carregar

    icfg = yaml.safe_load(open("configs/infer_oficial.yaml", encoding="utf-8"))  # noqa: SIM115
    icfg["dtype"] = "float32"
    (tmp_path / "infer.yaml").write_text(yaml.safe_dump(icfg, allow_unicode=True), encoding="utf-8")
    (tmp_path / "eval.yaml").write_text(yaml.safe_dump({"infer_config": str(tmp_path / "infer.yaml"), "prompt": "oficial"}))
    model, tok, _ = carregar(modelo_mini, device="cpu", dtype="float32")
    pares = []
    for i, q in enumerate(["Qual é o prazo?", "Quem aprova o projeto?"]):
        # o que o modelo escreveria vira a resposta certa: tem de contar como decorada até o token de fim
        texto, _, _ = gerar(model, tok, mensagens(icfg["prompts"]["oficial"], q), 5, [2], "cpu")
        pares += [{"id": f"{i}a", "pergunta": q, "resposta": texto, "fonte": "aneel"},
                  {"id": f"{i}b", "pergunta": q, "resposta": "30 dias úteis contados do protocolo", "fonte": "cemig"}]
    (tmp_path / "val.jsonl").write_text("".join(json.dumps(x) + "\n" for x in pares), encoding="utf-8")
    exemplos, _ = memoria.tokenizar(tok, pares, icfg["prompts"]["oficial"], "", 512)
    r = memoria.medir(model, exemplos, 0, "cpu")
    for i, x in enumerate(pares):
        igual = gerar(model, tok, mensagens(icfg["prompts"]["oficial"], x["pergunta"]), r[i]["tokens"], [2], "cpu")[0]
        assert r[i]["decorada"] == (igual == x["resposta"]), x
    args = ["--config", str(tmp_path / "eval.yaml"), "--snapshot", str(modelo_mini), "--device", "cpu", "--val", str(tmp_path / "val.jsonl")]
    assert memoria.main([*args, "--out-dir", str(tmp_path / "out"), "--lote", "3"]) == 0
    resumo = json.loads((tmp_path / "out" / "base_oficial_val.json").read_text(encoding="utf-8"))
    assert resumo["n"] == 4 and set(resumo["por_fonte"]) == {"aneel", "cemig"}
    linhas = [json.loads(x) for x in (tmp_path / "out" / "base_oficial_val.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [x["id"] for x in linhas] == ["0a", "0b", "1a", "1b"]  # na ordem do arquivo, não na do tamanho
