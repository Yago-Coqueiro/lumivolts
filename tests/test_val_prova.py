"""val_prova: sorteio por fonte, formato que a avaliação lê e folhas de conferência sem par repetido."""

import hashlib
import json
import random

import pytest
import yaml

from src.data import val_prova as V
from src.eval.run import ler_val


def _fato(i, fonte):
    return {"id": f"{fonte}:{i}#0~qwen~0", "alvo": f"{fonte}:{i}#0", "doc_id": f"{fonte}:{i}", "fonte": fonte, "tipo": "prazo",
            "resposta": f"{i} dias", "evidencia": f"em até {i} dias", "perguntas": {"1": f"Qual é o prazo {i}?"}}


FATOS = [_fato(i, f) for f in ("aneel", "cemig") for i in range(30)]


def test_escolher_equilibra_as_fontes_e_repete_com_a_mesma_seed():
    a = V.escolher(FATOS, 10, random.Random(42))
    assert sum(x["fonte"] == "aneel" for x in a) == 10 == sum(x["fonte"] == "cemig" for x in a)
    assert a == V.escolher(FATOS, 10, random.Random(42))
    assert len(V.escolher(FATOS, 100, random.Random(0))) == 60  # menos fatos que o pedido: vão todos


def test_folhas_nao_repetem_par_e_dividem_as_fontes():
    f = V.folhas([V.linha(x) for x in FATOS], ["yago", "felipe"], 20, random.Random(42))
    ids = [x["id"] for pares in f.values() for x in pares]
    assert len(ids) == 40 == len(set(ids))
    assert all(sum(x["fonte"] == "aneel" for x in pares) == 10 for pares in f.values())


def test_main_grava_no_formato_da_avaliacao_e_a_folha_traz_o_trecho(tmp_path):
    fatos, alvos = tmp_path / "f.jsonl", tmp_path / "a.jsonl"
    fatos.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in FATOS), encoding="utf-8")
    alvos.write_text("".join(json.dumps({"id": x["alvo"], "nome": "REN ANEEL nº 1/2026", "texto": x["evidencia"]},
                                        ensure_ascii=False) + "\n" for x in FATOS), encoding="utf-8")
    cfg = {"seed": 42, "fatos": str(fatos), "alvos": str(alvos), "por_fonte": 5, "saida": str(tmp_path / "val.jsonl"),
           "conferencia": {"pessoas": ["yago"], "por_pessoa": 4, "pasta": str(tmp_path / "conf")}}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert V.main(["--config", str(tmp_path / "c.yaml"), "--limit", "40"]) == 0  # 30 da ANEEL e 10 da CEMIG
    val = ler_val(tmp_path / "val.jsonl")
    assert len(val) == 10 and all(x["pergunta"].startswith("Qual é o prazo") for x in val)
    folha = (tmp_path / "conf" / "conferir_yago.md").read_text(encoding="utf-8")
    assert folha.count("**Pergunta:**") == 4 and "em até" in folha


def test_excluir_tira_do_arquivo_sem_mudar_o_sorteio_nem_reescrever_a_folha(tmp_path):
    fatos, alvos = tmp_path / "f.jsonl", tmp_path / "a.jsonl"
    fatos.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in FATOS), encoding="utf-8")
    alvos.write_text("".join(json.dumps({"id": x["alvo"], "texto": x["evidencia"]}) + "\n" for x in FATOS), encoding="utf-8")
    cfg = {"seed": 42, "fatos": str(fatos), "alvos": str(alvos), "por_fonte": 5, "saida": str(tmp_path / "val.jsonl"),
           "conferencia": {"pessoas": ["yago"], "por_pessoa": 4, "pasta": str(tmp_path / "conf")}}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert V.main(["--config", str(tmp_path / "c.yaml")]) == 0
    antes = [x["id"] for x in ler_val(tmp_path / "val.jsonl")]
    folha = tmp_path / "conf" / "conferir_yago.md"
    folha.write_text(folha.read_text(encoding="utf-8").replace("- [ ] certo", "- [x] certo", 1), encoding="utf-8")
    (tmp_path / "c.yaml").write_text(yaml.safe_dump({**cfg, "excluir": [antes[0]]}), encoding="utf-8")
    assert V.main(["--config", str(tmp_path / "c.yaml")]) == 0
    assert [x["id"] for x in ler_val(tmp_path / "val.jsonl")] == antes[1:]
    assert "- [x] certo" in folha.read_text(encoding="utf-8")  # as marcas de quem conferiu ficam


def test_fica_so_a_primeira_pergunta_quando_as_redacoes_vem_emendadas():
    # Com redacoes: 1, o Qwen pôs as três redações numa string só (155 de 159 fatos em 21/12).
    assert V.primeira_pergunta("Quando entra em vigor a REN nº 1/2026? A REN nº 1/2026 vale desde quando?") == (
        "Quando entra em vigor a REN nº 1/2026?"
    )
    assert V.primeira_pergunta("Qual é o prazo da REN nº 1/2026?") == "Qual é o prazo da REN nº 1/2026?"
    assert V.primeira_pergunta("Qual é o prazo da REN nº 1/2026? ") == "Qual é o prazo da REN nº 1/2026? "
    assert V.primeira_pergunta("Sem interrogação") == "Sem interrogação"


def test_v2_comeca_com_a_v1_intacta_e_nao_repete_pergunta(tmp_path):
    def grava(nome, linhas):
        (tmp_path / nome).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in linhas), encoding="utf-8", newline="\n")
        return str(tmp_path / nome)

    base = grava("v1.jsonl", [V.linha(FATOS[0])])
    treino = grava("treino.jsonl", [{"pergunta": "Qual é o prazo 1?", "doc_id": "aneel:1"}, {"pergunta": "Qual é o prazo 2?", "doc_id": "aneel:9"}])
    (tmp_path / "prova.csv").write_text("id,question\n1,Qual é o prazo 3?\n", encoding="utf-8")
    novos = [{**x, "id": x["id"] + "+n"} for x in FATOS[:5]]
    cfg = {"seed": 42, "fatos": grava("f.jsonl", novos), "alvos": grava("a.jsonl", []), "por_fonte": 100, "saida": str(tmp_path / "v2.jsonl"),
           "conferencia": {"pessoas": [], "por_pessoa": 0, "pasta": str(tmp_path)},
           "base": {"arquivo": base, "sha256": hashlib.sha256((tmp_path / "v1.jsonl").read_bytes()).hexdigest(), "limite": 1.0,
                    "referencias": [str(tmp_path / "prova.csv"), base, treino]}}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert V.main(["--config", str(tmp_path / "c.yaml")]) == 0
    assert (tmp_path / "v2.jsonl").read_bytes().startswith((tmp_path / "v1.jsonl").read_bytes())
    # saem a 0 (está na v1), a 1 (treino do mesmo documento) e a 3 (prova); a 2 fica, porque o treino a pergunta de outro documento
    assert [x["id"] for x in ler_val(tmp_path / "v2.jsonl")] == [FATOS[0]["id"], novos[2]["id"], novos[4]["id"]]
    cfg["base"] = {k: v for k, v in cfg["base"].items() if k not in ("arquivo", "sha256")}  # val_grandes: só as novas, com o mesmo filtro
    (tmp_path / "g.yaml").write_text(yaml.safe_dump({**cfg, "saida": str(tmp_path / "g.jsonl")}), encoding="utf-8")
    assert V.main(["--config", str(tmp_path / "g.yaml")]) == 0
    assert [x["id"] for x in ler_val(tmp_path / "g.jsonl")] == [novos[2]["id"], novos[4]["id"]]
    (tmp_path / "v1.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="versão congelada"):
        V.main(["--config", str(tmp_path / "c.yaml")])
