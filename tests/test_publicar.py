"""src/model/publicar.py: model card sem buraco, pasta conferida e nada enviado no --dry-run."""

import json

import pytest
import yaml

from src.model import publicar as P

MANIFESTO = {"base": {"modelo": "ceia-research/lumi-4b", "revisao": "27b30f40"}, "commit_do_codigo": "abc1234",
             "arquitetura": {"blocos": 42}, "lora": {"r": 16, "alpha": 32},
             "pesos": {"tensores_ajustados": 71, "tensores_identicos_ao_original": 192}}


@pytest.fixture
def cfg(tmp_path):
    (tmp_path / "m.json").write_text(json.dumps({"n": 300, "token_f1": 0.5123, "por_fonte": {"aneel": {"token_f1": 0.6}}}))
    return {"repo": "time/modelo", "nome": "Modelo X", "codigo": "time/codigo", "dados": "10 fatos", "cartao": "configs/publicar/cartao_modelo.md",
            "professores": [{"nome": "Gemma X", "repo": "g/x", "revisao": "d1c082be9cf3", "licenca": "Apache-2.0", "papel": "fatos"}],
            "resultados": [{"nome": "Este modelo", "metrics": str(tmp_path / "m.json")}], "obrigatorios": ["README.md", "config.json"]}


def test_cartao_preenche_tudo_e_preserva_o_codigo(cfg):
    molde = open(cfg["cartao"], encoding="utf-8").read()  # noqa: SIM115
    texto = P.cartao(molde, cfg, MANIFESTO, {"torch": "2.14.1", "transformers": "5.27.1"})
    assert "| Este modelo | 300 | 0,512 | 0,600 | — |" in texto and "base_model: ceia-research/lumi-4b" in texto
    assert '[{"role": "user", "content": pergunta}]' in texto and not P.CAMPO.findall(texto)  # nenhum {campo} sobrou
    assert "| [Gemma X](https://huggingface.co/g/x) | `d1c082be` | Apache-2.0 | fatos |" in texto
    with pytest.raises(ValueError, match="dados"):
        P.cartao(molde, {**cfg, "dados": "a definir"}, MANIFESTO, {"torch": "x", "transformers": "y"})
    with pytest.raises(ValueError, match="professores"):  # o regulamento pede os professores declarados
        P.cartao(molde, {**cfg, "professores": []}, MANIFESTO, {"torch": "x", "transformers": "y"})


def test_problemas_acha_falta_sobra_e_token(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "x.parcial").write_text("")
    (tmp_path / "notas.md").write_text("token: hf_" + "a" * 30)
    ruins = P.problemas(tmp_path, ["config.json", "model.safetensors"])
    assert ruins == ["falta model.safetensors", "parece ter um token: notas.md", "não deveria estar aqui: x.parcial"]


def test_dry_run_escreve_o_cartao_e_nao_envia(tmp_path, cfg, monkeypatch):
    pasta = tmp_path / "modelo"
    pasta.mkdir()
    (pasta / "manifesto_arquitetura.json").write_text(json.dumps(MANIFESTO))
    (pasta / "config.json").write_text("{}")
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    monkeypatch.setattr(P, "publicar", lambda *a: pytest.fail("não podia enviar"))
    args = ["--config", str(tmp_path / "cfg.yaml"), "--pasta", str(pasta)]
    assert P.main([*args, "--dry-run"]) == 0 and "# Modelo X" in (pasta / "README.md").read_text(encoding="utf-8")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert P.main(args) == 1  # sem token não envia
