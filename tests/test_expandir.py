"""src/model/expandir.py: blocos MLP novos começam sem efeito, a base fica inteira e o treino grava o que a inferência lê."""

import json
from pathlib import Path

import pytest
import yaml

from src.model import expandir as E

LUMI = "M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-"
TIPOS = [{"M": "mamba", "-": "mlp", "*": "attention"}[c] for c in LUMI]


def test_posicoes_sao_mlps_espalhados_pela_profundidade():
    p = E.posicoes(TIPOS, 4)
    assert len(p) == 4 and all(TIPOS[i] == "mlp" for i in p) and p == sorted(p)
    assert p[0] > 1 and p[-1] < len(TIPOS) - 1
    with pytest.raises(ValueError):
        E.posicoes(TIPOS, 18)


def test_expandir_mantem_os_42_na_ordem_e_poe_o_novo_logo_depois():
    tipos, mapa, novos = E.expandir_tipos(TIPOS, E.posicoes(TIPOS, 4))
    assert len(tipos) == 46 and sorted(mapa.values()) == sorted(set(mapa.values()))
    assert [tipos[mapa[i]] for i in range(42)] == TIPOS  # os 42 da base, na mesma ordem
    assert all(tipos[j] == "mlp" and j == origem + 1 for j, origem in novos.items())
    pad = E.padrao(tipos)
    assert (pad.count("M"), pad.count("-"), pad.count("*")) == (21, 21, 4)
    with pytest.raises(ValueError, match="não é MLP"):
        E.expandir_tipos(TIPOS, [0])


def test_regra_de_camadas_renumera_so_o_indice_do_bloco():
    padrao, troca = E.regra_de_camadas({0: 0, 1: 1, 2: 3})
    import re
    assert re.sub(padrao, troca, "model.layers.2.mixer.up_proj.weight") == "model.layers.3.mixer.up_proj.weight"
    assert re.sub(padrao, troca, "model.embeddings.weight") == "model.embeddings.weight"


def test_do_adapter_le_a_pasta_ou_a_de_cima(tmp_path):
    E.gravar(tmp_path, [1, 4], ["mamba", "mlp", "mamba", "attention", "mlp", "mamba", "mlp"])
    (tmp_path / "epoca-2").mkdir()
    assert E.do_adapter(tmp_path) == [1, 4] and E.do_adapter(tmp_path / "epoca-2") == [1, 4]
    assert E.do_adapter(None) is None and E.do_adapter(tmp_path / "nada" / "x") is None
    info = json.loads((tmp_path / "expansao.json").read_text(encoding="utf-8"))
    assert info["blocos"] == 9 and info["padrao"] == "M--M*--M-" and info["retencao_base"] == "7/7"


def test_expandido_sem_treino_responde_igual_ao_base(nemotron_mini):
    torch = pytest.importorskip("torch")
    from src.model.load import carregar

    base, tok, _ = carregar(Path(nemotron_mini), device="cpu", dtype="float32")
    exp, _, info = carregar(Path(nemotron_mini), device="cpu", dtype="float32", expansao=[1, 4])
    assert info["blocos_novos"] == [2, 6] and len(exp.model.layers) == 9
    ids = tok("Qual é o prazo da REN 1.170?", return_tensors="pt")["input_ids"]
    with torch.no_grad():
        assert torch.allclose(base(ids).logits, exp(ids).logits, atol=1e-6, rtol=0)
    # o bloco novo é a cópia do anterior, com a saída zerada; os da base são os mesmos pesos
    assert torch.equal(exp.model.layers[2].mixer.up_proj.weight, exp.model.layers[1].mixer.up_proj.weight)
    assert not exp.model.layers[2].mixer.down_proj.weight.any()
    assert torch.equal(exp.model.layers[7].mixer.in_proj.weight, base.model.layers[5].mixer.in_proj.weight)
    # e o bloco novo muda a resposta assim que ganha peso: ele está mesmo no caminho
    with torch.no_grad():
        exp.model.layers[2].mixer.down_proj.weight.normal_(0, 0.5)
        assert not torch.allclose(base(ids).logits, exp(ids).logits, atol=1e-3)


def test_sft_treina_os_blocos_novos_por_inteiro_e_a_inferencia_remonta(tmp_path, nemotron_mini):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from peft import PeftModel
    from safetensors.torch import load_file

    from src.model.load import carregar
    from src.train import sft

    pares = [{"pergunta": f"Qual é o prazo {i}?", "resposta": "90 dias"} for i in range(8)]
    (tmp_path / "treino.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pares), encoding="utf-8")
    cfg = yaml.safe_load(Path("configs/train/exp012_blocos.yaml").read_text(encoding="utf-8"))
    icfg = yaml.safe_load(Path(cfg["infer_config"]).read_text(encoding="utf-8"))
    icfg["dtype"] = "float32"
    (tmp_path / "infer.yaml").write_text(yaml.safe_dump(icfg, allow_unicode=True), encoding="utf-8")
    cfg.update({"infer_config": str(tmp_path / "infer.yaml"), "output_dir": str(tmp_path / "out"), "device": "cpu",
                "data": {"train": str(tmp_path / "treino.jsonl"), "val": None}, "blocos_novos": {"depois_de": [1, 4]}})
    cfg["lora"]["target_modules"] = ["in_proj", "up_proj", "down_proj"]
    cfg["train"].update({"batch_size": 4, "grad_accum": 1, "epochs": 1, "max_steps": -1, "gradient_checkpointing": False,
                         "chunk_size": None, "agrupar_por_tamanho": False, "salvar_por_epoca": False, "lr": 1e-2})
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    assert sft.main(["--config", str(tmp_path / "cfg.yaml"), "--snapshot", str(nemotron_mini), "--device", "cpu"]) == 0
    out = tmp_path / "out"
    assert E.do_adapter(out) == [1, 4]
    pesos = load_file(out / "adapter_model.safetensors")
    cheios = [k for k in pesos if "layers.2.mixer.down_proj" in k and "lora" not in k]
    assert cheios and pesos[cheios[0]].shape == (32, 64) and pesos[cheios[0]].any()  # treinado por inteiro, saiu do zero
    assert not any("layers.2.mixer" in k and "lora_" in k for k in pesos)  # bloco novo fora do LoRA
    assert any("layers.1.mixer.up_proj.lora_A" in k for k in pesos)  # o resto continua com LoRA
    # a inferência remonta o mesmo modelo pelo expansao.json e carrega o adapter sem sobrar nem faltar peso
    model, _, info = carregar(Path(nemotron_mini), device="cpu", dtype="float32", expansao=E.do_adapter(out))
    model = PeftModel.from_pretrained(model, str(out))
    assert info["blocos_novos"] == [2, 6]
    w = model.base_model.model.model.layers[2].mixer.down_proj
    assert w.modules_to_save["default"].weight.any() and torch.is_tensor(w.modules_to_save["default"].weight)


def test_grpo_parte_do_adapter_com_blocos_novos_e_mexe_so_no_lora(tmp_path, nemotron_mini, monkeypatch):
    """Etapa E do MVP 7.6: o reforço por cima do EXP-012 remonta os 46 blocos pelo expansao.json do adapter de
    partida, deixa os blocos novos como estão e grava o expansao.json junto do adapter final."""
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    from safetensors.torch import load_file

    from src.train import grpo, sft

    pares = [{"id": f"p{i}", "fato": f"f{i}", "pergunta": f"Qual é o prazo {i}?", "resposta": "90 dias"} for i in range(4)]
    (tmp_path / "treino.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pares), encoding="utf-8")
    icfg = yaml.safe_load(Path("configs/infer_oficial.yaml").read_text(encoding="utf-8"))
    icfg["dtype"] = "float32"
    (tmp_path / "infer.yaml").write_text(yaml.safe_dump(icfg, allow_unicode=True), encoding="utf-8")
    cfg = yaml.safe_load(Path("configs/train/exp012_blocos.yaml").read_text(encoding="utf-8"))
    cfg.update({"infer_config": str(tmp_path / "infer.yaml"), "output_dir": str(tmp_path / "sft"), "device": "cpu",
                "data": {"train": str(tmp_path / "treino.jsonl"), "val": None}, "blocos_novos": {"depois_de": [1, 4]}})
    cfg["lora"]["target_modules"] = ["in_proj", "up_proj", "down_proj"]
    cfg["train"].update({"batch_size": 4, "grad_accum": 1, "epochs": 1, "max_steps": -1, "gradient_checkpointing": False,
                         "chunk_size": None, "agrupar_por_tamanho": False, "salvar_por_epoca": False, "lr": 1e-2})
    (tmp_path / "sft.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    assert sft.main(["--config", str(tmp_path / "sft.yaml"), "--snapshot", str(nemotron_mini), "--device", "cpu"]) == 0

    g = yaml.safe_load(Path("configs/train/exp010_grpo.yaml").read_text(encoding="utf-8"))
    g.update({"infer_config": str(tmp_path / "infer.yaml"), "adapter_inicial": str(tmp_path / "sft"),
              "output_dir": str(tmp_path / "rl"), "device": "cpu", "data": {"train": str(tmp_path / "treino.jsonl")}})
    g["grpo"].update({"amostras": 3, "max_tokens": 4, "perguntas_por_passo": 2, "salvar_cada": 10, "chunk_size": None,
                      "lr": 1e-2})
    (tmp_path / "rl.yaml").write_text(yaml.safe_dump(g, allow_unicode=True), encoding="utf-8")
    # o modelo mini erra tudo (F1 0 em todas as respostas, sem sinal): uma recompensa que varia com o texto dá sinal
    monkeypatch.setattr(grpo, "recompensa", lambda texto, *_: len(texto) % 3 / 2)
    assert grpo.main(["--config", str(tmp_path / "rl.yaml"), "--snapshot", str(nemotron_mini), "--device", "cpu",
                      "--limit", "4"]) == 0
    assert E.do_adapter(tmp_path / "rl") == [1, 4]
    antes, depois = load_file(tmp_path / "sft" / "adapter_model.safetensors"), load_file(tmp_path / "rl" / "adapter_model.safetensors")
    assert set(antes) == set(depois)
    cheios = [k for k in antes if "lora_" not in k]
    assert cheios and all(antes[k].equal(depois[k]) for k in cheios)  # blocos novos congelados
    assert any(not antes[k].equal(depois[k]) for k in antes if "lora_" in k)  # o LoRA aprendeu
