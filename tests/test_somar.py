"""src/model/somar.py: alvo + c·(mais − menos) dá exatamente a soma dos ΔW, também no modelo com blocos novos."""

from pathlib import Path

import pytest

from src.model import expandir as E
from src.model import somar as S

torch = pytest.importorskip("torch")


def _adapter(r, alpha, mods, seed, n_in=6, n_out=5):
    g = torch.Generator().manual_seed(seed)
    t = {}
    for m in mods:
        t[f"{m}.lora_A.weight"] = torch.randn(r, n_in, generator=g)
        t[f"{m}.lora_B.weight"] = torch.randn(n_out, r, generator=g)
    return {"r": r, "lora_alpha": alpha}, t


def _delta(adapter, m):
    cfg, t = adapter
    return S.escala(cfg) * t[f"{m}.lora_B.weight"] @ t[f"{m}.lora_A.weight"]


M1, M2 = "base_model.model.model.layers.0.mixer.in_proj", "base_model.model.model.layers.3.mixer.up_proj"


def test_soma_exata_dos_deltas_com_escalas_diferentes():
    alvo, mais, menos = _adapter(2, 4, [M1, M2], 1), _adapter(3, 3, [M1, M2], 2), _adapter(2, 8, [M1, M2], 3)
    cfg, t = S.somar(alvo, [(mais, menos, 1.5, None)])
    assert cfg["r"] == 7 and S.escala(cfg) == 1.0
    for m in (M1, M2):
        esperado = _delta(alvo, m) + 1.5 * (_delta(mais, m) - _delta(menos, m))
        assert torch.allclose(t[f"{m}.lora_B.weight"] @ t[f"{m}.lora_A.weight"], esperado, atol=1e-5)


def test_modulo_que_falta_no_delta_entra_com_zeros_e_o_que_falta_no_alvo_falha():
    alvo, mais, menos = _adapter(2, 4, [M1, M2], 1), _adapter(2, 4, [M1], 2), _adapter(2, 4, [M1], 3)
    _, t = S.somar(alvo, [(mais, menos, 1.0, None)])
    assert torch.allclose(t[f"{M2}.lora_B.weight"] @ t[f"{M2}.lora_A.weight"], _delta(alvo, M2), atol=1e-5)
    with pytest.raises(ValueError, match="o alvo não tem"):
        S.somar(_adapter(2, 4, [M1], 1), [(_adapter(2, 4, [M1, M2], 2), _adapter(2, 4, [M1], 3), 1.0, None)])


def test_blocos_inteiros_do_alvo_passam_como_estao():
    cfg, t = _adapter(2, 4, [M1], 1)
    t["base_model.model.model.layers.2.mixer.up_proj.weight"] = torch.ones(3, 3)
    _, out = S.somar((cfg, t), [(_adapter(2, 4, [M1], 2), _adapter(2, 4, [M1], 3), 1.0, None)])
    assert out["base_model.model.model.layers.2.mixer.up_proj.weight"].equal(torch.ones(3, 3))


def test_renumeracao_bate_com_a_expansao_do_lumi():
    lumi = "M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-"
    tipos = [{"M": "mamba", "-": "mlp", "*": "attention"}[c] for c in lumi]
    depois_de = E.posicoes(tipos, 4)
    _, mapa, _ = E.expandir_tipos(tipos, depois_de)
    assert all(S.nova_camada(i, depois_de) == mapa[i] for i in range(42))
    assert S.renumerar("base_model.model.model.layers.41.mixer.up_proj.lora_A.weight", depois_de).endswith(f"layers.{mapa[41]}.mixer.up_proj.lora_A.weight")
    assert S.renumerar("x.layers.7.y", None) == "x.layers.7.y"


@pytest.mark.parametrize("expansao", [None, [1, 4]])
def test_ponta_a_ponta_no_nemotron_mini(tmp_path, nemotron_mini, expansao):
    """O adapter somado, carregado pelo peft, dá os mesmos logits que somar os ΔW à mão nos pesos."""
    pytest.importorskip("peft")
    from peft import LoraConfig, PeftModel, get_peft_model
    from safetensors.torch import load_file

    from src.model.load import carregar

    def novo(pasta, seed, exp):
        model, tok, _ = carregar(Path(nemotron_mini), device="cpu", dtype="float32", expansao=exp)
        torch.manual_seed(seed)
        extra = {"modules_to_save": E.nomes_dos_novos([2, 6])} if exp else {}
        pm = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, init_lora_weights=False,
                                              target_modules=["in_proj", "up_proj", "down_proj"], **extra))
        with torch.no_grad():
            for n, p in pm.named_parameters():
                if "modules_to_save" in n:
                    p.add_(torch.randn_like(p) * 0.1)  # bloco novo treinado, diferente da cópia zerada
        pm.save_pretrained(pasta)
        if exp:
            E.gravar(pasta, exp, ["mamba", "mlp", "mamba", "attention", "mlp", "mamba", "mlp"])
        return tok

    tok = novo(tmp_path / "alvo", 1, expansao)
    novo(tmp_path / "mais", 2, None)
    novo(tmp_path / "menos", 3, None)
    assert S.main(["--alvo", str(tmp_path / "alvo"), "--delta", str(tmp_path / "mais"), str(tmp_path / "menos"), "1.5",
                   "--out", str(tmp_path / "soma")]) == 0
    assert E.do_adapter(tmp_path / "soma") == expansao
    ids = tok("Qual é o prazo da REN 1.170?", return_tensors="pt")["input_ids"]

    base, _, _ = carregar(Path(nemotron_mini), device="cpu", dtype="float32", expansao=expansao)
    with torch.no_grad():
        obtido = PeftModel.from_pretrained(base, str(tmp_path / "soma")).eval()(ids).logits

    base, _, _ = carregar(Path(nemotron_mini), device="cpu", dtype="float32", expansao=expansao)
    esperado_m = PeftModel.from_pretrained(base, str(tmp_path / "alvo")).merge_and_unload().eval()
    mais, menos = load_file(tmp_path / "mais" / S.PESOS), load_file(tmp_path / "menos" / S.PESOS)
    with torch.no_grad():
        so_alvo = esperado_m(ids).logits.clone()
        for k in mais:
            if k.endswith("lora_A.weight"):
                mod = k.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
                kb = k.replace("lora_A", "lora_B")
                d = 1.5 * 2.0 * (mais[kb] @ mais[k] - menos[kb] @ menos[k])  # escala 4/2 = 2
                esperado_m.get_submodule(S.renumerar(mod, expansao)).weight.add_(d)
        esperado = esperado_m(ids).logits
    assert torch.allclose(obtido, esperado, atol=1e-4, rtol=1e-4)
    assert not torch.allclose(obtido, so_alvo, atol=1e-3)  # o delta mudou a saída: o teste não passa à toa
