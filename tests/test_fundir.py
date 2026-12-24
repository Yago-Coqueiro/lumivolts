import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from src.model import fundir as F
from src.model.load import carregar, ler_cabecalho


@pytest.fixture(scope="module")
def adapter(modelo_mini, tmp_path_factory):
    """LoRA aleatório (B diferente de zero) no modelo mini."""
    from peft import LoraConfig, get_peft_model

    model, _, _ = carregar(modelo_mini, device="cpu", dtype="bfloat16")
    torch.manual_seed(1)
    peft = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "o_proj", "up_proj"], task_type="CAUSAL_LM"))
    with torch.no_grad():
        for nome, p in peft.named_parameters():
            if "lora_B" in nome:
                p.normal_(std=0.05)
    pasta = tmp_path_factory.mktemp("adapter")
    peft.save_pretrained(pasta)
    return pasta


def _bytes(arq, chave):
    _, _, ini, fim = ler_cabecalho(arq)[chave]
    return arq.read_bytes()[ini:fim]


def test_fundido_responde_igual_ao_adapter(modelo_mini, adapter, tmp_path):
    from peft import PeftModel

    out = tmp_path / "fundido"
    assert F.main(["--adapter", str(adapter), "--snapshot", str(modelo_mini), "--out", str(out)]) == 0
    ids = torch.randint(5, 200, (2, 24), generator=torch.Generator().manual_seed(0))
    base, _, _ = carregar(modelo_mini, device="cpu", dtype="float32")
    fundido, tok, _ = carregar(out, device="cpu", dtype="float32")
    with torch.no_grad():
        original = base(ids).logits.clone()
        com_adapter = PeftModel.from_pretrained(base, adapter).eval()(ids).logits
        saida = fundido(ids).logits
    assert (saida - original).abs().max() > 0.05, "o LoRA do teste precisa mudar a saída"
    assert torch.allclose(saida, com_adapter, atol=0.02)
    assert tok.chat_template


def test_so_muda_o_que_o_lora_tocou(modelo_mini, adapter, tmp_path):
    out = tmp_path / "fundido"
    F.main(["--adapter", str(adapter), "--snapshot", str(modelo_mini), "--out", str(out)])
    antes, depois = modelo_mini / "model.safetensors", out / "model.safetensors"
    assert ler_cabecalho(antes) == ler_cabecalho(depois) and antes.stat().st_size == depois.stat().st_size
    mudaram = {k for k in ler_cabecalho(antes) if _bytes(antes, k) != _bytes(depois, k)}
    assert mudaram and all(any(x in k for x in ("q_proj", "o_proj", "up_proj")) for k in mudaram)
    m = json.loads((out / "manifesto_arquitetura.json").read_text(encoding="utf-8"))
    assert m["pesos"]["tensores_ajustados"] == len(mudaram) and m["pesos"]["sha256"]["model.safetensors"] == F.sha256(depois)
    assert m["pesos"]["tensores_identicos_ao_original"] == len(ler_cabecalho(antes)) - len(mudaram)
    for arq in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        assert (out / arq).read_bytes() == (modelo_mini / arq).read_bytes()
    assert json.loads((out / "generation_config.json").read_text())["eos_token_id"] == [2, 5]


def test_recusa_pasta_cheia_e_adapter_sem_suporte(modelo_mini, adapter, tmp_path):
    (tmp_path / "x").write_text("a")
    with pytest.raises(SystemExit, match="não está vazia"):
        F.main(["--adapter", str(adapter), "--snapshot", str(modelo_mini), "--out", str(tmp_path)])
    ruim = tmp_path / "ruim"
    ruim.mkdir()
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    (ruim / "adapter_config.json").write_text(json.dumps({**cfg, "use_dora": True}))
    with pytest.raises(ValueError, match="use_dora"):
        F.ler_adapter(ruim)


def test_blocos_do_lumi():
    seq = F.blocos({"hybrid_override_pattern": "M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-"})
    assert len(seq) == 42 and (seq.count("mamba2"), seq.count("mlp"), seq.count("atencao")) == (21, 17, 4)
    assert F.modulo_de("backbone.layers.3.mixer.in_proj.weight", [(r"backbone\.", "model.")]) == "model.layers.3.mixer.in_proj"


def test_codigo_publicado_nao_reinicializa_peso_carregado(tmp_path):
    arq = tmp_path / "modeling_nemotron_h.py"
    arq.write_text("import torch\n\n\nclass M:\n" + F.INICIO_PESOS + "        torch.nn.init.zeros_(module.weight)\n", encoding="utf-8")
    F.proteger_carga(arq)
    escopo = {}
    exec(arq.read_text(encoding="utf-8"), escopo)  # noqa: S102
    lido, novo = torch.nn.Linear(2, 2, bias=False), torch.nn.Linear(2, 2, bias=False)
    lido.weight._is_hf_initialized = True
    for m in (lido, novo):
        torch.nn.init.ones_(m.weight)
        escopo["M"]()._init_weights(m)
    assert lido.weight.sum() == 4 and novo.weight.sum() == 0
    arq.write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(RuntimeError):  # código do Lumi diferente do que conhecemos: parar, não publicar
        F.proteger_carga(arq)
