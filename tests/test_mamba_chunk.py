"""mudar_chunk: o chunk_size da Mamba muda a velocidade, nunca o resultado (NemotronH minúsculo, em CPU)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from src.model.load import mudar_chunk  # noqa: E402


@pytest.fixture(scope="module")
def nemotron():
    cfg = transformers.NemotronHConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, layer_types=["mamba", "attention", "mamba"],
        num_attention_heads=2, num_key_value_heads=2, head_dim=16, ssm_state_size=8, mamba_num_heads=4,
        mamba_head_dim=16, n_groups=2, expand=2, conv_kernel=4, chunk_size=256, use_mamba_kernels=True,
        bos_token_id=1, eos_token_id=2, pad_token_id=0, max_position_embeddings=512,
    )
    torch.manual_seed(42)
    return transformers.NemotronHForCausalLM(cfg).float().eval()


def test_muda_so_as_camadas_mamba_e_nao_a_config(nemotron):
    assert mudar_chunk(nemotron, 32) == 2
    assert nemotron.config.chunk_size == 256  # o modelo salvo continua com a config do Lumi
    with pytest.raises(ValueError):
        mudar_chunk(nemotron, 0)


@pytest.mark.parametrize("tamanho", [7, 64, 150])
def test_logits_e_gradientes_iguais_em_qualquer_chunk(nemotron, tamanho):
    ids = torch.randint(3, 64, (2, tamanho), generator=torch.Generator().manual_seed(tamanho))
    mascara = torch.ones_like(ids)
    mascara[1, tamanho - 3:] = 0  # padding à direita, como no treino

    def rodar(chunk):
        mudar_chunk(nemotron, chunk)
        nemotron.zero_grad()
        out = nemotron(input_ids=ids, attention_mask=mascara, labels=ids.masked_fill(mascara == 0, -100))
        out.loss.backward()
        grads = torch.cat([p.grad.flatten() for p in nemotron.parameters() if p.grad is not None])
        return out.logits.detach(), grads

    logits, grads = rodar(256)
    for chunk in (8, 32, 64):
        l2, g2 = rodar(chunk)
        assert torch.allclose(l2[mascara == 1], logits[mascara == 1], atol=1e-4)
        assert (g2 - grads).norm() <= 1e-3 * grads.norm()


def test_geracao_igual_em_qualquer_chunk(nemotron):
    ids = torch.randint(3, 64, (1, 40), generator=torch.Generator().manual_seed(1))
    saidas = []
    for chunk in (256, 16):
        mudar_chunk(nemotron, chunk)
        saidas.append(nemotron.generate(ids, max_new_tokens=12, do_sample=False, pad_token_id=0).tolist())
    assert saidas[0] == saidas[1]
