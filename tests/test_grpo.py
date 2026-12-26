"""src/train/grpo.py: recompensa, vantagem, lote, perda e o treino de ponta a ponta com o modelo mini em CPU."""

import json
import random
from pathlib import Path

import pytest
import yaml

from src.train import grpo as G


def test_recompensa_e_o_f1_e_resposta_sem_fim_vale_o_minimo():
    assert G.recompensa("90 dias", "90 dias", True, 0.0) == 1.0
    assert G.recompensa("90 dias", "90 dias", False, 0.0) == 0.0
    assert G.recompensa("<|im_end|> 90 dias", "90 dias", True, 0.0) == 1.0  # sobra de tag sai como na prova


def test_vantagem_e_recompensa_menos_a_media_e_grupo_igual_nao_ensina():
    assert G.vantagens([1.0, 0.0, 0.5, 0.5]) == [0.5, -0.5, 0.0, 0.0]
    assert G.vantagens([0.7, 0.7]) == [0.0, 0.0]
    assert G.vantagens([0.7, 0.7], normalizar_std=True) == [0.0, 0.0]
    assert G.vantagens([1.0, 0.0], normalizar_std=True) == [1.0, -1.0]


def test_escolher_perguntas_cobre_um_fato_antes_de_repetir():
    pares = [{"id": f"{f}~{k}", "fato": f} for f in "abc" for k in range(3)]
    p = G.escolher_perguntas(pares, 4, random.Random(42))
    assert len(p) == 4 and len({x["fato"] for x in p[:3]}) == 3
    assert len(G.escolher_perguntas(pares, None, random.Random(42))) == 9


def test_lote_com_padding_a_direita_e_ancora_so_depois_de_quem_parou():
    torch = pytest.importorskip("torch")
    ids, mask, pr, pa = G.montar_lote([5, 6], [[7, 11], [8, 9, 9]], pad_id=0, ancora_id=2, stop_ids=[11])
    assert ids.tolist() == [[5, 6, 7, 11, 2], [5, 6, 8, 9, 9]]
    assert mask.tolist() == [[1, 1, 1, 1, 1], [1, 1, 1, 1, 1]]
    assert pr.tolist() == [[0, 0, 1, 1, 0], [0, 0, 1, 1, 1]]
    assert pa.tolist() == [[0, 0, 0, 0, 1], [0, 0, 0, 0, 0]]
    ids, mask, _, pa = G.montar_lote([5], [[7], [8, 9, 11]], 0, None, [11])
    assert ids.tolist() == [[5, 7, 0, 0], [5, 8, 9, 11]] and mask[0].tolist() == [1, 1, 0, 0]
    assert float(pa.sum()) == 0 and torch is not None


class _Fixo:
    """Modelo de mentira: logits iguais em toda posição, para conferir a conta da perda à mão."""

    def __init__(self, torch, vocab):
        self.w = torch.zeros(vocab, requires_grad=True)

    def __call__(self, input_ids, attention_mask, use_cache):
        b, n = input_ids.shape

        class S:
            logits = self.w.expand(b, n, -1)

        return S


def test_perda_empurra_para_cima_a_resposta_acima_da_media():
    torch = pytest.importorskip("torch")
    m = _Fixo(torch, 4)
    ids, mask, pr, pa = G.montar_lote([0], [[1, 3], [2, 3]], pad_id=0, ancora_id=None, stop_ids=[3])
    perda, anc = G.perda_do_grupo(m, ids, mask, pr, pa, [0.5, -0.5], max_tokens=2)
    perda.backward()
    # o token 1 (resposta boa) ganha logit, o 2 (resposta ruim) perde, o 3 (nas duas) fica
    assert m.w.grad[1] < 0 < m.w.grad[2] and abs(float(m.w.grad[3])) < 1e-6
    assert float(anc.detach()) == 0.0


def test_ponta_a_ponta_com_modelo_mini_e_retomada(tmp_path, modelo_mini):
    pytest.importorskip("peft")
    icfg = yaml.safe_load(Path("configs/infer_oficial.yaml").read_text(encoding="utf-8"))
    (tmp_path / "infer.yaml").write_text(yaml.safe_dump(icfg, allow_unicode=True), encoding="utf-8")
    pares = [{"id": f"p{i}", "fato": f"f{i}", "pergunta": f"Qual é o prazo {i}?", "resposta": "90 dias"} for i in range(4)]
    (tmp_path / "treino.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pares), encoding="utf-8")
    cfg = yaml.safe_load(Path("configs/train/exp010_grpo.yaml").read_text(encoding="utf-8"))
    cfg.update({"infer_config": str(tmp_path / "infer.yaml"), "adapter_inicial": None, "output_dir": str(tmp_path / "out"),
                "data": {"train": str(tmp_path / "treino.jsonl")}})
    cfg["grpo"].update({"amostras": 3, "max_tokens": 4, "perguntas_por_passo": 2, "salvar_cada": 1, "chunk_size": None,
                        "lr": 1e-2})
    cfg["lora"]["target_modules"] = ["q_proj", "v_proj"]
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    args = ["--config", str(tmp_path / "cfg.yaml"), "--snapshot", str(modelo_mini), "--device", "cpu", "--limit", "4"]
    assert G.main(args) == 0
    out = tmp_path / "out"
    assert (out / "adapter_model.safetensors").exists() and (out / "checkpoint-2" / "estado.pt").exists()
    linhas = (out / "grpo.csv").read_text(encoding="utf-8").splitlines()
    assert len(linhas) == 3 and linhas[0].startswith("passo,")
    resumo = json.loads((out / "train.json").read_text(encoding="utf-8"))
    assert resumo["passos"] == 2 and resumo["perguntas"] == 4
    # retomada do último checkpoint: já fez tudo, não treina de novo nem apaga o histórico
    assert G.main([*args, "--resume"]) == 0
    assert len((out / "grpo.csv").read_text(encoding="utf-8").splitlines()) == 3


def test_com_ouro_troca_a_pior_so_quando_nenhuma_chega_ao_limiar():
    resp, recs = [[1], [2], [3]], [0.2, 0.0, 0.4]
    novas, notas, trocou = G.com_ouro(resp, recs, [9, 9], 1.0, 0.5)
    assert trocou and novas == [[1], [9, 9], [3]] and notas == [0.2, 1.0, 0.4]
    assert resp == [[1], [2], [3]] and recs == [0.2, 0.0, 0.4]  # não mexe nas listas de quem chamou
    assert G.com_ouro(resp, [0.6, 0.0, 0.1], [9], 1.0, 0.5) == (resp, [0.6, 0.0, 0.1], False)
    assert G.vantagens(notas)[1] > 0  # o gabarito fica acima da média: o grupo ganha sinal


def test_com_ouro_o_modelo_que_erra_tudo_tambem_aprende(tmp_path, modelo_mini):
    """O mini erra todas (F1 0, grupo sem sinal); com o gabarito no grupo, todo grupo tem sinal e o LoRA muda."""
    pytest.importorskip("peft")
    from safetensors.torch import load_file

    icfg = yaml.safe_load(Path("configs/infer_oficial.yaml").read_text(encoding="utf-8"))
    (tmp_path / "infer.yaml").write_text(yaml.safe_dump(icfg, allow_unicode=True), encoding="utf-8")
    pares = [{"id": f"p{i}", "fato": f"f{i}", "pergunta": f"Qual é o prazo {i}?", "resposta": "90 dias"} for i in range(4)]
    (tmp_path / "treino.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pares), encoding="utf-8")
    cfg = yaml.safe_load(Path("configs/train/exp016_grpo_ouro.yaml").read_text(encoding="utf-8"))
    cfg.update({"infer_config": str(tmp_path / "infer.yaml"), "adapter_inicial": None, "output_dir": str(tmp_path / "out"),
                "data": {"train": str(tmp_path / "treino.jsonl")}})
    cfg["grpo"].update({"amostras": 3, "max_tokens": 4, "perguntas_por_passo": 2, "salvar_cada": 10, "chunk_size": None,
                        "lr": 1e-2, "fim_ancora": None})
    cfg["lora"]["target_modules"] = ["q_proj", "v_proj"]
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    assert G.main(["--config", str(tmp_path / "cfg.yaml"), "--snapshot", str(modelo_mini), "--device", "cpu", "--limit", "4"]) == 0
    linhas = (tmp_path / "out" / "grpo.csv").read_text(encoding="utf-8").splitlines()
    assert linhas[0].endswith(",com_ouro") and [int(x.split(",")[-1]) for x in linhas[1:]] == [2, 2]
    assert [int(x.split(",")[4]) for x in linhas[1:]] == [2, 2]  # todo grupo com sinal
    assert any(v.abs().sum() > 0 for k, v in load_file(tmp_path / "out" / "adapter_model.safetensors").items() if "lora_B" in k)
