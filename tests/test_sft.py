"""src/train/sft.py: máscara da loss, descarte por tamanho e ponta a ponta com o modelo mini em CPU."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from src.train import sft


def test_loss_so_na_resposta():
    ex = sft.montar_exemplo([10, 11, 12], [20, 21], max_len=8)
    assert ex == {
        "input_ids": [10, 11, 12, 20, 21],
        "labels": [-100, -100, -100, 20, 21],
    }


def test_exemplo_que_nao_cabe_ou_sem_resposta_e_descartado():
    assert sft.montar_exemplo([1] * 6, [2] * 3, max_len=8) is None
    assert sft.montar_exemplo([1, 2], [], max_len=8) is None


def test_juntar_faz_padding_a_direita():
    torch = __import__("pytest").importorskip("torch")
    lote = sft.juntar(
        [
            {"input_ids": [5, 6, 7], "labels": [-100, 6, 7]},
            {"input_ids": [8], "labels": [8]},
        ],
        0,
    )
    assert lote["input_ids"].tolist() == [[5, 6, 7], [8, 0, 0]]
    assert lote["labels"].tolist() == [[-100, 6, 7], [8, -100, -100]]
    assert lote["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert lote["input_ids"].dtype == torch.long


def _ex(*ids):
    return {"input_ids": list(ids), "labels": [-100, *ids[1:]]}


def test_emendar_equilibra_as_linhas_e_nao_perde_nada():
    lote = [_ex(1, 2), _ex(3, 4, 5, 6), _ex(7, 8, 9), _ex(10, 11, 12)]
    linhas = sft.em_linhas(lote, 2)
    assert [len(x["input_ids"]) for x in linhas] == [6, 6]
    assert linhas[0]["input_ids"] == [1, 2, 3, 4, 5, 6]  # a ordem do sorteio, não a do tamanho
    assert linhas[0]["labels"] == [-100, 2, -100, 4, 5, 6]  # o começo de cada exemplo continua fora da loss
    assert len(sft.em_linhas(lote[:1], 3)) == 1  # último lote da época, menor que o número de linhas


def test_juntar_com_linhas_quase_nao_tem_padding():
    __import__("pytest").importorskip("torch")
    lote = sft.juntar([_ex(*range(1, 9)), _ex(1, 2, 3), _ex(4, 5, 6), _ex(7, 8, 9)], 0, linhas=2)
    assert lote["input_ids"].shape == (2, 9) and int(lote["attention_mask"].sum()) == 17


def _pares(tmp_path, nome, n):
    p = tmp_path / nome
    linhas = [
        {
            "id": f"{nome}{i}",
            "pergunta": f"Segundo a ND 5.{i}, qual é a tensão?",
            "resposta": "127/220 V",
        }
        for i in range(n)
    ]
    p.write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in linhas),
        encoding="utf-8",
    )
    return p


def test_mascara_real_decodifica_so_a_resposta(modelo_mini):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(modelo_mini)
    icfg = yaml.safe_load(Path("configs/infer.yaml").read_text())
    exs, desc = sft.tokenizar(
        tok,
        [{"pergunta": "Qual é a tensão?", "resposta": " 127/220 V "}],
        icfg["prompts"]["curto"],
        "<|im_end|>",
        512,
    )
    alvo = [t for t in exs[0]["labels"] if t != -100]
    assert desc == 0 and tok.decode(alvo) == "127/220 V<|im_end|>"


def test_leitura_entra_sem_chat_e_com_loss_so_no_texto(modelo_mini):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(modelo_mini)
    item = {"cabecalho": "ND-5.31 — 4.2 Medição\n", "texto": "A medição fica no limite da propriedade."}
    exs, desc = sft.tokenizar(tok, [item], {"system": "", "user": "{question}"}, "<|im_end|></s>", 512)
    alvo = [t for t in exs[0]["labels"] if t != -100]
    assert desc == 0 and tok.decode(alvo) == item["texto"] + "</s>"
    assert tok.decode(exs[0]["input_ids"]) == item["cabecalho"] + item["texto"] + "</s>"  # nada de <|im_start|>


def test_ler_pares_junta_arquivos_e_o_limite_vale_por_arquivo(tmp_path):
    a, b = _pares(tmp_path, "a", 5), _pares(tmp_path, "b", 3)
    assert len(sft.ler_pares([str(a), str(b)], None)) == 8 and len(sft.ler_pares(a, None)) == 5
    assert [x["id"] for x in sft.ler_pares([str(a), str(b)], 2)] == ["a0", "a1", "b0", "b1"]


def test_ponta_a_ponta_com_modelo_mini_e_adapter_na_validacao(tmp_path, modelo_mini):
    cfg = yaml.safe_load(Path("configs/train/lora_bf16.yaml").read_text())
    icfg = yaml.safe_load(Path("configs/infer.yaml").read_text())
    icfg["dtype"], icfg["max_new_tokens"] = "float32", 4
    (tmp_path / "infer.yaml").write_text(yaml.safe_dump(icfg, allow_unicode=True))
    cfg["infer_config"] = str(tmp_path / "infer.yaml")
    cfg["train"].update(
        max_steps=2,
        batch_size=2,
        grad_accum=2,
        logging_steps=1,
        save_steps=1,
        gradient_checkpointing=False,
        salvar_por_epoca=True,
        agrupar_por_tamanho=True,
        linhas=1,
    )
    cfg["data"] = {
        "train": str(_pares(tmp_path, "train", 12)),
        "val": str(_pares(tmp_path, "val", 4)),
    }
    (tmp_path / "train.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True))
    out = tmp_path / "exp"
    assert (
        sft.main(
            [
                "--config",
                str(tmp_path / "train.yaml"),
                "--snapshot",
                str(modelo_mini),
                "--device",
                "cpu",
                "--limit",
                "8",
                "--output-dir",
                str(out),
            ]
        )
        == 0
    )
    resumo = json.loads((out / "train.json").read_text())
    assert (
        resumo["exemplos_treino"] == 8 and resumo["passos"] == 2 and resumo["parcial"]
    )
    assert (out / "adapter_model.safetensors").exists() and (
        out / "adapter_config.json"
    ).exists()
    assert not list(out.glob("model*.safetensors"))  # nunca o modelo base inteiro
    assert (out / "epoca-1" / "adapter_model.safetensors").exists()  # 8 exemplos = 2 passos = 1 época
    assert len((out / "loss.csv").read_text().splitlines()) >= 3

    from src.eval import run

    ecfg = {
        "infer_config": str(tmp_path / "infer.yaml"),
        "prompt": "curto",
        "val": cfg["data"]["val"],
        "out_dir": str(tmp_path / "eval"),
    }
    (tmp_path / "eval.yaml").write_text(yaml.safe_dump(ecfg))
    assert (
        run.main(
            [
                "--config",
                str(tmp_path / "eval.yaml"),
                "--snapshot",
                str(modelo_mini),
                "--device",
                "cpu",
                "--adapter",
                str(out),
                "--limit",
                "2",
            ]
        )
        == 0
    )
    assert (
        json.loads(
            (tmp_path / "eval" / "exp_curto_limit" / "metrics.json").read_text()
        )["n"]
        == 2
    )
    # o adapter da época, numa validação fora da config, vai para uma pasta própria
    assert (
        run.main(
            [
                "--config",
                str(tmp_path / "eval.yaml"),
                "--snapshot",
                str(modelo_mini),
                "--device",
                "cpu",
                "--adapter",
                str(out / "epoca-1"),
                "--val",
                cfg["data"]["train"],
                "--limit",
                "2",
            ]
        )
        == 0
    )
    assert (tmp_path / "eval" / "exp-epoca-1_curto_train_limit" / "metrics.json").exists()


def test_resume_sem_checkpoint_comeca_do_zero(tmp_path, modelo_mini):
    cfg = yaml.safe_load(Path("configs/train/lora_bf16.yaml").read_text())
    icfg = yaml.safe_load(Path("configs/infer.yaml").read_text())
    icfg["dtype"] = "float32"
    (tmp_path / "infer.yaml").write_text(yaml.safe_dump(icfg, allow_unicode=True))
    cfg["infer_config"] = str(tmp_path / "infer.yaml")
    cfg["train"].update(
        max_steps=1, batch_size=2, grad_accum=1, gradient_checkpointing=False
    )
    cfg["data"] = {
        "train": str(_pares(tmp_path, "train", 4)),
        "val": str(_pares(tmp_path, "val", 2)),
    }
    (tmp_path / "train.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True))
    args = [
        "--config",
        str(tmp_path / "train.yaml"),
        "--snapshot",
        str(modelo_mini),
        "--device",
        "cpu",
        "--output-dir",
        str(tmp_path / "exp"),
        "--resume",
    ]
    assert sft.main(args) == 0


def test_sem_validacao_treina_sem_eval(tmp_path, modelo_mini):
    """Modelo final (exp003_final.yaml): val null, tudo vira treino e não há eval_loss."""
    cfg = yaml.safe_load(Path("configs/train/exp003_final.yaml").read_text())
    assert cfg["data"]["val"] is None
    icfg = yaml.safe_load(Path("configs/infer.yaml").read_text())
    icfg["dtype"] = "float32"
    (tmp_path / "infer.yaml").write_text(yaml.safe_dump(icfg, allow_unicode=True))
    cfg["infer_config"] = str(tmp_path / "infer.yaml")
    cfg["train"].update(
        max_steps=1, batch_size=2, grad_accum=1, gradient_checkpointing=False
    )
    cfg["data"]["train"] = str(_pares(tmp_path, "train", 4))
    (tmp_path / "train.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True))
    out = tmp_path / "exp"
    args = ["--config", str(tmp_path / "train.yaml"), "--snapshot", str(modelo_mini),
            "--device", "cpu", "--output-dir", str(out)]
    assert sft.main(args) == 0
    assert json.loads((out / "train.json").read_text())["exemplos_val"] == 0
    assert "eval_loss" not in (out / "loss.csv").read_text().split("\n", 1)[1]


def test_fim_da_resposta_padrao_e_duplo():
    icfg = {"stop_tokens": ["<|im_end|>", "</s>"]}
    assert sft.fim_da_resposta({}, icfg) == "<|im_end|>"
    assert sft.fim_da_resposta({"fim": ["<|im_end|>", "</s>"]}, icfg) == "<|im_end|></s>"


def test_fim_duplo_vira_dois_tokens(modelo_mini):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(modelo_mini)
    prompt = {"system": "", "user": "{question}"}
    exs, _ = sft.tokenizar(tok, [{"pergunta": "Quem?", "resposta": "ONS"}], prompt, "<|im_end|></s>", 512)
    alvo = [t for t in exs[0]["labels"] if t != -100]
    assert alvo[-2:] == tok.convert_tokens_to_ids(["<|im_end|>", "</s>"])
    assert tok.decode(alvo, skip_special_tokens=True) == "ONS"


def test_config_da_prova_treina_com_chunk_menor(tmp_path, modelo_mini):
    """exp004_prova.yaml de ponta a ponta no modelo mini: só a pergunta, fim duplo e chunk_size 64."""
    cfg = yaml.safe_load(Path("configs/train/exp004_prova.yaml").read_text(encoding="utf-8"))
    icfg = yaml.safe_load(Path(cfg["infer_config"]).read_text(encoding="utf-8"))
    assert icfg["prompts"][cfg["prompt"]] == {"system": "", "user": "{question}"}
    icfg["dtype"] = "float32"
    (tmp_path / "infer.yaml").write_text(yaml.safe_dump(icfg, allow_unicode=True), encoding="utf-8")
    cfg["infer_config"] = str(tmp_path / "infer.yaml")
    cfg["train"].update(max_steps=2, grad_accum=1, gradient_checkpointing=False, eval_steps=1, save_steps=1)
    cfg["data"] = {"train": str(_pares(tmp_path, "train", 6)), "val": str(_pares(tmp_path, "val", 2))}
    (tmp_path / "train.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    out = tmp_path / "exp"
    args = ["--config", str(tmp_path / "train.yaml"), "--snapshot", str(modelo_mini),
            "--device", "cpu", "--output-dir", str(out)]
    assert sft.main(args) == 0
    resumo = json.loads((out / "train.json").read_text(encoding="utf-8"))
    assert resumo["fim"] == "<|im_end|></s>" and resumo["prompt"] == "oficial"
    assert resumo["carga"]["chunk_size"].startswith("64 em ")


def test_eval_steps_epoca_avalia_no_fim_de_cada_epoca():
    t = {"batch_size": 8, "grad_accum": 1, "save_steps": 150}
    assert sft.passos_de_avaliacao({**t, "eval_steps": "epoca"}, 12261) == 1533  # o EXP-004
    assert sft.passos_de_avaliacao({**t, "eval_steps": "epoca", "batch_size": 2, "grad_accum": 4}, 12261) == 1533
    assert sft.passos_de_avaliacao({**t, "eval_steps": 100}, 12261) == 100
    assert sft.passos_de_avaliacao(t, 12261) == 150
