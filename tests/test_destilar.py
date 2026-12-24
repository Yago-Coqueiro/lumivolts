"""src/train/destilar.py: exemplos do professor e do aluno, a conta da perda e o treino com o modelo mini em CPU."""

import json
from pathlib import Path

import pytest
import yaml

from src.train import destilar as D


def test_com_trechos_poe_o_trecho_pelo_chunk_id_e_nao_troca_o_que_ja_tem():
    alvos = {"c1": {"id": "c1", "texto": "O prazo é de 90 dias.", "nome": "REN"}}
    pares = [{"id": "a", "chunk_id": "c1"}, {"id": "b", "chunk_id": "zz"}, {"id": "c", "chunk_id": "c1", "trecho": "outro"}]
    s = D.com_trechos(pares, alvos)
    assert s[0]["trecho"] == "O prazo é de 90 dias." and s[0]["nome"] == "REN"
    assert "trecho" not in s[1] and s[2]["trecho"] == "outro"


def test_taxa_aquece_e_desce_em_cosseno():
    assert D.taxa(0, 100, 0.1) == pytest.approx(0.1)
    assert D.taxa(9, 100, 0.1) == pytest.approx(1.0)
    assert D.taxa(10, 100, 0.1) == pytest.approx(1.0)
    assert D.taxa(99, 100, 0.1) < 0.01


def test_perda_sem_diferenca_entre_professor_e_aluno_tem_kl_zero():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    lg = torch.randn(2, 4, 6)
    y = torch.tensor([[-100, -100, 3, 1], [-100, 2, 5, -100]])
    tot, kl, ce = D.perda(lg, y, lg.clone(), y.clone(), torch.tensor([True, True]), peso_ce=0.5)
    assert float(kl) == pytest.approx(0.0, abs=1e-6) and float(tot) == pytest.approx(0.5 * float(ce))
    # professor só para o 2º exemplo: o lote dele tem uma linha, e os tokens casam com os do 2º exemplo do aluno
    prof = lg[1:].clone() + torch.randn(1, 4, 6)
    tot, kl, _ = D.perda(lg, y, prof, y[1:].clone(), torch.tensor([False, True]), peso_ce=0.5)
    assert float(kl) > 0
    with pytest.raises(RuntimeError, match="não casam"):
        D.perda(lg, y, prof, torch.tensor([[-100, 4, 3, 1]]), torch.tensor([False, True]), peso_ce=0.5)


def test_perda_com_as_linhas_do_professor_igual_a_com_os_logits_inteiros():
    """O treino passa só as linhas da resposta de cada exemplo do professor (um por vez), concatenadas na ordem do
    lote: a perda tem de ser a mesma que com o lote inteiro de logits do professor."""
    torch = pytest.importorskip("torch")
    torch.manual_seed(1)
    la = torch.randn(3, 5, 7)
    ya = torch.tensor([[-100, -100, 3, 1, 2], [-100, 2, 5, -100, -100], [-100, -100, -100, 6, 4]])
    tem = torch.tensor([True, False, True])
    # professor com prompts mais longos (o trecho) e padding à direita diferente, só para o 1º e o 3º exemplos
    yp = torch.tensor([[-100, -100, -100, -100, 3, 1, 2, -100], [-100, -100, -100, -100, -100, -100, 6, 4]])
    lp = torch.randn(2, 8, 7)
    ref = D.perda(la, ya, lp, yp, tem, peso_ce=0.5)
    linhas = torch.cat([D.respostas(lp[i: i + 1], yp[i: i + 1]) for i in range(2)])
    novo = D.perda(la, ya, None, None, tem, peso_ce=0.5, resp_prof=linhas)
    assert linhas.shape == (5, 7)
    for a, b in zip(ref, novo):
        assert float(a) == pytest.approx(float(b), abs=1e-6)


def test_exemplo_tem_a_mesma_resposta_para_professor_e_aluno(modelo_mini):
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(modelo_mini)
    par = {"pergunta": "Qual é o prazo?", "resposta": "90 dias", "trecho": "O prazo é de 90 dias.", "nome": "REN"}
    e = D.exemplo(tok, par, {"system": "", "user": "{question}"}, "Trecho de {nome}:\n{trecho}\n\nPergunta: {question}",
                  "<|im_end|></s>", 256, 1000)
    ra = [t for t, y in zip(e["aluno"]["input_ids"], e["aluno"]["labels"]) if y != -100]
    rp = [t for t, y in zip(e["professor"]["input_ids"], e["professor"]["labels"]) if y != -100]
    assert ra == rp and len(e["professor"]["input_ids"]) > len(e["aluno"]["input_ids"])
    assert "90 dias" in tok.decode(e["professor"]["input_ids"]) and tok.decode(ra).startswith("90 dias")
    assert D.exemplo(tok, {**par, "trecho": ""}, {"system": "", "user": "{question}"}, "{trecho}{question}",
                     "<|im_end|>", 256, 1000)["professor"] is None


def test_ponta_a_ponta_com_modelo_mini(tmp_path, modelo_mini):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file

    from src.model.load import carregar

    model, _, _ = carregar(Path(modelo_mini), device="cpu", dtype="float32")
    ini = tmp_path / "ini"
    get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], init_lora_weights=False,
                                     task_type="CAUSAL_LM")).save_pretrained(ini)
    icfg = yaml.safe_load(Path("configs/infer_oficial.yaml").read_text(encoding="utf-8"))
    icfg["dtype"] = "float32"
    (tmp_path / "infer.yaml").write_text(yaml.safe_dump(icfg, allow_unicode=True), encoding="utf-8")
    com = [{"id": f"o{i}", "pergunta": f"Qual é o prazo {i}?", "resposta": "90 dias", "trecho": "O prazo é de 90 dias.",
            "nome": "REN"} for i in range(5)]
    sem = [{"id": f"t{i}", "pergunta": f"Quem aprova {i}?", "resposta": "a distribuidora", "chunk_id": "c1"} for i in range(5)]
    (tmp_path / "com.jsonl").write_text("".join(json.dumps(x) + "\n" for x in com), encoding="utf-8")
    (tmp_path / "sem.jsonl").write_text("".join(json.dumps(x) + "\n" for x in sem), encoding="utf-8")
    cfg = yaml.safe_load(Path("configs/train/exp011_destilar.yaml").read_text(encoding="utf-8"))
    cfg.update({"infer_config": str(tmp_path / "infer.yaml"), "adapter_inicial": str(ini), "output_dir": str(tmp_path / "out"),
                "data": {"train": [{"arquivo": str(tmp_path / "com.jsonl")}, {"arquivo": str(tmp_path / "sem.jsonl")}],
                         "alvos": []}})
    cfg["destilar"].update({"batch_size": 4, "salvar_cada": 1, "log_cada": 1, "chunk_size": None, "lr": 1e-2})
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    args = ["--config", str(tmp_path / "cfg.yaml"), "--snapshot", str(modelo_mini), "--device", "cpu", "--limit", "4"]
    assert D.main(args) == 0
    out = tmp_path / "out"
    resumo = json.loads((out / "train.json").read_text(encoding="utf-8"))
    assert resumo["exemplos"] == 8 and resumo["com_trecho"] == 4 and resumo["passos"] == 2
    assert not (out / "professor").exists()  # só o aluno é gravado
    novo, velho = load_file(out / "adapter_model.safetensors"), load_file(ini / "adapter_model.safetensors")
    assert novo.keys() == velho.keys() and any(not torch.equal(novo[k], velho[k]) for k in novo)
    linhas = (out / "destilar.csv").read_text(encoding="utf-8").splitlines()
    assert linhas[0].startswith("passo,") and len(linhas) == 3
    assert D.main([*args, "--resume"]) == 0  # já terminou: retoma, não treina de novo
    assert len((out / "destilar.csv").read_text(encoding="utf-8").splitlines()) == 3
