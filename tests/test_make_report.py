"""Testes do make_report.py com as fixtures de tests/fixtures/vm (sem GPU)."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
FIXTURES = RAIZ / "tests" / "fixtures" / "vm"
sys.path.insert(0, str(RAIZ / "scripts" / "vm"))
_spec = importlib.util.spec_from_file_location("make_report", RAIZ / "scripts" / "vm" / "make_report.py")
mr = importlib.util.module_from_spec(_spec)
sys.modules["make_report"] = mr  # o @dataclass procura o módulo aqui
_spec.loader.exec_module(mr)  # type: ignore[union-attr]


@pytest.mark.parametrize(("cenario", "veredito"), [("conta_no_cgroup", mr.QLORA), ("nao_conta", mr.LORA_BF16)])
def test_relatorio_a_partir_das_fixtures(tmp_path: Path, cenario: str, veredito: str) -> None:
    assert mr.main(["--entrada", str(FIXTURES / cenario), "--saida", str(tmp_path)]) == 0
    md = (tmp_path / "relatorio.md").read_text()
    resumo = json.loads((tmp_path / "relatorio.json").read_text())
    assert (tmp_path / "mem_curve.png").stat().st_size > 10_000
    assert "cgroup sem cache de arquivos" not in md  # rótulo é só do gráfico
    assert resumo["veredito"] == veredito and resumo["fixture"] is True and resumo["grafico"] is True
    assert "NÃO SÃO RESULTADOS DA VM" in md
    for secao in ("## Veredito", "## Semáforo", "## Curva de memória", "## Módulos para o LoRA",
                  "## Exemplos de geração", "## Problemas e próximos passos"):
        assert secao in md
    assert len(resumo["semaforo"]) == 5


def test_sem_jsons_gera_relatorio_vermelho_e_inconclusivo(tmp_path: Path) -> None:
    assert mr.main(["--entrada", str(tmp_path), "--saida", str(tmp_path)]) == 0
    resumo = json.loads((tmp_path / "relatorio.json").read_text())
    assert resumo["veredito"] == mr.INCONCLUSIVO
    assert {linha["status"] for linha in resumo["semaforo"]} == {mr.VERMELHO}
    assert resumo["grafico"] is False


def _cenario(tmp_path: Path, etapa: str, mudar) -> dict:
    shutil.copytree(FIXTURES / "nao_conta", tmp_path / "d")
    caminho = tmp_path / "d" / f"{etapa}.json"
    dado = json.loads(caminho.read_text())
    mudar(dado)
    caminho.write_text(json.dumps(dado))
    return mr.carregar(tmp_path / "d")


def test_torch_instalou_e_reprovou_manda_treinar_fora(tmp_path: Path) -> None:
    def sem_kernel(d: dict) -> None:
        d.update(status="falhou")
        for t in d["tentativas"]:
            t.update(instalou=True, teste_ok=False, conclusivo=True, erro="no kernel image is available")
    dados = _cenario(tmp_path, "01_torch", sem_kernel)
    assert mr.decidir_veredito(mr.extrair_evidencias(dados))[0] == mr.FORA


@pytest.mark.parametrize("segunda", [
    {"instalou": True, "teste_ok": False, "conclusivo": False, "erro": "CUDA error: device busy"},
    {"instalou": False, "teste_ok": False, "conclusivo": False, "erro": "pip: ReadTimeoutError"},
])
def test_torch_parado_por_falha_passageira_depois_de_uma_conclusiva_e_inconclusivo(tmp_path: Path,
                                                                                   segunda: dict) -> None:
    def rodada(d: dict) -> None:
        d.update(status="falhou")
        d["tentativas"] = [
            {"indice": "cu130", "instalou": True, "teste_ok": False, "conclusivo": True, "erro": "no kernel image"},
            {"indice": "cu129", **segunda},
        ]
    dados = _cenario(tmp_path, "01_torch", rodada)
    assert mr.decidir_veredito(mr.extrair_evidencias(dados))[0] == mr.INCONCLUSIVO


def test_torch_sem_instalar_nada_e_inconclusivo(tmp_path: Path) -> None:
    def rede_caiu(d: dict) -> None:
        d.update(status="falhou")
        for t in d["tentativas"]:
            t["instalou"] = False
    dados = _cenario(tmp_path, "01_torch", rede_caiu)
    veredito, motivos = mr.decidir_veredito(mr.extrair_evidencias(dados))
    assert veredito == mr.INCONCLUSIVO and "01_torch" in motivos[0]


def test_lumi_caiu_antes_de_gerar_e_inconclusivo(tmp_path: Path) -> None:
    dados = _cenario(tmp_path, "03_lumi", lambda d: (d.update(status="falhou", erros=["timeout do Hugging Face"]),
                                                      d.pop("bf16"), d.pop("4bit")))
    ev = mr.extrair_evidencias(dados)
    assert mr.decidir_veredito(ev)[0] == mr.INCONCLUSIVO
    linha = next(l for l in mr.semaforo(dados, ev) if l["pergunta"] == "Lumi bf16 gera texto")
    assert "timeout do Hugging Face" in linha["evidencia"]


def test_memoria_inconclusiva_pede_para_refazer_02(tmp_path: Path) -> None:
    dados = _cenario(tmp_path, "02_mem", lambda d: d.update(conta_no_cgroup=None))
    veredito, motivos = mr.decidir_veredito(mr.extrair_evidencias(dados))
    assert veredito == mr.INCONCLUSIVO and "02_mem" in motivos[0]


def test_conta_no_cgroup_sem_folga_manda_treinar_fora() -> None:
    ev = mr.Evidencias(torch_ok=True, torch_estado=mr.FUNCIONA, lumi_estado=mr.FUNCIONA, conta_no_cgroup=True,
                       gb_utilizaveis=5.0, bf16_estado=mr.NAO_FUNCIONA, q4_ok=True, q4_estado=mr.FUNCIONA,
                       pico_4bit_gb=3.2)
    assert mr.decidir_veredito(ev)[0] == mr.FORA


def test_conta_no_cgroup_com_folga_escolhe_qlora() -> None:
    ev = mr.Evidencias(torch_ok=True, torch_estado=mr.FUNCIONA, lumi_estado=mr.FUNCIONA, conta_no_cgroup=True,
                       gb_utilizaveis=8.15, bf16_estado=mr.NAO_FUNCIONA, q4_ok=True, q4_estado=mr.FUNCIONA,
                       pico_4bit_gb=3.2, pico_cgroup_4bit_gb=4.0, memory_max_gb=10.0)
    assert mr.decidir_veredito(ev)[0] == mr.QLORA


def test_conta_no_cgroup_sem_pico_no_cgroup_fica_inconclusivo() -> None:
    """Medida faltando nunca vira "cabe": sem o pico no cgroup não dá para saber se o vigia mataria o treino."""
    ev = mr.Evidencias(torch_ok=True, torch_estado=mr.FUNCIONA, lumi_estado=mr.FUNCIONA, conta_no_cgroup=True,
                       gb_utilizaveis=8.15, bf16_estado=mr.NAO_FUNCIONA, q4_ok=True, q4_estado=mr.FUNCIONA,
                       pico_4bit_gb=3.2, memory_max_gb=10.0)
    assert mr.decidir_veredito(ev)[0] == mr.INCONCLUSIVO


def _cenario_em(tmp_path: Path, base: str, mudancas: dict) -> dict:
    """Copia a fixture `base` e aplica mudar(dado) em cada etapa de `mudancas`."""
    shutil.copytree(FIXTURES / base, tmp_path / "d")
    for etapa, mudar in mudancas.items():
        caminho = tmp_path / "d" / f"{etapa}.json"
        dado = json.loads(caminho.read_text())
        mudar(dado)
        caminho.write_text(json.dumps(dado))
    return mr.carregar(tmp_path / "d")


def _bloco(status: str, motivo: str, conclusivo: bool) -> dict:
    return {"status": status, "motivo": motivo, "conclusivo": conclusivo, "pico_cuda_gb": None,
            "pico_cgroup_gb": None, "tokens_por_s": None, "exemplos": []}


def test_02_inconclusivo_e_bf16_pulado_pela_regra_b_nao_viram_treinar_fora(tmp_path: Path) -> None:
    def lumi(d: dict) -> None:
        d.update(status="falhou")
        d["bf16"] = _bloco("pulado", "regra (b) 02_mem inconclusivo: estimativa bf16 9,5 GB > 0,85 × memory.max", True)
        d["4bit"] = _bloco("falhou", "torch.OutOfMemoryError: CUDA out of memory", True)
    dados = _cenario_em(tmp_path, "nao_conta", {"02_mem": lambda d: d.update(conta_no_cgroup=None), "03_lumi": lumi})
    veredito, motivos = mr.decidir_veredito(mr.extrair_evidencias(dados))
    assert veredito == mr.INCONCLUSIVO and any("02_mem" in m for m in motivos)


def test_4bit_falhou_no_pip_e_inconclusivo(tmp_path: Path) -> None:
    def lumi(d: dict) -> None:  # conta_no_cgroup: bf16 já vem pulado pela regra (a)
        d.update(status="falhou")
        d["4bit"] = _bloco("falhou", "ModuleNotFoundError: No module named 'bitsandbytes'", False)
    dados = _cenario_em(tmp_path, "conta_no_cgroup", {"03_lumi": lumi})
    veredito, motivos = mr.decidir_veredito(mr.extrair_evidencias(dados))
    assert veredito == mr.INCONCLUSIVO and any("03_lumi" in m for m in motivos)


def test_bf16_nao_cabe_e_4bit_reprovado_de_verdade_manda_treinar_fora(tmp_path: Path) -> None:
    def lumi(d: dict) -> None:
        d.update(status="falhou")
        d["bf16"]["conclusivo"] = True
        d["4bit"] = _bloco("falhou", "bitsandbytes: no kernel image is available for execution on the device", True)
    dados = _cenario_em(tmp_path, "conta_no_cgroup", {"03_lumi": lumi})
    assert mr.decidir_veredito(mr.extrair_evidencias(dados))[0] == mr.FORA


def test_semaforo_do_02_inconclusivo_mostra_motivo_da_parada(tmp_path: Path) -> None:
    dados = _cenario_em(tmp_path, "nao_conta", {"02_mem": lambda d: d.update(conta_no_cgroup=None, erros=[],
                                                                               motivo_parada="livre_baixo")})
    linha = next(l for l in mr.semaforo(dados, mr.extrair_evidencias(dados)) if l["pergunta"].startswith("Memória"))
    assert linha["status"] == mr.AMARELO and "livre_baixo" in linha["evidencia"]


@pytest.mark.parametrize("velocidade", [{"ganho_x": None, "caminho_rapido_mamba": True},
                                        {"ganho_x": 3.2, "caminho_rapido_mamba": False}])
def test_kernels_instalados_sem_ganho_medido_ficam_amarelos(tmp_path: Path, velocidade: dict) -> None:
    dados = _cenario_em(tmp_path, "nao_conta", {"04_kernels": lambda d: d["velocidade"].update(velocidade)})
    linha = next(l for l in mr.semaforo(dados, mr.extrair_evidencias(dados)) if l["pergunta"] == "Kernels Mamba")
    assert linha["status"] == mr.AMARELO


def test_gpu_fora_do_cgroup_ainda_exige_folga_na_ram_do_processo() -> None:
    base = dict(torch_ok=True, torch_estado=mr.FUNCIONA, lumi_estado=mr.FUNCIONA, conta_no_cgroup=False,
                gb_utilizaveis=20.0, memory_max_gb=10.0, bf16_ok=True, bf16_estado=mr.FUNCIONA, pico_bf16_gb=8.4,
                q4_estado=mr.NAO_FUNCIONA)
    assert mr.decidir_veredito(mr.Evidencias(**base, pico_cgroup_bf16_gb=2.1))[0] == mr.LORA_BF16
    assert mr.decidir_veredito(mr.Evidencias(**base, pico_cgroup_bf16_gb=7.9))[0] == mr.FORA


def test_grafico_que_quebra_nao_derruba_o_relatorio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shutil.copytree(FIXTURES / "nao_conta", tmp_path / "d")
    monkeypatch.setattr(mr, "_plotar", lambda *a, **k: 1 / 0)
    assert mr.main(["--entrada", str(tmp_path / "d"), "--saida", str(tmp_path / "s")]) == 0
    md = (tmp_path / "s" / "relatorio.md").read_text()
    assert "Sem gráfico" in md and "ZeroDivisionError" in md


@pytest.mark.parametrize("conclusivo", [True, False])
def test_bf16_pulado_pela_regra_b_e_02_refeito_depois_pede_refazer_03(tmp_path: Path, conclusivo: bool) -> None:
    # rodada 1: 02 inconclusivo, 03 pula o bf16 pela regra (b); rodada 2: 02 refeito dá conta=false
    def lumi(d: dict) -> None:
        d["bf16"] = _bloco("pulado", "regra (b) 02_mem inconclusivo: estimativa bf16 8,87 GB > 7,0 GB", conclusivo)
    dados = _cenario_em(tmp_path, "nao_conta", {"03_lumi": lumi})
    veredito, motivos = mr.decidir_veredito(mr.extrair_evidencias(dados))
    assert veredito == mr.INCONCLUSIVO and any("03_lumi" in m and "bf16" in m for m in motivos)


def test_gpu_no_cgroup_exige_folga_ate_o_vigia_no_pico_do_cgroup() -> None:
    base = dict(torch_ok=True, torch_estado=mr.FUNCIONA, lumi_estado=mr.FUNCIONA, conta_no_cgroup=True,
                gb_utilizaveis=8.15, memory_max_gb=10.0, bf16_estado=mr.NAO_FUNCIONA, bf16_status="pulado",
                q4_ok=True, q4_estado=mr.FUNCIONA, pico_4bit_gb=4.6)
    assert mr.decidir_veredito(mr.Evidencias(**base, pico_cgroup_4bit_gb=7.9))[0] == mr.FORA  # 7,9 + 3 > 8,5
    assert mr.decidir_veredito(mr.Evidencias(**base, pico_cgroup_4bit_gb=5.0))[0] == mr.QLORA


@pytest.mark.parametrize(("conclusivo", "veredito"), [(False, mr.INCONCLUSIVO), (True, mr.FORA)])
def test_torch_reprovado_so_manda_treinar_fora_se_a_falha_for_conclusiva(tmp_path: Path, conclusivo: bool,
                                                                        veredito: str) -> None:
    def gpu_ocupada(d: dict) -> None:
        d.update(status="falhou")
        for t in d["tentativas"]:
            t.update(instalou=True, teste_ok=False, conclusivo=conclusivo, motivo="CUDA error: device busy")
    dados = _cenario_em(tmp_path, "nao_conta", {"01_torch": gpu_ocupada})
    assert mr.decidir_veredito(mr.extrair_evidencias(dados))[0] == veredito


def test_bf16_sem_folga_e_4bit_com_falha_passageira_e_inconclusivo() -> None:
    ev = mr.Evidencias(torch_ok=True, torch_estado=mr.FUNCIONA, lumi_estado=mr.FUNCIONA, conta_no_cgroup=False,
                       gb_utilizaveis=20.0, memory_max_gb=10.0, bf16_ok=True, bf16_estado=mr.FUNCIONA,
                       pico_bf16_gb=8.4, pico_cgroup_bf16_gb=7.5, q4_estado=mr.DESCONHECIDO)
    veredito, motivos = mr.decidir_veredito(ev)
    assert veredito == mr.INCONCLUSIVO and any("4-bit" in m for m in motivos)


def test_precisao_com_falha_passageira_fica_amarela_no_semaforo(tmp_path: Path) -> None:
    def lumi(d: dict) -> None:
        d["4bit"] = _bloco("falhou", "GPU ocupada: 6,0 GB livres, 4,0 GB estimados", False)
    dados = _cenario_em(tmp_path, "nao_conta", {"03_lumi": lumi})
    linha = next(l for l in mr.semaforo(dados, mr.extrair_evidencias(dados)) if l["pergunta"] == "Lumi 4-bit gera texto")
    assert linha["status"] == mr.AMARELO and "rode de novo" in linha["evidencia"]


def test_rotulo_do_caminho_rapido_respeita_kernels_ja_instalados(tmp_path: Path) -> None:
    dados = _cenario_em(tmp_path, "nao_conta",
                        {"03_lumi": lambda d: d["arquitetura"].update(kernels_mamba_instalados=True)})
    md, _ = mr.montar(dados, None)
    assert "antes do 04" not in md and "com os kernels já instalados" in md


def test_qlora_com_kernels_traz_ressalva_do_out_proj_em_4bit(tmp_path: Path) -> None:
    dados = _cenario_em(tmp_path, "conta_no_cgroup", {"04_kernels": lambda d: d.update(
        resultado="compilado", velocidade={"precisao": "bf16", "sem_kernel_tps": 6.0, "com_kernel_tps": 18.0,
                                           "ganho_x": 3.0, "caminho_rapido_mamba": True, "fonte": "bench"})})
    md, resumo = mr.montar(dados, None)
    assert resumo["veredito"] == mr.QLORA
    assert any(l.startswith("- Ressalva") and "out_proj" in l for l in md.splitlines())


def test_fallback_mostra_a_velocidade_em_pytorch_puro(tmp_path: Path) -> None:
    dados = _cenario_em(tmp_path, "conta_no_cgroup", {"04_kernels": lambda d: d.update(
        velocidade={"precisao": "4bit", "sem_kernel_tps": 6.1, "com_kernel_tps": None, "ganho_x": None,
                    "caminho_rapido_mamba": None, "fonte": "bench"})})
    linha = next(l for l in mr.semaforo(dados, mr.extrair_evidencias(dados)) if l["pergunta"] == "Kernels Mamba")
    assert linha["status"] == mr.AMARELO and "6,1 tokens/s" in linha["evidencia"]


def test_semaforo_mostra_o_working_set_antes_da_carga(tmp_path: Path) -> None:
    dados = _cenario_em(tmp_path, "nao_conta", {"03_lumi": lambda d: d["bf16"].update(working_set_antes_gb=3.4)})
    linha = next(l for l in mr.semaforo(dados, mr.extrair_evidencias(dados)) if l["pergunta"] == "Lumi bf16 gera texto")
    assert "3,4 GB antes da carga" in linha["evidencia"]


def test_pip_sem_build_em_todas_as_tentativas_sem_nada_instalado_e_inconclusivo(tmp_path: Path) -> None:
    """Um 403/429 do índice também imprime "No matching distribution": sem nenhum torch instalado, não é prova."""
    def sem_build(d: dict) -> None:
        d.update(status="falhou", tentativas=[
            {"indice": i, "instalou": False, "teste_ok": False, "conclusivo": True,
             "motivo": "No matching distribution found for torch"} for i in ("cu130", "cu129", "cu128")])
    dados = _cenario_em(tmp_path, "nao_conta", {"01_torch": sem_build})
    assert mr.decidir_veredito(mr.extrair_evidencias(dados))[0] == mr.INCONCLUSIVO


def test_falta_de_medida_de_pico_e_inconclusiva_e_nao_um_nao_cabe(tmp_path: Path) -> None:
    def sem_pico_cgroup(d: dict) -> None:
        d["bf16"]["pico_cgroup_gb"] = None
    dados = _cenario_em(tmp_path, "nao_conta", {"03_lumi": sem_pico_cgroup})
    veredito, motivos = mr.decidir_veredito(mr.extrair_evidencias(dados))
    assert veredito == mr.INCONCLUSIVO and "bf16" in motivos[0]


def test_bf16_pulado_sem_regra_a_nao_conta_como_negativo(tmp_path: Path) -> None:
    def pulado_antigo(d: dict) -> None:
        d["bf16"].update(_bloco("pulado", "02_mem ausente: carga sem evidência", conclusivo=True))
    dados = _cenario_em(tmp_path, "conta_no_cgroup", {"03_lumi": pulado_antigo})
    assert mr.decidir_veredito(mr.extrair_evidencias(dados))[0] == mr.INCONCLUSIVO


@pytest.mark.parametrize("resultado", ["fallback", "wheel"])
def test_kernels_sem_medida_de_velocidade_pedem_para_refazer_o_04(tmp_path: Path, resultado: str) -> None:
    dados = _cenario_em(tmp_path, "nao_conta", {"04_kernels": lambda d: d.update(resultado=resultado, velocidade=None)})
    linha = next(l for l in mr.semaforo(dados, mr.extrair_evidencias(dados)) if l["pergunta"] == "Kernels Mamba")
    assert ".done_04_kernels" in linha["evidencia"]


def test_torch_parcial_com_aviso_conta_como_funcionando(tmp_path: Path) -> None:
    shutil.copytree(FIXTURES / "nao_conta", tmp_path / "d")
    torch = json.loads((tmp_path / "d" / "01_torch.json").read_text())
    torch["status"] = "parcial"
    torch["matmul_bf16"]["avisos"] = ["Found GPU0 NVIDIA GB10 which is of cuda capability 12.1 ..."]
    (tmp_path / "d" / "01_torch.json").write_text(json.dumps(torch))
    dados = mr.carregar(tmp_path / "d")
    ev = mr.extrair_evidencias(dados)
    assert ev.torch_ok and mr.decidir_veredito(ev)[0] == mr.LORA_BF16
    linha_torch = next(l for l in mr.semaforo(dados, ev) if l["pergunta"] == "PyTorch + GB10")
    assert linha_torch["status"] == mr.AMARELO


def test_pico_medido_com_notebooks_abertos_fica_inconclusivo() -> None:
    """O pico no cgroup inclui a memória dos outros processos: não serve para dizer se o treino cabe."""
    dados = mr.carregar(FIXTURES / "nao_conta")
    for precisao in ("bf16", "4bit"):
        dados["03_lumi"][precisao]["working_set_antes_gb"] = 5.0
    veredito, motivos = mr.decidir_veredito(mr.extrair_evidencias(dados))
    assert veredito == mr.INCONCLUSIVO and "outros processos" in motivos[0]


def test_kernels_parcial_sem_resultado_nao_vira_fallback() -> None:
    """04 parcial antes de instalar (GPU ocupada no bench) não responde "não instala"."""
    dados = mr.carregar(FIXTURES / "nao_conta")
    dados["04_kernels"].update(status="parcial", resultado=None, tentativas=[], velocidade=None,
                               erros=["bench sem kernel não concluiu (GPU ocupada): nada foi instalado"])
    linha = mr.semaforo(dados, mr.extrair_evidencias(dados))[-1]
    assert "Fallback" not in linha["evidencia"] and "rode de novo" in linha["evidencia"]
