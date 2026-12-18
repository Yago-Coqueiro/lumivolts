"""Lógica do scripts/vm/05_carga.py sem torch: casamento de chaves, raio-x, diagnóstico e decisão do pai."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

VM = Path(__file__).resolve().parents[1] / "scripts" / "vm"
sys.path.insert(0, str(VM))
_spec = importlib.util.spec_from_file_location("carga05", VM / "05_carga.py")
carga = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(carga)

GB = 1024**3


def test_casar_troca_so_o_prefixo_backbone():
    ckpt = {"backbone.embeddings.weight": (10, 4), "backbone.layers.0.mixer.in_proj.weight": (8, 4),
            "backbone.norm_f.weight": (4,), "lm_head.weight": (10, 4)}
    modelo = {"model.embeddings.weight": (10, 4), "model.layers.0.mixer.in_proj.weight": (8, 4),
              "model.norm_f.weight": (4,), "lm_head.weight": (10, 4)}
    mapa, sobrando, faltando, ignoradas = carga.casar_chaves(ckpt, modelo)
    assert mapa["backbone.norm_f.weight"] == "model.norm_f.weight" and mapa["lm_head.weight"] == "lm_head.weight"
    assert (sobrando, faltando, ignoradas) == ([], [], 0)


def test_casar_nunca_chuta_por_sufixo_nem_por_shape():
    ckpt = {"backbone.layers.0.foo.weight": (4,), "mtp.norm.weight": (4,)}
    modelo = {"model.layers.0.bar.weight": (4,), "model.norm_f.weight": (4,)}
    mapa, sobrando, faltando, _ = carga.casar_chaves(ckpt, modelo)
    assert mapa == {} and len(sobrando) == 2 and len(faltando) == 2


def test_casar_ignora_o_que_o_modelo_manda_ignorar():
    _, sobrando, faltando, ignoradas = carga.casar_chaves({"mtp.layers.0.w": (2,), "backbone.w": (2,)},
                                                          {"model.w": (2,)}, ignorar=[r"^mtp\."])
    assert (sobrando, faltando, ignoradas) == ([], [], 1)


def test_casar_aplica_as_renomeacoes_em_sequencia():
    regras = [(r"backbone\.", "model."), (r"embedding\.weight", "embeddings.weight")]
    mapa, _, faltando, _ = carga.casar_chaves({"backbone.embedding.weight": (10, 4)}, {"model.embeddings.weight": (10, 4)},
                                              renomear=regras)
    assert mapa == {"backbone.embedding.weight": "model.embeddings.weight"} and faltando == []


def test_regras_sem_transformers_usam_o_padrao(monkeypatch):
    # simula o ambiente sem transformers (None em sys.modules faz o import falhar), instalado ou não aqui
    monkeypatch.setitem(sys.modules, "transformers.conversion_mapping", None)
    assert carga.regras_de_renomear("nemotron_h") == list(carga.RENOMEAR)


def test_casar_exige_mesmo_shape():
    _, _, faltando, _ = carga.casar_chaves({"backbone.w": (3, 4)}, {"model.w": (4, 3)})
    assert faltando == ["model.w"]


def test_arquivos_de_pesos_usa_o_index(tmp_path):
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "m-1.safetensors", "b": "m-2.safetensors", "c": "m-1.safetensors"}}))
    (tmp_path / "consolidated.safetensors").write_text("")
    assert carga.arquivos_de_pesos(tmp_path) == {"m-1.safetensors": ["a", "c"], "m-2.safetensors": ["b"]}


def test_arquivos_de_pesos_sem_index_exige_um_arquivo(tmp_path):
    (tmp_path / "model.safetensors").write_text("")
    assert carga.arquivos_de_pesos(tmp_path) == {"model.safetensors": None}
    (tmp_path / "consolidated.safetensors").write_text("")
    with pytest.raises(RuntimeError):
        carga.arquivos_de_pesos(tmp_path)


def test_ler_proc_status_converte_kb():
    texto = "Name:\tpython\nVmLck:\t     2048 kB\nVmPin:\t        0 kB\nRssAnon:\t  1048576 kB\nRssShmem:\t 0 kB\n"
    assert carga.ler_proc_status(texto) == {"vm_lck": 2048 * 1024, "vm_pin": 0, "rss_anon": GB, "rss_shmem": 0}


def test_ler_memory_stat_ignora_lixo():
    assert carga.ler_memory_stat("anon 10\nfile 20\nlixo x\n") == {"anon": 10, "file": 20}


def test_resumir_curva_pico_ultima_fase_e_crescimento():
    linhas = [{"fase": "cuda_init", "ws": 1 * GB, "anon": GB},
              {"fase": "from_pretrained", "ws": 7 * GB, "anon": 6 * GB, "unevictable": 0},
              {"fase": "pesos 3/10", "ws": 5 * GB}, {"fase": "x"}]
    r = carga.resumir_curva(linhas)
    assert r["pico_working_set_gb"] == 7.0 and r["fase_no_pico"] == "from_pretrained"
    assert r["ultima_fase"] == "pesos 3/10" and r["pontos"] == 3
    assert r["crescimento_no_pico"]["anon"] == 5.0 and r["crescimento_no_pico"]["ws"] == 6.0


def test_resumir_curva_vazia():
    assert carga.resumir_curva([]) == {"pontos": 0}


def test_passageiro_reconhece_gpu_ocupada():
    assert carga.passageiro("AcceleratorError: CUDA error: CUDA-capable device(s) is/are busy or unavailable")
    assert carga.passageiro("GPU ocupada: 10.00 GB livres, 8.88 GB estimados, mínimo 16 GB livre")
    assert not carga.passageiro("morto pelo vigia de memória: working set 7.93 GB passou de 7.92 GB")


def _hf_morto():
    return {"status": "falhou", "motivo": "morto pelo vigia de memória: x", "pico_working_set_gb": 7.93,
            "fase_no_pico": "from_pretrained", "crescimento_no_pico": {"ws": 7.4, "anon": 7.1}}


def test_diagnostico_com_folga_conclui_que_o_jeito_de_carregar_falhou():
    modos = {"tensor": {"status": "ok", "pico_working_set_gb": 2.1, "tokens_por_s": 12.3, "fase_no_pico": "gerando",
                        "crescimento_no_pico": {"ws": 1.6, "anon": 1.5}}, "hf": _hf_morto()}
    linhas = carga.diagnostico(modos, 7.92)
    assert any("a maior parte anon (7.1 GB)" in x for x in linhas)
    assert any("cabe com folga" in x and "jeito de carregar" in x for x in linhas)


def test_diagnostico_sem_folga_nao_afirma_que_cabe():
    modos = {"tensor": {"status": "ok", "pico_working_set_gb": 7.8, "tokens_por_s": 9.0,
                        "crescimento_no_pico": {"ws": 7.2, "anon": 7.0}}}
    linhas = carga.diagnostico(modos, 7.92)
    assert any("coube no limite" in x for x in linhas) and not any("jeito de carregar" in x for x in linhas)


def test_diagnostico_passageiro_nao_vira_medida():
    modos = {"tensor": {"status": "falhou", "passageiro": True, "motivo": "busy or unavailable",
                        "pico_working_set_gb": 1.6, "crescimento_no_pico": {"ws": 0.4}}}
    assert carga.diagnostico(modos, 7.92) == ["tensor: falha passageira (busy or unavailable), nada concluído; "
                                              "rode de novo"]


def test_diagnostico_cita_memoria_travada():
    modos = {"hf": {**_hf_morto(), "crescimento_no_pico": {"ws": 7.4, "anon": 6.0, "unevictable": 5.5}}}
    assert "5.5 GB unevictable (travada) entram no working set" in carga.diagnostico(modos, 7.92)[0]


def test_diagnostico_mmap_fica_fora_do_working_set():
    modos = {"tensor": {"status": "falhou", "pico_working_set_gb": 1.5, "fase_no_pico": "pesos 9/400",
                        "crescimento_no_pico": {"ws": 1.0, "anon": 0.8, "file_mapped": 6.5}}}
    linha = carga.diagnostico(modos, 7.92)[0]
    assert "unevictable" not in linha and "fora do working set do vigia: 6.5 GB mapeada de arquivo" in linha


def test_diagnostico_sem_fatia_dominante_nao_inventa_maioria():
    modos = {"hf": {**_hf_morto(), "crescimento_no_pico": {"ws": 6.0, "anon": 0.2, "unevictable": 5.8},
                    "composicao_no_pico": {"current": 9.1}}}
    linha = carga.diagnostico(modos, 7.92)[0]
    assert "sem fatia dominante" in linha and "5.8 GB unevictable (travada) entram no working set" in linha
    assert "memory.current no pico 9.1 GB (OOM do cgroup em 9.32 GB)" in linha


def test_diagnostico_sem_raio_x_nao_conclui_que_cabe():
    linhas = carga.diagnostico({"tensor": {"status": "ok", "pico_working_set_gb": None, "tokens_por_s": 9.0}}, 7.92)
    assert linhas == ["a carga tensor a tensor gerou texto, mas sem raio-x da memória: nada concluído sobre caber"]


# Decisão do pai (rodar_modo) com o vigia falso
class _Vigiado:
    def __init__(self, rc=0, morto_por=None, detalhe=None):
        self.returncode, self.morto_por, self.detalhe = rc, morto_por, detalhe


@pytest.fixture
def pai(tmp_path, monkeypatch):
    monkeypatch.setattr(carga.vmlib, "LOGS_DIR", tmp_path)
    monkeypatch.setattr(carga.time, "sleep", lambda _s: None)
    estado = {"ws_antes": 1 * GB, "ws_depois": 1 * GB, "rodou": False, "resultado": None, "vigia": _Vigiado()}

    def run_watched(cmd, **_kw):
        estado["rodou"] = True
        if estado["resultado"] is not None:
            Path(cmd[cmd.index("--resultado") + 1]).write_text(json.dumps(estado["resultado"]))
        return estado["vigia"]

    monkeypatch.setattr(carga.vmlib, "run_watched", run_watched)
    monkeypatch.setattr(carga.vmlib, "cgroup_working_set",
                        lambda: estado["ws_depois"] if estado["rodou"] else estado["ws_antes"])
    return estado


def test_pai_ok(pai):
    pai["resultado"] = {"status": "ok", "tokens_por_s": 10.0}
    r = carga.rodar_modo("tensor", "abc", 1)
    assert r["status"] == "ok" and r["passageiro"] is False


def test_pai_morto_pelo_vigia_e_conclusivo(pai):
    pai["vigia"] = _Vigiado(125, "memoria", "working set 7.93 GB passou de 7.92 GB")
    r = carga.rodar_modo("hf", "abc", 1)
    assert r["status"] == "falhou" and r["passageiro"] is False and r["motivo"].startswith("morto pelo vigia de memória")


def test_pai_morto_com_outros_processos_crescendo_e_passageiro(pai):
    pai["vigia"] = _Vigiado(125, "memoria", "x")
    pai["ws_depois"] = 3 * GB  # depois da morte do filho, o cgroup segue 2 GB acima: não é dele
    r = carga.rodar_modo("hf", "abc", 1)
    assert r["passageiro"] is True and "outros processos" in r["motivo"]


def test_pai_timeout_e_passageiro(pai):
    pai["vigia"] = _Vigiado(124, "timeout", "timeout de 1800 s")
    assert carga.rodar_modo("tensor", "abc", 1)["passageiro"] is True


def test_pai_filho_sem_resultado(pai):
    pai["vigia"] = _Vigiado(1)
    r = carga.rodar_modo("tensor", "abc", 1)
    assert r["status"] == "falhou" and "sem resultado" in r["motivo"]


def test_pai_relanca_o_filho_quando_a_gpu_esta_ocupada(pai, monkeypatch):
    respostas = [{"status": "falhou", "motivo": "AcceleratorError: device(s) is/are busy or unavailable"},
                 {"status": "ok", "tokens_por_s": 10.0}]
    chamadas = []

    def run_watched(cmd, **_kw):
        chamadas.append(1)
        Path(cmd[cmd.index("--resultado") + 1]).write_text(json.dumps(respostas[len(chamadas) - 1]))
        return _Vigiado()

    monkeypatch.setattr(carga.vmlib, "run_watched", run_watched)
    r = carga.rodar_modo("hf", "abc", 1)
    assert r["status"] == "ok" and r["tentativas"] == 2 and len(chamadas) == 2


def test_pai_pula_com_notebooks_abertos(pai):
    pai["ws_antes"] = 5 * GB
    r = carga.rodar_modo("tensor", "abc", 1)
    assert r["status"] == "pulado" and r["passageiro"] is True


def _safetensors_a_mao(caminho, tensores: dict[str, tuple[str, tuple, bytes]], meta: dict | None = None) -> None:
    """Escreve um .safetensors pelo formato (u64 + JSON + dados), sem o pacote safetensors."""
    cab, dados, pos = ({"__metadata__": meta} if meta else {}), b"", 0
    for k, (dtype, shape, raw) in tensores.items():
        cab[k] = {"dtype": dtype, "shape": list(shape), "data_offsets": [pos, pos + len(raw)]}
        dados, pos = dados + raw, pos + len(raw)
    js = json.dumps(cab).encode()
    caminho.write_bytes(len(js).to_bytes(8, "little") + js + dados)


def test_ler_cabecalho_offsets_absolutos(tmp_path):
    f = tmp_path / "m.safetensors"
    _safetensors_a_mao(f, {"a": ("BF16", (2, 3), b"\x01" * 12), "b": ("F32", (4,), b"\x02" * 16)}, {"format": "pt"})
    cab = carga.ler_cabecalho(f)
    assert set(cab) == {"a", "b"}
    raw = f.read_bytes()
    dtype, shape, ini, fim = cab["b"]
    assert (dtype, shape) == ("F32", (4,)) and raw[ini:fim] == b"\x02" * 16
    assert raw[cab["a"][2]:cab["a"][3]] == b"\x01" * 12


def test_ler_cabecalho_recusa_lixo_tamanho_e_offsets(tmp_path):
    lixo = tmp_path / "x.safetensors"
    lixo.write_bytes((10**12).to_bytes(8, "little") + b"{}")
    with pytest.raises(ValueError, match="não parece safetensors"):
        carga.ler_cabecalho(lixo)
    f = tmp_path / "m.safetensors"
    _safetensors_a_mao(f, {"a": ("BF16", (3,), b"\x00" * 4)})  # 3 bf16 pedem 6 bytes
    with pytest.raises(ValueError, match="pede outro tamanho"):
        carga.ler_cabecalho(f)
    js = json.dumps({"a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}}).encode()
    f.write_bytes(len(js).to_bytes(8, "little") + js + b"\x00\x00")  # dados cortados
    with pytest.raises(ValueError, match="fora do arquivo"):
        carga.ler_cabecalho(f)


def test_ler_cabecalho_dtype_desconhecido_so_erra_se_usado(tmp_path):
    f = tmp_path / "m.safetensors"
    _safetensors_a_mao(f, {"mtp.x": ("F4_X", (2,), b"\x00"), "a": ("F8_E4M3", (2,), b"\x00\x00")})
    cab = carga.ler_cabecalho(f)
    assert cab["mtp.x"][0] == "F4_X" and cab["a"][0] == "F8_E4M3"


def test_diagnostico_pread_com_folga():
    modos = {"pread": {"status": "ok", "pico_working_set_gb": 2.0, "tokens_por_s": 10.0, "fase_no_pico": "gerando",
                       "crescimento_no_pico": {"ws": 1.8, "anon": 1.7}, "composicao_no_pico": {"current": 3.0}}}
    linhas = carga.diagnostico(modos, 7.92)
    assert any(x.startswith("a carga por pread cabe com folga (2.0 de 7.92 GB)") and "jeito de carregar" in x
               for x in linhas)


def test_modos_padrao_so_pread():
    assert carga.MODOS_PADRAO == ("pread",) and set(carga.MODOS_PADRAO) <= set(carga.MODOS)
