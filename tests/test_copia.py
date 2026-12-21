"""Testes do 06_copia.py sem torch nem GPU: conclusão por método, resumo, folga e o pai com um vigia falso."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

VM = Path(__file__).resolve().parents[1] / "scripts" / "vm"
sys.path.insert(0, str(VM))
spec = importlib.util.spec_from_file_location("copia06", VM / "06_copia.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
import vmlib  # noqa: E402

MAX = int(9.31 * vmlib.GB)


def res(antes: float, buffer: float | None, solta_cpu: float | None, solta_gpu: float | None,
        soma_ok: bool = True, status: str = "ok") -> dict:
    """Pontos com o working set (ws_gb) dado; RssAnon igual, só para aparecer ao lado."""
    def p(v):
        return {"ws_gb": v, "rss_anon_gb": v}
    pts = {"antes": p(antes), "cpu_pronta": p(buffer), "copiado": p(solta_cpu), "cpu_solta": p(solta_cpu),
           "gpu_solta": p(solta_gpu)}
    return {"status": status, "soma_ok": soma_ok, "pontos": {k: v for k, v in pts.items() if v["ws_gb"] is not None}}


def test_controle_nao_conta():
    c = m.concluir("gpu", res(0.3, 0.3, 0.35, 0.3), 2.0)
    assert c["conta_no_limite"] is False and c["volta_ao_liberar"] is None


def test_copia_cobrada_e_volta():
    c = m.concluir("pageavel", res(0.3, 2.3, 2.3, 0.4), 2.0)
    assert c["cobrado_gb"] == 2.0 and c["conta_no_limite"] is True and c["volta_ao_liberar"] is True


def test_copia_cobrada_e_nao_volta():
    c = m.concluir("pinned", res(0.3, 2.3, 2.3, 2.2), 2.0)
    assert c["conta_no_limite"] is True and c["volta_ao_liberar"] is False


def test_sem_medida_nao_chuta():
    assert m.concluir("gpu", res(0.3, None, None, None), 2.0)["conta_no_limite"] is None
    assert m.concluir("gpu", {}, 2.0)["conta_no_limite"] is None
    c = m.concluir("pedacos", res(0.3, 0.4, 2.3, None, status="falhou"), 2.0)
    assert c["conta_no_limite"] is True and c["volta_ao_liberar"] is None


def test_copia_nao_conferida_nao_conclui():
    c = m.concluir("pedacos", res(0.3, 0.4, 0.3, 0.3, soma_ok=False), 2.0)
    assert c["conta_no_limite"] is None and "conferida" in c["motivo_sem_conclusao"]


def test_buffer_invisivel_nao_conclui():
    c = m.concluir("pageavel", res(0.3, 0.5, 0.3, 0.3), 2.0)  # 2 GB de CPU não apareceram no working set
    assert c["conta_no_limite"] is None and "buffer" in c["motivo_sem_conclusao"]


def test_resumo_por_caso():
    def r(metodo, **kw):
        d = res(**kw) if "antes" in kw else {"status": "falhou", "motivo": "morto pelo vigia"}
        d["conclusao"] = m.concluir(metodo, d, 2)
        return d
    linhas = m.resumo({
        "gpu": r("gpu", antes=0.3, buffer=0.3, solta_cpu=0.3, solta_gpu=0.3),
        "pageavel": r("pageavel", antes=0.3, buffer=2.3, solta_cpu=2.3, solta_gpu=2.3),
        "pinned": r("pinned"),
        "pedacos": r("pedacos", antes=0.3, buffer=0.4, solta_cpu=0.3, solta_gpu=0.3, soma_ok=False),
    })
    assert "NÃO conta" in linhas[0]
    assert "NÃO volta" in linhas[1]
    assert "não concluiu (morto pelo vigia)" in linhas[2]
    assert "sem conclusão" in linhas[3]


def test_pico_estimado_cabe_no_vigia_com_o_maximo():
    teto = 0.85 * MAX / vmlib.GB - m.MARGEM_GB
    for metodo in m.METODOS:
        assert m.pico_estimado_gb(metodo, m.GB_MAX, 0.3) < teto
    assert m.pico_estimado_gb("pageavel", 2.0, 0.3) > m.pico_estimado_gb("pedacos", 2.0, 0.3)


@pytest.fixture
def pai(monkeypatch):
    estado = {"ws": 0.5 * vmlib.GB, "resultado": None, "morto_por": None, "rc": 0, "cmds": []}
    monkeypatch.setattr(vmlib, "cgroup_working_set", lambda: estado["ws"])

    def falso(cmd, **kw):
        estado["cmds"].append((cmd, kw))
        if estado["resultado"] is not None:
            Path(cmd[cmd.index("--resultado") + 1]).write_text(json.dumps(estado["resultado"]))
        return vmlib.Vigiado(estado["rc"], estado["morto_por"], "detalhe" if estado["morto_por"] else None)

    monkeypatch.setattr(vmlib, "run_watched", falso)
    return estado


def test_pai_ok_sem_token_no_ambiente(pai, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "x")
    pai["resultado"] = res(0.3, 0.3, 0.3, 0.3)
    r = m.rodar("gpu", 2.0, MAX)
    assert r["status"] == "ok" and r["conclusao"]["conta_no_limite"] is False and r["ws_antes_gb"] == 0.5
    cmd, kw = pai["cmds"][0]
    assert "--filho" in cmd and "HF_TOKEN" not in kw["env"]


def test_pai_morto_pelo_vigia_guarda_parcial(pai):
    pai["resultado"] = res(0.3, 0.4, 2.3, None, status="falhou")
    pai["morto_por"], pai["rc"] = "memoria", 125
    r = m.rodar("pedacos", 2.0, MAX)
    assert r["status"] == "falhou" and "vigia" in r["motivo"]
    assert r["conclusao"]["conta_no_limite"] is True  # o que foi medido antes de morrer vale


def test_pai_sem_resultado(pai):
    pai["rc"] = 1
    r = m.rodar("pinned", 2.0, MAX)
    assert r["status"] == "falhou" and "código 1" in r["motivo"]


def test_pai_pula_com_notebooks_abertos(pai):
    pai["ws"] = 5 * vmlib.GB
    r = m.rodar("gpu", 2.0, MAX)
    assert r["status"] == "pulado" and not pai["cmds"]


def test_pai_pula_quando_o_pico_nao_cabe(pai):
    pai["ws"] = 2.95 * vmlib.GB  # abaixo de WS_BASE_MAX_GB, mas 2,95 + 0,5 + 4 passa do teto de 7,41
    r = m.rodar("pageavel", 2.0, MAX)
    assert r["status"] == "pulado" and r["pico_estimado_gb"] > 7.4 and not pai["cmds"]
    assert m.rodar("gpu", 2.0, MAX)["status"] != "pulado"  # o controle cabe


def test_gb_limitado(pai, monkeypatch, tmp_path):
    monkeypatch.setattr(vmlib, "read_cgroup", lambda: {"memory_max": MAX})
    monkeypatch.setattr(vmlib, "LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr(m, "PID_FILE", tmp_path / "06_copia.pid")
    monkeypatch.setattr(m, "processo_vivo", lambda *a: None)
    vistos = []
    monkeypatch.setattr(m, "rodar", lambda metodo, gb, mm: vistos.append(gb) or {"status": "ok", "conclusao": {}})
    monkeypatch.setattr(m, "gravar", lambda *a: "ok")
    m.main(["--gb", "9"])
    assert set(vistos) == {m.GB_MAX}


def test_main_recusa_com_outro_diagnostico_vivo(monkeypatch, tmp_path):
    monkeypatch.setattr(vmlib, "read_cgroup", lambda: {"memory_max": MAX})
    monkeypatch.setattr(vmlib, "cgroup_working_set", lambda: 0.5 * vmlib.GB)
    monkeypatch.setattr(vmlib, "REPORTS_DIR", tmp_path)
    (tmp_path / "05_carga.pid").write_text(f"{os.getppid()}\n")
    monkeypatch.setattr(m, "processo_vivo", lambda arq, marca: os.getppid() if marca == "05_carga.py" else None)
    monkeypatch.setattr(m, "rodar", lambda *a: pytest.fail("não podia rodar"))
    assert m.main([]) == 2


def test_processo_vivo_ignora_pid_morto(tmp_path):
    f = tmp_path / "x.pid"
    f.write_text("999999999\n")
    assert m.processo_vivo(f, "run_all.sh") is None
    assert m.processo_vivo(tmp_path / "nao_existe", "run_all.sh") is None


def test_cache_pinned_nao_esvaziado_nao_conclui():
    r = res(0.3, 2.3, 2.3, 0.3)
    r["cache_pinned_esvaziado"] = False
    c = m.concluir("pinned", r, 2.0)
    assert c["conta_no_limite"] is None and "cache pinned" in c["motivo_sem_conclusao"]


def test_filho_morto_por_sinal_tem_motivo(pai):
    pai["resultado"], pai["rc"] = res(0.3, 0.4, None, None, status="falhou"), -11
    r = m.rodar("pedacos", 2.0, MAX)
    assert "código -11" in r["motivo"]


def test_main_recusa_sem_working_set(monkeypatch):
    monkeypatch.setattr(vmlib, "read_cgroup", lambda: {"memory_max": MAX})
    monkeypatch.setattr(vmlib, "cgroup_working_set", lambda: None)
    monkeypatch.setattr(m, "rodar", lambda *a: pytest.fail("não podia rodar"))
    assert m.main([]) == 2


def test_cabe_agora(monkeypatch):
    monkeypatch.setattr(vmlib, "read_cgroup", lambda: {"memory_max": MAX})
    monkeypatch.setattr(vmlib, "cgroup_working_set", lambda: 3.0 * vmlib.GB)
    assert m.cabe_agora(4.0) and not m.cabe_agora(4.5)
    monkeypatch.setattr(vmlib, "cgroup_working_set", lambda: None)
    assert not m.cabe_agora(0.1)
