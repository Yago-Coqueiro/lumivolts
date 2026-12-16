"""Junta os JSONs do kit de validação em relatorio.md, relatorio.json e mem_curve.png.

Uso:
    python scripts/vm/make_report.py                           # lê e grava em reports/vm/
    python scripts/vm/make_report.py --entrada tests/fixtures/vm/nao_conta --saida /tmp/x
    python scripts/vm/make_report.py --dry-run

O gráfico precisa de matplotlib; sem ele, o relatório sai sem o gráfico e diz isso.
Contratos dos JSONs e regras do veredito: scripts/vm/CONTRATOS.md
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vmlib  # noqa: E402

ETAPAS = ("00_env", "01_torch", "02_mem", "03_lumi", "04_kernels")
VERDE, AMARELO, VERMELHO = "🟢", "🟡", "🔴"
QLORA, LORA_BF16, FORA, INCONCLUSIVO = "QLoRA", "LoRA bf16", "treinar fora da VM", "inconclusivo"
FUNCIONA, NAO_FUNCIONA, DESCONHECIDO = "funciona", "não funciona", "desconhecido"

# Memória do treino além do pico da inferência (ativações, gradientes e otimizador do adaptador).
# Chutes de partida: a Etapa E troca por medidas do primeiro treino curto.
MARGEM_TREINO_QLORA_GB = 3.0
MARGEM_TREINO_LORA_BF16_GB = 4.0
FOLGA_RAM_TREINO_GB = 1.5  # GPU fora do cgroup: a RAM do processo ainda conta até o vigia
VIGIA_PCT = 0.85           # o vigia do vmlib mata nesta fração do memory.max

log = vmlib.setup_logging("make_report")

def carregar(entrada: Path) -> dict[str, dict[str, Any] | None]:
    dados: dict[str, dict[str, Any] | None] = {}
    for etapa in ETAPAS:
        caminho = entrada / f"{etapa}.json"
        try:
            dados[etapa] = json.loads(caminho.read_text())
        except FileNotFoundError:
            dados[etapa] = None
        except json.JSONDecodeError as exc:
            log.warning("JSON inválido em %s: %s", caminho, exc)
            dados[etapa] = {"etapa": etapa, "status": "falhou", "erros": [f"JSON inválido: {exc}"]}
    return dados

def _ok(bloco: dict[str, Any] | None) -> bool:
    """Concluiu? "parcial" = concluiu com ressalvas em erros."""
    return bool(bloco) and bloco.get("status") in ("ok", "parcial")

def _fmt(valor: float | int | None, casas: int = 1) -> str:
    return "?" if valor is None else f"{valor:.{casas}f}".replace(".", ",")

@dataclass
class Evidencias:
    torch_ok: bool = False
    torch_estado: str = DESCONHECIDO
    lumi_estado: str = DESCONHECIDO   # funciona = gerou em alguma precisão
    conta_no_cgroup: bool | None = None
    gb_utilizaveis: float | None = None
    memory_max_gb: float | None = None
    # estado: não funciona = não roda ou não cabe, com evidência
    bf16_ok: bool = False; bf16_estado: str = DESCONHECIDO; bf16_status: str | None = None  # noqa: E702
    pico_bf16_gb: float | None = None; pico_cgroup_bf16_gb: float | None = None  # noqa: E702
    q4_ok: bool = False; q4_estado: str = DESCONHECIDO  # noqa: E702
    pico_4bit_gb: float | None = None; pico_cgroup_4bit_gb: float | None = None  # noqa: E702
    kernels: str | None = None        # wheel | compilado | fallback | None
    faltando: list[str] = field(default_factory=list)

def _negativo_conclusivo(bloco: dict[str, Any], conta_no_cgroup: bool | None) -> bool:
    """A precisão respondeu "não roda / não cabe"? `conclusivo: false` nunca conta; pulado só
    pela regra (a) do 03 (o 02 diz que a GPU conta e a estimativa não cabe)."""
    if bloco.get("status") not in ("falhou", "pulado") or not bloco.get("motivo") or bloco.get("conclusivo") is False:
        return False
    if bloco.get("status") == "pulado":
        return conta_no_cgroup is True and str(bloco["motivo"]).startswith("regra (a)")
    return True

def _todas_reprovadas_de_vez(tentativas: list[dict[str, Any]]) -> bool:
    """Nenhum build serve: toda tentativa reprovada com `conclusivo: true` e algum torch instalado.

    Sem nada instalado, três "No matching distribution" não provam nada (um 403/429 do índice
    imprime o mesmo). Uma rodada parada por falha passageira deixa índices sem testar.
    """
    return (bool(tentativas) and all(not t.get("teste_ok") and t.get("conclusivo") is True for t in tentativas)
            and any(t.get("instalou") is True for t in tentativas))

def _estado_precisao(bloco: dict[str, Any], conta_no_cgroup: bool | None) -> str:
    if _ok(bloco):
        return FUNCIONA
    return NAO_FUNCIONA if _negativo_conclusivo(bloco, conta_no_cgroup) else DESCONHECIDO

def extrair_evidencias(d: dict[str, dict[str, Any] | None]) -> Evidencias:
    ev = Evidencias(faltando=[e for e in ETAPAS if d.get(e) is None])
    torch = d.get("01_torch") or {}
    ev.torch_ok = _ok(torch) and bool(torch.get("cuda_disponivel")) and bool((torch.get("matmul_bf16") or {}).get("ok"))
    if ev.torch_ok:
        ev.torch_estado = FUNCIONA
    elif torch.get("status") == "falhou" and _todas_reprovadas_de_vez(torch.get("tentativas") or []):
        ev.torch_estado = NAO_FUNCIONA

    mem = d.get("02_mem") or {}
    if _ok(mem):
        ev.conta_no_cgroup, ev.gb_utilizaveis, ev.memory_max_gb = (
            mem.get("conta_no_cgroup"), mem.get("gb_utilizaveis"), mem.get("memory_max_gb"))

    lumi = d.get("03_lumi") or {}
    bf16, q4 = lumi.get("bf16") or {}, lumi.get("4bit") or {}
    ev.bf16_ok, ev.bf16_status, ev.q4_ok = _ok(bf16), bf16.get("status"), _ok(q4)
    ev.pico_bf16_gb, ev.pico_cgroup_bf16_gb = bf16.get("pico_cuda_gb"), bf16.get("pico_cgroup_gb")
    ev.pico_4bit_gb, ev.pico_cgroup_4bit_gb = q4.get("pico_cuda_gb"), q4.get("pico_cgroup_gb")
    # pico no cgroup medido com notebooks abertos inclui a memória deles: vira medida faltando (inconclusivo)
    if (bf16.get("working_set_antes_gb") or 0) > vmlib.WS_BASE_MAX_GB:
        ev.pico_cgroup_bf16_gb = None
    if (q4.get("working_set_antes_gb") or 0) > vmlib.WS_BASE_MAX_GB:
        ev.pico_cgroup_4bit_gb = None
    ev.bf16_estado = _estado_precisao(bf16, ev.conta_no_cgroup)
    ev.q4_estado = _estado_precisao(q4, ev.conta_no_cgroup)
    if FUNCIONA in (ev.bf16_estado, ev.q4_estado):
        ev.lumi_estado = FUNCIONA
    elif ev.bf16_estado == ev.q4_estado == NAO_FUNCIONA:
        ev.lumi_estado = NAO_FUNCIONA

    kern = d.get("04_kernels") or {}
    ev.kernels = kern.get("resultado") if _ok(kern) else None
    return ev

def cabe(pico_gb: float | None, pico_cgroup_gb: float | None, margem_gb: float, ev: Evidencias) -> bool | None:
    """O treino cabe na memória que a VM deixa usar? None = falta a medida para responder."""
    if pico_gb is None:
        return None
    if ev.conta_no_cgroup is False:
        if ev.memory_max_gb is None:
            return True  # sem limite no cgroup
        if pico_cgroup_gb is None:
            return None
        return pico_cgroup_gb + FOLGA_RAM_TREINO_GB <= VIGIA_PCT * ev.memory_max_gb
    if ev.gb_utilizaveis is None:
        return None
    if pico_gb + margem_gb > ev.gb_utilizaveis:
        return False
    if pico_cgroup_gb is None or ev.memory_max_gb is None:
        return None
    return pico_cgroup_gb + margem_gb <= VIGIA_PCT * ev.memory_max_gb  # GPU + RAM do processo até o vigia

def _falta_medida(precisao: str) -> str:
    return (f"Refazer 03_lumi ({precisao}): gerou texto, mas falta a medida de pico (na GPU, no cgroup ou "
            "a memória utilizável do 02), ou ela foi medida com outros processos no servidor, para saber se o treino "
            "cabe. Feche os notebooks e apague o .done_03_lumi.")

def decidir_veredito(ev: Evidencias) -> tuple[str, list[str]]:
    """QLoRA, LoRA bf16 ou treinar fora, só pela memória e pelo que roda. Falta de evidência
    (etapa ausente, falha passageira) dá INCONCLUSIVO com as etapas a refazer, nunca "fora"."""
    if ev.torch_estado == NAO_FUNCIONA:
        return FORA, ["Nenhum build do PyTorch (cu130, cu129, cu128) passou no teste de aceite na GB10 (01_torch)."]
    if ev.torch_estado == DESCONHECIDO:
        return INCONCLUSIVO, ["Refazer 01_torch: o teste do PyTorch não concluiu (ausente, pulado, o pip não instalou "
                              "ou falha passageira, como GPU ocupada ou timeout)."]
    refazer = []
    if ev.conta_no_cgroup is None:  # sem o 02, um bf16 "pulado" é só cautela
        refazer.append("02_mem (sem resposta se a memória da GPU conta no cgroup)")
    if ev.lumi_estado == DESCONHECIDO:
        refazer.append("03_lumi (o Lumi não gerou texto e a falha não é conclusiva: ausente, pip, rede ou tempo)")
    if refazer:
        return INCONCLUSIVO, [f"Refazer {item}." for item in refazer]
    if ev.lumi_estado == NAO_FUNCIONA:
        return FORA, ["O Lumi não gerou texto nem em bf16 nem em 4-bit, com falha conclusiva registrada (03_lumi)."]

    cabe_bf16 = cabe(ev.pico_bf16_gb, ev.pico_cgroup_bf16_gb, MARGEM_TREINO_LORA_BF16_GB, ev)
    if ev.bf16_estado == FUNCIONA and cabe_bf16 is None:
        return INCONCLUSIVO, [_falta_medida("bf16")]
    if ev.bf16_estado == FUNCIONA and cabe_bf16:
        return LORA_BF16, [f"O Lumi roda em bf16 com pico de {_fmt(ev.pico_bf16_gb)} GB na GPU.",
                           "LoRA bf16 evita a perda da quantização e a desquantização a cada passo."]
    if ev.bf16_estado == DESCONHECIDO:
        return INCONCLUSIVO, ["Refazer 03_lumi (bf16): o bf16 não foi testado de forma conclusiva "
                              "(pulado sem o 02 conclusivo, ou falha passageira). Apague o .done_03_lumi."]
    cabe_4bit = cabe(ev.pico_4bit_gb, ev.pico_cgroup_4bit_gb, MARGEM_TREINO_QLORA_GB, ev)
    if ev.q4_estado == FUNCIONA and cabe_4bit is None:
        return INCONCLUSIVO, [_falta_medida("4-bit")]
    if ev.q4_estado == FUNCIONA and cabe_4bit:
        motivo_bf16 = ("o bf16 roda, mas não deixa folga para treinar" if ev.bf16_ok else
                       "o bf16 foi pulado porque a estimativa não cabe na memória" if ev.bf16_status == "pulado" else
                       "o bf16 falhou")
        return QLORA, [f"O Lumi roda em 4-bit com pico de {_fmt(ev.pico_4bit_gb)} GB e {motivo_bf16}.",
                       f"Memória utilizável: {_fmt(ev.gb_utilizaveis)} GB; QLoRA cabe com "
                       f"{_fmt(MARGEM_TREINO_QLORA_GB)} GB de margem."]
    if ev.q4_estado == DESCONHECIDO:
        return INCONCLUSIVO, ["Refazer 03_lumi (4-bit): o bf16 não deixa folga para treinar e o 4-bit não foi "
                              "testado de forma conclusiva (falha passageira). Apague o .done_03_lumi."]
    return FORA, ["Nenhuma precisão deixa margem de memória para treinar dentro do limite do contêiner."]

def ajustar_por_velocidade(veredito: str, motivos: list[str], ev: Evidencias) -> tuple[str, list[str]]:
    """Ajusta o veredito pela velocidade (kernels Mamba e tokens/s).

    Decisão do time, ainda em aberto: sem os kernels mamba-ssm/causal-conv1d o Lumi roda
    no caminho em PyTorch puro, que pode ser várias vezes mais lento. Até onde ainda vale
    treinar na VM? Hoje esta função não muda o veredito.
    """
    # TODO(time): regra de velocidade. Ex.: fallback + tokens/s abaixo de um piso → FORA.
    return veredito, motivos

def _linha(pergunta: str, status: str, evidencia: str) -> dict[str, str]:
    return {"pergunta": pergunta, "status": status, "evidencia": evidencia.replace("|", "/").replace("\n", " ")}

def _motivo_ausente(bloco: dict[str, Any] | None, etapa: str) -> str:
    if bloco is None:
        return f"Etapa {etapa} não rodou"
    erros = bloco.get("erros") or []
    return f"{etapa} terminou com status `{bloco.get('status')}`" + (f": {erros[0]}" if erros else "")

def _semaforo_memoria(mem: dict[str, Any] | None) -> dict[str, str]:
    titulo = "Memória da GPU conta no cgroup?"
    if not _ok(mem):
        return _linha(titulo, VERMELHO, _motivo_ausente(mem, "02_mem"))
    alocados = max((p.get("gb_alocados") or 0 for p in mem.get("curva") or []), default=0)
    if mem.get("conta_no_cgroup") is False:
        return _linha(titulo, VERDE, f"Não conta: ≥ {_fmt(mem.get('gb_utilizaveis'))} GB alocados na GPU "
                                     f"(parou por `{mem.get('motivo_parada')}`)")
    if mem.get("conta_no_cgroup") is True:
        cor = AMARELO if (mem.get("gb_utilizaveis") or 0) >= 6 else VERMELHO
        return _linha(titulo, cor, f"Conta: ~{_fmt(mem.get('gb_utilizaveis'))} GB utilizáveis de "
                                   f"{_fmt(mem.get('memory_max_gb'))} GB do cgroup (estimado; {_fmt(alocados)} GB "
                                   f"alocados no teste, inclinação {_fmt(mem.get('inclinacao'), 2)})")
    erros = mem.get("erros") or []
    return _linha(titulo, AMARELO, f"Inconclusivo (parou por `{mem.get('motivo_parada')}`, {_fmt(alocados)} GB "
                                   f"alocados): " + (erros[0] if erros else "poucos pontos na curva"))

def _semaforo_torch(torch: dict[str, Any] | None, ev: Evidencias) -> dict[str, str]:
    if ev.torch_ok:
        mm = torch.get("matmul_bf16") or {}
        avisos = mm.get("avisos") or []
        return _linha("PyTorch + GB10", AMARELO if avisos else VERDE,
                      f"`{torch.get('indice_usado')}`, torch {torch.get('torch_versao')}, "
                      f"sm_{str(torch.get('capability', '?')).replace('.', '')}, matmul bf16 {_fmt(mm.get('tflops'))} "
                      f"TFLOPS" + (f", {len(avisos)} aviso(s)" if avisos else ""))
    if ev.torch_estado == DESCONHECIDO and torch and torch.get("status") == "falhou":
        return _linha("PyTorch + GB10", AMARELO, "Inconclusivo, rode de novo: " + _motivo_ausente(torch, "01_torch"))
    return _linha("PyTorch + GB10", VERMELHO, _motivo_ausente(torch, "01_torch"))

def _semaforo_precisao(lumi: dict[str, Any] | None, chave: str, titulo: str) -> dict[str, str]:
    bloco = (lumi or {}).get(chave)
    if bloco is None:
        return _linha(titulo, VERMELHO, _motivo_ausente(lumi, "03_lumi"))
    if bloco.get("status") == "ok":
        antes = (f", {_fmt(bloco['working_set_antes_gb'])} GB antes da carga"
                 if bloco.get("working_set_antes_gb") is not None else "")
        return _linha(titulo, VERDE, f"{_fmt(bloco.get('tokens_por_s'))} tokens/s, pico {_fmt(bloco.get('pico_cuda_gb'))} "
                                     f"GB na GPU ({_fmt(bloco.get('pico_cgroup_gb'))} GB no cgroup{antes}), "
                                     f"carga {_fmt(bloco.get('tempo_carga_s'), 0)} s"
                                     + (f"; GB10 em {bloco['gpu_util_antes_pct']}% de uso por outros: tokens/s pode "
                                        "estar baixo" if (bloco.get("gpu_util_antes_pct") or 0) > 10 else ""))
    if bloco.get("status") == "pulado":
        return _linha(titulo, AMARELO, f"Pulado: {bloco.get('motivo')}")
    if bloco.get("conclusivo") is False:
        return _linha(titulo, AMARELO, f"Falhou por causa passageira, rode de novo: {bloco.get('motivo')}")
    return _linha(titulo, VERMELHO, f"Falhou: {bloco.get('motivo')}")

def _semaforo_kernels(kern: dict[str, Any] | None, ev: Evidencias) -> dict[str, str]:
    if not _ok(kern):
        return _linha("Kernels Mamba", VERMELHO, _motivo_ausente(kern, "04_kernels"))
    if kern.get("resultado") not in ("wheel", "compilado", "ja_instalado", "fallback"):  # parcial sem resposta: nada concluiu
        erros = kern.get("erros") or []
        return _linha("Kernels Mamba", AMARELO, "Inconclusivo, rode de novo: " + (erros[0] if erros else "o 04 não concluiu"))
    vel = kern.get("velocidade") or {}
    refazer = (" Sem medida de velocidade, mas o Lumi gera no 03: apague o .done_04_kernels e rode de novo."
               if FUNCIONA in (ev.bf16_estado, ev.q4_estado) else "")
    if kern.get("resultado") in ("wheel", "compilado", "ja_instalado"):
        # verde só com ganho medido e o caminho rápido confirmado no modelo carregado
        cor = VERDE if vel.get("ganho_x") is not None and vel.get("caminho_rapido_mamba") is True else AMARELO
        return _linha("Kernels Mamba", cor,
                      f"{kern.get('resultado')}: {_fmt(vel.get('sem_kernel_tps'))} → {_fmt(vel.get('com_kernel_tps'))} "
                      f"tokens/s ({_fmt(vel.get('ganho_x'), 2)}×, bench {vel.get('precisao', '?')}, caminho rápido "
                      f"{vel.get('caminho_rapido_mamba')})" + (refazer if vel.get("com_kernel_tps") is None else ""))
    falhas = "; ".join(f"{t.get('nome')}: {t.get('motivo') or t.get('erro_resumo') or 'falhou'}"
                       for t in kern.get("tentativas", []))
    medida = (f": {_fmt(vel['sem_kernel_tps'])} tokens/s (bench {vel.get('precisao', '?')})"
              if vel.get("sem_kernel_tps") is not None else "")
    return _linha("Kernels Mamba", AMARELO, f"Fallback em PyTorch puro{medida} ({falhas})"
                  + (refazer if vel.get("sem_kernel_tps") is None else ""))

def semaforo(d: dict[str, dict[str, Any] | None], ev: Evidencias) -> list[dict[str, str]]:
    lumi = d.get("03_lumi")
    return [_semaforo_memoria(d.get("02_mem")), _semaforo_torch(d.get("01_torch"), ev),
            _semaforo_precisao(lumi, "bf16", "Lumi bf16 gera texto"),
            _semaforo_precisao(lumi, "4bit", "Lumi 4-bit gera texto"), _semaforo_kernels(d.get("04_kernels"), ev)]

def desenhar_curva(mem: dict[str, Any] | None, destino: Path) -> str | None:
    """Gera mem_curve.png; devolve None ou o motivo de não haver gráfico. Nunca levanta:
    um gráfico quebrado não pode impedir o relatório."""
    if not mem or not mem.get("curva"):
        return "sem curva de memória (02_mem não rodou ou não registrou pontos)"
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return "matplotlib não instalado"
    try:
        _plotar(plt, mem, destino)
    except Exception as exc:  # noqa: BLE001
        log.warning("gráfico não gerado: %s", exc)
        return f"erro ao desenhar ({type(exc).__name__}: {exc})"
    return None

def _plotar(plt: Any, mem: dict[str, Any], destino: Path) -> None:
    curva = sorted(mem["curva"], key=lambda p: p["gb_alocados"])
    campo = "working_set_gb" if all(p.get("working_set_gb") is not None for p in curva) else "memory_current_gb"
    if curva[0]["gb_alocados"] > 0:  # sem o ponto 0, começa no uso inicial
        curva = [{"gb_alocados": 0.0, campo: mem.get("working_set_inicial_gb") or 0.0}] + curva
    xs, ys = [p["gb_alocados"] for p in curva], [p[campo] for p in curva]
    inicial, maximo, pct = ys[0], mem.get("memory_max_gb"), mem.get("limite_pct") or 0.8
    teto_x = max(xs) * 1.05 + 0.5
    teto_y = max(max(ys), maximo or 0, inicial + 1) * 1.15
    tinta, tinta2 = "#191919", "#666666"
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)

    def referencia(x1: float, y0: float, y1: float, rotulo: str) -> None:
        ax.plot([0, x1], [y0, y1], linestyle=(0, (6, 4)), linewidth=1.5, color=tinta2, zorder=1)
        ax.annotate(rotulo, xy=(x1, y1), xytext=(4, 0), textcoords="offset points", va="center", ha="left",
                    fontsize=8, color=tinta2, annotation_clip=False)

    if maximo:
        referencia(teto_x, maximo, maximo, f"memory.max {_fmt(maximo)} GB")
        referencia(teto_x, maximo * pct, maximo * pct, f"parada {int(pct * 100)}% {_fmt(maximo * pct)} GB")
    # "se a GPU contasse": inclinação 1 desde o uso inicial; se bate no topo, o nome vai na ponta
    fim_y = min(inicial + teto_x, teto_y * 0.95)
    if fim_y < inicial + teto_x:
        referencia(fim_y - inicial, inicial, fim_y, "se a GPU contasse")
    else:
        ax.plot([0, teto_x], [inicial, fim_y], linestyle=(0, (6, 4)), linewidth=1.5, color=tinta2, zorder=1)
        ax.annotate("se a GPU contasse", xy=(0.3 * teto_x, inicial + 0.3 * teto_x), xytext=(-6, 6),
                    textcoords="offset points", va="bottom", ha="right", fontsize=8, color=tinta2)
    ax.plot(xs, ys, color="#257de0", linewidth=2, marker="o" if len(xs) <= 20 else None, markersize=5, zorder=3,
            markeredgecolor="#ffffff", markeredgewidth=1.5)
    ax.annotate(f"{_fmt(ys[-1])} GB", xy=(xs[-1], ys[-1]), xytext=(0, 8), textcoords="offset points",
                ha="center", fontsize=8, color=tinta)
    titulo = {True: "A memória da GPU conta no cgroup", False: "A memória da GPU não conta no cgroup",
              None: "Teste de memória inconclusivo"}[mem.get("conta_no_cgroup")]
    ax.set_title(titulo, loc="left", fontsize=11, color=tinta, fontweight="bold")
    ax.set_xlabel("GB alocados na GPU (torch)", fontsize=9, color=tinta2)
    ax.set_ylabel("cgroup sem cache de arquivos (GB)" if campo == "working_set_gb" else "memory.current do cgroup (GB)",
                  fontsize=9, color=tinta2)
    ax.set_xlim(0, teto_x)
    ax.set_ylim(0, teto_y)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for lado in ("top", "right", "left", "bottom"):
        ax.spines[lado].set_visible(lado in ("left", "bottom")); ax.spines[lado].set_color("#cccccc")  # noqa: E702
    ax.tick_params(colors=tinta2, labelsize=8)
    fig.tight_layout()
    fig.subplots_adjust(right=0.80)
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, facecolor="#ffffff")
    plt.close(fig)

def _secao_modulos(d: dict[str, dict[str, Any] | None]) -> list[str]:
    arq = (d.get("03_lumi") or {}).get("arquitetura") or {}
    alvos = arq.get("target_modules") or {}
    if not alvos:
        return ["Sem dados (03_lumi não rodou)."]
    md = [f"- **{g}:** {', '.join(f'`{m}`' for m in alvos[g])}" for g in ("atencao", "mamba", "mlp", "outros")
          if alvos.get(g)]
    tipos = ", ".join(f"{k} {v}" for k, v in (arq.get("tipos_camada") or {}).items() if v)
    quando = "com os kernels já instalados de uma rodada anterior" if arq.get("kernels_mamba_instalados") else "antes do 04"
    md += ["", f"`{arq.get('model_type', '?')}`, {_fmt(arq.get('num_parametros_b'), 2)} B parâmetros; camadas: {tipos}. "
               f"O 03 gerou {quando}."]
    vel = (d.get("04_kernels") or {}).get("velocidade") or {}
    if vel.get("caminho_rapido_mamba") is not None:
        md.append(f"Com os kernels do 04: caminho rápido {vel['caminho_rapido_mamba']}.")
    return md

def _secao_exemplos(lumi: dict[str, Any]) -> list[str]:
    for chave in ("bf16", "4bit"):
        exemplos = (lumi.get(chave) or {}).get("exemplos") or []
        if exemplos:
            md = [f"Precisão: {chave}, greedy, thinking desligado.", ""]
            for i, ex in enumerate(exemplos, 1):
                md += [f"{i}. **{ex.get('pergunta')}**", f"   {(ex.get('resposta') or '').strip()}"]
            return md
    return ["Nenhuma geração registrada."]

def coletar_problemas(d: dict[str, dict[str, Any] | None]) -> list[str]:
    problemas: list[str] = []
    for etapa in ETAPAS:
        bloco = d.get(etapa) or {}
        problemas += [f"`{etapa}`: {erro}" for erro in bloco.get("erros") or []]
        for t in bloco.get("tentativas") or []:
            if t.get("ok") is False or t.get("teste_ok") is False or t.get("pulado"):
                motivo = t.get("motivo") or t.get("erro_resumo") or t.get("erro") or "falhou"
                problemas.append(f"`{etapa}` tentativa `{t.get('nome') or t.get('indice')}`: {motivo}")
    return problemas

def montar(d: dict[str, dict[str, Any] | None], motivo_sem_grafico: str | None) -> tuple[str, dict[str, Any]]:
    ev = extrair_evidencias(d)
    veredito, motivos = ajustar_por_velocidade(*decidir_veredito(ev), ev)
    linhas = semaforo(d, ev)
    fixture = any((j or {}).get("fixture") for j in d.values())
    data = dt.date.today().isoformat()

    md = [f"# VM CEIA: relatório de validação ({data})", ""]
    if fixture:
        md += ["> ⚠️ **GERADO A PARTIR DE FIXTURES. NÃO SÃO RESULTADOS DA VM.**", ""]
    if ev.faltando:
        md += [f"> Etapas sem JSON: {', '.join(f'`{e}`' for e in ev.faltando)}.", ""]
    md += ["## Veredito", "", f"**{veredito}**", ""] + [f"- {m}" for m in motivos[:3]]
    if veredito == QLORA and ev.kernels in ("wheel", "compilado", "ja_instalado"):
        md.append("- Ressalva: os kernels Mamba foram verificados com tensores soltos e medidos na geração, não no "
                  "treino em 4-bit. No QLoRA o `out_proj` fica empacotado pelo bitsandbytes e o caminho rápido "
                  "(`mamba_split_conv1d_scan_combined`) recebe o peso direto: valide no primeiro treino curto ou "
                  "deixe o `out_proj` fora da quantização (`llm_int8_skip_modules`).")
    md += ["", "## Semáforo", "", "| Pergunta | Status | Evidência |", "| --- | --- | --- |"]
    md += [f"| {l['pergunta']} | {l['status']} | {l['evidencia']} |" for l in linhas]
    md += ["", "## Curva de memória", "",
           "![](mem_curve.png)" if motivo_sem_grafico is None else f"Sem gráfico: {motivo_sem_grafico}."]
    md += ["", "## Módulos para o LoRA", ""] + _secao_modulos(d)
    md += ["", "## Exemplos de geração", ""] + _secao_exemplos(d.get("03_lumi") or {})
    problemas = coletar_problemas(d)
    md += ["", "## Problemas e próximos passos", ""]
    md += [f"- {p}" for p in problemas] if problemas else ["- Nenhum erro registrado pelas etapas."]
    md.append("- Próximo: refazer as etapas indicadas no veredito (apague o `.done_<etapa>` delas e rode `run_all.sh`)."
              if veredito == INCONCLUSIVO else
              "- Próximo: Etapa E do MVP 1.5 (aceitar o ADR-0002 com este veredito e atualizar `docs/04-treino.md`).")
    resumo = {"data": data, "fixture": fixture, "veredito": veredito, "motivos": motivos, "semaforo": linhas,
              "etapas": {e: (d[e] or {}).get("status") if d.get(e) else None for e in ETAPAS},
              "evidencias": ev.__dict__, "grafico": motivo_sem_grafico is None}
    return "\n".join(md) + "\n", resumo

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", type=Path, default=vmlib.REPORTS_DIR, help="pasta com os JSONs das etapas")
    ap.add_argument("--saida", type=Path, default=None, help="pasta de saída (padrão: a de entrada)")
    ap.add_argument("--dry-run", action="store_true", help="mostra o que leria e gravaria, sem gravar")
    args = ap.parse_args(argv)
    saida = args.saida or args.entrada
    dados = carregar(args.entrada)
    if args.dry_run:
        for etapa, bloco in dados.items():
            log.info("%-11s %s", etapa, "ausente" if bloco is None else f"status={bloco.get('status')}")
        log.info("gravaria %s/relatorio.md, relatorio.json e mem_curve.png", saida)
        return 0
    saida.mkdir(parents=True, exist_ok=True)
    motivo = desenhar_curva(dados.get("02_mem"), saida / "mem_curve.png")
    md, resumo = montar(dados, motivo)
    (saida / "relatorio.md").write_text(md)
    (saida / "relatorio.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2) + "\n")
    log.info("veredito: %s | relatório em %s", resumo["veredito"], saida / "relatorio.md")
    return 0

if __name__ == "__main__":
    sys.exit(main())
