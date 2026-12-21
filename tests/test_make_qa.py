"""Testes da geração de pares sem GPU: seleção do piloto, prompt, leitura do JSON e filtros (MVP 4, Etapa C)."""

import collections
import copy
import json
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")
from src.data import make_qa as mq

CFG = yaml.safe_load(
    (Path(__file__).parents[1] / "configs/qa.yaml").read_text(encoding="utf-8")
)
F = CFG["filtros"]
CHUNK = {
    "id": "aneel:3673#0",
    "doc_id": "aneel:3673",
    "fonte": "aneel",
    "formato": "json",
    "titulo": "Despacho nº 3673, 21/09/2026",
    "secao": None,
    "texto": "As tarifas do Plano Pré-Pago têm vigência de 1º de outubro de 2026 a 30 de junho de 2027, "
    "na área da Energisa Paraíba (EPB). TUSD de R$ 460,32/MWh.",
}
BOM = {
    "pergunta": "Segundo o Despacho nº 3.673/2026 da ANEEL, qual a TUSD do Plano Pré-Pago da EPB?",
    "resposta": "R$ 460,32/MWh",
    "evidencia": "TUSD de R$ 460,32/MWh.",
}


def _par(**mudar):
    return {**BOM, **mudar}


def test_par_bom_passa():
    assert mq.motivo_rejeicao(BOM, CHUNK, F) is None


@pytest.mark.parametrize(
    ("mudar", "motivo"),
    [
        ({"resposta": ""}, "campo_vazio"),
        ({"resposta": "a " * 25}, "resposta_longa"),
        (
            {
                "pergunta": "Qual a TUSD do Plano Pré-Pago neste documento, Despacho 3673?"
            },
            "pergunta_depende_do_trecho",
        ),
        (
            {"pergunta": "Qual a TUSD do Plano Pré-Pago da EPB?"},
            "pergunta_sem_documento",
        ),
        ({"resposta": "R$ 512,90/MWh"}, "resposta_fora_do_trecho"),
        (
            {"evidencia": "A tarifa foi reajustada em 12% pela distribuidora."},
            "evidencia_fora_do_trecho",
        ),
        (
            {"pergunta": "O Despacho 3673 fixa a TUSD de R$ 460,32/MWh?"},
            "resposta_repete_pergunta",
        ),
    ],
)
def test_cada_filtro_rejeita_com_seu_motivo(mudar, motivo):
    assert mq.motivo_rejeicao(_par(**mudar), CHUNK, F) == motivo


def test_id_do_documento_casa_com_milhar_e_versao():
    assert mq.contem_sequencia(
        mq.id_do_documento("Despacho nº 3673, 21/09/2026"),
        mq.tokens("Despacho 3.673/2026"),
    )
    assert mq.contem_sequencia(
        mq.id_do_documento("ND 5.1 – Fornecimento"), mq.tokens("Segundo a ND 5.1, qual")
    )
    assert not mq.contem_sequencia(
        mq.id_do_documento("ND 5.1 – Fornecimento"), mq.tokens("Segundo a ND 5.12")
    )


@pytest.mark.parametrize(
    "titulo",
    ["AD_ES 3003b –", "TD_AT 9A – Alicate volt-amperímetro digital – Categoria IV"],
)
def test_codigo_com_letra_casa_com_o_prefixo(titulo):
    # o tokenizador mantém "3003b" inteiro; o ID precisa levar a letra junto
    ref = mq.referencia(titulo, CFG["referencia"])
    assert mq.contem_sequencia(
        mq.id_do_documento(titulo),
        mq.tokens(mq.prefixar("qual é o prazo?", ref, "Segundo")),
    )


def test_ler_pares_tolera_cerca_e_rejeita_lixo():
    assert mq.ler_pares('```json\n[{"pergunta": "a", "resposta": "b"}, 3]\n```') == [
        {"pergunta": "a", "resposta": "b"}
    ]
    assert mq.ler_pares("[]") == []
    assert (
        mq.ler_pares("não sei") is None and mq.ler_pares('[{"pergunta": "a",') is None
    )


def test_filtrar_conta_motivos_duplicadas_e_json_invalido():
    brutos = [
        {
            "chunk_id": CHUNK["id"],
            "gerador": "lumi",
            "saida": json.dumps([BOM, BOM, _par(resposta="")]),
        },
        {"chunk_id": CHUNK["id"], "gerador": "lumi", "saida": "desculpe"},
    ]
    aprovados, st = mq.filtrar(brutos, {CHUNK["id"]: CHUNK}, CFG)
    assert (
        len(aprovados) == 1
        and aprovados[0]["doc_id"] == "aneel:3673"
        and aprovados[0]["resposta"] == "R$ 460,32/MWh"
    )
    assert st["json_invalido"] == 1 and st["pares_brutos"] == 3
    assert st["rejeitados_por_motivo"] == {"duplicada": 1, "campo_vazio": 1}


def test_prompt_preenche_campos_e_mantem_chaves_do_json():
    user = mq.mensagens(CHUNK, CFG)[1]["content"]
    assert (
        "Documento: Despacho nº 3673, 21/09/2026" in user
        and "Seção: —" in user
        and CHUNK["texto"] in user
        and 'Comece toda pergunta com "Segundo o Despacho nº 3673/2026, "' in user
    )
    assert (
        '[{"pergunta": "...", "resposta": "...", "evidencia": "..."}]' in user
        and "até 3 perguntas" in user
    )


def test_piloto_estratificado_um_por_documento_e_sem_assinatura():
    chunks = []
    for g, (fonte, fmt) in enumerate(
        [("aneel", "json"), ("aneel", "pdf"), ("aneel", "docx"), ("cemig", "md")]
    ):
        for d in range(30):
            for k in range(2):
                texto = (
                    "Texto útil. " * 50
                    if d % 5
                    else "Documento assinado eletronicamente por Fulano. " * 20
                )
                chunks.append(
                    {
                        "id": f"{g}:{d}#{k}",
                        "doc_id": f"{g}:{d}",
                        "fonte": fonte,
                        "formato": fmt,
                        "texto": texto,
                        "n_chars": len(texto),
                    }
                )
    cfg = copy.deepcopy(CFG)
    sel = mq.selecionar_piloto(chunks, cfg)
    assert len(sel) == 50 and len({c["doc_id"] for c in sel}) == 50
    assert not any("assinado" in c["texto"] for c in sel)
    assert sel == mq.selecionar_piloto(chunks, cfg)  # seed fixa


@pytest.mark.parametrize(
    ("titulo", "ref"),
    [
        ("Despacho nº 3673, 21/09/2026 · Voto", "o Despacho nº 3673/2026"),
        ("Portaria SNTEP nº 3235, 21/09/2026", "a Portaria SNTEP nº 3235/2026"),
        ("_ ND.5.2 – Fornecimento de energia elétrica", "a ND.5.2"),
        ("AD_ES 41 –", "o documento AD_ES 41"),
        (
            "Manual do usuário – Sistema APR Web",
            "o Manual do usuário – Sistema APR Web",
        ),
        ("", "o documento"),
    ],
)
def test_referencia_do_documento(titulo, ref):
    assert mq.referencia(titulo, CFG["referencia"]) == ref


def test_prefixar_poe_documento_e_preserva_sigla():
    assert (
        mq.prefixar("Qual é o prazo?", "a ND 2.1", "Segundo")
        == "Segundo a ND 2.1, qual é o prazo?"
    )
    assert mq.prefixar("ANEEL fixou o quê?", "a ND 2.1", "Segundo").endswith(
        ", ANEEL fixou o quê?"
    )


def test_filtrar_prefixa_pergunta_sem_documento():
    sem_doc = _par(pergunta="Qual a TUSD do Plano Pré-Pago da EPB?")
    brutos = [
        {"chunk_id": CHUNK["id"], "gerador": "qwen3-8b", "saida": json.dumps([sem_doc])}
    ]
    aprovados, st = mq.filtrar(brutos, {CHUNK["id"]: CHUNK}, CFG)
    assert st["prefixadas"] == 1 and len(aprovados) == 1
    assert (
        aprovados[0]["pergunta"]
        == "Segundo o Despacho nº 3673/2026, qual a TUSD do Plano Pré-Pago da EPB?"
    )
    sem_prefixo = copy.deepcopy(CFG)
    sem_prefixo["filtros"]["prefixar_sem_documento"] = False
    _, st2 = mq.filtrar(brutos, {CHUNK["id"]: CHUNK}, sem_prefixo)
    assert st2["rejeitados_por_motivo"] == {"pergunta_sem_documento": 1}


def test_documento_sem_numero_casa_pelo_nome():
    titulo = "Manual do usuário – Sistema APR Web"
    assert mq.contem_sequencia(
        mq.id_do_documento(titulo),
        mq.tokens("Segundo o Manual do usuário – Sistema APR Web, quem aprova a APR?"),
    )


def test_filtrar_recupera_objetos_de_lista_quebrada():
    quebrada = (
        json.dumps(BOM, ensure_ascii=False) + "  \n[" + '{"pergunta": "sem fecho"'
    )
    brutos = [{"chunk_id": CHUNK["id"], "gerador": "lumi", "saida": "[" + quebrada}]
    assert mq.ler_pares(brutos[0]["saida"]) is None
    aprovados, st = mq.filtrar(brutos, {CHUNK["id"]: CHUNK}, CFG)
    assert (
        st["json_recuperado"] == 1 and st["json_invalido"] == 0 and len(aprovados) == 1
    )


# ---------- rodada 2 do piloto (C.2) ----------


@pytest.mark.parametrize(
    "pergunta,bruta,limpa",
    [
        (
            "qual é o número do processo?",
            "Processo nº 48500.027285/2026-69",
            "48500.027285/2026-69",
        ),
        ("qual é a TUSD?", "Resposta: R$ 460,32/MWh", "R$ 460,32/MWh"),
        ("qual é o número do despacho?", "Despacho nº. 3.673", "3.673"),
        ("qual o número do ofício?", "o Ofício n° 12/2026", "12/2026"),
        # a pergunta pede o ato, não o número: o nome do ato é parte da resposta
        (
            "qual ato fixa o prazo?",
            "Resolução Normativa nº 1.000/2021",
            "Resolução Normativa nº 1.000/2021",
        ),
        (
            "qual é o rito?",
            "Processo administrativo sancionador",
            "Processo administrativo sancionador",
        ),
        ("qual é o prazo?", "10 (dez) dias", "10 (dez) dias"),
    ],
)
def test_limpar_resposta_tira_rotulo_so_quando_a_pergunta_pede_o_numero(
    pergunta, bruta, limpa
):
    assert mq.limpar_resposta(bruta, pergunta, CFG["limpeza"]) == limpa


def test_resposta_precisa_ser_copia_literal_do_trecho():
    # todos os tokens estão no trecho, mas não em sequência: era aprovada pelo recall, agora não
    par = _par(resposta="460,32 TUSD", evidencia="TUSD de R$ 460,32/MWh.")
    assert mq.motivo_rejeicao(par, CHUNK, F) == "resposta_nao_literal"
    assert mq.motivo_rejeicao(_par(resposta="460,32/MWh"), CHUNK, F) is None


def test_resposta_cortada_com_reticencias_e_rejeitada():
    par = _par(resposta="1º de outubro de 2026 a ...")
    assert mq.motivo_rejeicao(par, CHUNK, F) == "resposta_cortada"


def test_filtrar_limpa_a_resposta_antes_dos_filtros():
    texto = CHUNK["texto"] + " Processo nº 48500.027285/2026-69."
    chunk = {**CHUNK, "texto": texto}
    par = {
        "pergunta": "Segundo o Despacho nº 3673/2026, qual é o número do processo?",
        "resposta": "Processo nº 48500.027285/2026-69",
        "evidencia": "Processo nº 48500.027285/2026-69.",
    }
    bruto = {"chunk_id": chunk["id"], "gerador": "qwen3-8b", "saida": json.dumps([par])}
    aprovados, stats = mq.filtrar([bruto], {chunk["id"]: chunk}, CFG)
    assert [a["resposta"] for a in aprovados] == ["48500.027285/2026-69"]
    assert stats["respostas_limpas"] == 1


def test_prompt_v2_pede_copia_literal_e_condicao():
    user = mq.mensagens(CHUNK, CFG)[1]["content"]
    assert "copiad" in user and "condição" in user and "Processo nº" in user


def test_ida_e_volta_mantem_so_quem_o_gerador_responde_igual():
    pares = [
        {
            "id": "a",
            "chunk_id": CHUNK["id"],
            "pergunta": "P1?",
            "resposta": "R$ 460,32/MWh",
        },
        {
            "id": "b",
            "chunk_id": CHUNK["id"],
            "pergunta": "P2?",
            "resposta": "30 de junho de 2027",
        },
    ]
    respostas = {"P1?": "TUSD de R$ 460,32/MWh", "P2?": "1º de outubro de 2026"}
    vistas = []

    def responder(msgs, par):
        vistas.append(msgs[-1]["content"])
        return next(r for p, r in respostas.items() if p in msgs[-1]["content"])

    mantidos, stats = mq.conferir_pares(pares, {CHUNK["id"]: CHUNK}, CFG, responder)
    assert [m["id"] for m in mantidos] == ["a"]
    assert mantidos[0]["resposta_ida_volta"] == "TUSD de R$ 460,32/MWh"
    assert stats["conferidos"] == 2 and stats["mantidos"] == 1
    assert CHUNK["texto"] in vistas[0]  # o gerador responde lendo o trecho
    assert CFG["ida_volta"]["min_f1"] == 0.6


def test_ler_jsonl_tolera_ultima_linha_cortada(tmp_path, caplog):
    p = tmp_path / "parcial.jsonl"
    p.write_text('{"id": "a"}\n{"id": "b"}\n{"id": "c", "vol', encoding="utf-8")
    assert [r["id"] for r in mq.ler_jsonl(p)] == ["a", "b"]
    assert "cortada" in caplog.text
    p.write_text('{"id": "a"}\nlixo\n{"id": "c"}\n', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        list(
            mq.ler_jsonl(p)
        )  # linha ruim no meio não é queda no meio da escrita: é erro


def test_conferir_pares_segue_quando_um_par_falha():
    pares = [
        {
            "id": "a",
            "chunk_id": CHUNK["id"],
            "pergunta": "P1?",
            "resposta": "R$ 460,32/MWh",
        },
        {
            "id": "b",
            "chunk_id": CHUNK["id"],
            "pergunta": "P2?",
            "resposta": "30 de junho de 2027",
        },
    ]

    def responder(msgs, par):
        if par["id"] == "a":
            raise RuntimeError("CUDA out of memory")
        return "30 de junho de 2027"

    mantidos, stats = mq.conferir_pares(pares, {CHUNK["id"]: CHUNK}, CFG, responder)
    assert [m["id"] for m in mantidos] == ["b"] and stats["falhas"] == 1


def _chunks(n):
    return [
        {
            "id": f"d{i % 7}#{i}",
            "doc_id": f"d{i % 7}",
            "fonte": "aneel" if i % 2 else "cemig",
            "formato": "json",
            "n_chars": 400 + (i * 37) % 900,
            "texto": "x" * 400,
        }
        for i in range(n)
    ]


def test_selecionar_escala_e_ordenar_para_lote():
    cs = _chunks(40) + [{**_chunks(1)[0], "id": "curto", "n_chars": 10}]
    a = mq.selecionar_escala(cs, CFG)
    assert a == mq.selecionar_escala(cs, CFG)  # seed fixa
    assert {c["id"] for c in a} == {c["id"] for c in cs} - {"curto"}
    o = mq.ordenar_para_lote(a, 8)
    assert sorted(c["id"] for c in o) == sorted(c["id"] for c in a)
    for k in range(0, len(o), 8):  # mesma janela, ordenada por tamanho
        assert {c["id"] for c in o[k : k + 8]} == {c["id"] for c in a[k : k + 8]}
        assert [c["n_chars"] for c in o[k : k + 8]] == sorted(
            c["n_chars"] for c in o[k : k + 8]
        )


def test_dividir_por_documento_sem_vazamento():
    pares = [
        {
            "id": f"p{i}",
            "doc_id": f"{f}{i % 20}",
            "fonte": f,
            "pergunta": "?",
            "resposta": "r s",
            "chunk_id": "c",
        }
        for f in ("aneel", "cemig")
        for i in range(200)
    ]
    tr, va = mq.dividir_por_documento(pares, 0.1, 42)
    assert (tr, va) == mq.dividir_por_documento(pares, 0.1, 42)
    assert not {p["doc_id"] for p in tr} & {p["doc_id"] for p in va}
    assert len(tr) + len(va) == len(pares)
    for f in ("aneel", "cemig"):  # 10% dos 20 documentos de cada fonte
        assert len({p["doc_id"] for p in va if p["fonte"] == f}) == 2
    st = mq.stats_split(tr, va)
    assert st["docs_nos_dois"] == 0 and st["val"]["pares"] == len(va)


def test_separar_vistos_tira_pares_mas_mantem_documentos():
    treino = [
        {"id": f"{f}{i}", "doc_id": f"{f}d{i % 10}", "chunk_id": f"{f}c{i % 50}", "fonte": f}
        for f in ("aneel", "cemig")
        for i in range(200)
    ]
    resto, vistos = mq.separar_vistos(treino, 0.1, 42)
    assert (resto, vistos) == mq.separar_vistos(treino, 0.1, 42)
    assert len(vistos) == 40 and len(resto) == 360
    assert not {p["id"] for p in resto} & {p["id"] for p in vistos}
    assert collections.Counter(p["fonte"] for p in vistos) == {"aneel": 20, "cemig": 20}
    st = mq.stats_vistos(resto, vistos)
    assert st["doc_no_treino"] == 40 and st["treino_restante"] == 360
    assert mq.separar_vistos(treino, 0.1, 7)[1] != vistos  # a seed decide quem sai


def test_gerar_varios_refaz_um_por_um_quando_o_lote_falha(monkeypatch):
    import src.infer.predict as pr

    def lote_quebra(*a, **k):
        raise RuntimeError("CUDA out of memory")

    def um(model, tok, msgs, *a):
        if msgs == "ruim":
            raise RuntimeError("OOM de novo")
        return (msgs.upper(), 1, True)

    monkeypatch.setattr(pr, "gerar_lote", lote_quebra)
    monkeypatch.setattr(pr, "gerar", um)
    monkeypatch.setattr(mq, "_liberar_memoria", lambda: None)
    res = mq.gerar_varios(
        None, None, ["a", "ruim", "b"], 8, [0], "cpu", ["1", "2", "3"]
    )
    assert res == [("A", 1, True), None, ("B", 1, True)]
