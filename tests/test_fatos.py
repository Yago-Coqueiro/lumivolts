import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

from src.data import fatos as F
from src.data.servidor import Servidor

CFG = yaml.safe_load(Path("configs/fatos.yaml").read_text(encoding="utf-8"))
DOC = {"doc_id": "aneel:1", "fonte": "aneel", "prioridade": 1, "nome": "REN ANEEL nº 1.234/2020", "artigo": "a",
       "apelidos": ["Resolução Normativa nº 1.234/2020"], "assunto": "vistorias"}
TEXTO = "Art. 4º A distribuidora deve responder ao pedido de vistoria em até 10 (dez) dias úteis, contados do protocolo."


def _chunk(i, texto=TEXTO * 3, doc="aneel:1", fonte="aneel"):
    return {"id": f"{doc}#{i}", "doc_id": doc, "fonte": fonte, "ordem": i, "secao": f"Seção {i}", "texto": texto, "n_chars": len(texto)}


def _alvo(**extra):
    return {**F.alvo_do_trecho(_chunk(0), None, DOC, 5, CFG["alvos"]), **extra}


def _fato(resposta="10 (dez) dias úteis.", perguntas=None, evidencia="responder ao pedido de vistoria em até 10 (dez) dias úteis"):
    return {"tipo": "prazo", "evidencia": evidencia, "resposta": resposta,
            "perguntas": perguntas or ["Em quanto tempo a distribuidora responde ao pedido de vistoria na REN ANEEL nº 1.234/2020?",
                                       "Qual é o prazo de resposta a um pedido de vistoria?",
                                       "Na Resolução Normativa nº 1.234/2020, que prazo tem a distribuidora para a vistoria?"]}


def _bruto(fatos, id_="aneel:1#0", parou=True):
    return {"id": id_, "saida": json.dumps({"fatos": fatos}, ensure_ascii=False), "tokens": 10, "parou": parou}


# ---------- alvos ----------


def test_sumario_e_trecho_curto_ficam_de_fora():
    sumario = "\n".join(f"{i}. Seção {'.' * 40} {i}" for i in range(12))
    assert F.eh_sumario(sumario, 0.3) and not F.eh_sumario(TEXTO, 0.3)
    assert not F.elegivel(_chunk(0, sumario), CFG["alvos"]) and not F.elegivel(_chunk(0, "curto"), CFG["alvos"])
    assert F.elegivel(_chunk(0), CFG["alvos"])


def test_controle_de_revisao_fica_de_fora_mas_indice_tecnico_nao():
    assert not F.elegivel({**_chunk(0), "secao": "Anexo 3 – Controle de Revisão"}, CFG["alvos"])
    assert F.elegivel({**_chunk(0), "secao": "7.2.3.4 Índice de Proteção Mecânico"}, CFG["alvos"])


def test_alvo_do_trecho_leva_o_fim_do_anterior():
    anterior = _chunk(0, "inicio " + "palavra " * 200)
    alvo = F.alvo_do_trecho(_chunk(1), anterior, DOC, 5, CFG["alvos"])
    assert alvo["contexto"].startswith("palavra") and len(alvo["contexto"]) <= CFG["alvos"]["contexto_chars"]
    assert (alvo["nome"], alvo["modo"], alvo["n"]) == ("REN ANEEL nº 1.234/2020", "trecho", 1)
    assert [F.quantos(n, 280, 6) for n in (100, 560, 1500, 5000)] == [1, 2, 5, 6]


def test_visao_geral_lista_secoes_e_tabelas():
    chunks = [_chunk(0), _chunk(1, "TABELA 7 – ENCARGO DE ENERGIA\n" + TEXTO * 3)]
    alvo = F.alvo_geral(DOC, chunks, 6, CFG["alvos"])
    assert alvo["id"] == "aneel:1#geral" and "Seção 0" in alvo["contexto"]
    assert "TABELA 7 – ENCARGO DE ENERGIA" in alvo["contexto"] and TEXTO in alvo["texto"]


P1 = {"prioridades": [1], "max_fatos": 6, "gerais": True}


def test_montar_alvos_por_prioridade_e_sorteio():
    catalogo = {"aneel:1": DOC, "aneel:2": {**DOC, "doc_id": "aneel:2", "prioridade": 3},
                "cemig:1": {**DOC, "doc_id": "cemig:1", "fonte": "cemig"}}
    chunks = [_chunk(i, doc=d, fonte=d.split(":")[0]) for d in catalogo for i in range(3)]
    p1 = F.montar_alvos(chunks, catalogo, P1, CFG["alvos"], 42)
    assert {a["doc_id"] for a in p1} == {"aneel:1", "cemig:1"}
    assert sum(a["modo"] == "geral" for a in p1) == 2 and len(p1) == 8
    assert p1 == F.montar_alvos(chunks, catalogo, P1, CFG["alvos"], 42)  # seed fixa
    piloto = F.montar_alvos(chunks, catalogo, {"max_fatos": 5, "sorteio": {"aneel/1": 5, "aneel/3": 1}, "gerais": 2}, CFG["alvos"], 42)
    assert [a["doc_id"] for a in piloto] == ["aneel:1", "aneel:2", "aneel:1", "cemig:1"]  # um trecho por documento + 2 gerais
    dois = F.montar_alvos(chunks, catalogo, {"max_fatos": 2, "sorteio": {"aneel/1": 5}, "trechos_por_documento": 2, "gerais": 0}, CFG["alvos"], 42)
    assert [a["doc_id"] for a in dois] == ["aneel:1", "aneel:1"] and len({a["id"] for a in dois}) == 2
    densos = F.montar_alvos(chunks, catalogo, {**P1, "fonte": "aneel", "chars_por_fato": 100}, CFG["alvos"], 42)
    assert {a["doc_id"] for a in densos} == {"aneel:1"} and {a["n"] for a in densos if a["modo"] == "trecho"} == {3}


def test_recorte_por_tipo_e_secao():
    ren, nd = {**DOC, "tipo": "Resolução Normativa"}, {**DOC, "doc_id": "cemig:1", "fonte": "cemig", "tipo": "normas_tecnicas"}
    catalogo = {"aneel:1": ren, "cemig:1": nd, "aneel:2": {**DOC, "doc_id": "aneel:2", "tipo": "Portaria"}}
    chunks = [_chunk(i, doc=d, fonte=d.split(":")[0]) for d in catalogo for i in range(3)]
    chunks[4]["secao"], chunks[5]["secao"] = "3. DEFINIÇÕES", None
    alvos = F.montar_alvos(chunks, catalogo, {**P1, "tipos": {"Resolução Normativa": None, "normas_tecnicas": "defini[cç]"}}, CFG["alvos"], 42)
    assert sorted(a["id"] for a in alvos) == ["aneel:1#0", "aneel:1#1", "aneel:1#2", "aneel:1#geral", "cemig:1#1", "cemig:1#geral"]


def test_nucleo_da_config_escolhe_as_secoes_que_a_prova_cobra():
    secoes = CFG["conjuntos"]["nucleo"]["tipos"]["normas_tecnicas"]
    assert all(re.search(secoes, s, re.IGNORECASE) for s in ("1 INTRODUÇÃO", "2. Terminologia", "1.1 Objetivos e Escopo", "3 DEFINIÇÕES"))
    assert not any(re.search(secoes, s, re.IGNORECASE) for s in ("REFERÊNCIAS BIBLIOGRÁFICAS", "Tabela 4", "DESENHO 7 - POSTE"))
    assert CFG["conjuntos"]["val-nucleo"]["tipos"] == CFG["conjuntos"]["nucleo"]["tipos"]


def test_segunda_passada_da_p1_usa_os_mesmos_alvos_da_primeira():
    # os fatos já aprovados casam pelo id do alvo: se um parâmetro mudar, a segunda passada não vê o que a primeira fez
    cj = CFG["conjuntos"]
    for fonte in ("aneel", "cemig"):
        primeira, segunda = cj[f"p1-{fonte}"], cj[f"p1-{fonte}-lacunas"]
        assert {k: v for k, v in segunda.items() if k not in ("sufixo", "lacunas")} == primeira
        assert segunda["lacunas"] == [f"data/interim/fatos/p1-{fonte}/gemma.jsonl"] and segunda["sufixo"] == "+l"


def test_val_grandes_so_tem_documento_com_muitos_fatos(tmp_path):
    def grava(nome, linhas):
        (tmp_path / nome).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in linhas), encoding="utf-8")
        return str(tmp_path / nome)

    docs = [{**DOC, "ato": "aneel:1"}, {**DOC, "doc_id": "aneel:2", "ato": "aneel:2"}]
    fatos = grava("p1.jsonl", [{"doc_id": d} for d in ("aneel:1", "aneel:1", "aneel:2")])
    cfg = {**CFG, "chunks": grava("ch.jsonl", [_chunk(i, doc=d) for d in ("aneel:1", "aneel:2") for i in range(2)]), "catalogo": grava("cat.jsonl", docs),
           "conjuntos": {"g": {**CFG["conjuntos"]["val-grandes"], "cheios": {"minimo": 2, "fatos": [fatos]}}}}
    alvos = F.carregar_alvos(cfg, "g", tmp_path / "g")
    assert {a["doc_id"] for a in alvos} == {"aneel:1"} and all(a["id"].endswith("+g") for a in alvos)


def test_segunda_passada_leva_os_fatos_que_ja_existem_e_tem_ids_proprios(tmp_path):
    def grava(nome, linhas):
        (tmp_path / nome).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in linhas), encoding="utf-8")
        return str(tmp_path / nome)

    ja = {"alvo": "aneel:1#0", "resposta": "10 dias úteis", "perguntas": {"1": "Qual é o prazo da vistoria?"}}
    cfg = {**CFG, "chunks": grava("ch.jsonl", [_chunk(0), _chunk(1)]), "catalogo": grava("cat.jsonl", [DOC]),
           "conjuntos": {"n": {**P1, "gerais": False, "sufixo": "+n", "lacunas": [grava("p1.jsonl", [ja])]}}}
    com, sem = sorted(F.carregar_alvos(cfg, "n", tmp_path / "n"), key=lambda a: a["id"])
    assert (com["id"], sem["id"]) == ("aneel:1#0+n", "aneel:1#1+n")
    assert "- Qual é o prazo da vistoria? → 10 dias úteis" in F.mensagens(com, cfg)[1]["content"]
    assert "Já existem" not in F.mensagens(sem, cfg)[1]["content"]
    cfg["conjuntos"]["n"]["lacunas"] = [str(tmp_path / "falta.jsonl")]
    with pytest.raises(FileNotFoundError):  # sem a primeira passada, o Gemma repetiria os fatos dela
        F.carregar_alvos(cfg, "n", tmp_path / "outro")


# ---------- prompt e leitura ----------


def test_prompt_usa_o_nome_da_prova_e_preserva_chaves_do_texto():
    alvo = _alvo(texto="fórmula {x} e {n} chaves", n=4)
    system, user = (m["content"] for m in F.mensagens(alvo, CFG))
    assert "Documento: a REN ANEEL nº 1.234/2020" in user and "até 4 fatos" in user
    assert "fórmula {x} e {n} chaves" in user and "3 perguntas diferentes" in system
    assert "{" not in system.split("Saída:")[0]


def test_ler_fatos_recupera_saida_cortada():
    inteira = json.dumps({"fatos": [_fato(), _fato("30 dias")]}, ensure_ascii=False)
    assert len(F.ler_fatos(inteira)) == 2
    assert [x["resposta"] for x in F.ler_fatos(inteira[:-40])] == ["10 (dez) dias úteis."]
    assert F.ler_fatos("nada") is None


# ---------- filtros ----------


@pytest.mark.parametrize("bruta, limpa", [
    ("10 (dez) dias úteis.", "10 dias úteis"), ("25% (vinte e cinco por cento)", "25%"), ("  a   CCEE ", "a CCEE"),
    ("75 kW (inclusive)", "75 kW (inclusive)"), ('"banco de dutos"', "banco de dutos"), ("Art. 13 (caput)", "Art. 13 (caput)")])
def test_limpar_resposta(bruta, limpa):
    assert F.limpar_resposta(bruta) == limpa


def test_pergunta_sem_documento_ganha_o_nome():
    alvo = _alvo()
    assert F.ajeitar_pergunta("Qual é o prazo", alvo) == "Segundo a REN ANEEL nº 1.234/2020, qual é o prazo?"
    assert F.ajeitar_pergunta("Qual é o prazo da REN ANEEL nº 1.234/2020 ?", alvo) == "Qual é o prazo da REN ANEEL nº 1.234/2020?"
    assert F.ajeitar_pergunta("ONS faz o quê?", alvo) == "Segundo a REN ANEEL nº 1.234/2020, ONS faz o quê?"
    assert F.ajeitar_pergunta("A que se refere o prazo?", alvo) == "Segundo a REN ANEEL nº 1.234/2020, a que se refere o prazo?"


@pytest.mark.parametrize("nome, artigo, pergunta", [
    ("Nota Técnica ANEEL nº 11/2026, anexa ao Despacho ANEEL nº 3.853/2026", "a",
     "Qual era a data prevista na Nota Técnica ANEEL nº 11/2026?"),
    ("Resolução Autorizativa ANEEL nº 16.790/2026", "a", "Quando a Resolução Autorizativa nº 16.790, de 29 de setembro de 2026 entra em vigor?"),
    ("Portaria SNTEP/MME nº 3.243/2026", "a", "Qual é o período do projeto na Portaria nº 3.243/2026?"),
    ("voto da Portaria ANEEL nº 364/2026", "o", "Quando será o workshop citado na Portaria ANEEL nº 364/2026?"),
    ("documento da Cemig sobre o Sistema de Medição para Faturamento (SMF) em consumidores livres", "o",
     "Até quando o prazo fica suspenso na documentação da Cemig sobre o Sistema de Medição para Faturamento (SMF) em consumidores livres?"),
])
def test_pergunta_que_cita_o_documento_de_outro_jeito_nao_ganha_o_nome_de_novo(nome, artigo, pergunta):
    assert F.ajeitar_pergunta(pergunta, _alvo(nome=nome, artigo=artigo, apelidos=[])) == pergunta


def test_outro_ato_com_o_mesmo_numero_nao_conta_e_ano_errado_sai():
    mme = _alvo(nome="Portaria MME nº 143/2026", artigo="a", apelidos=[])
    assert F.ajeitar_pergunta("O que diz a Lei nº 143/2026?", mme) == "Segundo a Portaria MME nº 143/2026, o que diz a Lei nº 143/2026?"
    assert F.citacao("A Portaria MME nº 143/2020 permite ajustar o cronograma por quais motivos?", mme) == "outro_ano"
    assert F.citacao("Quem assina o Contrato nº 143/2020?", mme) is None
    fatos = [_fato(perguntas=["Qual prazo a REN ANEEL nº 1.234/2019 dá para a vistoria?", "Qual é o prazo de resposta a um pedido de vistoria?"])]
    aprovados, st = F.filtrar([_bruto(fatos)], {"aneel:1#0": _alvo()}, "g", CFG)
    assert list(aprovados[0]["perguntas"]) == ["1"] and st["rejeitados"] == {"documento_com_outro_ano": 1}


def test_filtrar_conta_motivos_e_guarda_so_o_que_presta():
    fatos = [_fato(), _fato("60 dias"), _fato("", ["?"] * 3), _fato(evidencia="frase que não existe em lugar nenhum do texto"),
             _fato(perguntas=["O que diz o trecho sobre vistoria?", "Os 10 dias úteis são dias úteis?", "Qual prazo vale para a vistoria?"])]
    aprovados, st = F.filtrar([_bruto(fatos), {"id": "aneel:1#0", "saida": "x", "tokens": 1, "parou": False}], {"aneel:1#0": _alvo()}, "g", CFG)
    assert [x["resposta"] for x in aprovados] == ["10 dias úteis", "10 dias úteis"]
    assert list(aprovados[0]["perguntas"]) == ["0", "1", "2"] and list(aprovados[1]["perguntas"]) == ["2"]
    assert st["rejeitados"] == {"resposta_fora_do_trecho": 1, "resposta_vazia": 1, "evidencia_fora_do_trecho": 1,
                                "pergunta_depende_do_trecho": 1, "pergunta_entrega_a_resposta": 1}
    assert (st["fatos"], st["perguntas"], st["sem_json"], st["cortados"]) == (2, 4, 1, 1)


def test_importar_junta_as_redacoes_do_mesmo_fato():
    base = {"fato": "aneel:1#1~q~0", "resposta": "10 (dez) dias úteis.", "doc_id": "aneel:1", "chunk_id": "aneel:1#1", "fonte": "aneel"}
    pares = [{**base, "origem": "gerador", "pergunta": f"P{i}?"} for i in range(3)] + [{**base, "origem": "construcao/data", "pergunta": "Data?"}]
    alvos, fatos = F.importar(pares, [_chunk(0), _chunk(1), _chunk(2)], {"aneel:1": DOC}, CFG["alvos"])
    assert [a["id"] for a in alvos] == ["aneel:1#1"] and alvos[0]["contexto"] != "—"
    assert len(fatos) == 1 and fatos[0]["perguntas"] == {"0": "P0?", "1": "P1?", "2": "P2?"}
    assert fatos[0]["resposta"] == "10 dias úteis" and fatos[0]["prioridade"] == 1


# ---------- conferência ----------


def test_volta_separa_redacoes_e_aprovar_usa_f1_e_juiz(tmp_path):
    aprovados, _ = F.filtrar([_bruto([_fato(), _fato("protocolo", ["De onde conta o prazo?"] * 3, "contados do protocolo")])],
                             {"aneel:1#0": _alvo()}, "g", CFG)
    lotes = F.lotes_da_volta(aprovados)
    assert [(x["r"], len(x["itens"])) for x in lotes] == [("0", 2), ("1", 1), ("2", 1)]
    volta = {"aneel:1#0|0": ["10 dias úteis", "não sei"], "aneel:1#0|1": ["20 meses"], "aneel:1#0|2": ["até 10 dias úteis"]}
    (tmp_path / "g_volta.jsonl").write_text("".join(json.dumps({"id": k, "saida": json.dumps({"respostas": v})}) + "\n" for k, v in volta.items()),
                                            encoding="utf-8")
    votos = [{"certa": True, "completa": True, "clara": True}] * 2
    (tmp_path / "g_juiz.jsonl").write_text(json.dumps({"id": "aneel:1#0", "saida": json.dumps({"votos": votos})}) + "\n", encoding="utf-8")
    finais, st = F.aprovar(aprovados, tmp_path, "g", CFG)
    assert [list(x["perguntas"]) for x in finais] == [["0", "2"]]
    assert st["rejeitados"] == {"releitura_diferente": 1} and st["taxa"] == 0.5
    votos = [{"certa": False, "completa": True, "clara": False}] * 2
    (tmp_path / "g_juiz.jsonl").write_text(json.dumps({"id": "aneel:1#0", "saida": json.dumps({"votos": votos})}) + "\n", encoding="utf-8")
    assert F.aprovar(aprovados, tmp_path, "g", CFG)[1]["rejeitados"] == {"juiz:certa+clara": 2}


# ---------- servidor ----------


class _Falso(BaseHTTPRequestHandler):
    """llama-server de mentira: devolve um JSON que respeita o esquema pedido."""

    def log_message(self, *a):
        pass

    def _json(self, dados):
        corpo = json.dumps(dados).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(corpo)

    def do_GET(self):
        self._json({"status": "ok"})

    def do_POST(self):
        pedido = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        props = pedido["response_format"]["json_schema"]["schema"]["properties"]
        campo = next(iter(props))
        k = props[campo]["maxItems"]
        saida = {"fatos": [_fato()], "respostas": ["10 dias úteis"] * k, "votos": [{"certa": True, "completa": True, "clara": True}] * k}[campo]
        self._json({"choices": [{"message": {"content": json.dumps({campo: saida}, ensure_ascii=False)}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 7}})


def test_rodar_de_ponta_a_ponta_e_retoma(tmp_path, monkeypatch):
    http = ThreadingHTTPServer(("127.0.0.1", 0), _Falso)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    cfg = {**CFG, "chunks": str(tmp_path / "chunks.jsonl"), "catalogo": str(tmp_path / "cat.jsonl"), "saida_dir": str(tmp_path / "saida"),
           "servidor": {**CFG["servidor"], "porta": http.server_port}}
    (tmp_path / "chunks.jsonl").write_text("".join(json.dumps(_chunk(i)) + "\n" for i in range(3)), encoding="utf-8")
    (tmp_path / "cat.jsonl").write_text(json.dumps(DOC) + "\n", encoding="utf-8")
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    monkeypatch.setattr(F, "abrir_servidor", lambda c, g: Servidor(c["servidor"], None))
    args = ["--config", str(tmp_path / "cfg.yaml"), "--conjunto", "p1-aneel", "--gerador", "gemma"]
    try:
        assert F.main(["rodar", *args]) == 0
        pasta = tmp_path / "saida" / "p1-aneel"
        bruto = (pasta / "gemma_bruto.jsonl").read_text(encoding="utf-8")
        assert len(bruto.splitlines()) == 4  # 3 trechos + a visão geral
        finais = [json.loads(x) for x in (pasta / "gemma.jsonl").read_text(encoding="utf-8").splitlines()]
        assert finais and all(x["resposta"] == "10 dias úteis" for x in finais)
        assert F.main(["rodar", *args]) == 0  # de novo: nada é refeito
        assert (pasta / "gemma_bruto.jsonl").read_text(encoding="utf-8") == bruto
        assert F.main(["amostra", *args, "--n", "4"]) == 0
        assert "10 dias úteis" in (pasta / "gemma_amostra.md").read_text(encoding="utf-8")
    finally:
        http.shutdown()


def test_gerador_muda_o_servidor_so_no_que_declara():
    cfg = {"servidor": {"paralelo": 8, "contexto": 7168, "porta": 8099},
           "geradores": {"gemma": {"repo": "x", "servidor": {"paralelo": 16}}, "qwen": {"repo": "y"}}}
    assert F.config_do_servidor(cfg, "gemma") == {"paralelo": 16, "contexto": 7168, "porta": 8099}
    assert F.config_do_servidor(cfg, "qwen") == cfg["servidor"]
