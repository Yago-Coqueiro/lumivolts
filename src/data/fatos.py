"""Fatos dos documentos no estilo da prova: evidência, resposta curta e três perguntas por fato (MVP 6.5).

  python -m src.data.fatos --config configs/fatos.yaml alvos    --conjunto p1                      # sem GPU
  python -m src.data.fatos --config configs/fatos.yaml prompt   --conjunto p1 --limit 1            # sem GPU
  python -m src.data.fatos --config configs/fatos.yaml rodar    --conjunto piloto --gerador gemma  # na VM: os três abaixo
  python -m src.data.fatos --config configs/fatos.yaml gerar    --conjunto piloto --gerador gemma
  python -m src.data.fatos --config configs/fatos.yaml filtrar  --conjunto piloto --gerador gemma  # sem GPU
  python -m src.data.fatos --config configs/fatos.yaml conferir --conjunto piloto --gerador gemma
  python -m src.data.fatos --config configs/fatos.yaml amostra  --conjunto piloto --gerador gemma --n 50   # sem GPU
  python -m src.data.fatos --config configs/fatos.yaml importar --conjunto antigos --gerador gemma         # sem GPU; depois, conferir

O que muda em relação a src/data/make_qa.py (docs/02-dados.md, "Fatos"): o alvo é escolhido pela prioridade do
documento; o documento é citado pelo nome que a prova usa; cada fato já nasce com várias perguntas; há uma visão geral
por documento (objetivo, escopo, vigência, o que cada tabela traz); e o gerador é maior, em 4 bits, no llama.cpp.
Tudo retoma: cada etapa grava uma linha por alvo e pula o que já está no arquivo.
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import random
import re
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

from src.data.extract import gravar_atomico, gravar_jsonl, ler_parcial
from src.data.make_qa import contem_sequencia, recall, tokens
from src.data.servidor import Servidor, em_paralelo, pesos
from src.eval.token_f1 import normalize, token_f1

log = logging.getLogger("fatos")
Alvo = dict[str, Any]
TIPOS = ["objetivo", "definicao", "responsavel", "prazo", "condicao", "valor", "remissao", "procedimento", "lista",
         "tabela", "outro"]
PONTILHADO = re.compile(r"\.{5,}|(?:\. ){4,}|…{2,}")
LEGENDA = re.compile(r"^(?:#{1,6}\s*)?((?:tabela|quadro|anexo)\s+[\dIVX][^\n|]{0,140})", re.IGNORECASE | re.MULTILINE)
EXTENSO = re.compile(r"(\d[\d.,]*\s?%?)\s*\(([a-zà-ÿ\s]+)\)", re.IGNORECASE)
_EXTENSO = """um uma dois duas três tres quatro cinco seis sete oito nove dez onze doze treze catorze quatorze quinze dezesseis
dezessete dezoito dezenove vinte trinta quarenta cinquenta sessenta setenta oitenta noventa cem cento duzentos duzentas trezentos
trezentas quatrocentos quatrocentas quinhentos quinhentas seiscentos seiscentas setecentos setecentas oitocentos oitocentas novecentos
novecentas mil e por vírgula inteiros zero meio meia"""
NUMEROS = set(_EXTENSO.split())
ANO = re.compile(r"(?:19|20)\d\d")
LIGACAO = {"a", "o", "da", "do", "de", "das", "dos", "ao", "anexa", "anexo"}  # fora das palavras do tipo de um ato


# ---------- alvos ----------


def eh_sumario(texto: str, maximo: float) -> bool:
    linhas = [ln for ln in texto.splitlines() if ln.strip()]
    return bool(linhas) and sum(bool(PONTILHADO.search(ln)) for ln in linhas) / len(linhas) > maximo


def secao_pulada(chunk: dict[str, Any], cfg: dict[str, Any]) -> bool:
    """Seção que só rende fato inútil para a prova, como "Controle de Revisão" (data e letra de cada revisão)."""
    secao = (chunk.get("secao") or "").lower()
    return any(s in secao for s in cfg.get("pular_secao", ()))


def elegivel(chunk: dict[str, Any], cfg: dict[str, Any]) -> bool:
    return (chunk["n_chars"] >= cfg["min_chars"] and not eh_sumario(chunk["texto"], cfg["max_pontilhado"])
            and not any(s in chunk["texto"] for s in cfg["pular_se_contem"]) and not secao_pulada(chunk, cfg))


def fim_de(texto: str, n: int) -> str:
    """Os últimos ~n caracteres, sem começar no meio de uma palavra."""
    if len(texto) <= n:
        return texto.strip()
    return texto[-n:].split(None, 1)[-1].strip()


def quantos(n_chars: int, chars_por_fato: int, maximo: int) -> int:
    return min(maximo, max(1, round(n_chars / chars_por_fato)))


def _base(doc: dict[str, Any]) -> dict[str, Any]:
    return {"doc_id": doc["doc_id"], "fonte": doc["fonte"], "prioridade": doc["prioridade"], "nome": doc["nome"],
            "artigo": doc["artigo"], "apelidos": doc["apelidos"], "assunto": doc["assunto"] or "—"}


def alvo_do_trecho(chunk: dict[str, Any], anterior: dict[str, Any] | None, doc: dict[str, Any], maximo: int,
                   cfg: dict[str, Any]) -> Alvo:
    return {"id": chunk["id"], "modo": "trecho", **_base(doc), "secao": chunk["secao"] or "—",
            "contexto": fim_de(anterior["texto"], cfg["contexto_chars"]) if anterior else "—", "texto": chunk["texto"],
            "n": quantos(chunk["n_chars"], cfg["chars_por_fato"], maximo)}


def alvo_geral(doc: dict[str, Any], chunks: list[dict[str, Any]], maximo: int, cfg: dict[str, Any]) -> Alvo:
    """Visão geral: o começo do documento e a lista de seções e tabelas."""
    uteis = [c for c in chunks if elegivel(c, cfg)] or chunks
    abertura = ""
    for c in uteis:
        if abertura and len(abertura) + len(c["texto"]) > cfg["abertura_chars"]:
            break
        abertura += c["texto"] + "\n\n"
    titulos = [t for c in uteis for t in (c["secao"], *LEGENDA.findall(c["texto"])) if t]
    estrutura = "\n".join(dict.fromkeys(" ".join(t.split())[:160] for t in titulos))[: cfg["estrutura_chars"]]
    return {"id": f"{doc['doc_id']}#geral", "modo": "geral", **_base(doc), "secao": "—", "contexto": estrutura,
            "texto": abertura.strip()[: 2 * cfg["abertura_chars"]], "n": maximo}


def montar_alvos(chunks: Iterable[dict[str, Any]], catalogo: dict[str, dict[str, Any]], conjunto: dict[str, Any],
                 cfg: dict[str, Any], seed: int) -> list[Alvo]:
    """Alvos do conjunto em ordem aleatória (seed): um job cortado no meio ainda é uma amostra de todos os documentos.

    `tipos` no conjunto recorta por tipo do catálogo e, dentro do tipo, pela seção: {tipo: regex, ou vazio para tudo}."""
    cfg = {**cfg, "chars_por_fato": conjunto.get("chars_por_fato", cfg["chars_por_fato"])}
    por_doc: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for c in chunks:
        if conjunto.get("fonte") in (None, c["fonte"]):
            por_doc[c["doc_id"]].append(c)
    rng, maximo, tipos = random.Random(seed), conjunto["max_fatos"], conjunto.get("tipos")
    trechos, gerais = [], []
    for doc_id, cs in por_doc.items():
        doc = catalogo[doc_id]
        if tipos and doc["tipo"] not in tipos:
            continue
        secoes = re.compile((tipos[doc["tipo"]] if tipos else None) or "", re.IGNORECASE)
        cs.sort(key=lambda c: c["ordem"])
        if len(cs) >= 2:
            gerais.append(alvo_geral(doc, cs, maximo, cfg))
        for i, c in enumerate(cs):
            if elegivel(c, cfg) and secoes.search(c["secao"] or ""):
                trechos.append(alvo_do_trecho(c, cs[i - 1] if i else None, doc, maximo, cfg))
    if conjunto.get("sorteio"):
        return sortear(trechos, gerais, conjunto, rng)
    alvos = [t for t in trechos if t["prioridade"] in conjunto["prioridades"]]
    if conjunto["gerais"]:
        alvos += [g for g in gerais if g["prioridade"] in conjunto["prioridades"]]
    rng.shuffle(alvos)
    return alvos


def sortear(trechos: list[Alvo], gerais: list[Alvo], conjunto: dict[str, Any], rng: random.Random) -> list[Alvo]:
    """N trechos por grupo "fonte/prioridade", poucos por documento, e as visões gerais, metade de cada fonte."""
    escolhidos: list[Alvo] = []
    rng.shuffle(trechos)
    for grupo, n in conjunto["sorteio"].items():
        por_doc: collections.Counter[str] = collections.Counter()
        do_grupo = [t for t in trechos if f"{t['fonte']}/{t['prioridade']}" == grupo]
        for volta in range(conjunto.get("trechos_por_documento", 1)):  # um de cada documento antes do segundo de algum
            for t in do_grupo:
                if sum(por_doc.values()) < n and por_doc[t["doc_id"]] == volta and t not in escolhidos:
                    por_doc[t["doc_id"]] += 1
                    escolhidos.append(t)
    rng.shuffle(gerais)
    for fonte in ("aneel", "cemig"):
        escolhidos += [g for g in gerais if g["fonte"] == fonte and g["prioridade"] == 1][: conjunto["gerais"] // 2]
    return escolhidos


def docs_cheios(fatos: Iterable[dict[str, Any]], catalogo: dict[str, dict[str, Any]], minimo: int) -> set[str]:
    """Os documentos dos atos com pelo menos `minimo` fatos: é onde o EXP-005 mais confunde um fato com outro."""
    n = collections.Counter(catalogo[f["doc_id"]]["ato"] for f in fatos)
    return {d for d, doc in catalogo.items() if n[doc["ato"]] >= minimo}


def com_lacunas(alvos: list[Alvo], fatos: Iterable[dict[str, Any]]) -> list[Alvo]:
    """Segunda passada: cada alvo leva em `ja` os fatos que a primeira aprovou nele, para o gerador escrever só os outros."""
    ja: dict[str, list[str]] = collections.defaultdict(list)
    for f in fatos:
        ja[f["alvo"]].append(f"- {next(iter(f['perguntas'].values()))} → {f['resposta']}")
    return [{**a, "ja": "\n".join(ja[a["id"]])} for a in alvos]


# ---------- geração ----------


def preencher(molde: str, alvo: Alvo, **extras: Any) -> str:
    """Troca {campo} num passo só: o texto do documento pode ter chaves."""
    campos = {**alvo, "o_nome": f"{alvo['artigo']} {alvo['nome']}", **extras}
    return re.sub(r"\{(\w+)\}", lambda m: str(campos[m.group(1)]) if m.group(1) in campos else m.group(0), molde)


def mensagens(alvo: Alvo, cfg: dict[str, Any]) -> list[dict[str, str]]:
    pedido = cfg["prompt"][alvo["modo"]] + ("\n\n" + cfg["prompt"]["lacunas"] if alvo.get("ja") else "")
    return [{"role": "system", "content": cfg["prompt"]["system"].replace("{redacoes}", str(cfg["redacoes"]))},
            {"role": "user", "content": preencher(pedido, alvo)}]


def _objeto(**campos: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": campos, "required": list(campos), "additionalProperties": False}


def _lista(itens: dict[str, Any], minimo: int, maximo: int) -> dict[str, Any]:
    return {"type": "array", "items": itens, "minItems": minimo, "maxItems": maximo}


def esquema_fatos(n: int, redacoes: int) -> dict[str, Any]:
    texto = {"type": "string"}
    return _objeto(fatos=_lista(_objeto(tipo={"enum": TIPOS}, evidencia=texto, resposta=texto,
                                        perguntas=_lista(texto, redacoes, redacoes)), 0, n))


def ler_fatos(saida: str) -> list[dict[str, Any]] | None:
    """Os fatos da saída. Saída cortada no limite de tokens: ficam os fatos que terminaram."""
    try:
        return json.loads(saida)["fatos"]
    except (json.JSONDecodeError, KeyError, TypeError):
        for m in reversed(list(re.finditer(r"\]\s*\}", saida))):
            try:
                return json.loads(saida[: m.end()] + "]}")["fatos"]
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    return None


def pendentes(itens: list[Any], arquivo: Path, chave: Any) -> list[Any]:
    feitos = {x["id"] for x in ler_parcial(arquivo)} if arquivo.exists() else set()
    return [x for x in itens if chave(x) not in feitos]


def rodar_em_lote(itens: list[Any], arquivo: Path, chave: Any, pedir: Any, servidor: Servidor, rotulo: str) -> None:
    """Uma linha por item em `arquivo`, na ordem em que terminam; o que já está lá é pulado."""
    faltam = pendentes(itens, arquivo, chave)
    log.info("%s: %d itens, %d faltam", rotulo, len(itens), len(faltam))
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    t0, feitos, gerados = time.perf_counter(), 0, 0
    with arquivo.open("a", encoding="utf-8") as fh:
        for item, r in em_paralelo(faltam, pedir, servidor.cfg["paralelo"]):
            if r is None:
                continue
            fh.write(json.dumps({"id": chave(item), "saida": r.texto, "tokens": r.tokens, "parou": r.parou}, ensure_ascii=False) + "\n")
            fh.flush()
            feitos, gerados = feitos + 1, gerados + r.tokens
            if feitos % 20 == 0 or feitos == len(faltam):
                s = time.perf_counter() - t0
                log.info("%s: %d/%d, %.0f tokens/s, faltam ~%.0f min", rotulo, feitos, len(faltam), gerados / s,
                         s / feitos * (len(faltam) - feitos) / 60)


def gerar(alvos: list[Alvo], bruto: Path, servidor: Servidor, cfg: dict[str, Any]) -> None:
    def pedir(alvo: Alvo) -> Any:
        return servidor.chat(mensagens(alvo, cfg), max_tokens=cfg["max_tokens"], seed=cfg["seed"],
                             esquema=esquema_fatos(alvo["n"], cfg["redacoes"]))

    rodar_em_lote(alvos, bruto, lambda a: a["id"], pedir, servidor, "gerar")


# ---------- filtros ----------


def limpar_resposta(resposta: str) -> str:
    """Sem espaços a mais, aspas em volta, ponto final nem número por extenso: "10 (dez) dias." → "10 dias"."""
    r = " ".join(resposta.split()).strip("\"“”' ")
    r = EXTENSO.sub(lambda m: m.group(1).strip() if set(m.group(2).lower().split()) <= NUMEROS else m.group(0), r)
    return r[:-1].rstrip() if r.endswith(".") and not r.endswith("..") else r


def atos_do_nome(nome: str) -> list[tuple[list[str], str, str | None]]:
    """Cada "<tipo> nº <número>[/<ano>]" do nome, sem "ANEEL": as palavras do tipo, o número e o ano, se houver.
    "Nota Técnica ANEEL nº 11/2026, anexa ao Despacho ANEEL nº 3.853/2026" → (nota técnica, 11, 2026) e (despacho, 3853, 2026)."""
    t, atos, inicio = [x for x in tokens(nome) if x != "aneel"], [], 0
    for i in range(1, len(t) - 1):
        if t[i] == "no" and t[i + 1][:1].isdigit():
            ano = t[i + 2] if i + 2 < len(t) and ANO.fullmatch(t[i + 2]) else None
            if tipo := [x for x in t[inicio:i] if x not in LIGACAO]:
                atos.append((tipo, t[i + 1], ano))
            inicio = i + (3 if ano else 2)
    return atos


def citacao(pergunta: str, alvo: Alvo) -> str | None:
    """Como a pergunta cita o documento: "nome" (o nome, um apelido ou o nome sem a primeira palavra, como em
    "documentação da Cemig sobre ..."), "ato" (um ato do nome pelo tipo e número, como "Nota Técnica ANEEL nº 11/2026"
    para a nota anexa a um despacho, ou a portaria de um voto), "outro_ano" (esse ato com outro ano) ou None."""
    todos = tokens(pergunta)
    q, achou = [x for x in todos if x != "aneel"], None
    for nome in (alvo["nome"], *alvo["apelidos"]):
        t = tokens(nome)
        if contem_sequencia(t, todos) or (len(t) > 5 and contem_sequencia(t[1:], todos)):
            return "nome"
        for tipo, numero, ano in atos_do_nome(nome):
            for i in range(1, len(q) - 1):
                if q[i] != "no" or q[i + 1] != numero or q[i - 1] not in tipo:
                    continue
                seguinte = q[i + 2] if i + 2 < len(q) else ""
                if not (ano and ANO.fullmatch(seguinte) and seguinte != ano):
                    return "ato"
                if tipo[0] in q[max(0, i - 3) : i]:
                    achou = "outro_ano"
    return achou


def ajeitar_pergunta(pergunta: str, alvo: Alvo) -> str:
    """Espaços, interrogação e, se a pergunta não cita o documento, "Segundo a <nome>, ..." na frente."""
    p = " ".join(pergunta.split()).rstrip("?. ") + "?"
    if citacao(p, alvo) in ("nome", "ato"):
        return p
    primeira = p.split(" ", 1)[0]
    if len(primeira) == 1 or primeira[1:2].islower():  # "A que ..." → "a que ..."; sigla como "ONS" fica
        p = p[0].lower() + p[1:]
    return f"Segundo {alvo['artigo']} {alvo['nome']}, {p}"


def motivo_do_fato(fato: dict[str, Any], alvo: Alvo, f: dict[str, Any]) -> str | None:
    fonte = f"{alvo['texto']}\n{alvo['contexto']}" if alvo["modo"] == "geral" else alvo["texto"]
    if not normalize(fato["resposta"]):
        return "resposta_vazia"
    if fato["resposta"].endswith(("...", "…")):
        return "resposta_cortada"
    if len(fato["resposta"].split()) > f["max_palavras_resposta"]:
        return "resposta_longa"
    if recall(fato["resposta"], fonte) < f["min_recall_resposta"]:
        return "resposta_fora_do_trecho"
    if recall(fato["evidencia"], fonte) < f["min_recall_evidencia"]:
        return "evidencia_fora_do_trecho"
    return None


def motivo_da_pergunta(pergunta: str, resposta: str, f: dict[str, Any]) -> str | None:
    minuscula = pergunta.lower()
    if any(x in minuscula for x in f["proibidas_na_pergunta"]):
        return "pergunta_depende_do_trecho"
    if len(pergunta.split()) > f["max_palavras_pergunta"]:
        return "pergunta_longa"
    if recall(resposta, pergunta) > f["max_resposta_na_pergunta"]:
        return "pergunta_entrega_a_resposta"
    return None


def filtrar(brutos: Iterable[dict[str, Any]], alvos: dict[str, Alvo], gerador: str, cfg: dict[str, Any]
            ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fatos aprovados pelas regras, cada um com as perguntas que sobraram, e as contagens."""
    f, motivos, aprovados = cfg["filtros"], collections.Counter(), []
    vistas: set[tuple[str, str]] = set()
    n = {"alvos": 0, "sem_json": 0, "cortados": 0, "fatos_brutos": 0, "perguntas_brutas": 0}
    for b in brutos:
        alvo = alvos[b["id"]]
        n["alvos"] += 1
        n["cortados"] += not b["parou"]
        fatos = ler_fatos(b["saida"])
        if fatos is None:
            n["sem_json"] += 1
            continue
        for i, bruto in enumerate(fatos):
            n["fatos_brutos"] += 1
            fato = {**bruto, "resposta": limpar_resposta(bruto["resposta"]), "evidencia": " ".join(bruto["evidencia"].split())}
            if motivo := motivo_do_fato(fato, alvo, f):
                motivos[motivo] += 1
                continue
            perguntas = {}
            for r, p in enumerate(bruto["perguntas"]):
                n["perguntas_brutas"] += 1
                pergunta = ajeitar_pergunta(p, alvo)
                chave = (alvo["doc_id"], " ".join(normalize(pergunta)))
                motivo = (("documento_com_outro_ano" if citacao(p, alvo) == "outro_ano" else None)
                          or motivo_da_pergunta(pergunta, fato["resposta"], f) or ("pergunta_repetida" if chave in vistas else None))
                if motivo:
                    motivos[motivo] += 1
                    continue
                vistas.add(chave)
                perguntas[str(r)] = pergunta
            if len(perguntas) < f["min_redacoes"]:
                motivos["fato_sem_pergunta"] += 1
                continue
            aprovados.append({"id": f"{alvo['id']}~{gerador}~{i}", "alvo": alvo["id"], "doc_id": alvo["doc_id"], "fonte": alvo["fonte"],
                              "prioridade": alvo["prioridade"], "modo": alvo["modo"], "gerador": gerador, "tipo": fato["tipo"],
                              "resposta": fato["resposta"], "evidencia": fato["evidencia"], "perguntas": perguntas})
    return aprovados, {**n, **contar(aprovados), "rejeitados": dict(motivos.most_common())}


def contar(fatos: list[dict[str, Any]]) -> dict[str, Any]:
    palavras = sorted(len(x["resposta"].split()) for x in fatos)
    return {"fatos": len(fatos), "perguntas": sum(len(x["perguntas"]) for x in fatos),
            "documentos": len({x["doc_id"] for x in fatos}),
            "por_fonte": dict(collections.Counter(x["fonte"] for x in fatos)),
            "por_tipo": dict(collections.Counter(x["tipo"] for x in fatos).most_common()),
            "palavras_resposta": {"mediana": palavras[len(palavras) // 2], "p90": palavras[int(0.9 * len(palavras))]} if fatos else {}}


# ---------- conferência ----------


def lotes_da_volta(fatos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Um pedido por alvo e redação: as três perguntas do mesmo fato nunca vão juntas, para uma não ajudar a outra."""
    grupos: dict[tuple[str, str], list[tuple[str, str]]] = collections.defaultdict(list)
    for x in fatos:
        for r, pergunta in x["perguntas"].items():
            grupos[(x["alvo"], r)].append((x["id"], pergunta))
    return [{"id": f"{alvo}|{r}", "alvo": alvo, "r": r, "itens": itens} for (alvo, r), itens in grupos.items()]


def lotes_do_juiz(fatos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grupos: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for x in fatos:
        grupos[x["alvo"]].append(x)
    return [{"id": alvo, "alvo": alvo, "itens": [(x["id"], next(iter(x["perguntas"].values())), x["resposta"]) for x in xs]}
            for alvo, xs in grupos.items()]


def conferir(fatos: list[dict[str, Any]], alvos: dict[str, Alvo], pasta: Path, gerador: str, servidor: Servidor,
             cfg: dict[str, Any]) -> None:
    """Grava as respostas da releitura (<gerador>_volta) e os votos do juiz (<gerador>_juiz)."""
    cv, cj = cfg["conferencia"], cfg["juiz"]

    def volta(lote: dict[str, Any]) -> Any:
        perguntas = "\n".join(f"{i}. {p}" for i, (_, p) in enumerate(lote["itens"], 1))
        k = len(lote["itens"])
        return servidor.chat([{"role": "system", "content": cv["system"]},
                              {"role": "user", "content": preencher(cv["user"], alvos[lote["alvo"]], perguntas=perguntas)}],
                             max_tokens=cv["max_tokens"], seed=cfg["seed"], esquema=_objeto(respostas=_lista({"type": "string"}, k, k)))

    def julgar(lote: dict[str, Any]) -> Any:
        pares = "\n".join(f"{i}. Pergunta: {p}\n   Resposta: {r}" for i, (_, p, r) in enumerate(lote["itens"], 1))
        k, voto = len(lote["itens"]), {"type": "boolean"}
        return servidor.chat([{"role": "system", "content": cj["system"]},
                              {"role": "user", "content": preencher(cj["user"], alvos[lote["alvo"]], pares=pares)}],
                             max_tokens=cj["max_tokens"], seed=cfg["seed"],
                             esquema=_objeto(votos=_lista(_objeto(certa=voto, completa=voto, clara=voto), k, k)))

    rodar_em_lote(lotes_da_volta(fatos), pasta / f"{gerador}_volta.jsonl", lambda x: x["id"], volta, servidor, "volta")
    rodar_em_lote(lotes_do_juiz(fatos), pasta / f"{gerador}_juiz.jsonl", lambda x: x["id"], julgar, servidor, "juiz")


def _saidas(lotes: list[dict[str, Any]], arquivo: Path, campo: str) -> Iterable[tuple[dict[str, Any], list[Any]]]:
    """(lote, lista de saídas) só dos lotes cuja resposta tem um item para cada pergunta."""
    feitos = {x["id"]: x["saida"] for x in ler_parcial(arquivo)} if arquivo.exists() else {}
    for lote in lotes:
        try:
            itens = json.loads(feitos[lote["id"]])[campo]
        except (KeyError, TypeError, json.JSONDecodeError):
            continue
        if len(itens) == len(lote["itens"]):
            yield lote, itens


def aprovar(fatos: list[dict[str, Any]], pasta: Path, gerador: str, cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fica a pergunta cuja releitura bate com a resposta (Token F1) e o fato que o juiz aprova nos três votos."""
    releituras: dict[tuple[str, str], str] = {}
    for lote, respostas in _saidas(lotes_da_volta(fatos), pasta / f"{gerador}_volta.jsonl", "respostas"):
        releituras.update({(fato_id, lote["r"]): v for (fato_id, _), v in zip(lote["itens"], respostas, strict=True)})
    votos: dict[str, dict[str, bool]] = {}
    for lote, vs in _saidas(lotes_do_juiz(fatos), pasta / f"{gerador}_juiz.jsonl", "votos"):
        votos.update({fato_id: v for (fato_id, _, _), v in zip(lote["itens"], vs, strict=True)})
    aprovados, motivos = [], collections.Counter()
    for x in fatos:
        notas = {r: round(token_f1(limpar_resposta(releituras[(x["id"], r)]), x["resposta"]), 3)
                 for r in x["perguntas"] if (x["id"], r) in releituras}
        boas = {r: x["perguntas"][r] for r, nota in notas.items() if nota >= cfg["conferencia"]["min_f1"]}
        voto = votos.get(x["id"])
        if not notas or voto is None:
            motivos["sem_conferencia"] += 1
        elif not all(voto.values()):
            motivos["juiz:" + "+".join(k for k, v in voto.items() if not v)] += 1
        elif len(boas) < cfg["filtros"]["min_redacoes"]:
            motivos["releitura_diferente"] += 1
        else:
            aprovados.append({**x, "perguntas": boas, "f1_volta": notas, "juiz": voto})
    return aprovados, {"conferidos": len(fatos), **contar(aprovados), "taxa": round(len(aprovados) / len(fatos), 3) if fatos else 0.0,
                       "rejeitados": dict(motivos.most_common())}


# ---------- pares antigos ----------


def importar(pares: Iterable[dict[str, Any]], chunks: Iterable[dict[str, Any]], catalogo: dict[str, dict[str, Any]],
             cfg: dict[str, Any]) -> tuple[list[Alvo], list[dict[str, Any]]]:
    """Pares do make_qa/variar no formato de fatos já filtrados, para passarem pela mesma conferência dos novos."""
    fatos: dict[str, dict[str, Any]] = {}
    for p in pares:
        if p["origem"] != "gerador":  # os por construção saem do metadado: não há o que conferir
            continue
        doc = catalogo[p["doc_id"]]
        fato = fatos.setdefault(p["fato"], {
            "id": p["fato"], "alvo": p["chunk_id"], "doc_id": p["doc_id"], "fonte": p["fonte"], "prioridade": doc["prioridade"],
            "modo": "trecho", "gerador": "qwen3-8b", "tipo": "outro", "resposta": limpar_resposta(p["resposta"]), "evidencia": "",
            "perguntas": {}})
        fato["perguntas"][str(len(fato["perguntas"]))] = p["pergunta"]
    usados = {x["alvo"] for x in fatos.values()}
    por_doc: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for c in chunks:
        por_doc[c["doc_id"]].append(c)
    alvos = []
    for doc_id, cs in por_doc.items():
        cs.sort(key=lambda c: c["ordem"])
        alvos += [alvo_do_trecho(c, cs[i - 1] if i else None, catalogo[doc_id], 1, cfg) for i, c in enumerate(cs) if c["id"] in usados]
    return alvos, list(fatos.values())


# ---------- amostra para conferir à mão ----------


def amostra(fatos: list[dict[str, Any]], alvos: dict[str, Alvo], n: int, seed: int) -> str:
    """n fatos sorteados, metade de cada fonte, com o trecho ao lado, para ler e marcar certo ou errado."""
    rng, escolhidos = random.Random(seed), []
    for fonte in ("aneel", "cemig"):
        da_fonte = [x for x in fatos if x["fonte"] == fonte]
        escolhidos += rng.sample(da_fonte, min(n // 2, len(da_fonte)))
    md, anterior = [], None
    for k, x in enumerate(sorted(escolhidos, key=lambda x: x["alvo"]), 1):
        if x["alvo"] != anterior:
            alvo = alvos[x["alvo"]]
            md += [f"\n## {alvo['nome']} · {alvo['modo']} · {alvo['secao'][:100]}\n", "```", alvo["texto"], "```\n"]
            anterior = x["alvo"]
        md.append(f"**{k}.** `{x['id']}` ({x['tipo']}) → **{x['resposta']}**")
        md += [f"   - {p}" for p in x["perguntas"].values()]
        md.append(f"   - evidência: {x['evidencia']}")
    return "\n".join(md) + "\n"


# ---------- CLI ----------


def config_do_servidor(cfg: dict[str, Any], gerador: str) -> dict[str, Any]:
    """O bloco `servidor`, com o que o gerador muda nele (ex.: o Gemma cabe com mais conversas ao mesmo tempo)."""
    return {**cfg["servidor"], **cfg["geradores"][gerador].get("servidor", {})}


def abrir_servidor(cfg: dict[str, Any], gerador: str) -> Servidor:
    return Servidor(config_do_servidor(cfg, gerador), pesos(cfg["geradores"][gerador]), Path("reports/qa") / f"llama_{gerador}.log")


def carregar_alvos(cfg: dict[str, Any], conjunto: str, pasta: Path) -> list[Alvo]:
    """Os alvos gravados do conjunto; na primeira vez, monta e grava (a lista não muda no meio de um job)."""
    arquivo = pasta / "alvos.jsonl"
    if not arquivo.exists():
        catalogo, cj = {d["doc_id"]: d for d in ler_parcial(Path(cfg["catalogo"]))}, cfg["conjuntos"][conjunto]
        chunks = ler_parcial(Path(cfg["chunks"]))
        if cheios := cj.get("cheios"):
            docs = docs_cheios((f for a in cheios["fatos"] for f in ler_parcial(Path(a))), catalogo, cheios["minimo"])
            chunks = [c for c in chunks if c["doc_id"] in docs]
        alvos = montar_alvos(chunks, catalogo, cj, cfg["alvos"], cfg["seed"])
        if lacunas := cj.get("lacunas"):
            alvos = com_lacunas(alvos, [f for a in lacunas for f in ler_parcial(Path(a))])
        # o id do fato sai do id do alvo: sem o sufixo, a segunda passada repetiria os ids da primeira no mesmo trecho
        gravar_jsonl(arquivo, [{**a, "id": a["id"] + cj.get("sufixo", "")} for a in alvos])
    return list(ler_parcial(arquivo))


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("etapa", choices=["alvos", "prompt", "importar", "gerar", "filtrar", "conferir", "rodar", "amostra"])
    p.add_argument("--config", type=Path, default=Path("configs/fatos.yaml"))
    p.add_argument("--conjunto", required=True, help="nome em conjuntos: piloto, p1-aneel, p1-cemig, p2, p3, val, nucleo, val-nucleo, val-grandes")
    p.add_argument("--gerador", help="nome em geradores")
    p.add_argument("--limit", type=int, help="só os N primeiros alvos (teste pequeno, em pasta própria)")
    p.add_argument("--n", type=int, default=50, help="fatos da amostra")
    a = p.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    if a.etapa == "importar":
        return _importar(cfg, a.conjunto, a.gerador)
    if a.conjunto not in {**cfg["conjuntos"], **cfg["importar"]}:
        p.error(f"--conjunto precisa ser um de: {', '.join([*cfg['conjuntos'], *cfg['importar']])}")
    cfg["redacoes"] = cfg["conjuntos"].get(a.conjunto, {}).get("redacoes", cfg["redacoes"])
    pasta = Path(cfg["saida_dir"]) / a.conjunto
    lista = carregar_alvos(cfg, a.conjunto, pasta)
    if a.limit:
        lista, pasta = lista[: a.limit], pasta / f"limit{a.limit}"
    if a.etapa == "alvos":
        log.info("%s: %d alvos (%s), %d fatos pedidos no máximo", a.conjunto, len(lista),
                 dict(collections.Counter(f"{x['fonte']}/{x['modo']}" for x in lista)), sum(x["n"] for x in lista))
        return 0
    if a.etapa == "prompt":
        for alvo in lista:
            for m in mensagens(alvo, cfg):
                print(f"--- {m['role']} ---\n{m['content']}")
        return 0
    if a.gerador not in cfg["geradores"]:
        p.error(f"--gerador precisa ser um de: {', '.join(cfg['geradores'])}")
    alvos, g = {x["id"]: x for x in lista}, a.gerador
    bruto, filtrado, final = (pasta / f"{g}{s}.jsonl" for s in ("_bruto", "_filtrado", ""))

    def etapa_filtrar() -> list[dict[str, Any]]:
        fatos, st = filtrar([b for b in ler_parcial(bruto) if b["id"] in alvos], alvos, g, cfg)
        gravar_jsonl(filtrado, fatos)
        _gravar_stats(pasta / f"{g}_filtrado.stats.json", st)
        return fatos

    def etapa_conferir(servidor: Servidor) -> None:
        fatos = list(ler_parcial(filtrado))
        conferir(fatos, alvos, pasta, g, servidor, cfg)
        aprovados, st = aprovar(fatos, pasta, g, cfg)
        gravar_jsonl(final, aprovados)
        _gravar_stats(pasta / f"{g}.stats.json", st)

    if a.etapa == "filtrar":
        etapa_filtrar()
    elif a.etapa == "amostra":
        saida = pasta / f"{g}_amostra.md"
        gravar_atomico(saida, amostra(list(ler_parcial(final)), alvos, a.n, cfg["seed"]))
        log.info("amostra em %s", saida)
    else:
        with abrir_servidor(cfg, g) as servidor:
            if a.etapa in ("gerar", "rodar"):
                gerar(lista, bruto, servidor, cfg)
            if a.etapa == "rodar":
                etapa_filtrar()
            if a.etapa in ("conferir", "rodar"):
                etapa_conferir(servidor)
    return 0


def _importar(cfg: dict[str, Any], conjunto: str, gerador: str) -> int:
    pasta = Path(cfg["saida_dir"]) / conjunto
    catalogo = {d["doc_id"]: d for d in ler_parcial(Path(cfg["catalogo"]))}
    alvos, fatos = importar(ler_parcial(Path(cfg["importar"][conjunto])), ler_parcial(Path(cfg["chunks"])), catalogo, cfg["alvos"])
    gravar_jsonl(pasta / "alvos.jsonl", alvos)
    gravar_jsonl(pasta / f"{gerador}_filtrado.jsonl", fatos)
    log.info("%s: %d fatos de %d trechos prontos para conferir com %s", conjunto, len(fatos), len(alvos), gerador)
    return 0


def _gravar_stats(arquivo: Path, st: dict[str, Any]) -> None:
    gravar_atomico(arquivo, json.dumps(st, ensure_ascii=False, indent=2) + "\n")
    log.info("%s: %s", arquivo.name, json.dumps(st, ensure_ascii=False))


if __name__ == "__main__":
    raise SystemExit(main())
