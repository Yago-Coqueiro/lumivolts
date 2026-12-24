"""Pares P&R a partir dos chunks (MVP 4, ADR-0004): um LLM lê o trecho e escreve perguntas autocontidas.

  python -m src.data.make_qa --config configs/qa.yaml piloto                  # escolhe os 50 chunks (sem GPU)
  python -m src.data.make_qa --config configs/qa.yaml prompt --limit 1        # mostra o prompt (sem GPU)
  python -m src.data.make_qa --config configs/qa.yaml gerar --gerador lumi --limit 2    # na VM
  python -m src.data.make_qa --config configs/qa.yaml filtrar --gerador lumi            # sem GPU
  python -m src.data.make_qa --config configs/qa.yaml conferir --gerador qwen3-8b       # na VM: ida e volta
  python -m src.data.make_qa --config configs/qa.yaml escala                  # chunks da Etapa D (sem GPU)
  python -m src.data.make_qa --config configs/qa.yaml gerar --gerador qwen3-8b --conjunto escala --limit 64
  python -m src.data.make_qa --config configs/qa.yaml split --gerador qwen3-8b --conjunto escala   # sem GPU

`gerar` grava uma linha por chunk em qa_raw_<gerador>.jsonl e retoma de onde parou. `filtrar` lê esse
arquivo, aplica os filtros de configs/qa.yaml e grava qa_<gerador>.jsonl (aprovados) e as contagens.
`conferir` faz o gerador responder cada pergunta aprovada lendo o chunk e grava qa_<gerador>_conferido.jsonl
só com os pares em que a resposta dele bate com a do par (Token F1 >= ida_volta.min_f1).
`--conjunto escala` usa os chunks e a pasta de escala.* (Etapa D); `lote` gera várias conversas por vez.
`split` separa os pares conferidos em treino e validação por documento (ninguém aparece nos dois).
O modelo vem do cache do Hugging Face; nenhum token é lido.
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import os
import random
import re
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

from src.data.extract import gravar_atomico, gravar_jsonl, ler_parcial
from src.eval.token_f1 import normalize, token_f1

log = logging.getLogger("make_qa")

MILHAR = re.compile(
    r"(?<=\d)\.(?=\d{3}\b)"
)  # "3.722" → "3722", para casar com o título
ID_DOC = re.compile(
    r"\d+(?:[.\-]\d+)*(?:[A-Za-z]\b)?"
)  # "3003b", "9A": o tokenizador não separa a letra
ATO = re.compile(
    r"^(.*?nº\s*\d+),\s*\d{1,2}/\d{1,2}/(\d{4})$"
)  # "Despacho nº 3673, 21/09/2026"


# ---------- seleção e prompt ----------


def ler_jsonl(caminho: Path) -> Iterator[dict]:
    yield from ler_parcial(
        caminho
    )  # gerar e conferir retomam de arquivos que podem ter caído no meio


def elegivel(c: dict, p: dict) -> bool:
    """Chunk grande o bastante e que não é só assinatura ou rodapé de autenticação."""
    return c["n_chars"] >= p["min_chars"] and not any(
        s in c["texto"] for s in p["pular_se_contem"]
    )


def selecionar_escala(chunks: list[dict], cfg: dict) -> list[dict]:
    """Todos os chunks elegíveis em ordem aleatória (seed): qualquer começo da lista é uma amostra de
    todo o corpus, então um job cortado no meio ainda deixa um conjunto representativo."""
    bons = [c for c in chunks if elegivel(c, cfg["piloto"])]
    random.Random(cfg["seed"]).shuffle(bons)
    return bons


def ordenar_para_lote(chunks: list[dict], janela: int) -> list[dict]:
    """Ordena por tamanho dentro de janelas de `janela` chunks: o lote tem menos padding e a ordem
    aleatória do conjunto se mantém de janela em janela."""
    return [
        c
        for i in range(0, len(chunks), janela)
        for c in sorted(chunks[i : i + janela], key=lambda c: c["n_chars"])
    ]


def selecionar_piloto(chunks: list[dict], cfg: dict) -> list[dict]:
    p = cfg["piloto"]
    rng = random.Random(cfg["seed"])
    escolhidos = []
    for grupo, n in p["por_grupo"].items():
        bons = [
            c
            for c in chunks
            if f"{c['fonte']}/{c['formato']}" == grupo and elegivel(c, p)
        ]
        if len(bons) < n:
            raise ValueError(
                f"{grupo}: só {len(bons)} chunks elegíveis, o piloto pede {n}"
            )
        # no máximo um chunk por documento, para o piloto ver documentos diferentes
        rng.shuffle(bons)
        vistos: set[str] = set()
        for c in bons:
            if c["doc_id"] not in vistos:
                escolhidos.append(c)
                vistos.add(c["doc_id"])
            if len(vistos) == n:
                break
    return escolhidos


def nome_do_documento(titulo: str | None) -> str:
    """ "Despacho nº 3673, 21/09/2026 · Voto" → "Despacho nº 3673/2026"; "ND 2.1 – Instalações…" → "ND 2.1"."""
    base = (titulo or "").split(" · ")[0].strip(" _–-")
    cabeca = base.split(" – ")[0].strip(" _–-")
    if re.search(r"\d", cabeca):
        base = cabeca
    return ATO.sub(r"\1/\2", base)


def referencia(titulo: str | None, r: dict) -> str:
    """Nome do documento com artigo, para abrir a pergunta: "o Despacho nº 3673/2026", "a ND 2.1"."""
    nome = nome_do_documento(titulo)
    if not nome:
        return r["padrao"]
    primeira = re.split(r"[\s._]", nome, maxsplit=1)[0].lower()
    if primeira in r["feminino"]:
        return f"a {nome}"
    if primeira in r["masculino"]:
        return f"o {nome}"
    return f"{r['padrao']} {nome}"


def prefixar(pergunta: str, ref: str, prefixo: str) -> str:
    """ "Qual é o prazo?" → "Segundo o Despacho nº 3673/2026, qual é o prazo?" (sigla inicial fica como está)."""
    p = pergunta.strip()
    if len(p) > 1 and p[1].islower():
        p = p[0].lower() + p[1:]
    return f"{prefixo} {ref}, {p}"


def mensagens(chunk: dict, cfg: dict) -> list[dict[str, str]]:
    campos = {
        "titulo": chunk.get("titulo") or "",
        "referencia": referencia(chunk.get("titulo"), cfg["referencia"]),
        "secao": chunk.get("secao") or "—",
        "texto": chunk["texto"],
        "n": str(cfg["perguntas_por_chunk"]),
    }
    user = re.sub(
        r"\{(titulo|referencia|secao|texto|n)\}",
        lambda m: campos[m.group(1)],
        cfg["prompt"]["user"],
    )
    return [
        {"role": "system", "content": cfg["prompt"]["system"]},
        {"role": "user", "content": user},
    ]


# ---------- leitura da saída e filtros ----------


OBJETO = re.compile(r"\{[^{}]*\}")


def ler_pares(saida: str) -> list[dict] | None:
    """A lista JSON da saída do modelo (tolera texto e ``` em volta); None se não houver lista válida."""
    ini, fim = saida.find("["), saida.rfind("]")
    if ini < 0 or fim < ini:
        return None
    try:
        dados = json.loads(saida[ini : fim + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(dados, list):
        return None
    return [d for d in dados if isinstance(d, dict)]


def recuperar_pares(saida: str) -> list[dict]:
    """Quando a lista não é JSON válido: cada objeto {...} que for JSON válido sozinho."""
    pares = []
    for m in OBJETO.finditer(saida):
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict):
            pares.append(d)
    return pares


def tokens(texto: str) -> list[str]:
    return normalize(MILHAR.sub("", texto or ""))


def recall(parte: str, todo: str) -> float:
    p = collections.Counter(tokens(parte))
    if not p:
        return 0.0
    return sum((p & collections.Counter(tokens(todo))).values()) / sum(p.values())


def id_do_documento(titulo: str) -> list[str]:
    """Tokens do número do documento; sem número no título, os tokens do nome inteiro."""
    m = ID_DOC.search(MILHAR.sub("", titulo or ""))
    return normalize(m.group(0)) if m else normalize(nome_do_documento(titulo))


def contem_sequencia(seq: list[str], alvo: list[str]) -> bool:
    n = len(seq)
    return n > 0 and any(alvo[i : i + n] == seq for i in range(len(alvo) - n + 1))


PEDE_NUMERO = re.compile(r"\bn[úu]mero\b", re.IGNORECASE)


def limpar_resposta(resposta: str, pergunta: str, limpeza: dict) -> str:
    """Tira "Resposta:" sempre e o rótulo do ato ("Processo nº") só quando a pergunta pede o número.

    Se a pergunta pede o ato ("qual resolução fixa…"), o nome do ato é parte da resposta e fica.
    Nunca deixa a resposta vazia."""
    padroes = list(limpeza.get("prefixos_resposta", []))
    if PEDE_NUMERO.search(pergunta or ""):
        padroes += limpeza.get("rotulos_de_numero", [])
    r = resposta.strip()
    for padrao in padroes:
        limpa = re.sub(padrao, "", r, count=1).strip()
        if limpa:
            r = limpa
    return r


def motivo_rejeicao(par: dict, chunk: dict, f: dict) -> str | None:
    """None se o par passa em todos os filtros; senão, o primeiro motivo."""
    pergunta, resposta, evidencia = (
        str(par.get(k) or "").strip() for k in ("pergunta", "resposta", "evidencia")
    )
    if not pergunta or not resposta:
        return "campo_vazio"
    if f.get("rejeitar_reticencias") and resposta.rstrip().endswith(("...", "…")):
        return "resposta_cortada"
    if len(resposta.split()) > f["max_palavras_resposta"]:
        return "resposta_longa"
    pl = pergunta.lower()
    if any(x in pl for x in f["proibidas_na_pergunta"]):
        return "pergunta_depende_do_trecho"
    if f["exigir_id_do_documento"] and not contem_sequencia(
        id_do_documento(chunk.get("titulo")), tokens(pergunta)
    ):
        return "pergunta_sem_documento"
    if recall(resposta, chunk["texto"]) < f["min_recall_resposta"]:
        return "resposta_fora_do_trecho"
    if f.get("exigir_resposta_literal") and not contem_sequencia(
        tokens(resposta), tokens(chunk["texto"])
    ):
        return "resposta_nao_literal"
    if not evidencia or recall(evidencia, chunk["texto"]) < f["min_recall_evidencia"]:
        return "evidencia_fora_do_trecho"
    if recall(resposta, pergunta) > f["max_resposta_na_pergunta"]:
        return "resposta_repete_pergunta"
    return None


def filtrar(
    brutos: list[dict], chunks: dict[str, dict], cfg: dict
) -> tuple[list[dict], dict[str, Any]]:
    aprovados, motivos, vistas = [], collections.Counter(), set()
    n_pares = json_invalido = recuperados = prefixadas = limpas = 0
    f, r = cfg["filtros"], cfg["referencia"]
    limpeza = cfg.get("limpeza", {})
    for b in brutos:
        pares = ler_pares(b["saida"])
        if pares is None:
            pares = recuperar_pares(b["saida"]) if f["recuperar_json"] else []
            if not pares:
                json_invalido += 1
                continue
            recuperados += 1
        chunk = chunks[b["chunk_id"]]
        for i, par in enumerate(pares):
            n_pares += 1
            resposta = str(par.get("resposta") or "").strip()
            pergunta_bruta = str(par.get("pergunta") or "")
            if (
                resposta
                and (limpa := limpar_resposta(resposta, pergunta_bruta, limpeza))
                != resposta
            ):
                par = {**par, "resposta": limpa}
                limpas += 1
            pergunta = str(par.get("pergunta") or "").strip()
            if (
                f["prefixar_sem_documento"]
                and pergunta
                and not contem_sequencia(
                    id_do_documento(chunk.get("titulo")), tokens(pergunta)
                )
            ):
                par = {
                    **par,
                    "pergunta": prefixar(
                        pergunta, referencia(chunk.get("titulo"), r), r["prefixo"]
                    ),
                }
                prefixadas += 1
            motivo = motivo_rejeicao(par, chunk, f)
            chave = " ".join(tokens(str(par.get("pergunta"))))
            if motivo is None and chave in vistas:
                motivo = "duplicada"
            if motivo:
                motivos[motivo] += 1
                continue
            vistas.add(chave)
            aprovados.append(
                {
                    "id": f"{b['chunk_id']}~{b['gerador']}~{i}",
                    "chunk_id": b["chunk_id"],
                    "doc_id": chunk["doc_id"],
                    "fonte": chunk["fonte"],
                    "gerador": b["gerador"],
                    "pergunta": " ".join(str(par["pergunta"]).split()),
                    "resposta": " ".join(str(par["resposta"]).split()),
                    "evidencia": " ".join(str(par["evidencia"]).split()),
                }
            )
    palavras = sorted(len(a["resposta"].split()) for a in aprovados)
    stats = {
        "chunks": len(brutos),
        "json_invalido": json_invalido,
        "json_recuperado": recuperados,
        "pares_brutos": n_pares,
        "aprovados": len(aprovados),
        "taxa_aprovacao": round(len(aprovados) / n_pares, 3) if n_pares else 0.0,
        "prefixadas": prefixadas,
        "respostas_limpas": limpas,
        "rejeitados_por_motivo": dict(motivos.most_common()),
        "palavras_resposta_mediana": palavras[len(palavras) // 2] if palavras else 0,
    }
    return aprovados, stats


def mensagens_ida_volta(par: dict, chunk: dict, cfg: dict) -> list[dict[str, str]]:
    iv = cfg["ida_volta"]
    user = (
        iv["user"]
        .replace("{texto}", chunk["texto"])
        .replace("{pergunta}", par["pergunta"])
    )
    return [
        {"role": "system", "content": iv["system"]},
        {"role": "user", "content": user},
    ]


def conferir_pares(
    pares: list[dict], chunks: dict[str, dict], cfg: dict, responder: Any
) -> tuple[list[dict], dict[str, Any]]:
    """Ida e volta: `responder(mensagens, par) -> texto` responde lendo o chunk; fica o par com F1 >= min_f1."""
    minimo = cfg["ida_volta"]["min_f1"]
    mantidos, f1s, falhas = [], [], 0
    for par in pares:
        msgs = mensagens_ida_volta(par, chunks[par["chunk_id"]], cfg)
        try:
            volta = " ".join(str(responder(msgs, par)).split())
        except Exception as exc:  # noqa: BLE001 — um par ruim (ex.: OOM num chunk longo) não derruba os outros
            log.error(
                "%s: ida e volta falhou: %s: %s", par["id"], type(exc).__name__, exc
            )
            falhas += 1
            continue
        f1 = token_f1(volta, par["resposta"])
        f1s.append(f1)
        if f1 >= minimo:
            mantidos.append(
                {**par, "resposta_ida_volta": volta, "f1_ida_volta": round(f1, 3)}
            )
    f1s.sort()
    stats = {
        "conferidos": len(pares),
        "mantidos": len(mantidos),
        "taxa": round(len(mantidos) / len(pares), 3) if pares else 0.0,
        "f1_mediano": round(f1s[len(f1s) // 2], 3) if f1s else 0.0,
        "min_f1": minimo,
        "falhas": falhas,
    }
    return mantidos, stats


# ---------- geração (VM) ----------


def carregar_gerador(
    cfg: dict, nome: str, snapshot: str | None
) -> tuple[Any, Any, list[int]]:
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        os.environ.pop(k, None)  # o modelo vem do cache; nenhum token chega ao processo
    import torch
    from huggingface_hub import snapshot_download

    from src.infer.predict import ids_de_parada
    from src.model.load import carregar

    g = cfg["geradores"][nome]
    torch.manual_seed(cfg["seed"])
    padroes = ["*.json", "*.safetensors", "*.jinja", "tokenizer*", "*.txt"]
    snap = (
        Path(snapshot)
        if snapshot
        else Path(
            snapshot_download(
                g["model"], revision=g["revision"], token=False, allow_patterns=padroes
            )
        )
    )
    t0 = time.perf_counter()
    model, tok, info = carregar(snap, device=cfg["device"], dtype=cfg["dtype"])
    log.info(
        "%s carregado em %.1f s (%s)",
        nome,
        time.perf_counter() - t0,
        json.dumps(info, ensure_ascii=False)[:200],
    )
    return model, tok, ids_de_parada(tok, g["stop_tokens"])


def gerar_varios(
    model: Any,
    tok: Any,
    conversas: list[list[dict[str, str]]],
    max_new_tokens: int,
    stop: list[int],
    device: str,
    ids: list[str],
) -> list[tuple[str, int, bool] | None]:
    """Um lote de uma vez; se o lote falhar (ex.: falta de memória num lote de chunks longos), refaz um
    por um. Quem falhar sozinho volta como None e fica para a retomada."""
    from src.infer.predict import gerar as gerar_um
    from src.infer.predict import gerar_lote

    if len(conversas) > 1:
        try:
            return list(gerar_lote(model, tok, conversas, max_new_tokens, stop, device))
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "lote de %d falhou (%s: %s); refazendo um por um",
                len(conversas),
                type(exc).__name__,
                exc,
            )
            _liberar_memoria()
    saida: list[tuple[str, int, bool] | None] = []
    for msgs, i in zip(conversas, ids, strict=True):
        try:
            saida.append(gerar_um(model, tok, msgs, max_new_tokens, stop, device))
        except Exception as exc:  # noqa: BLE001 — um item ruim não derruba os outros
            log.error("%s falhou: %s: %s", i, type(exc).__name__, exc)
            _liberar_memoria()
            saida.append(None)
    return saida


def _liberar_memoria() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def conferir(
    cfg: dict,
    nome: str,
    pares: list[dict],
    chunks: dict[str, dict],
    parcial: Path,
    snapshot: str | None,
) -> tuple[list[dict], dict[str, Any]]:
    """Respostas de ida e volta, uma linha por par em `parcial` (retoma de onde parou)."""
    feitas = (
        {r["id"]: r["volta"] for r in ler_jsonl(parcial)} if parcial.exists() else {}
    )
    faltam = [p for p in pares if p["id"] not in feitas]
    log.info(
        "%s: %d pares, %d já conferidos, %d faltam",
        nome,
        len(pares),
        len(feitas),
        len(faltam),
    )
    if faltam:
        model, tok, stop = carregar_gerador(cfg, nome, snapshot)
        parcial.parent.mkdir(parents=True, exist_ok=True)
        n_lote = int(cfg.get("lote", 1))
        feitos_agora = 0
        with parcial.open("a", encoding="utf-8") as fp:
            for k in range(0, len(faltam), n_lote):
                lote = faltam[k : k + n_lote]
                t = time.perf_counter()
                res = gerar_varios(
                    model,
                    tok,
                    [mensagens_ida_volta(p, chunks[p["chunk_id"]], cfg) for p in lote],
                    cfg["ida_volta"]["max_new_tokens"],
                    stop,
                    cfg["device"],
                    [p["id"] for p in lote],
                )
                for par, r in zip(lote, res, strict=True):
                    if r is None:
                        continue
                    feitas[par["id"]] = r[0]
                    fp.write(
                        json.dumps({"id": par["id"], "volta": r[0]}, ensure_ascii=False)
                        + "\n"
                    )
                    feitos_agora += 1
                fp.flush()
                log.info(
                    "%d/%d pares (lote de %d em %.1f s)",
                    feitos_agora,
                    len(faltam),
                    len(lote),
                    time.perf_counter() - t,
                )
    respondidos = [
        p for p in pares if p["id"] in feitas
    ]  # os que falharam ficam para a retomada
    return conferir_pares(
        respondidos, chunks, cfg, lambda _msgs, par: feitas[par["id"]]
    )


def gerar(
    cfg: dict, nome: str, chunks: list[dict], saida: Path, snapshot: str | None
) -> None:
    feitos = {r["chunk_id"] for r in ler_jsonl(saida)} if saida.exists() else set()
    faltam = [c for c in chunks if c["id"] not in feitos]
    log.info(
        "%s: %d chunks, %d já feitos, %d faltam",
        nome,
        len(chunks),
        len(feitos),
        len(faltam),
    )
    if not faltam:
        return
    n_lote = int(cfg.get("lote", 1))
    if n_lote > 1:
        faltam = ordenar_para_lote(faltam, int(cfg.get("janela_ordem", 256)))
    model, tok, stop = carregar_gerador(cfg, nome, snapshot)
    saida.parent.mkdir(parents=True, exist_ok=True)
    feitos_agora, t0 = 0, time.perf_counter()
    with saida.open("a", encoding="utf-8") as fp:
        for k in range(0, len(faltam), n_lote):
            lote = faltam[k : k + n_lote]
            t = time.perf_counter()
            res = gerar_varios(
                model,
                tok,
                [mensagens(c, cfg) for c in lote],
                cfg["max_new_tokens"],
                stop,
                cfg["device"],
                [c["id"] for c in lote],
            )
            s_lote = round(time.perf_counter() - t, 1)
            for c, r in zip(lote, res, strict=True):
                if r is None:
                    continue
                txt, n, parou = r
                linha = {
                    "chunk_id": c["id"],
                    "gerador": nome,
                    "saida": txt,
                    "tokens": n,
                    "parou": parou,
                    "s": s_lote,
                }
                fp.write(json.dumps(linha, ensure_ascii=False) + "\n")
                feitos_agora += 1
            fp.flush()
            ritmo = (time.perf_counter() - t0) / max(feitos_agora, 1)
            log.info(
                "%d/%d chunks (lote de %d em %.1f s; %.1f s/chunk; faltam ~%.0f min)",
                feitos_agora,
                len(faltam),
                len(lote),
                s_lote,
                ritmo,
                ritmo * (len(faltam) - feitos_agora) / 60,
            )


# ---------- split ----------


def dividir_por_documento(
    pares: list[dict], frac_val: float, seed: int
) -> tuple[list[dict], list[dict]]:
    """~frac_val dos documentos de cada fonte vão inteiros para a validação; nenhum documento fica nos
    dois lados (pergunta do mesmo documento no treino vazaria a resposta)."""
    rng = random.Random(seed)
    val_docs: set[str] = set()
    for fonte in sorted({p["fonte"] for p in pares}):
        docs = sorted({p["doc_id"] for p in pares if p["fonte"] == fonte})
        rng.shuffle(docs)
        val_docs.update(docs[: max(1, round(len(docs) * frac_val))])
    treino = [p for p in pares if p["doc_id"] not in val_docs]
    val = [p for p in pares if p["doc_id"] in val_docs]
    return treino, val


def separar_vistos(
    treino: list[dict], frac: float, seed: int
) -> tuple[list[dict], list[dict]]:
    """~frac dos pares de treino de cada fonte saem do treino, mas os documentos deles continuam lá:
    mede se o modelo guarda fatos de documentos que viu (o que o Kaggle pergunta). Corta por par, não
    por chunk: o modelo só aprende pelos pares, então um fato só é "visto" se outro par o cobre."""
    rng = random.Random(seed)
    fora: set[str] = set()
    for fonte in sorted({p["fonte"] for p in treino}):
        ids = sorted(p["id"] for p in treino if p["fonte"] == fonte)
        rng.shuffle(ids)
        fora.update(ids[: round(len(ids) * frac)])
    resto = [p for p in treino if p["id"] not in fora]
    vistos = [p for p in treino if p["id"] in fora]
    return resto, vistos


def stats_vistos(resto: list[dict], vistos: list[dict]) -> dict[str, Any]:
    docs, chunks = {p["doc_id"] for p in resto}, {p["chunk_id"] for p in resto}
    return {
        "pares": len(vistos),
        "por_fonte": dict(collections.Counter(p["fonte"] for p in vistos)),
        "doc_no_treino": sum(p["doc_id"] in docs for p in vistos),
        "chunk_no_treino": sum(p["chunk_id"] in chunks for p in vistos),
        "treino_restante": len(resto),
    }


CAMPOS_SPLIT = ("id", "pergunta", "resposta", "doc_id", "chunk_id", "fonte")


def stats_split(treino: list[dict], val: list[dict]) -> dict[str, Any]:
    def lado(ps: list[dict]) -> dict[str, Any]:
        palavras = sorted(len(p["resposta"].split()) for p in ps)
        return {
            "pares": len(ps),
            "documentos": len({p["doc_id"] for p in ps}),
            "por_fonte": dict(collections.Counter(p["fonte"] for p in ps)),
            "palavras_resposta_mediana": palavras[len(palavras) // 2] if ps else 0,
            "palavras_resposta_hist": dict(
                sorted(collections.Counter(min(n, 16) for n in palavras).items())
            ),
        }

    comuns = {p["doc_id"] for p in treino} & {p["doc_id"] for p in val}
    return {"treino": lado(treino), "val": lado(val), "docs_nos_dois": len(comuns)}


# ---------- CLI ----------


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument(
        "etapa",
        choices=["piloto", "escala", "prompt", "gerar", "filtrar", "conferir", "split"],
    )
    ap.add_argument(
        "--conjunto",
        choices=["piloto", "escala"],
        default="piloto",
        help="chunks do piloto (padrão) ou da escala (Etapa D)",
    )
    ap.add_argument("--gerador", help="nome em configs/qa.yaml (geradores)")
    ap.add_argument("--limit", type=int, help="só os N primeiros chunks do conjunto")
    ap.add_argument(
        "--lote", type=int, help="sobrepõe `lote` da config (teste de velocidade)"
    )
    ap.add_argument(
        "--snapshot", help="pasta local do modelo (padrão: cache do Hugging Face)"
    )
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    piloto = Path(cfg["piloto_chunks"])
    if a.lote:
        cfg["lote"] = a.lote
    if a.conjunto == "escala":
        piloto = Path(cfg["escala"]["chunks"])
        cfg["saida_dir"] = cfg["escala"]["saida_dir"]

    if a.etapa == "piloto":
        escolhidos = selecionar_piloto(list(ler_jsonl(Path(cfg["chunks"]))), cfg)
        gravar_jsonl(piloto, escolhidos)
        log.info(
            "%d chunks do piloto → %s: %s",
            len(escolhidos),
            piloto,
            dict(
                collections.Counter(f"{c['fonte']}/{c['formato']}" for c in escolhidos)
            ),
        )
        return 0

    if a.etapa == "escala":
        escolhidos = selecionar_escala(list(ler_jsonl(Path(cfg["chunks"]))), cfg)
        gravar_jsonl(Path(cfg["escala"]["chunks"]), escolhidos)
        log.info(
            "%d chunks da escala (ordem aleatória, seed %d) → %s: %s",
            len(escolhidos),
            cfg["seed"],
            cfg["escala"]["chunks"],
            dict(
                collections.Counter(f"{c['fonte']}/{c['formato']}" for c in escolhidos)
            ),
        )
        return 0

    chunks = list(ler_jsonl(piloto))[: a.limit] if a.limit else list(ler_jsonl(piloto))
    if a.etapa == "prompt":
        for c in chunks:
            for m in mensagens(c, cfg):
                print(f"--- {m['role']} ---\n{m['content']}")
        return 0
    if a.gerador not in cfg["geradores"]:
        ap.error(f"--gerador precisa ser um de: {', '.join(cfg['geradores'])}")
    sufixo = f"_limit{a.limit}" if a.limit else ""
    raw = Path(cfg["saida_dir"]) / f"qa_raw_{a.gerador}{sufixo}.jsonl"
    if a.etapa == "gerar":
        gerar(cfg, a.gerador, chunks, raw, a.snapshot)
        return 0
    por_id = {c["id"]: c for c in chunks}
    base = Path(cfg["saida_dir"]) / f"qa_{a.gerador}{sufixo}"
    if a.etapa == "split":
        sp = cfg["split"]
        pares = list(ler_jsonl(base.with_name(base.name + "_conferido.jsonl")))
        treino, val = dividir_por_documento(pares, sp["frac_val_docs"], cfg["seed"])

        def so(ps: list[dict]) -> list[dict]:
            return [{k: p[k] for k in CAMPOS_SPLIT} for p in ps]

        gravar_jsonl(Path(sp["train"]), so(treino))
        gravar_jsonl(Path(sp["val"]), so(val))
        st = stats_split(treino, val)
        if sp.get("frac_val_vistos"):
            resto, vistos = separar_vistos(treino, sp["frac_val_vistos"], cfg["seed"])
            gravar_jsonl(Path(sp["train_menos_vistos"]), so(resto))
            gravar_jsonl(Path(sp["val_vistos"]), so(vistos))
            st["val_vistos"] = stats_vistos(resto, vistos)
        if sp.get("tudo"):  # modelo final (MVP 6 D): treino + validação, sem medida local possível
            gravar_jsonl(Path(sp["tudo"]), so(treino + val))
            st["tudo"] = len(treino) + len(val)
        gravar_atomico(
            Path(sp["train"]).with_name("qa_split_stats.json"),
            json.dumps(st, ensure_ascii=False, indent=2) + "\n",
        )
        log.info("split: %s", json.dumps(st, ensure_ascii=False))
        return 0
    if a.etapa == "conferir":
        pares = list(ler_jsonl(base.with_suffix(".jsonl")))
        parcial = base.with_name(base.name + "_ida_volta.parcial.jsonl")
        mantidos, stats = conferir(cfg, a.gerador, pares, por_id, parcial, a.snapshot)
        gravar_jsonl(base.with_name(base.name + "_conferido.jsonl"), mantidos)
        gravar_atomico(
            base.with_name(base.name + "_conferido_stats.json"),
            json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
        )
        log.info("%s ida e volta: %s", a.gerador, json.dumps(stats, ensure_ascii=False))
        return 0
    brutos = [b for b in ler_jsonl(raw) if b["chunk_id"] in por_id]
    aprovados, stats = filtrar(brutos, por_id, cfg)
    gravar_jsonl(base.with_suffix(".jsonl"), aprovados)
    gravar_atomico(
        base.with_name(base.name + "_stats.json"),
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
    )
    log.info("%s: %s", a.gerador, json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
