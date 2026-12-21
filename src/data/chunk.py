"""Chunking v1: data/interim/docs.jsonl → data/interim/chunks.jsonl (MVP 4, Etapa B).

  python -m src.data.chunk --config configs/data.yaml --limit 5   # 5 documentos por fonte × formato
  python -m src.data.chunk --config configs/data.yaml

Cada chunk é a entrada do gerador de pares: um trecho de até `chunk.max_chars` caracteres, com o título do
documento e a seção onde começa, para a pergunta gerada poder dizer de que documento fala.

- Blocos: parágrafos (separados por linha em branco). Bloco maior que o máximo é quebrado por linha, depois
  por frase e, em último caso, por palavra. Linha de tabela nunca é partida ao meio se couber inteira.
- Os blocos são somados até o máximo. Já com `corte_preferido` do máximo, o chunk fecha antes de um título
  Markdown ou de um "Art. N", para não começar artigo ou seção no fim de um chunk.
- Resto menor que `min_chars` junta no chunk anterior.
- Tabela (linhas com "|"): o chunk que começa no meio dela leva no começo o título da tabela e a linha de
  cabeçalho (campo `contexto`), dentro de `contexto_tabela` × max. Sem isso o gerador não sabe o que é cada
  coluna e escolhe uma célula ambígua (piloto, rodada 1).
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import re
import statistics
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

from src.data.extract import aplicar_limite, gravar_atomico, gravar_jsonl

log = logging.getLogger("chunk")

TITULO = re.compile(
    r"^(#{1,6} \S|Art\.\s*\d|CAP[IÍ]TULO\s|SE[CÇ][AÃ]O\s)", re.IGNORECASE
)
FRASE = re.compile(r"(?<=[.;:!?])\s+(?=[A-ZÀ-Ý0-9(])")
SEPARADOR = re.compile(r"^\|?\s*:?-{3,}")  # "| --- | --- |" da tabela Markdown
LEGENDA = re.compile(r"^(#{1,6}\s*)?(tabela|quadro|anexo)\b", re.IGNORECASE)
TITULO_MAX = 200


def eh_tabela(bloco: str) -> bool:
    """Toda linha é linha de tabela: começa com "|" (Markdown) ou tem " | " entre células (docx)."""
    linhas = [ln.strip() for ln in bloco.splitlines() if ln.strip()]
    return bool(linhas) and all(ln.startswith("|") or " | " in ln for ln in linhas)


CABECALHO_EXTRA_MAX = (
    3  # linhas de cabeçalho depois do "| --- |" (tabela com colspan/rowspan)
)


def _celulas(linha: str) -> list[str]:
    return [c.strip() for c in linha.strip().strip("|").split("|")]


def continua_cabecalho(linha: str, primeira: str) -> bool:
    """Linha depois do "| --- |" que ainda é cabeçalho: a extração repete o texto do rowspan, então a
    1ª célula é igual à do cabeçalho; ou a 1ª célula vem vazia e não há número na linha."""
    if not linha.startswith("|"):
        return False
    cel, cab = _celulas(linha), _celulas(primeira)
    return cel[0] == cab[0] != "" or (cel[0] == "" and not re.search(r"\d", linha))


def cabecalho_de(bloco: str) -> str:
    """Primeira linha da tabela; na Markdown, com a linha "| --- |" e as linhas de cabeçalho seguintes
    (TUSD/TE, unidades), que dizem o que é cada coluna quando o cabeçalho tem mais de uma linha."""
    linhas = bloco.strip().splitlines()
    if not (
        len(linhas) > 1
        and linhas[0].startswith("|")
        and SEPARADOR.match(linhas[1].strip())
    ):
        return linhas[0]
    fim = 2
    while (
        fim < len(linhas)
        and fim - 2 < CABECALHO_EXTRA_MAX
        and continua_cabecalho(linhas[fim].strip(), linhas[0])
    ):
        fim += 1
    if fim == 2:
        return "\n".join(linhas[:2])
    return fundir_cabecalho([linhas[0], *linhas[2:fim]]) + "\n" + linhas[1]


def fundir_cabecalho(linhas: list[str]) -> str:
    """Várias linhas de cabeçalho → uma, coluna a coluna, sem repetir texto: "APLICAÇÃO TUSD R$/kW"."""
    tabela = [_celulas(ln) for ln in linhas]
    n = max(len(t) for t in tabela)
    colunas = []
    for j in range(n):
        partes: list[str] = []
        for t in tabela:
            if j < len(t) and t[j] and t[j] not in partes:
                partes.append(t[j])
        colunas.append(" ".join(partes))
    return "| " + " | ".join(colunas) + " |"


def cabecalho_simples_de(bloco: str) -> str:
    """Só a 1ª linha (com "| --- |" na Markdown): o cabeçalho de antes, para tabela larga demais."""
    linhas = bloco.strip().splitlines()
    if (
        len(linhas) > 1
        and linhas[0].startswith("|")
        and SEPARADOR.match(linhas[1].strip())
    ):
        return "\n".join(linhas[:2])
    return linhas[0]


def tem_cabecalho_proprio(bloco: str) -> bool:
    linhas = bloco.strip().splitlines()
    return (
        len(linhas) > 1
        and linhas[0].startswith("|")
        and bool(SEPARADOR.match(linhas[1].strip()))
    )


def contexto_de(titulo: str | None, cabecalhos: list[str], orcamento: int) -> str:
    """Para cada cabeçalho, do mais informativo ao mais curto: título + cabeçalho se couber no
    orçamento, senão só o cabeçalho. Nada coube: contexto vazio."""
    for cab in dict.fromkeys(c for c in cabecalhos if c):
        for ctx in ([f"{titulo}\n\n{cab}"] if titulo else []) + [cab]:
            if len(ctx) <= orcamento:
                return ctx
    return ""


def _quebrar(texto: str, maximo: int, sep: str) -> list[str]:
    """Divide `texto` em pedaços de até `maximo`, juntando as partes de volta com `sep`."""
    pedacos: list[str] = []
    atual = ""
    for parte in texto.split(sep) if sep else [texto]:
        candidato = f"{atual}{sep}{parte}" if atual else parte
        if len(candidato) <= maximo:
            atual = candidato
            continue
        if atual:
            pedacos.append(atual)
        atual = parte
    if atual:
        pedacos.append(atual)
    return pedacos


def blocos(texto: str, maximo: int, reserva_tabela: int = 0) -> list[str]:
    """Parágrafos do texto, cada um com no máximo `maximo` caracteres.

    Tabela partida por linha usa `maximo - reserva_tabela`, para caber o contexto no chunk seguinte."""
    saida: list[str] = []
    for par in re.split(r"\n\s*\n", texto):
        par = par.strip()
        if not par:
            continue
        if len(par) <= maximo:
            saida.append(par)
            continue
        limite = maximo - reserva_tabela if eh_tabela(par) else maximo
        for linha in _quebrar(par, limite, "\n"):
            if len(linha) <= maximo:
                saida.append(linha)
                continue
            for frase in _quebrar_frases(linha, maximo):
                saida.extend(
                    _quebrar(frase, maximo, " ") if len(frase) > maximo else [frase]
                )
    # uma palavra sozinha maior que o máximo (sem espaço) é cortada à força
    return [b[i : i + maximo] for b in saida for i in range(0, len(b), maximo)]


def _quebrar_frases(linha: str, maximo: int) -> list[str]:
    pedacos: list[str] = []
    atual = ""
    for frase in FRASE.split(linha):
        candidato = f"{atual} {frase}" if atual else frase
        if len(candidato) <= maximo:
            atual = candidato
            continue
        if atual:
            pedacos.append(atual)
        atual = frase
    if atual:
        pedacos.append(atual)
    return pedacos


def secao_de(bloco: str) -> str | None:
    primeira = bloco.lstrip().split("\n", 1)[0].strip()
    return primeira.lstrip("#").strip()[:120] if TITULO.match(primeira) else None


def chunks_do_doc(doc: dict, cfg: dict) -> list[dict]:
    c = cfg["chunk"]
    maximo, minimo, preferido = (
        c["max_chars"],
        c["min_chars"],
        c["corte_preferido"] * c["max_chars"],
    )
    orcamento = int(c.get("contexto_tabela", 0) * maximo)
    grupos: list[tuple[list[str], str | None, str]] = []
    atual: list[str] = []
    tam = 0
    secao: str | None = None  # a última seção vista até o começo do chunk atual
    secao_inicio: str | None = None
    ctx_atual = ""
    anterior: str | None = None  # bloco antes da tabela: candidato a título dela
    tab_titulo: str | None = None
    tab_cabs: list[str] = []
    na_tabela = False
    for b in blocos(doc["texto"], maximo, orcamento):
        tabela = eh_tabela(b)
        # bloco com "| --- |" na 2ª linha é uma tabela nova, mesmo colada na anterior
        nova_tabela = tabela and (not na_tabela or tem_cabecalho_proprio(b))
        continua = tabela and not nova_tabela
        if nova_tabela:
            # fundido (diz o que é cada coluna) e, se ele não couber, a 1ª linha da tabela
            tab_cabs = [cabecalho_de(b), cabecalho_simples_de(b)]
            legenda = (
                anterior and len(anterior) <= TITULO_MAX and LEGENDA.match(anterior)
            )
            tab_titulo = anterior if legenda else None
        na_tabela, anterior = tabela, b
        nova = secao_de(b)
        cabe = tam + len(b) + (2 if atual else 0) <= maximo
        if atual and (not cabe or (nova and tam >= preferido)):
            grupos.append((atual, secao_inicio, ctx_atual))
            atual, tam = [], 0
        if nova:
            secao = nova
        if not atual:
            secao_inicio = secao
            ctx_atual = contexto_de(tab_titulo, tab_cabs, orcamento) if continua else ""
            if ctx_atual and len(ctx_atual) + 2 + len(b) > maximo:
                ctx_atual = (
                    ""  # linha de tabela enorme: o limite vale mais que o contexto
                )
            tam = len(ctx_atual) + 2 if ctx_atual else 0
        atual.append(b)
        tam += len(b) + (2 if len(atual) > 1 else 0)
    if atual:
        if grupos and tam < minimo:
            grupos[-1][0].extend(atual)  # resto pequeno junta no anterior
        else:
            grupos.append((atual, secao_inicio, ctx_atual))
    textos = ["\n\n".join(([ctx] if ctx else []) + partes) for partes, _, ctx in grupos]
    return [
        {
            "id": f"{doc['id']}#{i}",
            "doc_id": doc["id"],
            "fonte": doc["fonte"],
            "formato": doc["formato"],
            "tipo": doc.get("tipo"),
            "titulo": doc.get("titulo"),
            "secao": sec,
            "ordem": i,
            "contexto": ctx,
            "texto": texto,
            "n_chars": len(texto),
        }
        for i, ((_, sec, ctx), texto) in enumerate(zip(grupos, textos))
    ]


def ler_docs(caminho: Path) -> Iterator[dict]:
    with caminho.open(encoding="utf-8") as f:
        for linha in f:
            if linha.strip():
                yield json.loads(linha)


def estatisticas(docs: list[dict], chunks: list[dict], cfg: dict) -> dict[str, Any]:
    por_doc = collections.Counter(ch["doc_id"] for ch in chunks)
    grupos: dict[str, dict] = {}
    for g in sorted({f"{d['fonte']}/{d['formato']}" for d in docs}):
        cs = [ch["n_chars"] for ch in chunks if f"{ch['fonte']}/{ch['formato']}" == g]
        grupos[g] = {
            "docs": sum(1 for d in docs if f"{d['fonte']}/{d['formato']}" == g),
            "chunks": len(cs),
            "chars_mediana": statistics.median(cs) if cs else 0,
            "chars_max": max(cs, default=0),
        }
    limite = cfg["chunk"]["max_chars"] + cfg["chunk"]["min_chars"]
    return {
        "docs": len(docs),
        "docs_sem_chunk": sum(1 for d in docs if d["id"] not in por_doc),
        "chunks": len(chunks),
        "acima_do_limite": sum(1 for ch in chunks if ch["n_chars"] > limite),
        "com_secao": sum(1 for ch in chunks if ch["secao"]),
        "com_contexto_tabela": sum(1 for ch in chunks if ch.get("contexto")),
        "grupos": grupos,
    }


def main() -> int:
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
        "--limit", type=int, default=None, help="documentos por fonte × formato"
    )
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    c = cfg["chunk"]

    docs = list(ler_docs(Path(c["entrada"])))
    if args.limit:
        docs = [
            d
            for _, d, _ in aplicar_limite(
                [(d["fonte"], d, d["formato"]) for d in docs], args.limit
            )
        ]
    chunks = [ch for d in docs for ch in chunks_do_doc(d, cfg)]

    sufixo = f"_limit{args.limit}" if args.limit else ""
    out, stats_path = Path(c["out"]), Path(c["stats"])
    out = out.with_name(f"{out.stem}{sufixo}{out.suffix}")
    stats_path = stats_path.with_name(f"{stats_path.stem}{sufixo}{stats_path.suffix}")
    gravar_jsonl(out, chunks)
    st = estatisticas(docs, chunks, cfg)
    gravar_atomico(stats_path, json.dumps(st, ensure_ascii=False, indent=2) + "\n")
    for g, s in st["grupos"].items():
        log.info(
            "%-12s docs=%4d chunks=%5d mediana=%5d max=%5d",
            g,
            s["docs"],
            s["chunks"],
            s["chars_mediana"],
            s["chars_max"],
        )
    log.info(
        "total: %d chunks de %d documentos (%d sem chunk, %d acima do limite) → %s",
        st["chunks"],
        st["docs"],
        st["docs_sem_chunk"],
        st["acima_do_limite"],
        out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
