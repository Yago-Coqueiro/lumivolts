"""Extração v0: data/raw (ANEEL e CEMIG) → data/interim/docs.jsonl, um extrator por formato (ADR-0003).

  python -m src.data.extract --config configs/data.yaml --limit 3   # 3 arquivos por fonte × formato
  python -m src.data.extract --config configs/data.yaml

- ANEEL .json: o ato (texto em `corpo` + metadados). Os anexos (.pdf/.docx) viram documentos ligados ao ato.
- CEMIG .md: extração pronta com tabelas HTML → texto. O PDF da CEMIG só entra se não houver .md de mesmo
  nome, ou se o .md falhar.
- O formato vem do conteúdo (`%PDF`, `PK`, `{`), não da extensão: há um .doc que é docx.
- Falha em um arquivo não para a extração: vai para `falhas` com o motivo. Arquivos de terceiros: tamanho
  e páginas têm teto (configs/data.yaml, `limites`).
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import re
import statistics
import unicodedata
from collections.abc import Iterator
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

log = logging.getLogger("extract")


# ---------- texto ----------


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def limpar_espacos(texto: str) -> str:
    """Espaços repetidos viram um; linhas aparadas; no máximo uma linha em branco seguida."""
    linhas = [re.sub(r"[ \t ]+", " ", ln).strip() for ln in nfc(texto).splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(linhas)).strip()


LIGADURAS = {c: unicodedata.normalize("NFKC", c) for c in "ﬀﬁﬂﬃﬄﬅﬆ"}
LINK_MD = re.compile(r"\[([^\]]*)\]\((?:https?://|/)[^)\s]*\)")
BARRA_TI = re.compile(r"\b([A-Za-zÀ-ÿ]+)/([a-zà-ÿ]+)\b")


def normalizar(texto: str) -> str:
    """Ligaduras tipográficas (ﬁ → fi) e links Markdown ([957](https://…) → 957). Não mexe em º, ª, ²."""
    return LINK_MD.sub(r"\1", texto.translate(str.maketrans(LIGADURAS)))


def vocabulario(textos: list[str]) -> set[str]:
    return {w for t in textos for w in re.findall(r"[a-zà-ÿ]+", t.lower())}


def corrigir_barra_ti(texto: str, vocab: set[str], nao_ti: set[str]) -> str:
    """Fonte dos PDFs do SEI troca a ligadura "ti" por "/": u/lidade → utilidade, Mar/ns → Martins.
    Só troca quando a palavra com "ti" existe em outro lugar do corpus (e/ou, kV/A e siglas ficam)."""

    def troca(m: re.Match) -> str:
        a, b = m.group(1), m.group(2)
        if a.lower() in nao_ti or b in nao_ti or (a + "ti" + b).lower() not in vocab:
            return m.group(0)
        return a + "ti" + b

    return BARRA_TI.sub(troca, texto)


def chave_linha(linha: str) -> str:
    """Forma de comparar: espaços colapsados, minúsculas e números viram # ("Página 3" = "Página 7")."""
    return re.sub(r"\d+", "#", " ".join(linha.split()).lower())


def remover_repetidas_por_pagina(
    paginas: list[str], frac: float, min_paginas: int, max_chars: int, bordas: int = 3
) -> list[str]:
    """Tira as linhas curtas das bordas (primeiras/últimas `bordas` linhas) que se repetem em pelo menos
    `frac` das páginas. Só nas bordas: no meio da página, linhas que diferem só no número são corpo."""
    if len(paginas) < min_paginas:
        return paginas

    def indices_borda(linhas: list[str]) -> set[int]:
        cheias = [i for i, ln in enumerate(linhas) if ln.strip()]
        return set(cheias[:bordas] + cheias[-bordas:])

    contagem: collections.Counter = collections.Counter()
    for pg in paginas:
        linhas = pg.splitlines()
        contagem.update(
            {
                chave_linha(linhas[i])
                for i in indices_borda(linhas)
                if len(linhas[i].strip()) <= max_chars
            }
        )
    repetidas = {k for k, n in contagem.items() if n >= frac * len(paginas)}
    saida = []
    for pg in paginas:
        linhas = pg.splitlines()
        borda = indices_borda(linhas)
        saida.append(
            "\n".join(
                ln
                for i, ln in enumerate(linhas)
                if not (i in borda and chave_linha(ln) in repetidas)
            )
        )
    return saida


def remover_repetidas(texto: str, min_vezes: int, max_chars: int, sep: str) -> str:
    """Sem páginas (os .md): tira linhas curtas idênticas que se repetem pelo menos `min_vezes`.
    Comparação exata (sem trocar números) e linhas de tabela nunca saem: senão linhas numéricas
    diferentes ("13,8 | 2,5") e cabeçalhos de tabela repetidos ("ITEM | QUANT. | DESCRIÇÃO") somem."""
    linhas = texto.splitlines()

    def candidata(ln: str) -> bool:
        return 0 < len(ln.strip()) <= max_chars and sep.strip() not in ln

    contagem = collections.Counter(ln.strip().lower() for ln in linhas if candidata(ln))
    repetidas = {k for k, n in contagem.items() if n >= min_vezes}
    return "\n".join(
        ln for ln in linhas if not (candidata(ln) and ln.strip().lower() in repetidas)
    )


FORMULA_BLOCO = re.compile(
    r"^[ \t]*\$\$[ \t]*\n(.*?)\n[ \t]*\$\$[ \t]*$", re.MULTILINE | re.DOTALL
)
FORMULA_LINHA = re.compile(r"^[ \t]*\$[^\n]*\$[ \t]*$", re.MULTILINE)
TOKEN_REPETIDO = re.compile(
    r"\b(\w+)(?:\s+\1\b){7,}"
)  # "MÁS MÁS MÁS …" (8+ vezes seguidas) do OCR
TRACOS = re.compile(r"(?:[—–-][ \t]*){6,}")
TEM_ALFANUM = re.compile(r"[0-9A-Za-zÀ-ÿ]")


def remover_lixo_ocr(texto: str, sep: str, min_vezes: int) -> str:
    """O OCR dos .md da CEMIG alucina fórmulas em desenhos ($3\\sqrt{2}$, $4\\sqrt{5}$… 7.327 vezes no ND 2.7;
    $E = mc^2$; $y = \\sin(x)$) e desenha caixas com │ ─. Sai, se repetido `min_vezes` ou mais no documento:
    - bloco $$…$$ com o MESMO texto (a alucinação se repete idêntica; cálculos reais de demanda têm a mesma
      forma mas números diferentes e ficam);
    - linha que é só fórmula com a mesma forma, números trocados por # ($3\\sqrt{2}$, $4\\sqrt{5}$…).
    Linha de tabela nunca sai. Linha sem letra nem dígito sai (caixas, ---)."""

    def exato(s: str) -> str:
        return " ".join(s.split()).lower()

    # "— — — …" de linhas desenhadas (16 mil caracteres no ND 2.1) e "MÁS MÁS MÁS …" do OCR encolhem
    texto = TOKEN_REPETIDO.sub(r"\1 \1 \1 …", TRACOS.sub("——— ", texto))
    blocos = collections.Counter(
        exato(m.group(1)) for m in FORMULA_BLOCO.finditer(texto)
    )
    texto = FORMULA_BLOCO.sub(
        lambda m: "" if blocos[exato(m.group(1))] >= min_vezes else m.group(0), texto
    )

    def eh_formula(ln: str) -> bool:
        return bool(FORMULA_LINHA.fullmatch(ln)) and sep.strip() not in ln

    linhas = texto.splitlines()
    formulas = collections.Counter(chave_linha(ln) for ln in linhas if eh_formula(ln))
    return "\n".join(
        ln
        for ln in linhas
        if not ln.strip()
        or (
            TEM_ALFANUM.search(ln)
            and not (eh_formula(ln) and formulas[chave_linha(ln)] >= min_vezes)
        )
    )


# Tags que o OCR dos .md usa. Um "<" que não abre uma delas é texto ("600<E<=15000", "1 kV<E ≤ 36,2 kV"):
# vira &lt; antes do parser, senão o HTMLParser o lê como tag e engole o texto até o próximo ">".
TAGS_HTML = (
    "table|thead|tbody|tfoot|tr|td|th|caption|colgroup|col|br|hr|p|div|span|ul|ol|li|h[1-6]|img|"
    "sup|sub|b|i|u|em|strong|center|font|a|pre|code|blockquote|small|big|s|strike|"
    "form|input|button|label|select|option|textarea|fieldset|legend|section|article|header|footer|nav|"
    "figure|figcaption|dl|dt|dd|abbr|cite|q|mark|del|ins|kbd|var|tt"
)
MENOR_TEXTO = re.compile(rf"<(?!/?(?:{TAGS_HTML})\b[^<>]*>|!--)", re.IGNORECASE)


class _HtmlParaTexto(HTMLParser):
    """Markdown com HTML embutido → texto. Tabela vira uma linha por <tr>, células separadas por `sep`.
    Tolera o HTML do OCR: <tr>/<td> sem fechar, <td> fora de <tr>, tabela dentro de célula (vira texto da
    célula, linhas separadas por " ; "), HTML truncado no fim."""

    QUEBRA = frozenset(
        {
            "p",
            "div",
            "thead",
            "tbody",
            "ul",
            "ol",
            "li",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
        }
    )

    def __init__(self, sep: str, max_celula: int = 5000, max_vazias: int = 20) -> None:
        super().__init__(convert_charrefs=True)
        self.sep, self.max_celula, self.max_vazias = sep, max_celula, max_vazias
        self.saida: list[str] = []
        self.celulas: list[str] | None = None  # linha aberta
        self.celula: list[str] | None = None  # célula aberta
        self.pilha: list[
            tuple[list[str], list[str] | None, list[str] | None]
        ] = []  # tabelas aninhadas

    def _escrever(self, s: str) -> None:
        (self.celula if self.celula is not None else self.saida).append(s)

    def _fechar_celula(self) -> None:
        if self.celula is not None:
            bruto = "".join(self.celula)
            self.celula = None
            if self.celulas is None:  # <td> fora de <tr>
                self.celulas = []
            truncada = bruto.lstrip().startswith("</") or "\n\n#" in bruto
            if len(bruto) > self.max_celula and truncada:
                # OCR truncou a tag (<th></ …) e a célula engoliu o resto do documento: fecha a linha
                # e grava o conteúdo como parágrafos, com as quebras de linha e os títulos que tinha
                self._fechar_linha()
                self.saida.append("\n" + re.sub(r"^\s*</\s*", "", bruto) + "\n")
                return
            self.celulas.append(
                " ".join(bruto.split())
            )  # vazia fica: senão as colunas se deslocam

    def _fechar_linha(self) -> None:
        self._fechar_celula()
        if self.celulas is not None:
            while self.celulas and not self.celulas[-1]:  # as vazias do fim saem
                self.celulas.pop()
            # só corridas muito longas de vazias (OCR com 1.363 <th> vazios) encolhem; corridas curtas
            # são colunas de verdade, e encurtá-las desloca os valores para a coluna errada
            compacta: list[str] = []
            vazias = 0
            for c in self.celulas:
                vazias = vazias + 1 if c == "" else 0
                if c != "" or vazias < self.max_vazias:
                    compacta.append(c)
            self.celulas = compacta
            if any(self.celulas):
                self.saida.append("\n" + self.sep.join(self.celulas) + "\n")
            self.celulas = None

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag == "table":
            if self.celula is not None:  # tabela dentro de célula
                self.pilha.append((self.saida, self.celulas, self.celula))
                self.saida, self.celulas, self.celula = [], None, None
            else:
                self._fechar_linha()
                self.saida.append("\n")
        elif tag == "tr":
            self._fechar_linha()
            self.celulas = []
        elif tag in ("td", "th"):
            self._fechar_celula()
            if self.celulas is None:
                self.celulas = []
            self.celula = []
        elif tag == "br":
            self._escrever(" ")
        elif tag in self.QUEBRA:
            self._escrever("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th"):
            self._fechar_celula()
        elif tag == "tr":
            self._fechar_linha()
        elif tag == "table":
            self._fechar_linha()
            if self.pilha:
                interna = " ; ".join(
                    ln.strip() for ln in "".join(self.saida).splitlines() if ln.strip()
                )
                self.saida, self.celulas, self.celula = self.pilha.pop()
                self._escrever(f" {interna} ")
            else:
                self.saida.append("\n")
        elif tag in self.QUEBRA:
            self._escrever("\n")

    def handle_data(self, data: str) -> None:
        self._escrever(data)

    def close(self) -> None:
        super().close()
        while self.pilha:  # HTML truncado: grava o que ficou pendente em vez de perder
            self.handle_endtag("table")
        self._fechar_linha()


def md_para_texto(
    md: str, sep: str, max_celula: int = 5000, max_vazias: int = 20
) -> str:
    md = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", md)  # ![image](image_1.png)
    fim = md.rfind(
        "-->"
    )  # "<!--" depois do último "-->" nunca fecha: é texto, senão engole o resto
    md = (
        md[: fim + 1] + md[fim + 1 :].replace("<!--", "&lt;!--")
        if fim >= 0
        else md.replace("<!--", "&lt;!--")
    )
    p = _HtmlParaTexto(sep, max_celula, max_vazias)
    p.feed(MENOR_TEXTO.sub("&lt;", md))
    p.close()
    return "".join(p.saida)  # convert_charrefs=True já desfez &lt; &amp; …


# ---------- extratores ----------


def formato(caminho: Path) -> str:
    with caminho.open("rb") as fh:
        cabeca = fh.read(8)
    if cabeca.startswith(b"%PDF"):
        return "pdf"
    if cabeca.startswith(
        b"PK"
    ):  # Office é zip: o que tem dentro diz se é Word ou Excel
        import zipfile

        with zipfile.ZipFile(caminho) as z:
            nomes = set(z.namelist())
        if "word/document.xml" in nomes:
            return "docx"
        return "xlsx" if "xl/workbook.xml" in nomes else "zip"
    if cabeca.lstrip(b"\xef\xbb\xbf \t\r\n").startswith(b"{"):
        return "json"
    if caminho.suffix.lower() == ".md":
        return "md"
    return "desconhecido"


def ler_texto(p: Path, max_bytes: int, estrito: bool = False) -> str:
    """Com teto de tamanho. JSON é estrito (UTF-8 inválido vira falha); .md do OCR tolera (vira �)."""
    if p.stat().st_size > max_bytes:
        raise ValueError(
            f"arquivo grande demais ({p.stat().st_size} bytes > {max_bytes})"
        )
    return p.read_text(encoding="utf-8-sig", errors="strict" if estrito else "replace")


def texto_pdf(caminho: Path, cfg: dict, lim: dict) -> tuple[str, int]:
    from pypdf import PdfReader

    if caminho.stat().st_size > lim["max_bytes_pdf"]:
        raise ValueError(f"PDF grande demais ({caminho.stat().st_size} bytes)")
    leitor = PdfReader(caminho)
    if leitor.is_encrypted:
        leitor.decrypt("")
    if len(leitor.pages) > lim["max_paginas_pdf"]:
        raise ValueError(f"PDF com páginas demais ({len(leitor.pages)})")
    paginas = [pg.extract_text() or "" for pg in leitor.pages]
    paginas = remover_repetidas_por_pagina(
        paginas,
        cfg["repetida_frac"],
        cfg["repetida_min_paginas"],
        cfg["repetida_max_chars"],
        cfg["repetida_bordas"],
    )
    return "\n\n".join(paginas), len(paginas)


W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
MC_FALLBACK = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"


def _ooxml_texto(el, sep: str, saida: list[str]) -> None:
    """Percorre o XML do Word em ordem. Lê caixas de texto (w:txbxContent), que o python-docx
    ignora, e pula mc:Fallback (cópia de compatibilidade do mesmo conteúdo, que duplicaria o texto)."""
    if el.tag == MC_FALLBACK:
        return
    if el.tag == f"{W}t" and el.text:
        saida.append(el.text)
    elif el.tag == f"{W}tab":
        saida.append(" ")
    elif el.tag in (f"{W}br", f"{W}cr"):
        saida.append("\n")
    if el.tag == f"{W}tbl":
        # mesclagem horizontal = um w:tc só; continuação de mesclagem vertical = célula vazia (fica vazia)
        for tr in el.findall(f"{W}tr"):
            celulas = []
            for tc in tr.findall(f"{W}tc"):
                partes: list[str] = []
                _ooxml_texto(tc, sep, partes)
                celulas.append(" ".join("".join(partes).split()))
            while celulas and not celulas[-1]:
                celulas.pop()
            saida.append("\n" + sep.join(celulas) + "\n")
        return
    for filho in el:
        _ooxml_texto(filho, sep, saida)
    if el.tag == f"{W}p":
        saida.append("\n")


def texto_docx(caminho: Path, sep: str, max_xml: int = 64_000_000) -> str:
    """word/document.xml com a stdlib (ADR-0003, Revisão): parágrafos, tabelas e caixas de texto em ordem;
    cabeçalho e rodapé do Word (outras partes do zip) ficam de fora. Também lê modelos (.dotx).
    O expat do Python 3.12 bloqueia expansão de entidades (billion laughs); o tamanho declarado no zip
    tem teto (zip bomb) e o zipfile não lê além dele."""
    import xml.etree.ElementTree as ET
    import zipfile

    with zipfile.ZipFile(caminho) as z:
        info = z.getinfo("word/document.xml")
        if info.file_size > max_xml:
            raise ValueError(
                f"word/document.xml grande demais ({info.file_size} bytes > {max_xml})"
            )
        raiz = ET.fromstring(z.read(info))
    corpo = raiz.find(f"{W}body")
    if corpo is None:
        raise ValueError("docx sem w:body")
    saida: list[str] = []
    _ooxml_texto(corpo, sep, saida)
    return "".join(saida)


META_ATO = (
    "tipo",
    "numero",
    "ano",
    "ementa",
    "data_documento",
    "data_publicacao",
    "situacao",
    "url",
)


def doc_ato(d: dict, origem: str) -> dict:
    return {
        "id": f"aneel:{d['id_origem']}",
        "fonte": "aneel",
        "formato": "json",
        "tipo": d.get("tipo"),
        "titulo": d.get("titulo"),
        "texto": d.get("corpo") or "",
        "origem": origem,
        "ato": None,
        "meta": {k: d.get(k) for k in META_ATO},
    }


# ---------- varredura ----------


def listar(
    raiz: Path, fontes: list[str], ignorar: set[str]
) -> tuple[list[tuple[str, Path]], collections.Counter]:
    arquivos, pulados = [], collections.Counter()
    for fonte in fontes:
        for p in sorted((raiz / fonte).rglob("*")):
            if p.is_symlink():
                pulados["symlink"] += 1
            elif p.is_file() and p.name in ignorar:
                pulados["ignorado"] += 1
            elif p.is_file():
                arquivos.append((fonte, p))
    return arquivos, pulados


def aplicar_limite(
    arquivos: list[tuple[str, Path, str]], limite: int | None
) -> list[tuple[str, Path, str]]:
    if limite is None:
        return arquivos
    vistos: collections.Counter = collections.Counter()
    saida = []
    for fonte, p, fmt in arquivos:
        if vistos[(fonte, fmt)] < limite:
            vistos[(fonte, fmt)] += 1
            saida.append((fonte, p, fmt))
    return saida


def _falha(origem: str, fonte: str, fmt: str, motivo: str) -> dict:
    return {"origem": origem, "fonte": fonte, "formato": fmt, "motivo": motivo[:300]}


def _ligar_anexos(
    arquivos: list[tuple[str, Path, str]], lim: dict
) -> tuple[dict[str, dict], collections.Counter]:
    """nome do anexo (NFC) → ato pai. Todos os .json são lidos, mesmo com --limit, para ligar os anexos."""
    pai: dict[str, dict] = {}
    avisos: collections.Counter = collections.Counter()
    for f, p, fmt in arquivos:
        if f != "aneel" or fmt != "json":
            continue
        try:
            d = json.loads(ler_texto(p, lim["max_bytes_texto"], estrito=True))
            ato = f"aneel:{d['id_origem']}"
        except Exception as e:  # noqa: BLE001 — o próprio .json vira falha depois, em _extrair_um
            log.warning("json ilegível ao ligar anexos: %s (%s)", p.name, e)
            avisos["json_ilegivel"] += 1
            continue
        for a in d.get("arquivos") or []:
            if not isinstance(a, dict) or not isinstance(a.get("nome_arquivo"), str):
                log.warning("item inválido em arquivos de %s: %r", p.name, a)
                avisos["anexo_item_invalido"] += 1
                continue  # um item ruim não desliga os outros anexos do ato
            nome = nfc(a["nome_arquivo"])
            if nome in pai and pai[nome]["ato"] != ato:
                log.warning(
                    "anexo %s citado por %s e %s: fica o primeiro",
                    nome,
                    pai[nome]["ato"],
                    ato,
                )
                avisos["anexo_com_dois_atos"] += 1
                continue
            pai[nome] = {
                "ato": ato,
                "papel": a.get("papel"),
                "titulo": a.get("titulo"),
                "ato_titulo": d.get("titulo"),
                "tipo": d.get("tipo"),
            }
    return pai, avisos


def extrair(
    cfg: dict, limite: int | None = None, contagens: collections.Counter | None = None
) -> Iterator[tuple[dict | None, dict | None]]:
    """Gera (documento, None) ou (None, falha) para cada arquivo considerado. `contagens` (opcional)
    recebe o que não vira documento nem falha: PDFs cobertos por .md, ignorados, symlinks, avisos."""
    contagens = contagens if contagens is not None else collections.Counter()
    raiz = Path(cfg["raw_dir"])
    lim = cfg["limites"]
    listados, pulados = listar(raiz, cfg["fontes"], set(cfg["ignorar"]))
    contagens.update(pulados)

    arquivos = []
    for f, p in listados:
        try:
            arquivos.append((f, p, formato(p)))
        except Exception as e:  # noqa: BLE001 — zip corrompido etc. vira falha
            yield (
                None,
                _falha(
                    p.relative_to(raiz).as_posix(),
                    f,
                    "desconhecido",
                    f"{type(e).__name__}: {e}",
                ),
            )

    pai, avisos = _ligar_anexos(arquivos, lim)
    contagens.update(avisos)

    # PDFs da CEMIG cobertos por um .md de mesmo nome ficam de reserva: só entram se o .md falhar (ADR-0003)
    pdf_cemig = {
        nfc(p.stem): p for f, p, fmt in arquivos if f == "cemig" and fmt == "pdf"
    }
    md_cemig = {nfc(p.stem) for f, p, fmt in arquivos if f == "cemig" and fmt == "md"}
    selecionados = [
        (f, p, fmt)
        for f, p, fmt in arquivos
        if not (f == "cemig" and fmt == "pdf" and nfc(p.stem) in md_cemig)
    ]
    contagens["pdf_coberto_por_md"] += len(arquivos) - len(selecionados)

    for fonte, p, fmt in aplicar_limite(selecionados, limite):
        doc, falha = _tentar(fonte, p, fmt, raiz, pai, pdf_cemig, cfg)
        if (
            doc
            and doc["fonte"] == "aneel"
            and doc["formato"] in ("pdf", "docx")
            and not doc["ato"]
        ):
            contagens["anexo_sem_ato"] += 1
        if falha and fonte == "cemig" and fmt == "md" and nfc(p.stem) in pdf_cemig:
            # o PDF de reserva deixa de ser "coberto": é tentado, e o resultado dele é registrado
            reserva = pdf_cemig[nfc(p.stem)]
            log.warning("%s falhou (%s): tentando o PDF", p.name, falha["motivo"])
            contagens["pdf_coberto_por_md"] -= 1
            doc2, falha2 = _tentar(fonte, reserva, "pdf", raiz, pai, pdf_cemig, cfg)
            if doc2:
                doc2["meta"]["no_lugar_do_md"] = falha["motivo"]
                falha["substituido_por"] = doc2["origem"]
            yield None, falha
            yield doc2, falha2
            continue
        yield doc, falha


def _tentar(
    fonte: str, p: Path, fmt: str, raiz: Path, pai: dict, pdf_cemig: dict, cfg: dict
) -> tuple[dict | None, dict | None]:
    origem = p.relative_to(raiz).as_posix()
    try:
        doc = _extrair_um(fonte, p, fmt, origem, pai, pdf_cemig, cfg)
    except Exception as e:  # noqa: BLE001 — um arquivo ruim não derruba o resto
        return None, _falha(origem, fonte, fmt, f"{type(e).__name__}: {e}")
    texto = normalizar(doc["texto"]) if cfg["limpeza"]["normalizar"] else doc["texto"]
    doc["texto"] = limpar_espacos(texto)
    if len(doc["texto"]) < cfg["min_chars_doc"]:
        return None, _falha(
            origem, fonte, fmt, f"sem_texto ({len(doc['texto'])} caracteres)"
        )
    doc["n_chars"] = len(doc["texto"])
    return doc, None


def _tipo_cemig(p: Path, pdf_cemig: dict) -> tuple[str, str | None]:
    """Tipo e área vêm da pasta do PDF (…/<área>/<tipo>/x.pdf); o .md mora em extracoes/, sem essa info."""
    pdf = pdf_cemig.get(nfc(p.stem))
    return (pdf.parent.name, pdf.parent.parent.name) if pdf else ("extracao", None)


def _extrair_um(
    fonte: str, p: Path, fmt: str, origem: str, pai: dict, pdf_cemig: dict, cfg: dict
) -> dict:
    sep, lim, md = cfg["md"]["separador_celula"], cfg["limites"], cfg["md"]
    if fonte == "aneel" and fmt == "json":
        return doc_ato(
            json.loads(ler_texto(p, lim["max_bytes_texto"], estrito=True)), origem
        )
    if fmt == "md":
        texto = md_para_texto(
            ler_texto(p, lim["max_bytes_texto"]),
            sep,
            md["max_celula"],
            md["max_vazias_seguidas"],
        )
        if md["remover_lixo_ocr"]:
            texto = remover_lixo_ocr(texto, sep, md["formula_min_vezes"])
        texto = remover_repetidas(
            texto, md["repetida_min_vezes"], md["repetida_max_chars"], sep
        )
        tipo, area = (
            _tipo_cemig(p, pdf_cemig) if fonte == "cemig" else (p.parent.name, None)
        )
        return {
            "id": f"{fonte}:{nfc(p.stem)}",
            "fonte": fonte,
            "formato": "md",
            "tipo": tipo,
            "titulo": nfc(p.stem),
            "texto": texto,
            "origem": origem,
            "ato": None,
            "meta": {"area": area},
        }
    if fmt in ("pdf", "docx"):
        paginas = None
        if fmt == "pdf":
            texto, paginas = texto_pdf(p, cfg["pdf"], lim)
        else:
            texto = texto_docx(p, sep, lim["max_xml_docx"])
        meta: dict[str, Any] = {"paginas": paginas}
        if fonte == "aneel":
            ligacao = pai.get(nfc(p.name), {})
            if not ligacao:
                log.warning("anexo sem ato: %s", origem)
            id_ = f"{ligacao.get('ato', 'aneel:sem_ato')}:{nfc(p.name)}"  # com extensão: x.pdf ≠ x.docx
            titulo = " · ".join(
                x for x in (ligacao.get("ato_titulo"), ligacao.get("titulo")) if x
            ) or nfc(p.stem)
            tipo = f"anexo ({ligacao.get('tipo')})" if ligacao else "anexo"
            meta["papel"] = ligacao.get("papel")
            ato = ligacao.get("ato")
        else:
            id_, titulo, ato = f"{fonte}:{nfc(p.stem)}", nfc(p.stem), None
            tipo, meta["area"] = p.parent.name, p.parent.parent.name
        return {
            "id": id_,
            "fonte": fonte,
            "formato": fmt,
            "tipo": tipo,
            "titulo": titulo,
            "texto": texto,
            "origem": origem,
            "ato": ato,
            "meta": meta,
        }
    raise ValueError(f"formato não suportado: {fmt}")


# ---------- saída ----------


def gravar_atomico(caminho: Path, conteudo: str) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_suffix(caminho.suffix + ".tmp")
    # LF também no Windows: o sha do arquivo é o mesmo gerado na VM
    tmp.write_text(conteudo, encoding="utf-8", newline="\n")
    tmp.replace(caminho)


def ler_parcial(caminho: Path) -> Iterator[dict]:
    """JSONL de um job que pode ter caído no meio de uma escrita: a última linha cortada é pulada com aviso."""
    linhas = [ln for ln in caminho.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for i, ln in enumerate(linhas):
        try:
            yield json.loads(ln)
        except json.JSONDecodeError:
            if i < len(linhas) - 1:
                raise
            logging.getLogger("extract").warning(
                "%s: última linha cortada (queda no meio da escrita), pulada", caminho
            )


def gravar_jsonl(caminho: Path, linhas: list[dict]) -> None:
    gravar_atomico(
        caminho, "".join(json.dumps(ln, ensure_ascii=False) + "\n" for ln in linhas)
    )


def separar_ids_repetidos(docs: list[dict]) -> tuple[list[dict], list[dict]]:
    """Fica o primeiro de cada ID; os outros viram falha (não derrubam a extração inteira)."""
    vistos: set[str] = set()
    ficam, repetidos = [], []
    for d in docs:
        if d["id"] in vistos:
            repetidos.append(
                _falha(d["origem"], d["fonte"], d["formato"], f"id_repetido: {d['id']}")
            )
        else:
            vistos.add(d["id"])
            ficam.append(d)
    return ficam, repetidos


SEM_DOCUMENTO = {"pdf_coberto_por_md", "ignorado", "symlink"}


def estatisticas(
    docs: list[dict], falhas: list[dict], contagens: collections.Counter
) -> dict[str, Any]:
    grupos: dict[str, dict] = {}
    for chave in sorted(
        {(d["fonte"], d["formato"]) for d in docs}
        | {(f["fonte"], f["formato"]) for f in falhas}
    ):
        ds = [d["n_chars"] for d in docs if (d["fonte"], d["formato"]) == chave]
        fs = [f for f in falhas if (f["fonte"], f["formato"]) == chave]
        grupos["/".join(chave)] = {
            "docs": len(ds),
            "falhas": sum(1 for f in fs if "substituido_por" not in f),
            "substituidas": sum(1 for f in fs if "substituido_por" in f),
            "chars_total": sum(ds),
            "chars_mediana": statistics.median(ds) if ds else 0,
        }
    return {
        "docs": len(docs),
        "falhas": sum(1 for f in falhas if "substituido_por" not in f),
        "substituidas": sum(1 for f in falhas if "substituido_por" in f),
        "chars_total": sum(d["n_chars"] for d in docs),
        # nem documento nem falha (o arquivo não foi extraído), com o motivo
        "sem_documento": {
            k: n for k, n in sorted(contagens.items()) if k in SEM_DOCUMENTO
        },
        # virou documento, mas com algo a conferir (anexo sem ato, json ilegível ao ligar anexos…)
        "avisos": {
            k: n for k, n in sorted(contagens.items()) if k not in SEM_DOCUMENTO and n
        },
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
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="N arquivos por fonte × formato (teste rápido)",
    )
    a = ap.parse_args()

    import yaml

    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    out, out_falhas, out_stats = (
        Path(cfg["out"]),
        Path(cfg["falhas"]),
        Path(cfg["stats"]),
    )
    if a.limit is not None:  # teste nunca sobrescreve a extração completa
        out, out_falhas, out_stats = (
            p.with_name(p.stem + f"_limit{a.limit}" + p.suffix)
            for p in (out, out_falhas, out_stats)
        )

    docs, falhas, contagens = [], [], collections.Counter()
    for i, (doc, falha) in enumerate(extrair(cfg, a.limit, contagens), 1):
        if doc:
            docs.append(doc)
        if falha:
            falhas.append(falha)
            log.warning("falha: %s (%s)", falha["origem"], falha["motivo"])
        if i % 100 == 0:
            log.info("%d arquivos", i)

    limpeza = cfg["limpeza"]
    if limpeza[
        "corrigir_barra_ti"
    ]:  # precisa do corpus inteiro: o vocabulário decide a troca
        vocab, nao_ti = vocabulario([d["texto"] for d in docs]), set(limpeza["nao_ti"])
        for d in docs:
            if d["formato"] in limpeza["barra_ti_formatos"]:
                d["texto"] = corrigir_barra_ti(d["texto"], vocab, nao_ti)
                d["n_chars"] = len(d["texto"])

    docs, repetidos = separar_ids_repetidos(docs)
    for f in repetidos:
        log.error("falha: %s (%s)", f["origem"], f["motivo"])
    falhas += repetidos

    st = estatisticas(docs, falhas, contagens)
    gravar_jsonl(out, docs)
    gravar_jsonl(out_falhas, falhas)
    gravar_atomico(out_stats, json.dumps(st, ensure_ascii=False, indent=2))
    for g, v in st["grupos"].items():
        log.info(
            "%-12s docs=%4d falhas=%3d chars=%10d mediana=%8.0f",
            g, v["docs"], v["falhas"], v["chars_total"], v["chars_mediana"],
        )  # fmt: skip
    log.info(
        "sem documento (com motivo): %s | avisos: %s", st["sem_documento"], st["avisos"]
    )
    log.info(
        "total: %d documentos, %d falhas, %.1f M caracteres → %s",
        st["docs"], st["falhas"], st["chars_total"] / 1e6, out,
    )  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
