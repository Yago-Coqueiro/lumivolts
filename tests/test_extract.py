"""Extração v0 (src/data/extract.py): uma regra por teste, com arquivos mínimos montados em tmp_path."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("pypdf")
yaml = pytest.importorskip("yaml")

from src.data import extract as ex

CFG_REAL = yaml.safe_load(
    (Path(__file__).parents[1] / "configs" / "data.yaml").read_text(encoding="utf-8")
)
CFG = {
    **CFG_REAL,
    "min_chars_doc": 20,
    "md": {**CFG_REAL["md"], "repetida_min_vezes": 3, "formula_min_vezes": 3},
}
NAO_TI = set(CFG_REAL["limpeza"]["nao_ti"])


def test_limpar_espacos_colapsa_e_mantem_uma_linha_em_branco():
    assert ex.limpar_espacos("  a \t  b \n\n\n\n c  d ") == "a b\n\nc d"


def test_cabecalho_repetido_sai_e_corpo_fica():
    corpo = "\n".join(
        f"Item {j} da página" for j in range(1, 8)
    )  # meio da página: só muda o número
    paginas = [
        f"CEMIG - Página {i} de 4\n{corpo}\nClassificação: Público" for i in range(1, 5)
    ]
    saida = ex.remover_repetidas_por_pagina(paginas, 0.5, 3, 120, bordas=2)
    assert all("Página" not in p and "Classificação" not in p for p in saida)
    assert "Item 4 da página" in saida[2]


def test_poucas_paginas_nao_remove_nada():
    paginas = ["Cabeçalho\nA", "Cabeçalho\nB"]
    assert ex.remover_repetidas_por_pagina(paginas, 0.5, 3, 120) == paginas


def test_md_tabela_vira_linhas_colspan_uma_vez_e_valor_repetido_fica():
    md = (
        '# Título\n<table><tr><th>Item</th><th colspan="2">Tensão</th></tr>'
        "<tr><td>1</td><td>0,00</td><td>0,00</td></tr></table>\nfim ![image](img.png)"
    )
    texto = ex.limpar_espacos(ex.md_para_texto(md, " | "))
    assert texto.splitlines() == [
        "# Título",
        "",
        "Item | Tensão",
        "",
        "1 | 0,00 | 0,00",
        "",
        "fim",
    ]


def test_md_html_truncado_nao_perde_texto():
    assert "90±1" in ex.md_para_texto("<table><tr><td>TOTAL</td><td>90±1", " | ")


def test_md_linha_repetida_sai():
    texto = "Classificação: Público\nA\nClassificação: Público\nB\nClassificação: Público\nC"
    assert ex.remover_repetidas(texto, 3, 80, " | ").split() == ["A", "B", "C"]


def test_md_repeticao_nao_apaga_tabela_nem_linha_que_so_muda_numero():
    texto = "\n".join(
        ["ITEM | QUANT. | DESCRIÇÃO", "R-3 | 2 | CRUZETA"] * 4
        + [f"Nota {i}" for i in range(4)]
    )
    assert ex.remover_repetidas(texto, 3, 80, " | ") == texto


def test_lixo_ocr_repetido_sai_e_formula_de_verdade_fica():
    lixo = "\n".join(
        ["$$\nE = mc^2\n$$"] * 3 + [f"${i}\\sqrt{{{2 * i + 1}}}$" for i in range(3, 6)]
    )
    texto = (
        "Corrente $I = P/V$ nominal.\n$$\n\\text{Demanda} = 5,97 \\times 0,64 = 3,82 \\text{kVA}\n$$\n"
        "$E = \\frac{\\text{comp. poste}}{10} + 0,60m$\n"
        f"{lixo}\n│      │\n---\n$h \\leq 11$ | $h > 35$\nR-3 | 2 | CRUZETA"
    )
    saida = ex.limpar_espacos(ex.remover_lixo_ocr(texto, " | ", 3))
    assert (
        "mc^2" not in saida
        and "sqrt" not in saida
        and "│" not in saida
        and "---" not in saida
    )
    for fica in (
        "$I = P/V$",
        "\\text{Demanda} = 5,97",
        "comp. poste",
        "$h \\leq 11$ | $h > 35$",
        "R-3 | 2 | CRUZETA",
    ):
        assert fica in saida, fica


def test_menor_que_no_texto_nao_vira_tag():
    md = "<table><tr><td>600<E<=15000</td><td>0,19</td></tr><tr><th>1 kV<E ≤ 36,2 kV</th></tr></table>\nI<In nominal"
    texto = ex.limpar_espacos(ex.md_para_texto(md, " | "))
    assert texto.splitlines() == [
        "600<E<=15000 | 0,19",
        "",
        "1 kV<E ≤ 36,2 kV",
        "",
        "I<In nominal",
    ]


def test_html_malformado_nao_perde_celula_nem_linha():
    md = "<table><tr><td>A<td>B</td><tr><td>C</td></tr><td>solta</td></table>"
    assert ex.limpar_espacos(ex.md_para_texto(md, " | ")).splitlines() == [
        "A | B",
        "",
        "C",
        "",
        "solta",
    ]


def test_tabela_aninhada_vira_texto_da_celula():
    md = "<table><tr><td>X<table><tr><td>a</td><td>b</td></tr><tr><td>c</td></tr></table></td><td>Y</td></tr></table>"
    assert ex.limpar_espacos(ex.md_para_texto(md, " | ")) == "X a | b ; c | Y"


def test_celula_vazia_no_meio_fica_e_do_fim_sai():
    md = "<table><tr><th>Classe</th><th>Mín</th><th>Máx</th></tr><tr><td>A</td><td></td><td>10</td><td></td></tr></table>"
    assert ex.limpar_espacos(ex.md_para_texto(md, " | ")).splitlines() == [
        "Classe | Mín | Máx",
        "",
        "A | | 10",
    ]


def test_normalizar_ligadura_e_link_sem_mexer_em_ordinal():
    assert (
        ex.normalizar("veriﬁcar a Resolução nº [957](https://leis.org/x/957)")
        == "verificar a Resolução nº 957"
    )


def test_barra_ti_so_troca_palavra_que_existe():
    vocab = {"utilidade", "martins"}
    texto = "declara de u/lidade pública, Mar/ns e/ou kV/A SCE/ANEEL xy/zw"
    assert (
        ex.corrigir_barra_ti(texto, vocab, NAO_TI)
        == "declara de utilidade pública, Martins e/ou kV/A SCE/ANEEL xy/zw"
    )


W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
MC = 'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"'
DOCX_CT = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"
)
DOTX_CT = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.template.main+xml"
)


def _word(caminho: Path, corpo: str, content_type: str = DOCX_CT) -> None:
    """Word mínimo: só [Content_Types].xml, _rels e word/document.xml com o corpo dado."""
    with zipfile.ZipFile(caminho, "w") as z:
        z.writestr(
            "[Content_Types].xml",
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            f'<Override PartName="/word/document.xml" ContentType="{content_type}"/></Types>',
        )
        z.writestr("_rels/.rels", "<Relationships/>")
        z.writestr(
            "word/document.xml",
            f"<w:document {W} {MC}><w:body>{corpo}</w:body></w:document>",
        )


def _p(texto: str) -> str:
    return f"<w:p><w:r><w:t>{texto}</w:t></w:r></w:p>"


def _tc(texto: str, extra: str = "") -> str:
    return f"<w:tc><w:tcPr>{extra}</w:tcPr>{_p(texto) if texto else '<w:p/>'}</w:tc>"


def _pdf_em_branco(caminho: Path) -> None:
    from pypdf import PdfWriter

    w = PdfWriter()
    w.add_blank_page(width=200, height=200)
    with caminho.open("wb") as fh:
        w.write(fh)


def test_formato_vem_do_conteudo(tmp_path):
    _word(tmp_path / "a.doc", _p("x"))
    _pdf_em_branco(tmp_path / "b.docx")
    (tmp_path / "c.txt").write_text('{"a": 1}')
    with zipfile.ZipFile(tmp_path / "d.pdf", "w") as z:
        z.writestr("xl/workbook.xml", "<workbook/>")
    assert [
        ex.formato(tmp_path / n) for n in ("a.doc", "b.docx", "c.txt", "d.pdf")
    ] == ["docx", "pdf", "json", "xlsx"]


def test_docx_tabela_mesclada_e_valor_repetido(tmp_path):
    tabela = (
        "<w:tbl>"
        f"<w:tr>{_tc('Usina')}{_tc('Potência', '<w:gridSpan w:val="2"/>')}</w:tr>"
        f"<w:tr>{_tc('UTE X', '<w:vMerge w:val="restart"/>')}{_tc('0,00')}{_tc('0,00')}</w:tr>"
        f"<w:tr>{_tc('', '<w:vMerge/>')}{_tc('3 MW')}{_tc('3 MW')}</w:tr>"
        "</w:tbl>"
    )
    _word(tmp_path / "a.docx", _p("Resumo do voto") + tabela)
    texto = ex.limpar_espacos(ex.texto_docx(tmp_path / "a.docx", " | "))
    assert texto.splitlines() == [
        "Resumo do voto",
        "",
        "Usina | Potência",
        "",
        "UTE X | 0,00 | 0,00",
        "",
        "| 3 MW | 3 MW",
    ]


def test_docx_le_caixa_de_texto_sem_duplicar_fallback(tmp_path):
    caixa = (
        "<w:p><w:r><mc:AlternateContent>"
        "<mc:Choice><w:drawing><w:txbxContent>"
        + _p("Fornecedor")
        + _p("Aneel")
        + "</w:txbxContent></w:drawing></mc:Choice>"
        "<mc:Fallback><w:pict><w:txbxContent>"
        + _p("Fornecedor")
        + _p("Aneel")
        + "</w:txbxContent></w:pict></mc:Fallback>"
        "</mc:AlternateContent></w:r></w:p>"
    )
    _word(tmp_path / "a.docx", _p("Descrição") + caixa)
    assert ex.limpar_espacos(ex.texto_docx(tmp_path / "a.docx", " | ")).split() == [
        "Descrição",
        "Fornecedor",
        "Aneel",
    ]


def test_modelo_do_word_tambem_e_lido(tmp_path):
    _word(tmp_path / "m.doc", _p("Aviso de tomada de subsídios"), DOTX_CT)
    assert (
        ex.texto_docx(tmp_path / "m.doc", " | ").strip()
        == "Aviso de tomada de subsídios"
    )


def _arvore(raiz: Path) -> None:
    atos = raiz / "aneel" / "aneel" / "documentos"
    anexos = raiz / "aneel" / "aneel" / "arquivos"
    cemig = raiz / "cemig" / "cemig" / "normas"
    extracoes = raiz / "cemig" / "cemig" / "extracoes"
    for p in (atos, anexos, cemig, extracoes):
        p.mkdir(parents=True)
    for i in (1, 2):
        (atos / f"despacho_{i}.json").write_text(
            json.dumps(
                {
                    "id_origem": str(500 + i),
                    "tipo": "Despacho",
                    "numero": str(i),
                    "ano": 2026,
                    "titulo": f"Despacho nº {i}",
                    "ementa": "e",
                    "corpo": f"## DESPACHO Nº {i}\n\nO diretor decide liberar a usina [UTE](https://leis.org/u) {i}.",
                    "arquivos": [
                        {
                            "papel": "anexo",
                            "titulo": "Voto",
                            "nome_arquivo": f"voto-{i}.docx",
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        _word(
            anexos / f"voto-{i}.docx",
            _p(f"Voto do relator sobre o despacho {i}, com análise técnica."),
        )
    (extracoes / "ND 5.1 – Fornecimento.md").write_text(
        "# ND 5.1\n\nA tensão de fornecimento é de 127/220 V.", encoding="utf-8"
    )
    _pdf_em_branco(cemig / "ND 5.1 – Fornecimento.pdf")  # coberto pelo .md: não entra
    _pdf_em_branco(
        cemig / "Escaneado.pdf"
    )  # sem .md e sem texto: falha, sem parar o resto


def test_extrair_liga_anexo_ao_ato_e_pula_pdf_coberto_por_md(tmp_path):
    _arvore(tmp_path)
    cfg = {**CFG, "raw_dir": str(tmp_path)}
    pares = list(ex.extrair(cfg))
    docs = {d["id"]: d for d, _ in pares if d}
    falhas = [f for _, f in pares if f]
    assert set(docs) == {
        "aneel:501",
        "aneel:502",
        "aneel:501:voto-1.docx",
        "aneel:502:voto-2.docx",
        "cemig:ND 5.1 – Fornecimento",
    }
    assert docs["aneel:501:voto-1.docx"]["ato"] == "aneel:501"
    assert docs["aneel:501:voto-1.docx"]["titulo"] == "Despacho nº 1 · Voto"
    assert (
        "https" not in docs["aneel:501"]["texto"]
        and "usina UTE 1" in docs["aneel:501"]["texto"]
    )
    assert [
        (f["origem"].rsplit("/", 1)[-1], f["motivo"].split()[0]) for f in falhas
    ] == [("Escaneado.pdf", "sem_texto")]


def test_limit_e_por_fonte_e_formato(tmp_path):
    _arvore(tmp_path)
    pares = list(ex.extrair({**CFG, "raw_dir": str(tmp_path)}, limite=1))
    grupos = sorted((d or f)["fonte"] + "/" + (d or f)["formato"] for d, f in pares)
    assert grupos == ["aneel/docx", "aneel/json", "cemig/md", "cemig/pdf"]


def test_md_herda_tipo_e_area_da_pasta_do_pdf(tmp_path):
    _arvore(tmp_path)
    docs = {d["id"]: d for d, _ in ex.extrair({**CFG, "raw_dir": str(tmp_path)}) if d}
    md = docs["cemig:ND 5.1 – Fornecimento"]
    assert (md["tipo"], md["meta"]["area"]) == ("normas", "cemig")


def test_pdf_coberto_por_md_e_contado(tmp_path):
    _arvore(tmp_path)
    contagens = __import__("collections").Counter()
    list(ex.extrair({**CFG, "raw_dir": str(tmp_path)}, contagens=contagens))
    assert contagens["pdf_coberto_por_md"] == 1


def test_md_que_falha_cai_no_pdf_de_mesmo_nome(tmp_path, monkeypatch):
    _arvore(tmp_path)
    (tmp_path / "cemig/cemig/extracoes/ND 5.1 – Fornecimento.md").write_text(
        "$$\n$$", encoding="utf-8"
    )
    monkeypatch.setattr(
        ex,
        "texto_pdf",
        lambda p, cfg, lim: ("Texto do PDF da ND 5.1 sobre fornecimento.", 1),
    )
    contagens = __import__("collections").Counter()
    pares = list(ex.extrair({**CFG, "raw_dir": str(tmp_path)}, contagens=contagens))
    docs = {d["id"]: d for d, _ in pares if d}
    falhas = [f["origem"].rsplit("/", 1)[-1] for _, f in pares if f]
    assert docs["cemig:ND 5.1 – Fornecimento"]["formato"] == "pdf"
    assert "ND 5.1 – Fornecimento.md" in falhas and contagens["pdf_coberto_por_md"] == 0
    md_falha = next(f for _, f in pares if f and f["origem"].endswith(".md"))
    assert md_falha["substituido_por"].endswith("ND 5.1 – Fornecimento.pdf")


def test_zip_e_json_corrompidos_viram_falha_sem_derrubar(tmp_path):
    _arvore(tmp_path)
    anexos = tmp_path / "aneel/aneel/arquivos"
    (anexos / "quebrado.docx").write_bytes(b"PK\x03\x04 isto nao e um zip")
    (tmp_path / "aneel/aneel/documentos/ruim.json").write_text(
        "{ não é json", encoding="utf-8"
    )
    (tmp_path / "aneel/aneel/documentos/sem_id.json").write_text(
        '{"corpo": "x"}', encoding="utf-8"
    )
    pares = list(ex.extrair({**CFG, "raw_dir": str(tmp_path)}))
    falhas = {f["origem"].rsplit("/", 1)[-1]: f["motivo"] for _, f in pares if f}
    assert {"quebrado.docx", "ruim.json", "sem_id.json"} <= set(falhas)
    assert sum(1 for d, _ in pares if d) == 5  # o resto saiu normal


def test_id_repetido_vira_falha_e_fica_o_primeiro():
    a = {"id": "cemig:X", "origem": "a/X.md", "fonte": "cemig", "formato": "md"}
    b = {"id": "cemig:X", "origem": "b/X.md", "fonte": "cemig", "formato": "md"}
    ficam, repetidos = ex.separar_ids_repetidos([a, b])
    assert ficam == [a] and repetidos[0]["origem"] == "b/X.md"


def test_arquivo_acima_do_teto_vira_falha(tmp_path):
    p = tmp_path / "grande.md"
    p.write_text("x" * 100, encoding="utf-8")
    with pytest.raises(ValueError, match="grande demais"):
        ex.ler_texto(p, 10)


# ---------- rodada 2 do revisor ----------


def test_calculos_de_mesma_forma_ficam_e_bloco_identico_repetido_sai():
    calculos = [
        f"$$\n\\text{{Demanda}} = {i},97 \\times 0,64 = {i},82 \\text{{kVA}}\n$$"
        for i in range(12)
    ]
    texto = "\n".join(calculos + ["$$\nE = mc^2\n$$"] * 12)
    saida = ex.remover_lixo_ocr(texto, " | ", 10)
    assert saida.count("Demanda") == 12 and "mc^2" not in saida


def test_tag_de_formulario_nao_vaza_e_comentario_sem_fim_nao_engole():
    md = '<input type="radio" name="x"> Opção A <button>OK</button>\ntexto <!-- sem fim\n\nTexto importante'
    texto = ex.md_para_texto(md, " | ")
    assert (
        "<input" not in texto
        and "Opção A" in texto
        and "OK" in texto
        and "Texto importante" in texto
    )


def test_celula_gigante_vira_paragrafos():
    resto = (
        "\n\n# ESPECIFICAÇÃO TÉCNICA\n\n1. Objetivo\n\n"
        + "Esta especificação fixa requisitos. " * 200
    )
    texto = ex.md_para_texto(
        "<table><tr><th>A</th><th>B</th><th></" + resto, " | ", max_celula=1000
    )
    linhas = [ln for ln in texto.splitlines() if ln.strip()]
    assert (
        linhas[0] == "A | B"
        and "# ESPECIFICAÇÃO TÉCNICA" in linhas
        and max(map(len, linhas)) < 8000
        and not any(ln.lstrip().startswith("</") for ln in linhas)
    )


def test_so_corrida_longa_de_vazias_encolhe_e_coluna_curta_fica():
    md = "<table><tr>" + "<th></th>" * 50 + "<th>X</th><th></th><th>Y</th></tr></table>"
    assert ex.limpar_espacos(ex.md_para_texto(md, " | ")).count("|") < 25
    curta = "<table><tr><td>PT2</td><td></td><td></td><td></td><td>102</td><td>80</td></tr></table>"
    assert ex.limpar_espacos(ex.md_para_texto(curta, " | ")) == "PT2 | | | | 102 | 80"


def test_celula_longa_sem_sinal_de_truncamento_fica_na_linha():
    longa = "legenda " * 1000
    md = f"<table><tr><td>A</td><td>{longa}</td><td>B</td></tr></table>"
    linhas = [
        ln
        for ln in ex.md_para_texto(md, " | ", max_celula=1000).splitlines()
        if ln.strip()
    ]
    assert (
        len(linhas) == 1
        and linhas[0].startswith("A | legenda")
        and linhas[0].endswith(" | B")
    )


def test_token_repetido_do_ocr_encolhe():
    assert (
        ex.remover_lixo_ocr("Nota: " + "MÁS " * 300 + "fim", " | ", 10)
        == "Nota: MÁS MÁS MÁS … fim"
    )


def test_item_ruim_em_arquivos_nao_desliga_os_outros_anexos(tmp_path):
    _arvore(tmp_path)
    j = tmp_path / "aneel/aneel/documentos/despacho_1.json"
    d = json.loads(j.read_text(encoding="utf-8"))
    d["arquivos"] = [5, {"titulo": "sem nome"}] + d["arquivos"]
    j.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    docs = {d["id"]: d for d, _ in ex.extrair({**CFG, "raw_dir": str(tmp_path)}) if d}
    assert docs["aneel:501:voto-1.docx"]["ato"] == "aneel:501"


def test_anexo_sem_ato_e_contado_e_json_com_utf8_invalido_vira_falha(tmp_path):
    _arvore(tmp_path)
    _word(
        tmp_path / "aneel/aneel/arquivos/orfao.docx",
        _p("Anexo que nenhum ato cita, com texto suficiente."),
    )
    (tmp_path / "aneel/aneel/documentos/latin1.json").write_bytes(
        '{"id_origem": "9", "corpo": "ação"}'.encode("latin-1")
    )
    contagens = __import__("collections").Counter()
    pares = list(ex.extrair({**CFG, "raw_dir": str(tmp_path)}, contagens=contagens))
    falhas = {f["origem"].rsplit("/", 1)[-1] for _, f in pares if f}
    assert contagens["anexo_sem_ato"] == 1 and "latin1.json" in falhas


def test_md_e_pdf_de_reserva_falhando_registram_as_duas_falhas(tmp_path):
    _arvore(tmp_path)
    (tmp_path / "cemig/cemig/extracoes/ND 5.1 – Fornecimento.md").write_text(
        "$$\n$$", encoding="utf-8"
    )
    contagens = __import__("collections").Counter()
    pares = list(ex.extrair({**CFG, "raw_dir": str(tmp_path)}, contagens=contagens))
    falhas = sorted(f["origem"].rsplit("/", 1)[-1] for _, f in pares if f)
    assert falhas == [
        "Escaneado.pdf",
        "ND 5.1 – Fornecimento.md",
        "ND 5.1 – Fornecimento.pdf",
    ]
    assert contagens["pdf_coberto_por_md"] == 0


def test_corrida_de_tracos_do_ocr_vira_uma():
    saida = ex.remover_lixo_ocr(
        "SÍMBOLO | " + "— " * 500 + "Primário | 13,8 - 2,5 kV", " | ", 10
    )
    assert saida == "SÍMBOLO | ——— Primário | 13,8 - 2,5 kV"


def test_gravar_jsonl_usa_lf_em_todo_computador(tmp_path):
    # No Windows, write_text sem newline troca \n por \r\n e o sha do arquivo deixa de ser o da VM.
    saida = tmp_path / "x.jsonl"
    ex.gravar_jsonl(saida, [{"a": "é"}, {"b": 2}])
    assert saida.read_bytes() == '{"a": "é"}\n{"b": 2}\n'.encode()
