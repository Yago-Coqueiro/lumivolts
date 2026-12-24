from src.data.contaminacao import Comparador, tirar_parecidas

TS37, TS40 = "Qual é o objeto da TS ANEEL nº 37/2026?", "Qual é o objeto da TS ANEEL nº 40/2026?"


def test_comparador_so_com_o_mesmo_documento():
    c = Comparador([TS37, "Qual é o prazo da prova?"], ["aneel:37", None])
    assert c.maior_f1(TS40) >= 0.8  # sem doc_id: compara com todas
    assert c.maior_f1(TS40, "aneel:40") < 0.8  # outro documento: o molde igual não entrega fato
    assert c.maior_f1(TS40, "aneel:37") >= 0.8  # mesmo documento: conta
    assert c.maior_f1("Qual é o prazo da prova?", "aneel:40") == 1.0  # referência sem documento vale para todos


def test_tirar_parecidas_com_e_sem_documento():
    pares = [{"pergunta": TS40, "doc_id": "aneel:40"}, {"pergunta": TS37, "doc_id": "aneel:37"}]
    assert tirar_parecidas(pares, [TS37], 0.8)[1] == 2
    mantidos, tiradas = tirar_parecidas(pares, [TS37], 0.8, ["aneel:37"])
    assert tiradas == 1 and [p["doc_id"] for p in mantidos] == ["aneel:40"]
