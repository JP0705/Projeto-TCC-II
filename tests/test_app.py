"""Testes de fumaça da interface (streamlit.testing.v1.AppTest), nas 3 páginas.

Precisam de Streamlit e Plotly; sem eles, o módulo inteiro é pulado.
"""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).parents[1] / "app.py")
PAGINAS = ["paginas/1_preco.py", "paginas/2_retorno.py", "paginas/3_comparacao.py"]
TITULOS = ["Prever o preço: a armadilha do R² alto", "Prever o retorno: o treino correto",
           "Comparação dos modelos"]
AVISO = "Trabalho acadêmico. Previsões não são garantia de comportamento futuro"
PENDENTE = "Resultado ainda não produzido"


def _abrir(monkeypatch, pasta, pagina: str | None = None) -> AppTest:
    monkeypatch.setenv("TCC_RESULTADOS", str(pasta))
    at = AppTest.from_file(APP, default_timeout=90)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    if pagina is not None:
        at.switch_page(pagina).run()
        assert not at.exception, (pagina, [e.value for e in at.exception])
    return at


def _avisos(at: AppTest) -> list[str]:
    return [w.value for w in at.warning] + [i.value for i in at.info]


@pytest.mark.parametrize("pagina,titulo", list(zip(PAGINAS, TITULOS)))
def test_paginas_abrem(monkeypatch, resultados_motor, pagina, titulo):
    at = _abrir(monkeypatch, resultados_motor, pagina)
    assert [t.value for t in at.title] == [titulo]
    assert not any(PENDENTE in a for a in _avisos(at)), _avisos(at)
    assert any(AVISO in c.value for c in at.caption), "aviso acadêmico no rodapé"
    assert not at.sidebar.children or all(not e for e in at.sidebar)


def test_primeira_pagina_e_a_do_preco(monkeypatch, resultados_motor):
    at = _abrir(monkeypatch, resultados_motor)
    assert [t.value for t in at.title] == [TITULOS[0]]
    rotulos = [m.label for m in at.metric]
    assert rotulos.count("R²") == 3 and rotulos.count("R² vs. baseline") == 3


def test_preco_troca_moeda_e_conjunto(monkeypatch, resultados_motor):
    at = _abrir(monkeypatch, resultados_motor, PAGINAS[0])
    for moeda in ("ETH", "SOL"):
        at.button_group(key="ativo_preco").set_value(moeda).run()
        assert not at.exception, moeda
    at.button_group(key="conj_preco").set_value("Validação walk-forward").run()
    assert not at.exception
    assert any("Correlação" in m.label for m in at.metric)


def test_retorno_todas_as_moedas_e_conjuntos(monkeypatch, resultados_motor):
    at = _abrir(monkeypatch, resultados_motor, PAGINAS[1])
    for moeda in ("BTC", "ETH", "SOL"):
        at.button_group(key="ativo").set_value(moeda).run()
        for conj in ("Validação walk-forward", "Teste final", "Ambos"):
            at.button_group(key="conjunto").set_value(conj).run()
            assert not at.exception, (moeda, conj)
            assert at.metric, (moeda, conj)
    assert any(m.value.startswith("**Previsões do dia") for m in at.markdown)
    from datetime import date

    at.select_slider(key="dia_SOL_ambos").set_value(date(2024, 6, 15)).run()
    assert not at.exception
    assert any(m.value == "**Previsões do dia 15/06/2024**" for m in at.markdown)


def test_retorno_nota_de_previsao_constante(monkeypatch, resultados_motor):
    """No retorno do BTC, o Lasso zera todas as variáveis e a previsão fica constante."""
    at = _abrir(monkeypatch, resultados_motor, PAGINAS[1])
    notas = [i.value for i in at.info if "constante" in i.value]
    assert len(notas) == 1 and "Lasso" in notas[0]  # uma nota só, mesmo com dois modelos


def test_comparacao_alterna_alvo_e_conjunto(monkeypatch, resultados_motor):
    at = _abrir(monkeypatch, resultados_motor, PAGINAS[2])
    for alvo in ("Preço (armadilha)", "Retorno (treino correto)"):
        at.button_group(key="alvo_comparacao").set_value(alvo).run()
        for conj in ("Validação walk-forward", "Teste final"):
            at.button_group(key="conj_comparacao").set_value(conj).run()
            assert not at.exception, (alvo, conj)
    assert any(s.value == "O mesmo modelo, treinado no preço ou no retorno"
               for s in at.subheader)


def test_sem_resultados(monkeypatch, tmp_path):
    for pagina in PAGINAS:
        at = _abrir(monkeypatch, tmp_path, pagina)
        assert any(PENDENTE in a for a in _avisos(at)), (pagina, _avisos(at))


def test_sem_destaque_avisa(monkeypatch, resultados_motor, tmp_path):
    import shutil

    pasta = tmp_path / "resultados"
    shutil.copytree(resultados_motor, pasta)
    (pasta / "retorno" / "metricas_teste_final_h1.csv").unlink()
    at = _abrir(monkeypatch, pasta, PAGINAS[1])
    assert any(PENDENTE in a for a in _avisos(at))
    assert any(s.value.endswith("modelo destaque —") for s in at.subheader)


def test_encerramento_com_agradecimento(monkeypatch, resultados_motor):
    from textos import AUTORES, TITULO_TCC

    at = _abrir(monkeypatch, resultados_motor, PAGINAS[2])
    at.button(key="btn_agradecimento").click().run()
    assert not at.exception, [e.value for e in at.exception]
    html = " ".join(m.value for m in at.markdown)
    assert "Obrigado!" in html and TITULO_TCC in html and AUTORES in html

    at.button(key="btn_voltar").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert [t.value for t in at.title] == [TITULOS[2]]
