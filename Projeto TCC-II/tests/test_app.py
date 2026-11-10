"""Testes de fumaça da interface (streamlit.testing.v1.AppTest).

Precisam de Streamlit e Plotly; sem eles, o módulo inteiro é pulado.
"""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).parents[1] / "app.py")
PAGINAS = ["Visão geral", "Real × previsto", "Comparação e confiabilidade",
           "Coeficientes e hiperparâmetros", "Metodologia e dados"]
ROTULO_PRECO = "Preço do dia seguinte"
AVISO = ("Trabalho acadêmico. Previsões não são garantia de comportamento futuro "
         "nem recomendação de investimento.")
PENDENTE = "Resultado ainda não produzido"


def _abrir(monkeypatch, pasta) -> AppTest:
    monkeypatch.setenv("TCC_RESULTADOS", str(pasta))
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _ir_para(at: AppTest, pagina: str) -> AppTest:
    at.radio(key="pagina").set_value(pagina).run()
    assert not at.exception, (pagina, [e.value for e in at.exception])
    return at


def _avisos(at: AppTest) -> list[str]:
    return [w.value for w in at.warning] + [i.value for i in at.info]


@pytest.mark.parametrize("pagina", PAGINAS)
def test_paginas_abrem(monkeypatch, resultados_motor, pagina):
    at = _ir_para(_abrir(monkeypatch, resultados_motor), pagina)
    assert not any(PENDENTE in a for a in _avisos(at)), _avisos(at)
    if pagina == "Real × previsto":
        cartoes = [(m.label, m.value) for m in at.metric]
        assert cartoes
        at.selectbox(key="atalho_ambos").set_value("Últimos 30 dias").run()
        assert not at.exception
        assert [(m.label, m.value) for m in at.metric] == cartoes
        assert any("período completo" in c.value for c in at.caption)


@pytest.mark.parametrize("pagina", PAGINAS)
def test_paginas_abrem_no_alvo_preco(monkeypatch, resultados_motor, pagina):
    at = _abrir(monkeypatch, resultados_motor)
    at.radio(key="alvo").set_value(ROTULO_PRECO).run()
    at = _ir_para(at, pagina)
    assert not any(PENDENTE in a for a in _avisos(at)), _avisos(at)


def test_todas_as_moedas_nos_dois_alvos(monkeypatch, resultados_motor):
    at = _ir_para(_abrir(monkeypatch, resultados_motor), "Real × previsto")
    for rotulo in ("Retorno do dia seguinte", ROTULO_PRECO):
        at.radio(key="alvo").set_value(rotulo).run()
        for moeda in ("BTC", "ETH", "SOL"):
            at.selectbox(key="ativo").set_value(moeda).run()
            assert not at.exception, (rotulo, moeda)
            assert at.metric, (rotulo, moeda)


def test_comparacao_mostra_preco_vs_retorno(monkeypatch, resultados_motor):
    at = _ir_para(_abrir(monkeypatch, resultados_motor), "Comparação e confiabilidade")
    assert any(s.value == "Preço vs. retorno na mesma escala" for s in at.subheader)
    assert not any("dois alvos" in a for a in _avisos(at))


def test_real_previsto_intervalo_personalizado(monkeypatch, resultados_motor):
    at = _ir_para(_abrir(monkeypatch, resultados_motor), "Real × previsto")
    at.selectbox(key="atalho_ambos").set_value("Intervalo personalizado").run()
    assert not at.exception
    assert len(at.date_input) == 2  # intervalo + data específica


def test_sem_resultados(monkeypatch, tmp_path):
    at = _abrir(monkeypatch, tmp_path)
    for pagina in PAGINAS:
        _ir_para(at, pagina)
        assert any(PENDENTE in a for a in _avisos(at)), (pagina, _avisos(at))


def test_aviso_academico(monkeypatch, resultados_motor):
    at = _abrir(monkeypatch, resultados_motor)
    for pagina in PAGINAS:
        _ir_para(at, pagina)
        assert any(AVISO == i.value for i in at.sidebar.info), pagina


def test_atalhos_conforme_conjunto(monkeypatch, resultados_motor):
    at = _ir_para(_abrir(monkeypatch, resultados_motor), "Real × previsto")
    at.radio(key="conjunto").set_value("Validação walk-forward").run()
    assert not at.exception
    opcoes = at.selectbox(key="atalho_validacao").options
    assert "Teste final completo" not in opcoes and "Validação completa" in opcoes
    at.radio(key="conjunto").set_value("Teste final").run()
    opcoes = at.selectbox(key="atalho_teste").options
    assert "Validação completa" not in opcoes and "Teste final completo" in opcoes


def test_nota_de_previsao_constante(monkeypatch, resultados_motor):
    """No retorno do BTC, o Lasso zera todas as variáveis e a previsão fica constante."""
    at = _ir_para(_abrir(monkeypatch, resultados_motor), "Real × previsto")
    at.multiselect(key="modelos_retorno_BTC").set_value(["Lasso"]).run()
    assert not at.exception
    assert [i.value for i in at.info if "Lasso é constante" in i.value]


def test_serie_completa_inclui_treino_inicial(monkeypatch, resultados_motor):
    at = _ir_para(_abrir(monkeypatch, resultados_motor), "Real × previsto")
    zoom = [c.value for c in at.caption if c.value.startswith("Zoom:")]
    assert zoom and zoom[0].startswith("Zoom: 01/01/2021"), zoom


def test_sem_destaque_nao_rotula_escolhido(monkeypatch, resultados_motor, tmp_path):
    import shutil

    pasta = tmp_path / "resultados"
    shutil.copytree(resultados_motor, pasta)
    (pasta / "retorno" / "metricas_teste_final_h1.csv").unlink()
    at = _ir_para(_abrir(monkeypatch, pasta), "Real × previsto")
    assert not any("**OLS**" in c.value for c in at.caption)
    assert any("modelo destaque (escolhido na validação): —" in c.value
               for c in at.caption)
    assert any(PENDENTE in a for a in _avisos(at))


def test_visao_geral_sem_indicacao_de_secao(monkeypatch, resultados_motor):
    at = _ir_para(_abrir(monkeypatch, resultados_motor), "Visão geral")
    textos = [m.value for m in at.markdown]
    assert textos
    assert not any("(TCC " in t for t in textos), [t for t in textos if "(TCC " in t]
