import math

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("plotly")

import graficos  # noqa: E402
from graficos import CORES  # noqa: E402
from resultados import (ATIVOS, BASELINE, MODELOS, carregar_precos,  # noqa: E402
                        carregar_resultados, faixas_periodos, previsoes_ativo,
                        rmse_relativo_por_dobra)

ROTULOS = ["Treino inicial", "Validação walk-forward (dobras 1 a 5)",
           "Teste final (usado uma única vez)"]


@pytest.fixture(scope="module")
def res(resultados_motor):
    return carregar_resultados(resultados_motor, "retorno")


@pytest.fixture(scope="module")
def res_preco(resultados_motor):
    return carregar_resultados(resultados_motor, "preco")


def _nomes(fig):
    return {t.name for t in fig.data}


def test_real_previsto_interativo(res):
    prev = previsoes_ativo(res, "BTC", "ambos")
    faixas = faixas_periodos(res.experimento, "BTC")
    fig = graficos.fig_real_previsto(prev, ["Lasso"], faixas, "t")
    assert _nomes(fig) == {"real", *MODELOS, BASELINE}
    visiveis = {t.name for t in fig.data if t.visible is not False and t.visible != "legendonly"}
    assert visiveis == {"real", "Lasso"}  # os demais começam desligados, na legenda
    for t in fig.data:
        assert t.line.color == CORES[t.name]
    assert len(fig.layout.shapes) == 3 and all(s.type == "rect" for s in fig.layout.shapes)
    assert {a.text for a in fig.layout.annotations} == set(ROTULOS)
    assert fig.layout.xaxis.rangeslider.visible is True
    botoes = fig.layout.updatemenus[0].buttons
    assert [b.label for b in botoes] == ["1M", "3M", "6M", "Tudo"]
    # "3M" termina no último dia dos dados (não depois) e reajusta o eixo vertical
    ini, fim = (pd.Timestamp(v) for v in botoes[1].args[0]["xaxis.range"])
    ultimo = prev["data"].max()
    assert abs(fim - ultimo) <= pd.Timedelta(days=1) and 85 <= (fim - ini).days <= 95
    baixo, alto = botoes[1].args[0]["yaxis.range"]
    janela = prev[prev["data"] >= ultimo - pd.Timedelta(days=90)]
    assert baixo < janela["real"].min() and alto > janela["real"].max()
    assert fig.layout.hovermode == "x unified"


def test_dispersao_retorno(res):
    prev = previsoes_ativo(res, "BTC", "teste")
    fig = graficos.fig_dispersao(prev, "Lasso")
    for eixo in (fig.layout.xaxis.range, fig.layout.yaxis.range):
        assert all(math.isfinite(v) for v in eixo) and eixo[1] > 0 and eixo[0] == -eixo[1]


def test_dispersao_preco_acompanha_os_valores(res_preco):
    prev = previsoes_ativo(res_preco, "BTC", "teste")
    fig = graficos.fig_dispersao(prev, "MQO", "preco")
    inf, sup = fig.layout.xaxis.range
    assert inf > 0 and inf <= prev["real"].min() and sup >= prev["real"].max()
    assert "USD" in fig.layout.xaxis.title.text


def test_real_previsto_rotula_a_unidade_do_alvo(res_preco):
    prev = previsoes_ativo(res_preco, "BTC", "teste")
    fig = graficos.fig_real_previsto(prev, ["MQO"], [], "t", "preco")
    assert "USD" in fig.layout.yaxis.title.text
    assert "US$" in fig.data[0].hovertemplate


def test_r2_enganoso(res_preco):
    from resultados import r2_lado_a_lado

    tab = r2_lado_a_lado(res_preco, "teste")
    fig = graficos.fig_r2_enganoso(tab, "t")
    assert len(fig.data) == 2
    np.testing.assert_allclose(fig.data[0].y, tab["R2"] * 100)
    np.testing.assert_allclose(fig.data[1].y, tab["R2_vs_baseline"] * 100)


def test_preco_vs_retorno(res, res_preco):
    from resultados import comparacao_alvos

    tab = comparacao_alvos(res, res_preco, "teste")
    fig = graficos.fig_preco_vs_retorno(tab, "t")
    assert len(fig.data) == 2 and all(len(t.y) == 15 for t in fig.data)


def test_coeficientes_destaca_niveis(res_preco):
    coef = res_preco.coeficientes["BTC"]
    fig = graficos.fig_coeficientes(coef, ["MQO"], "BTC", destacar=["fechamento"])
    cores = dict(zip(fig.data[0].y, fig.data[0].marker.color))
    assert cores["fechamento"] == graficos.TEMA and cores["retorno_log"] != graficos.TEMA


def test_heatmap_r2(res):
    met = res.metricas_teste
    # R2 trocado por um valor absurdo: o mapa deve ler só a coluna R2_vs_baseline
    fig = graficos.fig_heatmap_r2(met.assign(R2=999.0), "t")
    z = fig.data[0].z
    assert (len(z), len(z[0])) == (len(ATIVOS), len(MODELOS))
    assert list(fig.data[0].x) == MODELOS and list(fig.data[0].y) == ATIVOS
    esperado = (met.pivot(index="ativo", columns="modelo", values="R2_vs_baseline")
                .reindex(index=ATIVOS, columns=MODELOS).to_numpy())
    np.testing.assert_allclose(np.asarray(z, dtype=float), esperado, rtol=1e-12)
    assert fig.data[0].colorbar.title.text == "R² vs. baseline"


def test_rmse_relativo(res):
    fig = graficos.fig_rmse_relativo(res.metricas_validacao, "t")
    assert _nomes(fig) == set(MODELOS)
    assert len(fig.layout.shapes) == 1 and fig.layout.shapes[0].y0 == 1
    assert "baseline (persistência)" in [a.text for a in fig.layout.annotations]
    inf, sup = fig.layout.yaxis.range
    assert 0 < inf < 1 < sup  # aproximado em torno de 1, com a linha do baseline visível


def test_rmse_por_dobra(res):
    tab = rmse_relativo_por_dobra(res.previsoes_validacao)
    fig = graficos.fig_rmse_por_dobra(tab, "ETH")
    assert _nomes(fig) == set(MODELOS)
    assert all(len(t.x) == 5 for t in fig.data)


def test_coeficientes(res):
    fig = graficos.fig_coeficientes(res.coeficientes["BTC"], ["Ridge", "Lasso"], "BTC")
    assert _nomes(fig) == {"Ridge", "Lasso"}
    assert all(t.orientation == "h" for t in fig.data)


def test_alpha_por_dobra(res):
    fig = graficos.fig_alpha_por_dobra(res.hiperparametros, "Ridge")
    assert fig.layout.yaxis.type == "log"
    assert _nomes(fig) <= set(ATIVOS) and len(fig.data) >= 1


def test_precos():
    fig = graficos.fig_precos(carregar_precos(), "BTC")
    assert len(fig.data) == 1 and len(fig.data[0].x) > 100


def test_linha_do_tempo(res):
    fig = graficos.fig_linha_do_tempo(res.experimento, "BTC")
    assert _nomes(fig) == {"Treino", "Validação", "Teste final"}
    assert all(t.orientation == "h" for t in fig.data)


def test_atraso_deslocar_aproxima_do_real(res_preco):
    """A1: deslocada um dia, a previsão de preço cai quase sobre o preço real."""
    prev = previsoes_ativo(res_preco, "BTC", "teste")
    fig = graficos.fig_atraso(prev, "Huber", "t", dias=60)
    assert len(fig.data[0].x) == 60
    original, deslocada = (b.args[0]["y"][0] for b in fig.layout.updatemenus[0].buttons)
    real = np.array(fig.data[0].y, dtype=float)
    erro_orig = np.nanmean(np.abs(np.array(original, dtype=float) - real))
    erro_desl = np.nanmean(np.abs(np.array(deslocada[:-1], dtype=float) - real[:-1]))
    assert deslocada[-1] is None and erro_desl < erro_orig / 3


def test_placar(res):
    from resultados import erro_relativo_movel

    tab = erro_relativo_movel(previsoes_ativo(res, "BTC", "ambos"), 60)
    fig = graficos.fig_placar(tab, ["Lasso", "MQO"], "t")
    visiveis = {t.name for t in fig.data if t.visible is True}
    assert visiveis == {"Lasso", "MQO"} and _nomes(fig) == set(MODELOS)
    inf, sup = fig.layout.yaxis.range
    assert inf < 1 < sup


def test_ranking_pontos(res):
    fig = graficos.fig_ranking_pontos(res.metricas_teste, "t")
    assert _nomes(fig) == set(ATIVOS)
    for t in fig.data:
        assert list(t.y) == MODELOS and len(t.x) == len(MODELOS)
    esperado = res.metricas_teste.query("ativo == 'BTC' and modelo == 'Huber'")["R2_vs_baseline"]
    btc = next(t for t in fig.data if t.name == "BTC")
    assert btc.x[MODELOS.index("Huber")] == pytest.approx(esperado.iloc[0] * 100)
