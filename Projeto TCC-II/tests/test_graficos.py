import math

import numpy as np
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


def test_real_previsto(res):
    prev = previsoes_ativo(res, "BTC", "validacao")
    faixas = faixas_periodos(res.experimento, "BTC")
    zoom = (faixas[1]["inicio"], faixas[1]["fim"])
    fig = graficos.fig_real_previsto(prev, ["Lasso", "OLS"], faixas, zoom, "t")
    assert _nomes(fig) == {"real", "Lasso", "OLS"}
    for t in fig.data:
        assert t.line.color == CORES[t.name]
    assert len(fig.layout.shapes) == 3 and all(s.type == "rect" for s in fig.layout.shapes)
    assert {a.text for a in fig.layout.annotations} == set(ROTULOS)
    assert len(fig.layout.xaxis.range) == 2
    sem_zoom = graficos.fig_real_previsto(prev, ["OLS"], faixas, None, "t")
    assert sem_zoom.layout.xaxis.range is None


def test_dispersao_retorno(res):
    prev = previsoes_ativo(res, "BTC", "teste")
    fig = graficos.fig_dispersao(prev, "Lasso")
    for eixo in (fig.layout.xaxis.range, fig.layout.yaxis.range):
        assert all(math.isfinite(v) for v in eixo) and eixo[1] > 0 and eixo[0] == -eixo[1]


def test_dispersao_preco_acompanha_os_valores(res_preco):
    prev = previsoes_ativo(res_preco, "BTC", "teste")
    fig = graficos.fig_dispersao(prev, "OLS", "preco")
    inf, sup = fig.layout.xaxis.range
    assert inf > 0 and inf <= prev["real"].min() and sup >= prev["real"].max()
    assert "USD" in fig.layout.xaxis.title.text


def test_real_previsto_rotula_a_unidade_do_alvo(res_preco):
    prev = previsoes_ativo(res_preco, "BTC", "teste")
    fig = graficos.fig_real_previsto(prev, ["OLS"], [], None, "t", "preco")
    assert "USD" in fig.layout.yaxis.title.text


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
