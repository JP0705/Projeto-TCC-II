from datetime import date

import numpy as np
import pandas as pd
import pytest

import resultados as R


@pytest.fixture(scope="module")
def pasta_completa(resultados_motor):
    return resultados_motor


@pytest.fixture(scope="module")
def res(pasta_completa):
    return R.carregar_resultados(pasta_completa, "retorno")


@pytest.fixture(scope="module")
def res_preco(pasta_completa):
    return R.carregar_resultados(pasta_completa, "preco")


def _previsoes_falsas(valores_modelo, dobras):
    """Previsões sintéticas de uma moeda, para testar regras sem depender dos resultados."""
    datas = pd.date_range("2024-01-01", periods=len(valores_modelo), freq="D")
    base = {"data": datas, "ativo": "BTC", "dobra": dobras, "real": 0.01}
    colunas = {m: 0.001 * (i + 1) * np.arange(len(datas)) for i, m in enumerate(R.MODELOS)}
    colunas["Lasso"] = valores_modelo
    return pd.DataFrame({**base, **colunas, R.BASELINE: 0.0})


def test_carrega_completo(res):
    assert res.pendencias == []
    for m in (res.metricas_validacao, res.metricas_teste):
        assert len(m) == 18
        assert np.allclose(m["MSE"], m["RMSE"] ** 2)
    assert set(res.coeficientes) == set(R.ATIVOS)
    assert res.experimento is not None
    assert pd.api.types.is_datetime64_any_dtype(res.previsoes_teste["data"])
    assert len(res.hiperparametros_teste) == 15
    assert res.alvo == "retorno"


def test_carrega_os_dois_alvos(res, res_preco):
    assert res_preco.pendencias == [] and res_preco.alvo == "preco"
    assert res_preco.previsoes_teste["real"].median() > 1  # USD, não log-retorno
    assert abs(res.previsoes_teste["real"].median()) < 1


def test_pasta_vazia_lista_pendencias(tmp_path):
    r = R.carregar_resultados(tmp_path)
    assert r.metricas_validacao is None and r.metricas_teste is None
    assert r.previsoes_validacao is None and r.previsoes_teste is None
    assert r.hiperparametros is None and r.hiperparametros_teste is None
    assert r.experimento is None and r.coeficientes == {}
    assert r.pendencias and all(": ausente" in p for p in r.pendencias)
    assert R.indicadores_confianca(r) is not None  # nao lanca


def test_arquivo_corrompido(pasta_completa, tmp_path):
    import shutil

    pasta = tmp_path / "resultados"
    shutil.copytree(pasta_completa, pasta)
    arquivo = pasta / "retorno" / "metricas_h1.csv"
    df = pd.read_csv(arquivo).drop(columns=["MAE"])
    df.to_csv(arquivo, index=False)
    r = R.carregar_resultados(pasta)
    assert r.metricas_validacao is None
    assert "metricas_h1.csv: colunas inesperadas" in r.pendencias
    assert r.metricas_teste is not None


def test_independe_da_pasta_atual(pasta_completa, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TCC_RESULTADOS", str(pasta_completa))
    assert R.pasta_resultados_padrao() == pasta_completa
    assert R.carregar_resultados().pendencias == []


def test_carregar_precos():
    p = R.carregar_precos()
    assert set(p) == set(R.ATIVOS)
    assert list(p["BTC"].columns) == ["data", "fechamento"]
    assert len(p["SOL"]) == 1460


def test_previsoes_do_dia_sem_previsao(res):
    d = R.previsoes_do_dia(res, "BTC", date(2021, 2, 1))
    assert d.empty
    assert list(d.columns) == [
        "modelo", "real", "previsto", "conjunto", "dobra", "acertou_direcao"
    ]


def test_previsoes_do_dia_teste(res):
    d = R.previsoes_do_dia(res, "BTC", date(2024, 6, 15))
    assert len(d) == 6
    assert (d["conjunto"] == "Teste final").all()
    assert d["real"].nunique() == 1
    base = d[d["modelo"] == R.BASELINE]
    assert base["acertou_direcao"].isna().all()


def test_direcao_no_preco_usa_o_fechamento_de_hoje(res_preco):
    """Com preço, os sinais de previsto e real são sempre positivos: a direção é o movimento."""
    dia = date(2024, 6, 15)
    d = R.previsoes_do_dia(res_preco, "BTC", dia)
    prev = R.previsoes_ativo(res_preco, "BTC", "teste")
    hoje = prev[prev["data"].dt.date == dia].iloc[0][R.BASELINE]
    for linha in d[d["modelo"].isin(R.MODELOS)].itertuples():
        esperado = np.sign(linha.previsto - hoje) == np.sign(linha.real - hoje)
        assert bool(linha.acertou_direcao) == bool(esperado), linha.modelo


def test_previsoes_ativo_ambos(res):
    a = R.previsoes_ativo(res, "BTC", "ambos")
    assert len(a) == 970 + 292
    assert a["data"].is_monotonic_increasing
    assert list(a.columns) == [
        "data", "conjunto", "dobra", "real", *R.MODELOS, R.BASELINE
    ]
    t = R.previsoes_ativo(res, "BTC", "teste")
    assert t["dobra"].isna().all()


def test_previsao_constante():
    prev = _previsoes_falsas(np.full(6, 0.002), [1] * 6)
    assert R.previsao_constante(prev, "Lasso") is True
    assert R.previsao_constante(prev, "OLS") is False


def test_faixas(res):
    f = R.faixas_periodos(res.experimento, "BTC")
    assert [x["rotulo"] for x in f] == [
        "Treino inicial",
        "Validação walk-forward (dobras 1 a 5)",
        "Teste final (usado uma única vez)",
    ]
    for ant, atual in zip(f, f[1:]):
        assert atual["inicio"] > ant["fim"]
        assert (atual["inicio"] - ant["fim"]).days <= 2
    assert f[-1]["fim"] == date(2024, 12, 30)


def test_intervalo_atalho(res):
    t = R.previsoes_ativo(res, "BTC", "teste")
    assert R.intervalo_atalho("Últimos 30 dias", t) == (
        date(2024, 12, 1), date(2024, 12, 30))
    curto = t.head(100)
    ini, _ = R.intervalo_atalho("Últimos 250 dias", curto)
    assert ini == curto["data"].min().date()


def test_intervalo_atalho_conjuntos(res):
    a = R.previsoes_ativo(res, "BTC", "ambos")
    assert R.intervalo_atalho("Teste final completo", a) == (
        date(2024, 3, 14), date(2024, 12, 30))
    ini, fim = R.intervalo_atalho("Validação completa", a)
    assert fim <= date(2024, 3, 13) and ini < fim
    assert R.intervalo_atalho("Série completa", a)[0] == ini
    assert set(R.ATALHOS) >= {"Intervalo personalizado"}


def test_normalizar_intervalo():
    mn, mx = date(2025, 1, 1), date(2025, 12, 31)
    assert R.normalizar_intervalo((), mn, mx) == (mn, mx)
    d = date(2025, 6, 1)
    assert R.normalizar_intervalo((d,), mn, mx) == (d, mx)
    d2 = date(2025, 8, 1)
    assert R.normalizar_intervalo((d2, d), mn, mx) == (d, d2)
    assert R.normalizar_intervalo(
        (date(2020, 1, 1), date(2030, 1, 1)), mn, mx) == (mn, mx)


def test_indicadores_confianca(res):
    ind = R.indicadores_confianca(res)
    assert len(ind) == 15
    assert ind["r2_base_validacao"].notna().all() and ind["r2_base_teste"].notna().all()
    assert (ind["bate_baseline_teste"] == (ind["r2_base_teste"] > 0)).all()
    assert ind["coef_zerados"].between(0, 15).all()
    assert pd.isna(ind[ind.modelo == "OLS"]["alpha_no_limite"]).all()
    for modelo in ("Ridge", "Lasso", "ElasticNet", "Huber"):
        assert ind[ind.modelo == modelo]["alpha_no_limite"].notna().all(), modelo


def test_indicadores_sem_json(res):
    import dataclasses

    r = dataclasses.replace(res, experimento=None)
    ind = R.indicadores_confianca(r)
    assert pd.isna(ind["alpha_no_limite"]).all()


def test_rmse_relativo_por_dobra(res):
    r = R.rmse_relativo_por_dobra(res.previsoes_validacao)
    assert len(r) == 75
    assert (r["rmse_relativo"] > 0).all()
    assert list(r.columns) == ["ativo", "dobra", "modelo", "rmse_relativo"]


def test_fmt_br():
    assert R.fmt_br(0.027194, 5) == "0,02719"
    assert R.fmt_br(-0.0557, pct=True, casas=2) == "-5,57%"
    assert R.fmt_br(float("nan")) == "—"
    assert R.fmt_br(None) == "—"


def test_serie_completa_mostra_treino_inicial(res):
    f = R.faixas_periodos(res.experimento, "BTC")
    for conj in ("validacao", "teste", "ambos"):
        prev = R.previsoes_ativo(res, "BTC", conj)
        ini, fim = R.intervalo_atalho("Série completa", prev, f)
        assert ini <= f[0]["inicio"] < f[0]["fim"] < fim, conj
        assert R.limites_grafico(prev, f) == (ini, fim)
        assert fim == prev["data"].max().date()
    # sem faixas (JSON ausente), o zoom segue as datas das previsões
    a = R.previsoes_ativo(res, "BTC", "ambos")
    assert R.intervalo_atalho("Série completa", a, []) == R.limites_grafico(a)
    assert R.limites_grafico(a)[0] == a["data"].min().date()


def test_atalhos_para():
    assert R.atalhos_para("ambos") == R.ATALHOS
    val, tes = R.atalhos_para("validacao"), R.atalhos_para("teste")
    assert "Teste final completo" not in val and "Validação completa" in val
    assert "Validação completa" not in tes and "Teste final completo" in tes
    for lista in (val, tes):
        assert set(lista) == set(R.ATALHOS) - ({"Teste final completo"} if lista is val
                                               else {"Validação completa"})
        assert "Série completa" in lista and "Intervalo personalizado" in lista


def test_ajustes_constantes_por_conjunto():
    falsas = _previsoes_falsas(np.array([0.1, 0.2, 0.3, 0.3, 0.4, 0.4]), [1, 1, 2, 2, 3, 3])
    r = R.Resultados(previsoes_validacao=falsas.iloc[:4],
                     previsoes_teste=falsas.iloc[4:].drop(columns="dobra"))
    prev = R.previsoes_ativo(r, "BTC", "ambos")
    assert R.ajustes_constantes(prev, "Lasso") == {"teste": True, "dobras": [2], "n_dobras": 2}
    ols = R.ajustes_constantes(prev, "OLS")
    assert ols["teste"] is False and ols["dobras"] == []


def test_valor_numerico_corrompido(pasta_completa, tmp_path):
    import shutil

    pasta = tmp_path / "resultados"
    shutil.copytree(pasta_completa, pasta)
    arquivo = pasta / "retorno" / "metricas_teste_final_h1.csv"
    df = pd.read_csv(arquivo)
    df["RMSE"] = df["RMSE"].astype(object)
    df.loc[0, "RMSE"] = "abc"
    df.to_csv(arquivo, index=False)
    r = R.carregar_resultados(pasta)  # nao lanca
    assert r.metricas_teste is None
    assert "metricas_teste_final_h1.csv: colunas inesperadas" in r.pendencias
    assert r.metricas_validacao is not None


def test_comparacao_alvos_mesma_escala(res, res_preco):
    t = R.comparacao_alvos(res, res_preco, "teste")
    assert len(t) == 2 * 3 * 5
    assert set(t["alvo_treinado"]) == {"retorno", "preco"}
    assert (t["n"] + t["n_invalidas"] == 292).all()
    assert t["RMSE"].between(0.001, 1).all()  # log-retorno, não USD


def test_real_implicito_do_preco_e_o_retorno_real(res, res_preco):
    """Baseline igual nos dois alvos: o retorno real implícito no preço é o retorno real."""
    for conjunto in ("validacao", "teste"):
        for a in R.ATIVOS:
            ret = R.previsoes_ativo(res, a, conjunto)
            pre = R.previsoes_ativo(res_preco, a, conjunto)
            assert ret["data"].equals(pre["data"])
            np.testing.assert_allclose(np.log(pre["real"] / pre[R.BASELINE]), ret["real"],
                                       atol=1e-9)


def test_retorno_implicito_ignora_preco_nao_positivo():
    df = pd.DataFrame({"real": [101.0, 99.0], "Lasso": [-5.0, 100.0], R.BASELINE: [100.0, 100.0]})
    c = R._retornos_comparaveis(R.Resultados(alvo="preco"), df, "Lasso")
    assert np.isnan(c["previsto"].iloc[0]) and c["previsto"].iloc[1] == 0.0


def test_resumo_automatico(res):
    frases = R.resumo_automatico(res)
    assert len(frases) == 3
    assert "de 15 combinações" in frases[0] and "de 15 combinações" in frases[1]
    assert all(a in frases[2] for a in R.ATIVOS)
    assert R.resumo_automatico(R.Resultados()) == []
