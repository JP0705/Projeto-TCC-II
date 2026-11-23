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
    assert R.previsao_constante(prev, "MQO") is False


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








def test_indicadores_confianca(res):
    ind = R.indicadores_confianca(res)
    assert len(ind) == 15
    assert ind["r2_base_validacao"].notna().all() and ind["r2_base_teste"].notna().all()
    assert (ind["bate_baseline_teste"] == (ind["r2_base_teste"] > 0)).all()
    assert ind["coef_zerados"].between(0, 15).all()
    assert pd.isna(ind[ind.modelo == "MQO"]["alpha_no_limite"]).all()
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
    assert R.fmt_br(-0.00001, pct=True, casas=2) == "0,00%"  # sem "-0,00%"






def test_ajustes_constantes_por_conjunto():
    falsas = _previsoes_falsas(np.array([0.1, 0.2, 0.3, 0.3, 0.4, 0.4]), [1, 1, 2, 2, 3, 3])
    r = R.Resultados(previsoes_validacao=falsas.iloc[:4],
                     previsoes_teste=falsas.iloc[4:].drop(columns="dobra"))
    prev = R.previsoes_ativo(r, "BTC", "ambos")
    assert R.ajustes_constantes(prev, "Lasso") == {"teste": True, "dobras": [2], "n_dobras": 2}
    mqo = R.ajustes_constantes(prev, "MQO")
    assert mqo["teste"] is False and mqo["dobras"] == []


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


def test_modelo_destaque(res):
    assert R.modelo_destaque(res, "BTC") in R.MODELOS
    assert R.modelo_destaque(R.Resultados(), "BTC") is None


def test_r2_lado_a_lado_mostra_a_armadilha(res_preco):
    """No preço, o R² é alto e o R² vs. baseline fica perto de zero (ou negativo)."""
    for conj in ("validacao", "teste"):
        t = R.r2_lado_a_lado(res_preco, conj)
        assert list(t["ativo"]) == R.ATIVOS
        assert (t["R2"] > 0.9).all() and (t["R2_vs_baseline"] < 0.05).all()
    assert R.r2_lado_a_lado(R.Resultados(), "teste").empty


def test_evidencias_persistencia(res_preco):
    ev = R.evidencias_persistencia(res_preco, "teste")
    assert len(ev) == 15
    assert (ev["corr_hoje"] > 0.9).all()  # a previsão anda junto com o preço de hoje
    assert ev["peso_niveis"].between(0, 1).all()


def test_evidencias_peso_dos_niveis_conta_manual():
    datas = pd.date_range("2024-01-01", periods=3, freq="D")
    prev = pd.DataFrame({"data": datas, "ativo": "BTC", "real": [1.0, 2.0, 3.0],
                         **{m: [1.0, 2.0, 3.0] for m in R.MODELOS}, R.BASELINE: [1.0, 2.0, 3.5]})
    coef = pd.DataFrame({m: [3.0, -1.0, 0.0] for m in R.MODELOS},
                        index=["fechamento", "retorno_log", "abertura"])
    r = R.Resultados(previsoes_teste=prev, coeficientes={"BTC": coef}, alvo="preco")
    linha = R.evidencias_persistencia(r, "teste").query("ativo == 'BTC' and modelo == 'MQO'")
    assert linha["peso_niveis"].iloc[0] == pytest.approx(0.75)
    assert linha["corr_hoje"].iloc[0] == pytest.approx(np.corrcoef([1, 2, 3], [1, 2, 3.5])[0, 1])


def test_variaveis_preco_existem_no_motor():
    import cripto_regressao as motor

    assert set(R.VARIAVEIS_PRECO) <= set(motor.VARIAVEIS_NIVEL)


def test_erro_relativo_movel_conta_manual():
    datas = pd.date_range("2024-01-01", periods=4, freq="D")
    prev = pd.DataFrame({"data": datas, "conjunto": "Teste final", "real": [1.0, 1.0, 1.0, 1.0],
                         **{m: [1.0, 3.0, 1.0, 1.0] for m in R.MODELOS},
                         R.BASELINE: [2.0, 2.0, 2.0, 2.0]})
    t = R.erro_relativo_movel(prev, janela=2)
    assert len(t) == 3
    # janela 1: erros do modelo 0 e 4 (média 2), do baseline 1 e 1 (média 1) → √2
    assert t["MQO"].iloc[0] == pytest.approx(2 ** 0.5)
    assert t["MQO"].iloc[2] == pytest.approx(0.0)
