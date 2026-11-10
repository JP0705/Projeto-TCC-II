import json

import numpy as np
import pandas as pd
import pytest

import cripto_regressao as motor
from tests.conftest import ALVOS, BASELINE, MODELOS_PREV, RAIZ

ATIVOS = ["BTC", "ETH", "SOL"]
COL_VALIDACAO = ["data", "ativo", "dobra", "real", *MODELOS_PREV]
COL_TESTE = ["data", "ativo", "real", *MODELOS_PREV]


def test_metricas_conta_manual():
    y = pd.Series([0.01, -0.02, 0.03])
    pred = pd.Series([0.0, -0.01, 0.01])
    m = motor.metricas(y, pred)
    assert m["RMSE"] == pytest.approx(0.0141421, rel=1e-5)
    assert m["MAE"] == pytest.approx(0.0133333, rel=1e-5)
    assert m["R2"] == pytest.approx(0.5263158, rel=1e-5)
    assert m["R2_vs_baseline"] == pytest.approx(0.5714286, rel=1e-5)
    assert m["Acuracia_direcional"] == pytest.approx(2 / 3, rel=1e-6)


def test_metricas_com_referencia_de_preco():
    real = np.array([110.0, 90.0, 105.0])
    pred = np.array([104.0, 102.0, 95.0])
    ref = np.array([100.0, 100.0, 100.0])
    m = motor.metricas(real, pred, ref)
    # sobe/sobe (acerto), desce/sobe (erro), sobe/desce (erro)
    assert m["Acuracia_direcional"] == pytest.approx(1 / 3)
    esperado = 1 - (36 + 144 + 100) / (100 + 100 + 25)
    assert m["R2_vs_baseline"] == pytest.approx(esperado)


def test_baseline_nao_tem_direcao_e_empata_consigo():
    ref = np.array([100.0, 101.0])
    m = motor.metricas(np.array([101.0, 99.0]), ref, ref)
    assert np.isnan(m["Acuracia_direcional"])
    assert m["R2_vs_baseline"] == pytest.approx(0.0)


def test_variaveis_por_alvo():
    retorno = motor.ALVOS["retorno"]["variaveis"]
    preco = motor.ALVOS["preco"]["variaveis"]
    assert len(retorno) == 15 and len(preco) == 21
    assert not set(retorno) & set(motor.VARIAVEIS_NIVEL)
    assert set(retorno) < set(preco)
    for variaveis in (retorno, preco):
        assert not [v for v in variaveis if v.startswith("alvo_")]
        assert "conjunto" not in variaveis and "data" not in variaveis


def test_todas_as_colunas_da_base_tem_destino():
    base = motor.ler_base("BTC")
    usadas = set(motor.ALVOS["preco"]["variaveis"]) | {
        "conjunto", "alvo_retorno_t1", "alvo_fechamento_t1"}
    assert usadas == set(base.columns)


@pytest.mark.parametrize("simbolo", ATIVOS)
def test_baseline_de_persistencia_coincide_nos_dois_alvos(simbolo):
    """Prever preço de hoje equivale a prever retorno zero, com o mesmo alvo real."""
    base = motor.ler_base(simbolo)
    _, y_ret, ref_ret = motor.preparar_dados(base, "retorno")
    _, y_preco, ref_preco = motor.preparar_dados(base, "preco")
    assert (ref_ret == 0).all()
    pd.testing.assert_series_equal(ref_preco, base["fechamento"], check_names=False)
    np.testing.assert_allclose(np.log(y_preco / ref_preco), y_ret, atol=1e-9)


@pytest.mark.parametrize("simbolo", ATIVOS)
def test_divisao_segue_a_coluna_conjunto(simbolo):
    base = motor.ler_base(simbolo)
    dev, teste = motor.separar_conjuntos(base)
    assert (dev["conjunto"] == "treino").all() and (teste["conjunto"] == "teste").all()
    assert len(dev) == 1168 and len(teste) == 292
    assert dev.index.max() < teste.index.min()


def test_divisao_recusa_teste_antes_do_treino():
    idx = pd.date_range("2024-01-01", periods=4, freq="D")
    base = pd.DataFrame({"conjunto": ["teste", "teste", "treino", "treino"]}, index=idx)
    with pytest.raises(ValueError):
        motor.separar_conjuntos(base)


def test_escala_do_alvo_nao_muda_a_previsao_relativa():
    """Com y padronizado, multiplicar o alvo por uma constante só reescala a previsão."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 3)), columns=list("abc"))
    y = pd.Series(X["a"] * 2 + rng.normal(size=200))
    for nome in ("Ridge", "Lasso", "ElasticNet", "Huber"):
        p1 = motor.montar_estimador(nome, 1, False).fit(X, y).predict(X)
        p2 = motor.montar_estimador(nome, 1, False).fit(X, y * 60_000).predict(X)
        np.testing.assert_allclose(p2, p1 * 60_000, rtol=1e-3, atol=60), nome


def test_ajuste_final_descarta_ultimas_h(monkeypatch):
    registro = []

    class Falso:
        def fit(self, X, y):
            registro.append(len(X))
            return self

        def predict(self, X):
            return np.zeros(len(X))

    monkeypatch.setattr(motor, "montar_estimador", lambda *a, **k: Falso())
    idx = pd.date_range("2024-01-01", periods=12, freq="D")
    X_dev = pd.DataFrame({"a": np.arange(10.0)}, index=idx[:10])
    y_dev = pd.Series(np.arange(10.0), index=idx[:10])
    X_te = pd.DataFrame({"a": [1.0, 2.0]}, index=idx[10:])
    y_te = pd.Series([0.1, 0.2], index=idx[10:])
    ref = pd.Series(0.0, index=idx[10:])

    motor.avaliar_teste_final(X_dev, y_dev, X_te, y_te, ref, 1, False)
    assert registro and set(registro) == {9}


@pytest.mark.parametrize("alvo", ALVOS)
def test_colunas_previsoes(resultados_motor, alvo):
    val = pd.read_csv(resultados_motor / alvo / "previsoes_validacao_h1.csv")
    tes = pd.read_csv(resultados_motor / alvo / "previsoes_teste_final_h1.csv")
    assert list(val.columns) == COL_VALIDACAO
    assert list(tes.columns) == COL_TESTE
    assert not val[MODELOS_PREV].isna().any().any()
    assert not tes[MODELOS_PREV].isna().any().any()


@pytest.fixture(scope="module", params=ALVOS)
def experimento(request, resultados_motor):
    with open(resultados_motor / request.param / "experimento_h1.json", encoding="utf-8") as f:
        return json.load(f)


def test_divisao_temporal(experimento):
    assert set(experimento["ativos"]) == set(ATIVOS)
    assert experimento["fracao_teste"] == pytest.approx(0.2)
    for simbolo, a in experimento["ativos"].items():
        assert a["desenvolvimento"]["n"] == 1168, simbolo
        assert a["teste_final"]["n"] == 292, simbolo
        assert a["desenvolvimento"]["fim"] == "2024-03-13", simbolo
        assert a["teste_final"]["inicio"] == "2024-03-14", simbolo
        assert a["teste_final"]["fim"] == "2024-12-30", simbolo
        dobras = a["dobras"]
        assert len(dobras) == motor.N_SPLITS, simbolo
        for d in dobras:
            dif = pd.Timestamp(d["validacao_inicio"]) - pd.Timestamp(d["treino_fim"])
            assert dif == pd.Timedelta(days=2), simbolo  # gap de 1 observação
        for ant, prox in zip(dobras, dobras[1:]):
            assert (pd.Timestamp(prox["validacao_inicio"])
                    - pd.Timestamp(ant["validacao_fim"])) == pd.Timedelta(days=1)
        assert dobras[-1]["validacao_fim"] <= a["desenvolvimento"]["fim"]


def test_json_registra_origem(experimento):
    for simbolo, a in experimento["ativos"].items():
        assert a["sha256"] == motor.sha256_arquivo(RAIZ / a["arquivo"])
    assert experimento["busca_hiperparametros"] is True
    assert set(experimento["grades"]) == {"OLS", "Ridge", "Lasso", "ElasticNet", "Huber"}
    assert set(experimento["grades"]["ElasticNet"]) == {"alpha", "l1_ratio"}
    assert experimento["variaveis"] == motor.ALVOS[experimento["alvo"]]["variaveis"]


def test_hiperparametros_salvos_estao_na_grade(resultados_motor):
    for alvo in ALVOS:
        h = pd.read_csv(resultados_motor / alvo / "hiperparametros_h1.csv")
        with open(resultados_motor / alvo / "experimento_h1.json", encoding="utf-8") as f:
            grades = json.load(f)["grades"]
        for modelo, grade in grades.items():
            sub = h[h["modelo"] == modelo]
            assert len(sub) == 3 * motor.N_SPLITS, (alvo, modelo)
            for param, valores in grade.items():
                assert np.isin(sub[param].round(10), np.round(valores, 10)).all(), (alvo, modelo)


def test_coeficientes_usam_as_variaveis_do_alvo(resultados_motor):
    for alvo in ALVOS:
        coef = pd.read_csv(resultados_motor / alvo / "coeficientes_BTC_h1.csv", index_col=0)
        assert list(coef.index) == motor.ALVOS[alvo]["variaveis"]
        assert BASELINE not in coef.columns
