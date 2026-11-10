from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).parents[1]
PASTA_RESULTADOS = RAIZ / "resultados"
ALVOS = ["retorno", "preco"]
BASELINE = "Baseline (persistência)"
MODELOS_PREV = ["OLS", "Ridge", "Lasso", "ElasticNet", "Huber", BASELINE]
PARES_PREV_METRICAS = [("previsoes_validacao_h1.csv", "metricas_h1.csv"),
                       ("previsoes_teste_final_h1.csv", "metricas_teste_final_h1.csv")]


def conferir_metricas_das_previsoes(pasta: Path) -> None:
    """As métricas salvas em ``pasta`` são recalculadas a partir das previsões salvas."""
    import cripto_regressao as motor

    for arq_prev, arq_met in PARES_PREV_METRICAS:
        prev = pd.read_csv(pasta / arq_prev)
        met = pd.read_csv(pasta / arq_met)
        assert len(met) == prev["ativo"].nunique() * len(MODELOS_PREV), arq_met
        for ativo, g in prev.groupby("ativo"):
            for modelo in MODELOS_PREV:
                esperado = met[(met["ativo"] == ativo) & (met["modelo"] == modelo)].iloc[0]
                obtido = motor.metricas(g["real"], g[modelo], g[BASELINE])
                for k, v in obtido.items():
                    if np.isnan(v):
                        assert np.isnan(esperado[k]), (arq_prev, ativo, modelo, k)
                    else:
                        assert v == pytest.approx(esperado[k], abs=1e-9, rel=1e-9), \
                            (arq_prev, ativo, modelo, k)


@pytest.fixture(scope="session")
def resultados_motor() -> Path:
    """Raiz dos resultados salvos pelo motor, com uma subpasta por alvo.

    Rodar o motor a cada teste seria lento neste computador; ``test_reproducao.py``
    confere que uma nova execução reproduz estes arquivos.
    """
    if not (PASTA_RESULTADOS / "retorno" / "metricas_h1.csv").is_file():
        pytest.fail("resultados/ ausente: execute `python cripto_regressao.py`")
    return PASTA_RESULTADOS
