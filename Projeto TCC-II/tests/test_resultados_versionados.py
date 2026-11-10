"""Confere os resultados salvos em ``resultados/``, que o painel exibe."""
import pytest

import resultados as R
from conftest import ALVOS, PASTA_RESULTADOS, conferir_metricas_das_previsoes


@pytest.mark.parametrize("alvo", ALVOS)
def test_metricas_saem_das_previsoes(resultados_motor, alvo):
    conferir_metricas_das_previsoes(resultados_motor / alvo)


@pytest.mark.parametrize("alvo", ALVOS)
def test_painel_carrega_sem_pendencias(resultados_motor, alvo):
    assert R.carregar_resultados(PASTA_RESULTADOS, alvo).pendencias == []
