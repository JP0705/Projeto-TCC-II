"""Uma nova execução do motor reproduz os resultados salvos em ``resultados/``."""
import subprocess
import sys

import numpy as np
import pandas as pd

from conftest import RAIZ


def test_nova_execucao_reproduz_bitcoin(resultados_motor, tmp_path):
    subprocess.run(
        [sys.executable, str(RAIZ / "cripto_regressao.py"), "--moeda", "BTC",
         "--alvo", "retorno", "--saida", str(tmp_path)],
        cwd=tmp_path, timeout=600, check=True, capture_output=True,
    )
    for nome in ("metricas_h1.csv", "metricas_teste_final_h1.csv"):
        novo = pd.read_csv(tmp_path / "retorno" / nome)
        salvo = pd.read_csv(resultados_motor / "retorno" / nome)
        salvo = salvo[salvo["ativo"] == "BTC"].reset_index(drop=True)
        assert list(novo["modelo"]) == list(salvo["modelo"])
        for col in ("RMSE", "MAE", "R2", "R2_vs_baseline", "Acuracia_direcional"):
            assert np.allclose(novo[col], salvo[col], atol=1e-9, rtol=0, equal_nan=True), col


def test_rodada_parcial_nao_vai_para_a_pasta_principal():
    import cripto_regressao as motor

    assert motor.PASTA_PARCIAL != motor.PASTA_RESULTADOS
