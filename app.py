"""Painel do TCC (Streamlit): ponto de entrada e navegação entre as 3 páginas.

Só exibe resultados já salvos pelo motor (``python cripto_regressao.py``) em
``resultados/``. As páginas ficam em ``paginas/``; o que elas compartilham, em ``painel.py``.

Execução: ``streamlit run app.py``.
"""
import sys
from pathlib import Path

import streamlit as st

PASTA_APP = Path(__file__).parent
if str(PASTA_APP) not in sys.path:
    sys.path.insert(0, str(PASTA_APP))

import painel  # noqa: E402

PAGINAS = [
    st.Page("paginas/1_preco.py", title="1 · Preço: a armadilha do R²",
            icon=":material/warning:", default=True),
    st.Page("paginas/2_retorno.py", title="2 · Retorno: o treino correto",
            icon=":material/trending_up:"),
    st.Page("paginas/3_comparacao.py", title="3 · Comparação dos modelos",
            icon=":material/leaderboard:"),
]

st.set_page_config(layout="wide", page_title="TCC — Regressão em criptomoedas",
                   page_icon=":material/monitoring:", initial_sidebar_state="collapsed")
st.markdown(painel.CSS, unsafe_allow_html=True)
st.navigation(PAGINAS, position="top").run()
