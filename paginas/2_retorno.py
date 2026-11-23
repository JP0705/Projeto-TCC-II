"""Página 2: o alvo retorno, o treino correto."""
import pandas as pd
import streamlit as st

import graficos as g
import painel as p
from resultados import (
    ALVOS, BASELINE, CONJ_TESTE, CONJ_VALIDACAO, MODELOS, erro_relativo_movel, faixas_periodos,
    fmt_br, modelo_destaque, previsoes_ativo,
)
from textos import texto

res = p.resultados_do_alvo("retorno")
p.cabecalho("Prever o retorno: o treino correto", texto("intro_retorno"), res)

c1, c2 = st.columns([2, 3])
with c1:
    ativo = p.escolher_moeda("ativo")
with c2:
    rotulo_conj = p.escolher("Conjunto", list(p.CONJUNTOS), "conjunto", padrao="Ambos")
conj = p.CONJUNTOS[rotulo_conj]
destaque = modelo_destaque(res, ativo)

# ------------------------------------------------- 1. o modelo destaque
st.subheader(f"{ativo}: modelo destaque {destaque or '—'}")
st.caption("Destaque = menor erro na validação walk-forward; o teste final nunca é usado "
           "para escolher.")
if destaque is None:
    p.pendente("modelo destaque: coluna escolhido de metricas_teste_final_h1.csv")
else:
    fontes = []
    if conj in ("validacao", "ambos"):
        fontes.append((CONJ_VALIDACAO, res.metricas_validacao))
    if conj in ("teste", "ambos"):
        fontes.append((CONJ_TESTE, res.metricas_teste))
    for rotulo, met in fontes:
        if met is None:
            p.pendente()
            continue
        linha = met[(met["ativo"] == ativo) & (met["modelo"] == destaque)]
        if not linha.empty:
            p.cartoes_destaque(linha.iloc[0], "retorno", f"{rotulo} — período completo")

# ------------------------------------------------- 2. a série no tempo
st.subheader("Retorno de amanhã: real × previsto")
prev = previsoes_ativo(res, ativo, conj)
if prev.empty:
    p.pendente()
else:
    faixas = (faixas_periodos(res.experimento, ativo)
              if res.experimento and ativo in res.experimento.get("ativos", {}) else [])
    p.grafico(g.fig_real_previsto(prev, [destaque or MODELOS[0]], faixas,
                                  f"{ativo} — log-retorno de amanhã: real × previsto",
                                  "retorno"),
              "fig_serie_retorno")
    st.caption(texto("como_interagir"))
    p.nota_constante(prev)
    datas = prev["data"].dt.date.tolist()
    dia = st.select_slider("Arraste para escolher um dia e ver a previsão de cada modelo",
                           options=datas, value=datas[-1], format_func=p.data_br,
                           key=f"dia_{ativo}_{conj}")
    p.tabela_dia(res, ativo, dia)

    # --------------------------------------------- 3. placar ao longo do tempo
    st.subheader("Placar contra o baseline ao longo do tempo")
    janela = 60
    placar = erro_relativo_movel(previsoes_ativo(res, ativo, "ambos"), janela)
    if placar.empty:
        p.pendente()
    else:
        p.grafico(g.fig_placar(placar, [destaque or MODELOS[0], "MQO"],
                               f"{ativo} — erro do modelo ÷ erro do baseline, janelas de "
                               f"{janela} dias"),
                  "fig_placar")
        st.caption("Cada ponto resume os 60 dias anteriores. Na faixa verde (abaixo de 1), o "
                   "modelo errou menos que prever retorno zero naquele período. Linhas que "
                   "cruzam o 1 para cima e para baixo indicam que nenhum modelo vence de forma "
                   "consistente. Clique na legenda para incluir outros modelos.")

    # --------------------------------------------- 3. dispersão e coeficientes
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Previsto × real")
        m_disp = st.selectbox("Modelo", [*MODELOS, BASELINE],
                              index=MODELOS.index(destaque) if destaque in MODELOS else 0,
                              key="disp_modelo")
        p.grafico(g.fig_dispersao(prev, m_disp, "retorno"), "fig_dispersao")
        st.caption("Pontos sobre a diagonal seriam previsões perfeitas. Uma nuvem achatada na "
                   "horizontal indica previsões muito menores que a variação real.")
    with c2:
        st.subheader("Coeficientes")
        coef = res.coeficientes.get(ativo)
        if coef is None:
            p.pendente(f"coeficientes_{ativo}_h1.csv")
        else:
            modelos = st.multiselect("Modelos", MODELOS, default=MODELOS, key="modelos_coef")
            if modelos:
                p.grafico(g.fig_coeficientes(coef, modelos, ativo), "fig_coef")
            zerados = int((coef["Lasso"].abs() < 1e-12).sum())
            st.caption(f"O Lasso zerou {zerados} de {len(coef)} variáveis no ajuste final. "
                       f"{texto('ind_coef_zerados')}")

    # --------------------------------------------- detalhes técnicos
    with st.expander("Detalhes técnicos: hiperparâmetros e tabela completa de previsões"):
        p.detalhes_hiperparametros(res)
        st.markdown("**Todas as previsões**")
        casas = ALVOS["retorno"]["casas"]
        exib = pd.DataFrame({"Data": prev["data"].dt.strftime("%d/%m/%Y"),
                             "Conjunto": prev["conjunto"],
                             "Dobra": prev["dobra"].map(p.inteiro),
                             "Real": prev["real"].map(lambda v: fmt_br(v, casas))})
        for m in [*MODELOS, BASELINE]:
            exib[m] = prev[m].map(lambda v: fmt_br(v, casas))
        p.tabela(exib, altura=300)
        p.baixar(prev.assign(data=prev["data"].dt.strftime("%Y-%m-%d")),
                 f"previsoes_retorno_{ativo}_{conj}_h1.csv", "dl_previsoes")

p.saiba_mais_dados(res)
p.rodape()
