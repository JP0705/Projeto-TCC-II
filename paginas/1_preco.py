"""Página 1: o alvo preço e a armadilha do R² alto."""
import pandas as pd
import streamlit as st

import graficos as g
import painel as p
from resultados import (
    BASELINE, CONJ_TESTE, CONJ_VALIDACAO, VARIAVEIS_PRECO, evidencias_persistencia,
    faixas_periodos, modelo_destaque, previsoes_ativo, r2_lado_a_lado,
)
from textos import texto

res = p.resultados_do_alvo("preco")
p.cabecalho("Prever o preço: a armadilha do R² alto", texto("intro_preco"), res)
p.sobre_o_estudo(res)

rotulo_conj = p.escolher("Conjunto avaliado", [CONJ_TESTE, CONJ_VALIDACAO], "conj_preco")
conj = p.CONJUNTOS[rotulo_conj]

# ------------------------------------------------- 1. o número que engana
st.subheader("O R² parece excelente…")
lado = r2_lado_a_lado(res, conj)
if lado.empty:
    p.pendente()
else:
    for coluna, linha in zip(st.columns(len(lado)), lado.itertuples()):
        with coluna.container(border=True):
            st.markdown(f"**{linha.ativo}** · modelo destaque: {linha.modelo}")
            st.metric("R²", p.pct(linha.R2))
            st.metric("R² vs. baseline", p.pct(linha.R2_vs_baseline),
                      help=texto("ind_bate_baseline"), **p.selo_baseline(linha.R2_vs_baseline))
    perdem = int((lado["R2_vs_baseline"] <= 0).sum())
    st.markdown(f"**…mas, comparado com simplesmente repetir o preço de hoje, o modelo "
                f"destaque perde em {perdem} de {len(lado)} moedas** ({rotulo_conj.lower()}).")
    p.grafico(g.fig_r2_enganoso(lado, f"R² × R² vs. baseline — {rotulo_conj}"), "fig_r2_enganoso")

# ------------------------------------------------- 2. a série no tempo
st.subheader("Previsto × real ao longo do tempo")
ativo = p.escolher_moeda("ativo_preco")
prev = previsoes_ativo(res, ativo, "ambos")
if prev.empty:
    p.pendente()
else:
    destaque = modelo_destaque(res, ativo) or "MQO"
    faixas = (faixas_periodos(res.experimento, ativo)
              if res.experimento and ativo in res.experimento.get("ativos", {}) else [])
    teste = prev[prev["conjunto"] == CONJ_TESTE]
    p.grafico(g.fig_atraso(teste if not teste.empty else prev, destaque,
                           f"{ativo} — o atraso de um dia (últimos 60 dias do teste)"),
              "fig_atraso")
    st.caption(f"Clique em **Deslocar previsão 1 dia**: a previsão do {destaque} passa a cair "
               "quase exatamente sobre o preço real. A previsão de amanhã é, na prática, o preço "
               "de hoje com um pequeno ajuste.")
    with st.expander("Ver a série completa (validação e teste), com todos os modelos"):
        p.grafico(g.fig_real_previsto(prev, [destaque, BASELINE], faixas,
                                      f"{ativo} — preço de amanhã: real × previsto", "preco"),
                  "fig_serie_preco")
        st.caption(f"{texto('como_interagir')} A linha tracejada é o baseline: o preço de hoje.")

    # --------------------------------------------- 3. por que acontece
    st.subheader("Por que acontece: o modelo copia o preço de hoje")
    st.markdown(texto("armadilha"))
    ev = evidencias_persistencia(res, conj)
    linha = ev[(ev["ativo"] == ativo) & (ev["modelo"] == destaque)]
    if not linha.empty:
        c1, c2 = st.columns(2)
        c1.metric("Correlação entre a previsão de amanhã e o preço de hoje",
                  p.pct(linha["corr_hoje"].iloc[0]))
        c2.metric("Peso dos níveis de preço nos coeficientes",
                  p.pct(linha["peso_niveis"].iloc[0]),
                  help="Fração da soma dos coeficientes padronizados, em valor absoluto, que "
                       "cabe a abertura, máxima, mínima e fechamento do dia.")
    coef = res.coeficientes.get(ativo)
    if coef is not None:
        p.grafico(g.fig_coeficientes(coef, [destaque], ativo, destacar=VARIAVEIS_PRECO),
                  "fig_coef_preco")
        st.caption("Em vinho, as variáveis de nível de preço do dia; em cinza, as demais.")
    with st.expander("Ver as duas evidências para todos os modelos e moedas"):
        p.tabela(pd.DataFrame({
            "Criptomoeda": ev["ativo"], "Modelo": ev["modelo"],
            "Correlação previsão × preço de hoje": ev["corr_hoje"].map(p.pct),
            "Peso dos níveis de preço": ev["peso_niveis"].map(p.pct),
        }), altura=300)

with st.expander("Saiba mais: por que o R² do preço engana"):
    st.markdown(texto("preco_vs_retorno"))
    st.markdown("A comparação justa com o alvo retorno está na página **Comparação dos "
                "modelos**.")
p.saiba_mais_metricas()
p.rodape()
