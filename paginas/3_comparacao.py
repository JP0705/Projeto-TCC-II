"""Página 3: comparação dos modelos."""
import pandas as pd
import streamlit as st

import graficos as g
import painel as p
from resultados import (
    CONJ_TESTE, CONJ_VALIDACAO, MODELOS, MODELOS_ALPHA, comparacao_alvos, fmt_br,
    indicadores_confianca, resumo_automatico, rmse_relativo_por_dobra,
)
from textos import texto

# Encerramento: a cortina é desenhada antes de tudo e a página continua por baixo dela,
# para a animação subir sobre o conteúdo e o "Voltar" reencontrar a página como estava.
if st.session_state.get("agradecimento"):
    p.tela_agradecimento()

res_retorno = p.resultados_do_alvo("retorno")
res_preco = p.resultados_do_alvo("preco")
p.cabecalho("Comparação dos modelos", texto("intro_comparacao"), res_retorno, res_preco)

c1, c2 = st.columns(2)
with c1:
    rotulo_conj = p.escolher("Conjunto", [CONJ_TESTE, CONJ_VALIDACAO], "conj_comparacao")
with c2:
    rotulo_alvo = p.escolher("Alvo", ["Retorno (treino correto)", "Preço (armadilha)"],
                             "alvo_comparacao")
res = res_retorno if rotulo_alvo.startswith("Retorno") else res_preco
validacao = rotulo_conj == CONJ_VALIDACAO
met = res.metricas_validacao if validacao else res.metricas_teste

# ------------------------------------------------- 1. desempenho
st.subheader("Quem erra menos que o baseline?")
if met is None:
    p.pendente()
else:
    p.grafico(g.fig_ranking_pontos(met, f"R² vs. baseline por modelo e moeda — "
                                        f"{rotulo_alvo.lower()}, {rotulo_conj.lower()}"),
              "fig_ranking")
    st.caption("Cada ponto é uma moeda. À direita da linha tracejada (zona verde), o modelo "
               "errou menos que o baseline de persistência; à esquerda, errou mais. Use o "
               "seletor **Alvo** acima para comparar com o alvo preço.")

# ------------------------------------------------- 2. preço vs. retorno
st.subheader("O mesmo modelo, treinado no preço ou no retorno")
comp = comparacao_alvos(res_retorno, res_preco, "validacao" if validacao else "teste")
if comp.empty or comp["alvo_treinado"].nunique() < 2:
    p.pendente("é preciso ter os resultados dos dois alvos")
else:
    p.grafico(g.fig_preco_vs_retorno(comp, f"R² vs. baseline na mesma escala — {rotulo_conj}"),
              "fig_preco_vs_retorno")
    st.caption(texto("preco_vs_retorno"))

# ------------------------------------------------- 3. confiança
st.subheader("Quanto dá para confiar em cada modelo")
if res.metricas_validacao is None and res.metricas_teste is None:
    p.pendente()
else:
    ind = indicadores_confianca(res)
    exib = pd.DataFrame({
        "Criptomoeda": ind["ativo"], "Modelo": ind["modelo"],
        "Bate o baseline na validação?": ind["bate_baseline_validacao"].map(p.simnao),
        "Bate o baseline no teste?": ind["bate_baseline_teste"].map(p.simnao),
        "Sinal se mantém?": ind["consistente"].map(p.simnao),
        "Acurácia direcional (teste)": ind["acuracia_teste"].map(p.pct),
        "α no limite da grade?": [p.simnao(v) if m in MODELOS_ALPHA else "não se aplica"
                                  for m, v in zip(ind["modelo"], ind["alpha_no_limite"])],
        "Coeficientes zerados": ind["coef_zerados"].map(p.inteiro),
    })

    def _cor(v):
        return {"sim": "background-color: rgba(46,139,87,.18)",
                "não": "background-color: rgba(164,19,60,.16)"}.get(v, "")

    # "Sinal se mantém?" fica sem cor: manter o sinal pode ser manter-se ruim
    st.dataframe(exib.style.map(_cor, subset=["Bate o baseline na validação?",
                                              "Bate o baseline no teste?"]),
                 hide_index=True, height=35 * len(exib) + 40)
    with st.expander("Como ler os indicadores"):
        for chave in ["ind_bate_baseline", "ind_consistencia", "ind_acuracia",
                      "ind_alpha_limite", "ind_coef_zerados"]:
            st.markdown(f"- {texto(chave)}")

# ------------------------------------------------- 4. resumo
st.subheader("Resumo dos resultados")
frases = resumo_automatico(res)
with st.container(border=True):
    for frase in frases:
        st.markdown(f"- {frase}")
    if not frases:
        p.pendente()
    st.caption("Frases geradas dos arquivos de resultados; descrevem os números e não "
               "substituem a análise do TCC.")
st.markdown(texto("limitacoes"))

# ------------------------------------------------- detalhes técnicos
with st.expander("Detalhes técnicos: métricas completas, estabilidade entre dobras e "
                 "configuração"):
    if met is not None:
        st.markdown("**Mapa de calor e RMSE relativo (visões anteriores)**")
        c1, c2 = st.columns(2)
        with c1:
            p.grafico(g.fig_heatmap_r2(met, f"R² vs. baseline — {rotulo_conj}"), "fig_heatmap")
        with c2:
            p.grafico(g.fig_rmse_relativo(met, f"RMSE relativo ao baseline — {rotulo_conj}"),
                      "fig_rmse_relativo")
        alvo = res.alvo
        st.markdown(f"**Métricas completas — {rotulo_alvo.lower()}, {rotulo_conj.lower()}**")
        casas = 5 if alvo == "retorno" else 2
        p.tabela(pd.DataFrame({
            "Criptomoeda": met["ativo"], "Modelo": met["modelo"],
            "RMSE": met["RMSE"].map(lambda v: fmt_br(v, casas)),
            "MSE": met["MSE"].map(lambda v: fmt_br(v, casas + 1 if alvo == "retorno" else 2)),
            "MAE": met["MAE"].map(lambda v: fmt_br(v, casas)),
            "R²": met["R2"].map(p.pct), "R² vs. baseline": met["R2_vs_baseline"].map(p.pct),
            "Acurácia direcional": met["Acuracia_direcional"].map(p.pct),
        }), altura=300)
        p.baixar(met, f"metricas_{'validacao' if validacao else 'teste_final'}_{alvo}_h1_painel.csv",
                 "dl_metricas")
    if not comp.empty:
        st.markdown("**Preço × retorno na mesma escala (tabela)**")
        p.tabela(pd.DataFrame({
            "Criptomoeda": comp["ativo"], "Modelo": comp["modelo"],
            "Treinado para": comp["alvo_treinado"],
            "RMSE (log-retorno)": comp["RMSE"].map(lambda v: fmt_br(v, 5)),
            "R² vs. baseline": comp["R2_vs_baseline"].map(p.pct),
            "Acurácia direcional": comp["Acuracia_direcional"].map(p.pct),
            "Dias": comp["n"], "Dias sem retorno implícito": comp["n_invalidas"],
        }), altura=300)
    if res.previsoes_validacao is not None:
        st.markdown("**Estabilidade entre dobras da validação**")
        ativo = p.escolher_moeda("ativo_dobras")
        dobras = rmse_relativo_por_dobra(res.previsoes_validacao)
        if (dobras["ativo"] == ativo).any():
            p.grafico(g.fig_rmse_por_dobra(dobras, ativo), "fig_rmse_dobra")
            st.caption(texto("ind_estabilidade"))
            pivo = (dobras[dobras["ativo"] == ativo]
                    .pivot(index="modelo", columns="dobra", values="rmse_relativo")
                    .reindex(MODELOS).map(lambda v: fmt_br(v, 4)))
            pivo.columns = [f"Dobra {d}" for d in pivo.columns]
            p.tabela(pivo.reset_index(names="Modelo"))
    p.detalhes_configuracao(res)

p.saiba_mais_metricas()
p.botao_agradecimento()
p.rodape()
