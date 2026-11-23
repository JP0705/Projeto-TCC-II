"""Figuras Plotly do painel. Recebe DataFrames; nao le arquivos nem usa Streamlit."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from resultados import ALVOS, ATIVOS, BASELINE, MODELOS, fmt_br

TEMA = "#A4133C"        # vinho vivo: cor principal do painel
TEMA_CLARO = "#F3D6DE"
CORES = {
    "MQO": "#7f7f7f", "Ridge": "#1f77b4", "Lasso": "#e8a33d", "ElasticNet": "#9467bd",
    "Huber": "#2ca02c", BASELINE: TEMA, "real": "#8a8a8a",
}
CORES_MOEDA = {"BTC": "#2a78d6", "ETH": "#eb6834", "SOL": "#1baf7a"}
SIMBOLOS_MOEDA = {"BTC": "circle", "ETH": "diamond", "SOL": "triangle-up"}
VERDE = "#2e8b57"
_FAIXA_CORES = ["#9aa0a6", TEMA, "#e8a33d"]  # com opacidade baixa: servem aos dois temas
_UM_DIA_MS = 24 * 3600 * 1000
_FONTE = dict(family="Source Sans Pro, Segoe UI, sans-serif", size=13)
# vermelho-vinho (pior que o baseline) → branco → verde (melhor)
_ESCALA_DIVERGENTE = [[0.0, TEMA], [0.5, "#f7f7f7"], [1.0, "#2e8b57"]]


def _layout_padrao(fig: go.Figure, titulo: str) -> go.Figure:
    fig.update_layout(
        title=dict(text=titulo, font=dict(size=16)), font=_FONTE,
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
        margin=dict(l=60, r=30, t=60, b=60),
        hoverlabel=dict(bordercolor=TEMA),
    )
    return fig


def _formato_hover(alvo: str) -> str:
    return "US$ %{y:,.2f}" if alvo == "preco" else "%{y:.4f}"


PERIODOS = [("1M", 30), ("3M", 91), ("6M", 182), ("Tudo", None)]


def _botoes_periodo(prev: pd.DataFrame, colunas: list[str]) -> list[dict]:
    """Botões de período com o intervalo de datas e a escala vertical já calculados.

    Os botões automáticos do Plotly (rangeselector) contam a partir do fim do eixo, não do
    fim dos dados, e não reajustam o eixo vertical; por isso cada botão leva os dois.
    """
    fim = prev["data"].max()
    botoes = []
    for rotulo, dias in PERIODOS:
        ini = prev["data"].min() if dias is None else fim - pd.Timedelta(days=dias - 1)
        janela = prev.loc[prev["data"] >= ini, colunas].to_numpy(dtype=float)
        baixo, alto = float(np.nanmin(janela)), float(np.nanmax(janela))
        folga = max(0.08 * (alto - baixo), 1e-9)
        botoes.append(dict(label=rotulo, method="relayout", args=[{
            "xaxis.range": [(ini - pd.Timedelta(hours=12)).isoformat(),
                            (fim + pd.Timedelta(hours=12)).isoformat()],
            "yaxis.range": [baixo - folga, alto + folga]}]))
    return botoes


def fig_real_previsto(prev: pd.DataFrame, visiveis: list[str], faixas: list[dict],
                      titulo: str, alvo: str = "retorno") -> go.Figure:
    """Série real × previsões, interativa.

    Todos os modelos e o baseline entram no gráfico; os que não estão em ``visiveis``
    começam desligados e podem ser ligados clicando na legenda. Há barra de intervalo
    (rangeslider), botões de período e dica unificada por dia.
    """
    fig = go.Figure()
    formato = _formato_hover(alvo)
    fig.add_trace(go.Scatter(x=prev["data"], y=prev["real"], mode="lines", name="real",
                             line=dict(color=CORES["real"], width=1.3),
                             hovertemplate=f"{formato}<extra>real</extra>"))
    for m in [*MODELOS, BASELINE]:
        fig.add_trace(go.Scatter(
            x=prev["data"], y=prev[m], mode="lines", name=m,
            line=dict(color=CORES[m], width=1.8, dash="dash" if m == BASELINE else "solid"),
            visible=True if m in visiveis else "legendonly",
            hovertemplate=f"{formato}<extra>{m}</extra>"))
    for f, cor in zip(faixas, _FAIXA_CORES):
        fig.add_vrect(x0=pd.Timestamp(f["inicio"]),
                      x1=pd.Timestamp(f["fim"]) + pd.Timedelta(days=1),
                      fillcolor=cor, opacity=0.10, line_width=0, layer="below",
                      annotation_text=f["rotulo"], annotation_position="top left",
                      annotation_font_size=11)
    fig.update_xaxes(title_text="Data", rangeslider=dict(visible=True, thickness=0.08))
    fig.update_yaxes(title_text=ALVOS[alvo]["eixo"])
    _layout_padrao(fig, titulo)
    botoes = _botoes_periodo(prev, ["real", *visiveis])
    fig.update_layout(
        hovermode="x unified", height=540, legend=dict(y=-0.45), margin=dict(b=40, t=90),
        yaxis_range=botoes[-1]["args"][0]["yaxis.range"],
        updatemenus=[dict(type="buttons", direction="right", buttons=botoes, active=3,
                          x=1, xanchor="right", y=1.02, yanchor="bottom", showactive=True,
                          bgcolor="rgba(127,127,127,0.14)", bordercolor=TEMA_CLARO, pad=dict(r=4),
                          font=dict(size=12))])
    return fig


def _limite_simetrico(real: pd.Series) -> float:
    lim = np.nanpercentile(np.abs(real.to_numpy(dtype=float)), 99)
    return float(lim) if np.isfinite(lim) and lim > 0 else 0.01


def _limites_dispersao(prev: pd.DataFrame, modelo: str, alvo: str) -> tuple[float, float]:
    """Retorno: simétrico em torno de zero. Preço: faixa dos valores, com folga."""
    if alvo == "retorno":
        lim = _limite_simetrico(prev["real"])
        return -lim, lim
    valores = pd.concat([prev["real"], prev[modelo]]).to_numpy(dtype=float)
    minimo, maximo = float(np.nanmin(valores)), float(np.nanmax(valores))
    folga = max(0.03 * (maximo - minimo), 1e-9)
    return minimo - folga, maximo + folga


def fig_dispersao(prev: pd.DataFrame, modelo: str, alvo: str = "retorno") -> go.Figure:
    inf, sup = _limites_dispersao(prev, modelo, alvo)
    grandeza = "Log-retorno" if alvo == "retorno" else "Preço (USD)"
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=prev[modelo], y=prev["real"], mode="markers", name=modelo,
        marker=dict(color=CORES[modelo], size=6, opacity=0.55),
        customdata=prev["data"].dt.strftime("%d/%m/%Y"),
        hovertemplate="%{customdata}<br>previsto %{x:.4f}<br>real %{y:.4f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[inf, sup], y=[inf, sup], mode="lines",
                             name="previsão perfeita (y = x)", hoverinfo="skip",
                             line=dict(color="#8a8a8a", dash="dash", width=1)))
    fig.update_xaxes(title_text=f"{grandeza} previsto", range=[inf, sup])
    fig.update_yaxes(title_text=f"{grandeza} real", range=[inf, sup])
    return _layout_padrao(fig, f"Previsto × real — {modelo}")


def fig_r2_enganoso(tabela: pd.DataFrame, titulo: str) -> go.Figure:
    """R² (que parece ótimo) ao lado do R² vs. baseline (que revela o engano), por moeda."""
    fig = go.Figure()
    for col, nome, cor in (("R2", "R² (quanto da variação do preço é explicada)", "#9aa0a6"),
                           ("R2_vs_baseline", "R² vs. baseline (ganho sobre repetir o preço "
                                              "de hoje)", TEMA)):
        valores = tabela[col] * 100
        fig.add_trace(go.Bar(
            x=tabela["ativo"] + " · " + tabela["modelo"], y=valores, name=nome,
            marker_color=cor, text=[fmt_br(v, 1) + "%" for v in valores],
            textposition="outside", cliponaxis=False,
            hovertemplate="%{x}<br>%{y:.2f}%<extra>" + nome.split(" (")[0] + "</extra>"))
    fig.add_hline(y=0, line_color="#8a8a8a", line_width=1)
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="%", range=[min(-10.0, float(tabela["R2_vs_baseline"].min()) * 130),
                                            115])
    return _layout_padrao(fig, titulo)


def fig_heatmap_r2(metricas: pd.DataFrame, titulo: str) -> go.Figure:
    m = metricas[metricas["modelo"].isin(MODELOS)]
    z = (m.pivot(index="ativo", columns="modelo", values="R2_vs_baseline")
         .reindex(index=ATIVOS, columns=MODELOS))
    texto = [[fmt_br(v, casas=2, pct=True) for v in linha] for linha in z.to_numpy()]
    lim = max(float(np.nanmax(np.abs(z.to_numpy()))), 1e-9)
    fig = go.Figure(go.Heatmap(
        z=z.to_numpy(), x=MODELOS, y=ATIVOS, text=texto, texttemplate="%{text}",
        colorscale=_ESCALA_DIVERGENTE, zmin=-lim, zmax=lim, zmid=0, xgap=3, ygap=3,
        hovertemplate="%{y} · %{x}<br>R² vs. baseline: %{text}<extra></extra>",
        colorbar=dict(title="R² vs. baseline")))
    fig.update_yaxes(autorange="reversed")
    return _layout_padrao(fig, titulo)


def fig_rmse_relativo(metricas: pd.DataFrame, titulo: str) -> go.Figure:
    rmse = metricas.pivot(index="ativo", columns="modelo", values="RMSE").reindex(ATIVOS)
    rel = rmse[MODELOS].div(rmse[BASELINE], axis=0)
    fig = go.Figure()
    for m in MODELOS:
        fig.add_trace(go.Bar(x=rel.index.tolist(), y=rel[m].tolist(), name=m,
                             marker_color=CORES[m],
                             hovertemplate="%{x} · " + m + "<br>%{y:.4f}× o RMSE do baseline"
                                           "<extra></extra>"))
    fig.add_hline(y=1, line_dash="dash", line_color=TEMA,
                  annotation_text="baseline (persistência)")
    fig.update_layout(barmode="group")
    fig.update_xaxes(title_text="Criptomoeda")
    # eixo em torno de 1, senão as diferenças de poucos por cento não aparecem
    inf, sup = float(np.nanmin(rel.to_numpy())), float(np.nanmax(rel.to_numpy()))
    folga = max(0.005, 0.15 * (sup - inf))
    fig.update_yaxes(title_text="RMSE relativo ao baseline",
                     range=[min(inf, 1) - folga, max(sup, 1) + folga])
    return _layout_padrao(fig, titulo)


def fig_preco_vs_retorno(tabela: pd.DataFrame, titulo: str) -> go.Figure:
    """R² vs. baseline em log-retorno: o mesmo modelo treinado no preço e no retorno."""
    fig = go.Figure()
    nomes = {"preco": ("treinado para prever o preço", "#9aa0a6"),
             "retorno": ("treinado para prever o retorno", TEMA)}
    for alvo, (nome, cor) in nomes.items():
        t = tabela[tabela["alvo_treinado"] == alvo]
        valores = t["R2_vs_baseline"] * 100
        fig.add_trace(go.Bar(
            x=[t["ativo"].tolist(), t["modelo"].tolist()], y=valores, name=nome,
            marker_color=cor,
            hovertemplate="%{x}<br>R² vs. baseline: %{y:.2f}%<extra>" + nome + "</extra>"))
    fig.add_hline(y=0, line_color="#8a8a8a", line_width=1)
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="R² vs. baseline (%), em log-retorno")
    return _layout_padrao(fig, titulo)


def fig_rmse_por_dobra(tabela: pd.DataFrame, ativo: str) -> go.Figure:
    t = tabela[tabela["ativo"] == ativo]
    fig = go.Figure()
    for m in MODELOS:
        s = t[t["modelo"] == m].sort_values("dobra")
        fig.add_trace(go.Scatter(x=s["dobra"], y=s["rmse_relativo"], mode="lines+markers",
                                 name=m, line=dict(color=CORES[m])))
    fig.add_hline(y=1, line_dash="dash", line_color=TEMA)
    fig.update_xaxes(title_text="Dobra", dtick=1)
    fig.update_yaxes(title_text="RMSE relativo ao baseline")
    fig.update_layout(hovermode="x unified")
    return _layout_padrao(fig, f"RMSE relativo por dobra — {ativo}")


def fig_coeficientes(coefs: pd.DataFrame, modelos: list[str], ativo: str,
                     destacar: list[str] | None = None) -> go.Figure:
    """Coeficientes padronizados. Com um só modelo, ``destacar`` pinta essas variáveis de vinho."""
    ordem = coefs[modelos].abs().max(axis=1).sort_values(ascending=False).index.tolist()
    fig = go.Figure()
    for m in modelos:
        cor = CORES[m]
        if destacar is not None and len(modelos) == 1:
            cor = [TEMA if v in destacar else "#b8b8b8" for v in ordem]
        fig.add_trace(go.Bar(y=ordem, x=coefs.loc[ordem, m].tolist(), name=m,
                             orientation="h", marker_color=cor,
                             hovertemplate="%{y}: %{x:.4f}<extra>" + m + "</extra>"))
    fig.update_layout(barmode="group", height=max(380, 26 * len(ordem) + 140))
    fig.update_yaxes(autorange="reversed", title_text="")
    fig.update_xaxes(title_text="Coeficiente (variáveis e alvo padronizados)")
    return _layout_padrao(fig, f"Coeficientes — {ativo}")


def fig_alpha_por_dobra(hiper: pd.DataFrame, modelo: str) -> go.Figure:
    h = hiper[(hiper["modelo"] == modelo) & (hiper["alpha"] > 0)]
    fig = go.Figure()
    for a in ATIVOS:
        s = h[h["ativo"] == a].sort_values("dobra")
        if not s.empty:
            fig.add_trace(go.Scatter(x=s["dobra"], y=s["alpha"], mode="lines+markers", name=a))
    fig.update_xaxes(title_text="Dobra", dtick=1)
    fig.update_yaxes(title_text="alpha escolhido", type="log")
    return _layout_padrao(fig, f"alpha por dobra — {modelo}")


def fig_precos(precos: dict[str, pd.DataFrame], ativo: str) -> go.Figure:
    df = precos[ativo]
    fig = go.Figure(go.Scatter(x=df["data"], y=df["fechamento"], mode="lines",
                               name=f"{ativo} (fechamento)",
                               line=dict(color=TEMA, width=1.5)))
    fig.update_xaxes(title_text="Data")
    fig.update_yaxes(title_text="Preço de fechamento (USD)")
    return _layout_padrao(fig, f"Preço de fechamento — {ativo}")


def _barra(fig: go.Figure, nome: str, cor: str, linhas: list[tuple[str, str, str]]) -> None:
    """linhas: (rotulo, inicio, fim) em ISO; barra horizontal de inicio ate fim (inclusive)."""
    ini = [pd.Timestamp(i) for _, i, _ in linhas]
    dur = [(pd.Timestamp(f) - i).total_seconds() * 1000 + _UM_DIA_MS
           for (_, _, f), i in zip(linhas, ini)]
    fig.add_trace(go.Bar(y=[r for r, _, _ in linhas], x=dur, base=ini, orientation="h",
                         name=nome, marker_color=cor))


def fig_linha_do_tempo(experimento: dict, ativo: str) -> go.Figure:
    a = experimento["ativos"][ativo]
    dobras = sorted(a["dobras"], key=lambda d: d["dobra"])
    fig = go.Figure()
    _barra(fig, "Treino", "#b8b8b8",
           [(f"Dobra {d['dobra']}", d["treino_inicio"], d["treino_fim"]) for d in dobras])
    _barra(fig, "Validação", TEMA,
           [(f"Dobra {d['dobra']}", d["validacao_inicio"], d["validacao_fim"]) for d in dobras])
    if a.get("teste_final"):
        t = a["teste_final"]
        _barra(fig, "Teste final", "#e8a33d", [("Teste final", t["inicio"], t["fim"])])
    fig.update_layout(barmode="overlay")
    fig.update_yaxes(autorange="reversed", title_text="")
    fig.update_xaxes(type="date", title_text="Data")
    return _layout_padrao(fig, f"Linha do tempo do experimento — {ativo}")


def _lista(serie: pd.Series) -> list:
    """Valores para o Plotly, com NaN como lacuna (None)."""
    return [None if pd.isna(v) else float(v) for v in serie]


def fig_atraso(prev: pd.DataFrame, modelo: str, titulo: str, dias: int = 60) -> go.Figure:
    """Preço real de amanhã × previsão, com um botão que desloca a previsão um dia.

    Deslocada, a previsão feita amanhã cai sobre o preço real de hoje: o modelo de preço
    apenas repete o fechamento do dia anterior.
    """
    p = prev.tail(dias).reset_index(drop=True)
    original, deslocada = p[modelo], p[modelo].shift(-1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=p["data"], y=p["real"], mode="lines", name="preço real de amanhã",
                             line=dict(color=CORES["real"], width=2.4),
                             hovertemplate="US$ %{y:,.0f}<extra>real</extra>"))
    fig.add_trace(go.Scatter(x=p["data"], y=_lista(original), mode="lines",
                             name=f"previsão do {modelo}", line=dict(color=TEMA, width=2.4, dash="dash"),
                             hovertemplate="US$ %{y:,.0f}<extra>previsão</extra>"))
    fig.update_yaxes(title_text="Preço de fechamento (USD)", tickprefix="US$ ")
    _layout_padrao(fig, titulo)
    botoes = [
        dict(label="Previsão original", method="restyle",
             args=[{"y": [_lista(original)], "name": [f"previsão do {modelo}"]}, [1]]),
        dict(label="Deslocar previsão 1 dia ⟵", method="restyle",
             args=[{"y": [_lista(deslocada)], "name": [f"previsão do {modelo}, deslocada 1 dia"]}, [1]]),
    ]
    fig.update_layout(hovermode="x unified", height=460, margin=dict(t=90),
                      legend=dict(y=-0.12),
                      updatemenus=[dict(type="buttons", direction="right", buttons=botoes, active=0,
                                        x=1, xanchor="right", y=1.03, yanchor="bottom",
                                        showactive=True, bgcolor="rgba(127,127,127,0.14)",
                                        bordercolor=TEMA_CLARO, font=dict(size=12))])
    return fig


def fig_placar(tabela: pd.DataFrame, visiveis: list[str], titulo: str) -> go.Figure:
    """Erro do modelo ÷ erro do baseline em janela móvel; faixa verde onde o modelo vence."""
    fig = go.Figure()
    for m in MODELOS:
        fig.add_trace(go.Scatter(
            x=tabela["data"], y=tabela[m], mode="lines", name=m,
            line=dict(color=CORES[m], width=2.2), visible=True if m in visiveis else "legendonly",
            hovertemplate="%{y:.3f}× o erro do baseline<extra>" + m + "</extra>"))
    valores = tabela[MODELOS].to_numpy(dtype=float)
    baixo = min(float(np.nanmin(valores)), 0.995)
    alto = max(float(np.nanmax(valores)), 1.005)
    folga = 0.08 * (alto - baixo)
    fig.add_hrect(y0=baixo - folga, y1=1, fillcolor=VERDE, opacity=0.08, line_width=0,
                  layer="below", annotation_text="modelo vence o baseline",
                  annotation_position="bottom left", annotation_font_color=VERDE)
    teste = tabela.loc[tabela["conjunto"] == "Teste final", "data"]
    if not teste.empty:
        fig.add_vrect(x0=teste.min(), x1=teste.max(), fillcolor=TEMA, opacity=0.10,
                      line_width=0, layer="below", annotation_text="teste final",
                      annotation_position="top left")
    fig.add_hline(y=1, line_color=TEMA, line_dash="dash", line_width=1.5)
    fig.update_yaxes(title_text="Erro do modelo ÷ erro do baseline",
                     range=[baixo - folga, alto + folga])
    fig.update_xaxes(title_text="Fim da janela")
    _layout_padrao(fig, titulo)
    fig.update_layout(hovermode="x unified", height=440)
    return fig


def fig_ranking_pontos(metricas: pd.DataFrame, titulo: str) -> go.Figure:
    """Uma linha por modelo, um ponto por moeda; à direita do zero, o modelo venceu o baseline."""
    m = metricas[metricas["modelo"].isin(MODELOS)]
    fig = go.Figure()
    for a in ATIVOS:
        s = m[m["ativo"] == a].set_index("modelo").reindex(MODELOS)
        fig.add_trace(go.Scatter(
            x=s["R2_vs_baseline"] * 100, y=MODELOS, mode="markers", name=a,
            marker=dict(color=CORES_MOEDA[a], symbol=SIMBOLOS_MOEDA[a], size=15,
                        line=dict(color="white", width=2)),
            hovertemplate=a + " · %{y}<br>R² vs. baseline: %{x:.2f}%<extra></extra>"))
    valores = m["R2_vs_baseline"].to_numpy(dtype=float) * 100
    baixo, alto = min(float(np.nanmin(valores)), -0.1), max(float(np.nanmax(valores)), 0.1)
    folga = 0.12 * (alto - baixo)
    fig.add_vrect(x0=0, x1=alto + folga, fillcolor=VERDE, opacity=0.07, line_width=0,
                  layer="below", annotation_text="vence o baseline",
                  annotation_position="top right", annotation_font_color=VERDE)
    fig.add_vline(x=0, line_color=TEMA, line_dash="dash", line_width=1.5)
    fig.update_xaxes(title_text="R² vs. baseline (%)", range=[baixo - folga, alto + folga],
                     ticksuffix="%")
    fig.update_yaxes(autorange="reversed", title_text="", showgrid=True)
    _layout_padrao(fig, titulo)
    fig.update_layout(height=400)
    return fig
