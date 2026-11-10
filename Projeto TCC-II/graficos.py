"""Figuras Plotly do painel. Recebe DataFrames; nao le arquivos nem usa Streamlit."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from resultados import ALVOS, ATIVOS, BASELINE, MODELOS, fmt_br

CORES = {
    "OLS": "#7f7f7f", "Ridge": "#1f77b4", "Lasso": "#d62728", "ElasticNet": "#9467bd",
    "Huber": "#2ca02c", BASELINE: "#000000", "real": "#999999",
}
_FAIXA_CORES = ["#9aa5b1", "#4c78a8", "#e8a33d"]
_UM_DIA_MS = 24 * 3600 * 1000


def _layout_padrao(fig: go.Figure, titulo: str) -> go.Figure:
    fig.update_layout(
        template="plotly_white", title=titulo,
        legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="center", x=0.5),
        margin=dict(l=60, r=30, t=70, b=60),
    )
    return fig


def fig_real_previsto(prev: pd.DataFrame, modelos: list[str], faixas: list[dict],
                      zoom: tuple | None, titulo: str, alvo: str = "retorno") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=prev["data"], y=prev["real"], mode="lines", name="real",
                             line=dict(color=CORES["real"], width=1)))
    for m in modelos:
        fig.add_trace(go.Scatter(x=prev["data"], y=prev[m], mode="lines", name=m,
                                 line=dict(color=CORES[m], width=1.5)))
    for f, cor in zip(faixas, _FAIXA_CORES):
        fig.add_vrect(x0=pd.Timestamp(f["inicio"]), x1=pd.Timestamp(f["fim"]) + pd.Timedelta(days=1),
                      fillcolor=cor, opacity=0.12, line_width=0, layer="below",
                      annotation_text=f["rotulo"], annotation_position="top left")
    fig.update_xaxes(title_text="Data")
    fig.update_yaxes(title_text=ALVOS[alvo]["eixo"])
    if zoom is not None:
        fig.update_xaxes(range=[pd.Timestamp(zoom[0]), pd.Timestamp(zoom[1])])
    return _layout_padrao(fig, titulo)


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
    fig.add_trace(go.Scatter(x=prev[modelo], y=prev["real"], mode="markers", name=modelo,
                             marker=dict(color=CORES[modelo], size=5, opacity=0.5)))
    fig.add_trace(go.Scatter(x=[inf, sup], y=[inf, sup], mode="lines",
                             name="previsão perfeita (y = x)",
                             line=dict(color="#444444", dash="dash", width=1)))
    fig.update_xaxes(title_text=f"{grandeza} previsto", range=[inf, sup])
    fig.update_yaxes(title_text=f"{grandeza} real", range=[inf, sup])
    return _layout_padrao(fig, f"Previsto × real — {modelo}")


def fig_heatmap_r2(metricas: pd.DataFrame, titulo: str) -> go.Figure:
    m = metricas[metricas["modelo"].isin(MODELOS)]
    z = (m.pivot(index="ativo", columns="modelo", values="R2_vs_baseline")
         .reindex(index=ATIVOS, columns=MODELOS))
    texto = [[fmt_br(v, casas=2, pct=True) for v in linha] for linha in z.to_numpy()]
    lim = max(float(np.nanmax(np.abs(z.to_numpy()))), 1e-9)
    fig = go.Figure(go.Heatmap(
        z=z.to_numpy(), x=MODELOS, y=ATIVOS, text=texto, texttemplate="%{text}",
        colorscale="RdYlGn", zmin=-lim, zmax=lim, zmid=0,
        colorbar=dict(title="R² vs. baseline")))
    fig.update_yaxes(autorange="reversed")
    return _layout_padrao(fig, titulo)


def fig_rmse_relativo(metricas: pd.DataFrame, titulo: str) -> go.Figure:
    rmse = metricas.pivot(index="ativo", columns="modelo", values="RMSE").reindex(ATIVOS)
    rel = rmse[MODELOS].div(rmse[BASELINE], axis=0)
    fig = go.Figure()
    for m in MODELOS:
        fig.add_trace(go.Bar(x=rel.index.tolist(), y=rel[m].tolist(), name=m,
                             marker_color=CORES[m]))
    fig.add_hline(y=1, line_dash="dash", line_color=CORES[BASELINE],
                  annotation_text="baseline (persistência)")
    fig.update_layout(barmode="group")
    fig.update_xaxes(title_text="Criptomoeda")
    # eixo em torno de 1, senão as diferenças de poucos por cento não aparecem
    inf, sup = float(np.nanmin(rel.to_numpy())), float(np.nanmax(rel.to_numpy()))
    folga = max(0.005, 0.15 * (sup - inf))
    fig.update_yaxes(title_text="RMSE relativo ao baseline",
                     range=[min(inf, 1) - folga, max(sup, 1) + folga])
    return _layout_padrao(fig, titulo)


def fig_rmse_por_dobra(tabela: pd.DataFrame, ativo: str) -> go.Figure:
    t = tabela[tabela["ativo"] == ativo]
    fig = go.Figure()
    for m in MODELOS:
        s = t[t["modelo"] == m].sort_values("dobra")
        fig.add_trace(go.Scatter(x=s["dobra"], y=s["rmse_relativo"], mode="lines+markers",
                                 name=m, line=dict(color=CORES[m])))
    fig.update_xaxes(title_text="Dobra", dtick=1)
    fig.update_yaxes(title_text="RMSE relativo ao baseline")
    return _layout_padrao(fig, f"RMSE relativo por dobra — {ativo}")


def fig_coeficientes(coefs: pd.DataFrame, modelos: list[str], ativo: str) -> go.Figure:
    ordem = coefs[modelos].abs().max(axis=1).sort_values(ascending=False).index.tolist()
    fig = go.Figure()
    for m in modelos:
        fig.add_trace(go.Bar(y=ordem, x=coefs.loc[ordem, m].tolist(), name=m,
                             orientation="h", marker_color=CORES[m]))
    fig.update_layout(barmode="group")
    fig.update_yaxes(autorange="reversed", title_text="Variável")
    fig.update_xaxes(title_text="Coeficiente (variáveis padronizadas)")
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
                               line=dict(color="#1f77b4", width=1.5)))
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
    _barra(fig, "Treino", _FAIXA_CORES[0],
           [(f"Dobra {d['dobra']}", d["treino_inicio"], d["treino_fim"]) for d in dobras])
    _barra(fig, "Validação", _FAIXA_CORES[1],
           [(f"Dobra {d['dobra']}", d["validacao_inicio"], d["validacao_fim"]) for d in dobras])
    if a.get("teste_final"):
        t = a["teste_final"]
        _barra(fig, "Teste final", _FAIXA_CORES[2], [("Teste final", t["inicio"], t["fim"])])
    fig.update_layout(barmode="overlay")
    fig.update_yaxes(autorange="reversed", title_text="")
    fig.update_xaxes(type="date", title_text="Data")
    return _layout_padrao(fig, f"Linha do tempo do experimento — {ativo}")
