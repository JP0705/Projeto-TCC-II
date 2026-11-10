"""Painel demonstrativo do TCC (Streamlit).

Só exibe resultados já salvos pelo motor (``python cripto_regressao.py``) em
``resultados/`` e, no gráfico de preços, os CSVs de ``dados/``. Não treina
modelos e não faz cálculo científico: tudo vem de ``resultados.py``.

Execução: ``streamlit run app.py``.
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

PASTA_APP = Path(__file__).parent
if str(PASTA_APP) not in sys.path:
    sys.path.insert(0, str(PASTA_APP))

import graficos as g  # noqa: E402
from resultados import (  # noqa: E402
    ALVOS, ATIVOS, BASELINE, CONJ_TESTE, CONJ_VALIDACAO, MODELOS, MODELOS_ALPHA,
    MSG_PENDENTE, Resultados, ajustes_constantes, atalhos_para, carregar_precos,
    carregar_resultados, comparacao_alvos, faixas_periodos, fmt_br, indicadores_confianca,
    intervalo_atalho, limites_grafico, normalizar_intervalo, pasta_resultados_padrao,
    previsoes_ativo, previsoes_do_dia, resumo_automatico, rmse_relativo_por_dobra,
)
from textos import (  # noqa: E402
    AUTORES, AVISO_ACADEMICO, FONTE_DADOS, METRICAS_DEF, ORIENTACAO, TITULO_TCC, VARIAVEIS,
    texto,
)

PAGINAS = ["Visão geral", "Real × previsto", "Comparação e confiabilidade",
           "Coeficientes e hiperparâmetros", "Metodologia e dados"]
ROTULO_DERIVADO = "derivado das previsões salvas"
_ROTULOS_ALVO = {v["rotulo"]: k for k, v in ALVOS.items()}
_CONJUNTOS = {CONJ_VALIDACAO: "validacao", CONJ_TESTE: "teste", "Ambos": "ambos"}

_CSS = """
<style>
.block-container {padding-top: 2.2rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {
    background: #f7f9fc; border: 1px solid #e3e8ef; border-radius: 10px;
    padding: 10px 14px;
}
[data-testid="stMetricLabel"] p {font-size: 0.85rem; color: #4a5568;}
h1, h2, h3 {letter-spacing: -0.01em;}
</style>
"""


# ------------------------------------------------------------------ carga
def _assinatura(pasta: Path) -> tuple:
    """Nome, data de modificação e tamanho dos arquivos: renova o cache se o motor rodar de novo."""
    if not pasta.is_dir():
        return ()
    return tuple(sorted((p.name, p.stat().st_mtime_ns, p.stat().st_size)
                        for p in pasta.iterdir() if p.is_file()))


@st.cache_data(show_spinner="Carregando resultados…")
def _carregar(pasta: str, alvo: str, assinatura: tuple) -> Resultados:  # noqa: ARG001 (chave do cache)
    return carregar_resultados(Path(pasta), alvo)


def _resultados_do_alvo(alvo: str) -> Resultados:
    pasta = pasta_resultados_padrao()
    return _carregar(str(pasta), alvo, _assinatura(pasta / alvo))


@st.cache_data(show_spinner=False)
def _precos(pasta: str, assinatura: tuple) -> dict:  # noqa: ARG001 (chave do cache)
    return carregar_precos(Path(pasta))


# ------------------------------------------------------------- formatação
def _pct(x) -> str:
    return fmt_br(x, casas=2, pct=True)


def _simnao(v) -> str:
    return "—" if pd.isna(v) else ("sim" if bool(v) else "não")


def _inteiro(v) -> str:
    return "—" if pd.isna(v) else str(int(v))


def _num(v: float) -> str:
    return f"{v:g}".replace(".", ",")


def _num_ou_traco(v) -> str:
    return "—" if pd.isna(v) else _num(v)


def _data_br(x) -> str:
    if x is None or (not isinstance(x, (str, date)) and pd.isna(x)):
        return "—"
    return pd.Timestamp(x).strftime("%d/%m/%Y")


def _col(s: pd.Series, casas: int) -> pd.Series:
    return s.map(lambda v: fmt_br(v, casas))


def _fmt_metricas(df: pd.DataFrame, alvo: str) -> pd.DataFrame:
    casas, casas_mse = ALVOS[alvo]["casas"], ALVOS[alvo]["casas_mse"]
    out = pd.DataFrame({
        "Criptomoeda": df["ativo"], "Modelo": df["modelo"],
        "RMSE": _col(df["RMSE"], casas), "MSE": _col(df["MSE"], casas_mse),
        "MAE": _col(df["MAE"], casas),
        "R²": df["R2"].map(_pct), "R² vs. baseline": df["R2_vs_baseline"].map(_pct),
        "Acurácia direcional": df["Acuracia_direcional"].map(_pct),
    })
    if "escolhido" in df.columns:
        out["Modelo destaque"] = df["escolhido"]
    return out


def _tabela(df: pd.DataFrame) -> None:
    st.dataframe(df, hide_index=True)


def _baixar(df: pd.DataFrame, arquivo: str, key: str, index: bool = False) -> None:
    st.download_button("Baixar CSV", data=df.to_csv(index=index).encode("utf-8-sig"),
                       file_name=arquivo, mime="text/csv", key=key)


def _grafico(fig, key: str) -> None:
    st.plotly_chart(fig, key=key)


def _pendente(detalhe: str | None = None) -> None:
    st.warning(MSG_PENDENTE if detalhe is None else f"{MSG_PENDENTE} ({detalhe})")


def _pendencias_com(res: Resultados, trecho: str) -> list[str]:
    return [p for p in res.pendencias if trecho in p]


def _destaque(res: Resultados, ativo: str) -> str | None:
    """Modelo escolhido na validação (coluna ``escolhido`` do teste final), se houver."""
    mt = res.metricas_teste
    if mt is not None:
        esc = mt.loc[mt["ativo"] == ativo, "escolhido"].dropna()
        if not esc.empty and esc.iloc[0] in MODELOS:
            return str(esc.iloc[0])
    return None


def _cartoes(linha: pd.Series, alvo: str) -> None:
    casas, casas_mse = ALVOS[alvo]["casas"], ALVOS[alvo]["casas_mse"]
    itens = [
        ("RMSE", fmt_br(linha["RMSE"], casas)), ("MSE", fmt_br(linha["MSE"], casas_mse)),
        ("MAE", fmt_br(linha["MAE"], casas)), ("R²", _pct(linha["R2"])),
        ("R² vs. baseline", _pct(linha["R2_vs_baseline"])),
        ("Acurácia direcional", _pct(linha["Acuracia_direcional"])),
    ]
    for col, (rotulo, valor) in zip(st.columns(len(itens)), itens):
        col.metric(rotulo, valor)


# ------------------------------------------------------------- 1. Visão geral
def pagina_visao_geral(res: Resultados) -> None:
    st.title("Regressão linear na previsão de criptomoedas")
    st.caption(f"{TITULO_TCC} · {AUTORES} · {ORIENTACAO}")

    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.subheader("Questão de pesquisa")
        st.write(texto("pergunta_pesquisa"))
    with c2.container(border=True):
        st.subheader("Objetivo")
        st.write(texto("objetivo"))

    st.subheader("Escopo do experimento")
    exp = res.experimento
    if exp is None:
        _pendente()
    else:
        info = exp.get("ativos", {})
        ativos = [a for a in ATIVOS if a in info]
        primeiras = [info[a]["primeira_data"] for a in ativos]
        ultimas = [info[a]["ultima_data"] for a in ativos]
        cols = st.columns(4)
        cols[0].metric("Criptomoedas", str(len(ativos)), help=", ".join(ativos))
        cols[1].metric("Modelos", f"{len(exp.get('grades', {}))} + baseline",
                       help=", ".join([*exp.get("grades", {}), BASELINE]))
        cols[2].metric("Dados diários",
                       f"{min(primeiras)[:4]} a {max(ultimas)[:4]}" if ativos else "—",
                       help=(f"{_data_br(min(primeiras))} a {_data_br(max(ultimas))}"
                             if ativos else None))
        cols[3].metric("Horizonte", f"{exp.get('horizonte', '—')} dia(s)")
        cortes = pd.DataFrame([{
            "Criptomoeda": a,
            "Desenvolvimento": (f"{_data_br(info[a]['desenvolvimento']['inicio'])} a "
                                f"{_data_br(info[a]['desenvolvimento']['fim'])}"),
            "Obs. desenvolvimento": info[a]["desenvolvimento"]["n"],
            "Teste final": (f"{_data_br(info[a]['teste_final']['inicio'])} a "
                            f"{_data_br(info[a]['teste_final']['fim'])}"
                            if info[a].get("teste_final") else "—"),
            "Obs. teste final": ((info[a].get("teste_final") or {}).get("n", "—")),
        } for a in ativos])
        _tabela(cortes)
        st.caption(
            f"Teste final: últimos {fmt_br(exp.get('fracao_teste'), 0, pct=True)} da série, "
            f"separados antes de qualquer ajuste. Validação walk-forward com "
            f"{exp.get('n_dobras', '—')} dobras externas, gap = {exp.get('gap', '—')}, "
            f"e busca de hiperparâmetros aninhada ({exp.get('n_dobras_internas', '—')} "
            "dobras internas).")

    st.subheader("Resumo por criptomoeda")
    if res.metricas_validacao is None or res.metricas_teste is None:
        _pendente()
    else:
        ind = indicadores_confianca(res)
        linhas = []
        for a in ATIVOS:
            if not (res.metricas_teste["ativo"] == a).any():
                continue
            m = _destaque(res, a)
            sel = ind[(ind["ativo"] == a) & (ind["modelo"] == m)]
            linhas.append({"ativo": a, "modelo_destaque": m or "—",
                           "r2_vs_baseline_validacao": (sel["r2_base_validacao"].iloc[0]
                                                        if not sel.empty else pd.NA),
                           "r2_vs_baseline_teste": (sel["r2_base_teste"].iloc[0]
                                                    if not sel.empty else pd.NA)})
        resumo = pd.DataFrame(linhas)
        if resumo.empty:
            st.warning("Sem linhas de métricas para os ativos do estudo.")
        else:
            _tabela(pd.DataFrame({
                "Criptomoeda": resumo["ativo"],
                "Modelo destaque": resumo["modelo_destaque"],
                "R² vs. baseline (validação)": resumo["r2_vs_baseline_validacao"].map(_pct),
                "R² vs. baseline (teste final)": resumo["r2_vs_baseline_teste"].map(_pct),
            }))
            st.caption("Modelo destaque = menor RMSE na validação walk-forward (nunca "
                       "escolhido pelo teste). R² vs. baseline positivo = erro menor que "
                       "o baseline de persistência.")
            if (resumo["modelo_destaque"] == "—").any():
                _pendente("modelo destaque: coluna escolhido de metricas_teste_final_h1.csv")
            _baixar(resumo, "resumo_por_ativo_h1.csv", "dl_resumo")

    st.subheader("Resumo automático dos resultados")
    frases = resumo_automatico(res)
    if not frases:
        _pendente()
    with st.container(border=True):
        for frase in frases:
            st.markdown(f"- {frase}")
        st.caption("Frases geradas dos arquivos de resultados; descrevem os números e não "
                   "substituem a análise do TCC.")
    with st.container(border=True):
        st.markdown(f"**Limitações** — {texto('limitacoes')}")


# --------------------------------------------------------- 2. Real × previsto
def _onde_constante(prev: pd.DataFrame, modelo: str) -> str | None:
    """Onde a previsão do modelo é constante (teste final e/ou dobras), em texto."""
    aj = ajustes_constantes(prev, modelo)
    partes = []
    if aj["teste"]:
        partes.append("no teste final")
    if aj["dobras"]:
        if len(aj["dobras"]) == aj["n_dobras"]:
            partes.append("em todas as dobras da validação")
        else:
            nums = ", ".join(str(d) for d in aj["dobras"])
            rot = "na dobra" if len(aj["dobras"]) == 1 else "nas dobras"
            partes.append(f"{rot} {nums} da validação")
    return " e ".join(partes) if partes else None


def _secao_cartoes(res: Resultados, ativo: str, modelos: list[str], conj: str) -> None:
    st.subheader("Métricas oficiais")
    fontes = []
    if conj in ("validacao", "ambos"):
        fontes.append((CONJ_VALIDACAO, res.metricas_validacao))
    if conj in ("teste", "ambos"):
        fontes.append((CONJ_TESTE, res.metricas_teste))
    if any(df is None for _, df in fontes):
        _pendente()
    if not modelos:
        st.info("Selecione ao menos um modelo na barra lateral.")
        return
    for modelo in modelos:
        st.markdown(f"**{modelo}**")
        for rotulo, df in fontes:
            if df is None:
                continue
            linha = df[(df["ativo"] == ativo) & (df["modelo"] == modelo)]
            if linha.empty:
                st.warning(f"Sem métricas de {modelo} para {ativo} ({rotulo}).")
                continue
            st.caption(f"{rotulo} — período completo")
            _cartoes(linha.iloc[0], res.alvo)


def _tabela_dia(res: Resultados, ativo: str, dia: date | None) -> None:
    if not isinstance(dia, date):
        st.info("Escolha uma data específica na barra lateral.")
        return
    st.subheader(f"Previsões do dia {_data_br(dia)}")
    tab = previsoes_do_dia(res, ativo, dia)
    if tab.empty:
        st.info("Não há previsão salva para esta data.")
        return
    casas = ALVOS[res.alvo]["casas"]
    _tabela(pd.DataFrame({
        "Modelo": tab["modelo"],
        f"Real ({ALVOS[res.alvo]['unidade']})": _col(tab["real"], casas),
        "Previsto": _col(tab["previsto"], casas),
        "Conjunto": tab["conjunto"],
        "Dobra": tab["dobra"].map(_inteiro),
        "Acertou a direção?": tab["acertou_direcao"].map(_simnao),
    }))
    st.caption("A data é o dia t, e o valor previsto se refere a t+1. “Acertou a direção?” "
               "compara o movimento previsto com o real em relação ao dia t; não se aplica "
               "ao baseline.")
    _baixar(tab.assign(data=dia.isoformat()), f"previsoes_{ativo}_{dia.isoformat()}.csv",
            "dl_dia")


def pagina_real_previsto(res: Resultados) -> None:
    st.header("Real × previsto")
    sb = st.sidebar
    sb.subheader("Controles")
    ativo = sb.selectbox("Criptomoeda", ATIVOS, key="ativo")
    destaque = _destaque(res, ativo)
    modelos = sb.multiselect("Modelos", [*MODELOS, BASELINE], default=[destaque or MODELOS[0]],
                             key=f"modelos_{res.alvo}_{ativo}")
    rotulo_conj = sb.radio("Conjunto", list(_CONJUNTOS), index=2, key="conjunto")
    conj = _CONJUNTOS[rotulo_conj]
    atalhos = atalhos_para(conj)
    atalho = sb.selectbox("Período do gráfico", atalhos,
                          index=atalhos.index("Série completa"), key=f"atalho_{conj}")

    prev = previsoes_ativo(res, ativo, conj)
    exp = res.experimento
    faixas = (faixas_periodos(exp, ativo)
              if exp is not None and ativo in exp.get("ativos", {}) else [])
    zoom = dia = None
    if not prev.empty:
        minimo, maximo = prev["data"].min().date(), prev["data"].max().date()
        ini_graf, fim_graf = limites_grafico(prev, faixas)
        if atalho == "Intervalo personalizado":
            valor = sb.date_input("Intervalo do gráfico", value=(ini_graf, fim_graf),
                                  min_value=ini_graf, max_value=fim_graf,
                                  format="DD/MM/YYYY", key=f"intervalo_{ativo}_{conj}")
            zoom = normalizar_intervalo(valor, ini_graf, fim_graf)
        else:
            zoom = intervalo_atalho(atalho, prev, faixas)
        dia = sb.date_input("Data específica", value=maximo, min_value=minimo,
                            max_value=maximo, format="DD/MM/YYYY",
                            key=f"dia_{ativo}_{conj}")

    if destaque is None:
        st.caption(f"{ativo} · {rotulo_conj} · modelo destaque (escolhido na validação): —")
        _pendente("modelo destaque: coluna escolhido de metricas_teste_final_h1.csv")
    else:
        st.caption(f"{ativo} · {rotulo_conj} · modelo destaque (escolhido na validação): "
                   f"**{destaque}**")
    _secao_cartoes(res, ativo, modelos, conj)

    st.subheader("Série diária")
    if prev.empty:
        _pendente()
        return
    if modelos:
        _graficos_real_previsto(prev, ativo, modelos, faixas, zoom, res.alvo)
    else:
        st.info("Selecione ao menos um modelo na barra lateral.")

    _tabela_dia(res, ativo, dia)

    with st.expander("Tabela detalhada das previsões"):
        exib = pd.DataFrame({"Data": prev["data"].dt.strftime("%d/%m/%Y"),
                             "Conjunto": prev["conjunto"],
                             "Dobra": prev["dobra"].map(_inteiro),
                             "Real": _col(prev["real"], ALVOS[res.alvo]["casas"])})
        for m in [*MODELOS, BASELINE]:
            exib[m] = _col(prev[m], ALVOS[res.alvo]["casas"])
        _tabela(exib)
        _baixar(prev.assign(data=prev["data"].dt.strftime("%Y-%m-%d")),
                f"previsoes_{res.alvo}_{ativo}_{conj}_h1.csv", "dl_previsoes")


def _graficos_real_previsto(prev: pd.DataFrame, ativo: str, modelos: list[str],
                            faixas: list[dict], zoom: tuple[date, date], alvo: str) -> None:
    if not faixas:
        _pendente("faixas dos períodos: experimento_h1.json")
    fig = g.fig_real_previsto(prev, modelos, faixas, zoom,
                              f"{ativo} — {ALVOS[alvo]['rotulo'].lower()}: real × previsto",
                              alvo)
    _grafico(fig, "fig_real_previsto")
    st.caption(f"Zoom: {_data_br(zoom[0])} a {_data_br(zoom[1])}. O filtro de período só "
               "aproxima o gráfico; as métricas acima são sempre do período completo. "
               "Não há previsões no treino inicial (sem ajuste dentro da amostra).")
    for modelo in ("Lasso", "ElasticNet"):
        onde = _onde_constante(prev, modelo) if modelo in modelos else None
        if onde:
            st.info(f"A previsão do {modelo} é constante {onde}. "
                    f"{texto('previsao_constante')}")

    st.subheader("Dispersão previsto × real")
    m_disp = st.selectbox("Modelo", modelos, key=f"disp_{alvo}_{ativo}")
    c1, c2 = st.columns([3, 2])
    with c1:
        _grafico(g.fig_dispersao(prev, m_disp, alvo), "fig_dispersao")
    c2.caption("Cada ponto é um dia do conjunto escolhido (período completo). Pontos sobre "
               "a diagonal tracejada seriam previsões perfeitas; uma nuvem achatada na "
               "horizontal indica previsões muito menores que a variação real.")


# ------------------------------------------------ 3. Comparação e confiabilidade
def _fmt_indicadores(ind: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Criptomoeda": ind["ativo"], "Modelo": ind["modelo"],
        "R² vs. baseline (validação)": ind["r2_base_validacao"].map(_pct),
        "R² vs. baseline (teste)": ind["r2_base_teste"].map(_pct),
        "Bate o baseline (validação)?": ind["bate_baseline_validacao"].map(_simnao),
        "Bate o baseline (teste)?": ind["bate_baseline_teste"].map(_simnao),
        "Sinal se mantém validação → teste?": ind["consistente"].map(_simnao),
        "Acurácia direcional (validação)": ind["acuracia_validacao"].map(_pct),
        "Acurácia direcional (teste)": ind["acuracia_teste"].map(_pct),
        "α no limite da grade?": [
            _simnao(v) if m in MODELOS_ALPHA else "não avaliado"
            for m, v in zip(ind["modelo"], ind["alpha_no_limite"])],
        "Coeficientes zerados": ind["coef_zerados"].map(_inteiro),
    })


def _secao_preco_vs_retorno(rotulo: str) -> None:
    st.subheader("Preço vs. retorno na mesma escala")
    st.caption(ROTULO_DERIVADO)
    conjunto = "validacao" if rotulo == CONJ_VALIDACAO else "teste"
    tabela = comparacao_alvos(_resultados_do_alvo("retorno"), _resultados_do_alvo("preco"),
                              conjunto)
    if tabela.empty or tabela["alvo_treinado"].nunique() < 2:
        _pendente("é preciso ter os resultados dos dois alvos")
        return
    st.write(texto("preco_vs_retorno"))
    _tabela(pd.DataFrame({
        "Criptomoeda": tabela["ativo"], "Modelo": tabela["modelo"],
        "Treinado para prever": tabela["alvo_treinado"].map(
            lambda a: ALVOS[a]["rotulo"].split()[0].lower()),
        "RMSE (log-retorno)": _col(tabela["RMSE"], 5),
        "R² vs. baseline": tabela["R2_vs_baseline"].map(_pct),
        "Acurácia direcional": tabela["Acuracia_direcional"].map(_pct),
        "Dias": tabela["n"], "Dias sem retorno implícito": tabela["n_invalidas"],
    }))
    st.caption("“Dias sem retorno implícito”: dias em que o preço previsto foi zero ou "
               "negativo e por isso ficam de fora.")
    _baixar(tabela, f"preco_vs_retorno_{conjunto}_h1.csv", "dl_preco_retorno")


def pagina_comparacao(res: Resultados) -> None:
    st.header("Comparação de modelos e confiabilidade")
    rotulo = st.radio("Conjunto", [CONJ_VALIDACAO, CONJ_TESTE], horizontal=True,
                      key="conj_comparacao")
    met = res.metricas_validacao if rotulo == CONJ_VALIDACAO else res.metricas_teste
    arq_metricas = (f"metricas_validacao_{res.alvo}_h1_painel.csv" if rotulo == CONJ_VALIDACAO
                    else f"metricas_teste_final_{res.alvo}_h1_painel.csv")

    st.subheader(f"Desempenho — {rotulo}")
    if met is None:
        _pendente()
    else:
        c1, c2 = st.columns(2)
        with c1:
            _grafico(g.fig_heatmap_r2(met, f"R² vs. baseline — {rotulo}"), "fig_heatmap")
        with c2:
            _grafico(g.fig_rmse_relativo(met, f"RMSE relativo ao baseline — {rotulo}"),
                     "fig_rmse_relativo")
        st.caption("Mapa: verde = erro menor que o baseline (R² vs. baseline > 0); "
                   "vermelho = pior. Barras abaixo da linha tracejada em 1 = RMSE menor "
                   "que o do baseline; o eixo das barras não começa em zero, para as "
                   "diferenças ficarem visíveis.")
        st.markdown("**Tabela completa de métricas**")
        _tabela(_fmt_metricas(met, res.alvo))
        _baixar(met, arq_metricas, "dl_metricas")

    st.subheader("Quanto dá para confiar em cada modelo")
    if res.metricas_validacao is None and res.metricas_teste is None:
        _pendente()
    else:
        if res.metricas_validacao is None or res.metricas_teste is None:
            _pendente("parte das métricas")
        ind = indicadores_confianca(res)
        _tabela(_fmt_indicadores(ind))
        _baixar(ind, "indicadores_confianca_h1.csv", "dl_indicadores")
        with st.container(border=True):
            st.markdown("**Como ler os indicadores**")
            for chave in ["ind_bate_baseline", "ind_consistencia", "ind_acuracia",
                          "ind_alpha_limite", "ind_coef_zerados"]:
                st.markdown(f"- {texto(chave)}")

    _secao_preco_vs_retorno(rotulo)

    st.subheader("Estabilidade entre dobras")
    st.caption(ROTULO_DERIVADO)
    if res.previsoes_validacao is None:
        _pendente()
        return
    ativo = st.selectbox("Criptomoeda", ATIVOS, key="ativo_dobras")
    tabela = rmse_relativo_por_dobra(res.previsoes_validacao)
    if not (tabela["ativo"] == ativo).any():
        st.warning(f"Sem previsões de validação para {ativo}.")
        return
    _grafico(g.fig_rmse_por_dobra(tabela, ativo), "fig_rmse_dobra")
    st.caption(texto("ind_estabilidade"))
    sub = tabela[tabela["ativo"] == ativo]
    exib = sub.pivot(index="modelo", columns="dobra", values="rmse_relativo").reindex(MODELOS)
    exib = exib.map(lambda v: fmt_br(v, 4))
    exib.columns = [f"Dobra {d}" for d in exib.columns]
    _tabela(exib.reset_index(names="Modelo"))
    _baixar(tabela, "rmse_relativo_por_dobra_h1.csv", "dl_dobras")


# ---------------------------------------------- 4. Coeficientes e hiperparâmetros
def pagina_coeficientes(res: Resultados) -> None:
    st.header("Coeficientes e hiperparâmetros")
    c1, c2 = st.columns([1, 3])
    ativo = c1.selectbox("Criptomoeda", ATIVOS, key="ativo_coef")
    modelos = c2.multiselect("Modelos", MODELOS, default=MODELOS, key="modelos_coef")

    st.subheader(f"Coeficientes padronizados — {ativo}")
    coef = res.coeficientes.get(ativo)
    if coef is None:
        _pendente(f"coeficientes_{ativo}_h1.csv")
    elif not modelos:
        st.info("Selecione ao menos um modelo.")
    else:
        _grafico(g.fig_coeficientes(coef, modelos, ativo), "fig_coef")
        ind = indicadores_confianca(res)
        zer = ind[(ind["ativo"] == ativo) & (ind["modelo"] == "Lasso")]["coef_zerados"]
        if not zer.empty and not pd.isna(zer.iloc[0]):
            st.caption(f"Lasso: {int(zer.iloc[0])} de {len(coef)} coeficientes zerados "
                       "no ajuste final. Variáveis e alvo padronizados: os coeficientes são "
                       "comparáveis entre si.")
        exib = coef[modelos].map(lambda v: fmt_br(v, 6))
        _tabela(exib.reset_index(names="Variável"))
        _baixar(coef, f"coeficientes_{res.alvo}_{ativo}_h1.csv", "dl_coef", index=True)

    st.subheader("α escolhido em cada dobra (validação walk-forward)")
    hiper = res.hiperparametros
    if hiper is None:
        _pendente()
    else:
        com_alpha = ["Ridge", "Lasso", "ElasticNet", "Huber"]
        for aba, modelo in zip(st.tabs(com_alpha), com_alpha):
            with aba:
                _grafico(g.fig_alpha_por_dobra(hiper, modelo), f"fig_alpha_{modelo}")
        st.caption(texto("ind_alpha_limite"))
        hub = hiper[hiper["modelo"] == "Huber"]
        if not hub.empty:
            st.markdown("**ε do Huber por dobra**")
            eps = hub.pivot(index="ativo", columns="dobra", values="epsilon")
            eps = eps.reindex([a for a in ATIVOS if a in eps.index]).map(_num_ou_traco)
            eps.columns = [f"Dobra {d}" for d in eps.columns]
            _tabela(eps.reset_index(names="Criptomoeda"))
        net = hiper[hiper["modelo"] == "ElasticNet"]
        if not net.empty:
            st.markdown("**l1_ratio do Elastic Net por dobra**")
            l1 = net.pivot(index="ativo", columns="dobra", values="l1_ratio")
            l1 = l1.reindex([a for a in ATIVOS if a in l1.index]).map(_num_ou_traco)
            l1.columns = [f"Dobra {d}" for d in l1.columns]
            _tabela(l1.reset_index(names="Criptomoeda"))
        with st.expander("Tabela completa dos hiperparâmetros por dobra"):
            _tabela(pd.DataFrame({
                "Criptomoeda": hiper["ativo"], "Dobra": hiper["dobra"],
                "Modelo": hiper["modelo"],
                "α": hiper["alpha"].map(_num_ou_traco),
                "ε": hiper["epsilon"].map(_num_ou_traco),
                "l1_ratio": hiper["l1_ratio"].map(_num_ou_traco),
            }))
        _baixar(hiper, f"hiperparametros_{res.alvo}_h1.csv", "dl_hiper")

    st.subheader("Hiperparâmetros do ajuste final (usados no teste final)")
    final = res.hiperparametros_teste
    faltando = _pendencias_com(res, "hiperparametros_teste_final_")
    if faltando:
        _pendente(", ".join(faltando))
    if final is not None:
        _tabela(pd.DataFrame({
            "Criptomoeda": final["ativo"], "Modelo": final["modelo"],
            "α": final["alpha"].map(_num_ou_traco),
            "ε": final["epsilon"].map(_num_ou_traco),
            "l1_ratio": final["l1_ratio"].map(_num_ou_traco),
        }))
        _baixar(final, f"hiperparametros_teste_final_{res.alvo}_h1.csv", "dl_hiper_final")


# ------------------------------------------------------ 5. Metodologia e dados
def _secao_configuracao(exp: dict) -> None:
    versoes = exp.get("versoes", {})
    linhas = [
        ("Execução do motor", exp.get("executado_em", "—")),
        ("Tempo de execução (s)", exp.get("tempo_execucao_s")),
        ("Coluna alvo", exp.get("coluna_alvo")),
        ("Horizonte (dias)", exp.get("horizonte")),
        ("Fração do teste final", fmt_br(exp.get("fracao_teste"), 0, pct=True)),
        ("Dobras walk-forward externas", exp.get("n_dobras")),
        ("Dobras internas (busca de hiperparâmetros)", exp.get("n_dobras_internas")),
        ("Gap entre treino e validação", exp.get("gap")),
        ("Busca de hiperparâmetros", _simnao(exp.get("busca_hiperparametros"))),
        ("Semente", exp.get("semente")),
        *[(f"Versão: {k}", v) for k, v in versoes.items()],
    ]
    _tabela(pd.DataFrame([{"Parâmetro": k, "Valor": "—" if v is None else str(v)}
                          for k, v in linhas]))


def pagina_metodologia(res: Resultados) -> None:
    st.header("Metodologia e dados")
    exp = res.experimento

    st.subheader("Fluxo do motor")
    st.write(texto("fluxo_motor"))

    st.subheader("Configuração do experimento")
    if exp is None:
        _pendente()
    else:
        _secao_configuracao(exp)

    st.subheader("Variáveis explicativas")
    _tabela(pd.DataFrame(VARIAVEIS))
    st.caption("Alvos: log-retorno do dia seguinte, yₜ = ln(Pₜ₊₁/Pₜ), e fechamento do dia "
               "seguinte, yₜ = Pₜ₊₁. Um alvo nunca é usado como variável do outro.")

    st.subheader("Divisão temporal")
    ativo = st.selectbox("Criptomoeda", ATIVOS, key="ativo_meta")
    if exp is None or ativo not in exp.get("ativos", {}):
        _pendente()
    else:
        _grafico(g.fig_linha_do_tempo(exp, ativo), "fig_linha_tempo")
        dobras = pd.DataFrame(exp["ativos"][ativo]["dobras"])
        _tabela(pd.DataFrame({
            "Dobra": dobras["dobra"],
            "Treino": dobras["treino_inicio"].map(_data_br) + " a "
                      + dobras["treino_fim"].map(_data_br),
            "Obs. treino": dobras["n_treino"],
            "Validação": dobras["validacao_inicio"].map(_data_br) + " a "
                         + dobras["validacao_fim"].map(_data_br),
            "Obs. validação": dobras["n_validacao"],
        }))
        _baixar(dobras.assign(ativo=ativo), f"dobras_{ativo}_h1.csv", "dl_dobras_meta")

    st.subheader("Grades de hiperparâmetros")
    if exp is None:
        _pendente()
    else:
        grades = []
        for m, params in exp.get("grades", {}).items():
            if not params:
                grades.append({"Modelo": m, "Parâmetro": "—", "Valores": "sem hiperparâmetros"})
            grades += [{"Modelo": m, "Parâmetro": p,
                        "Valores": ", ".join(_num(v) for v in vals)}
                       for p, vals in params.items()]
        _tabela(pd.DataFrame(grades))

    st.subheader("Métricas")
    _tabela(pd.DataFrame(METRICAS_DEF))
    st.caption("y = valor real; ŷ = previsto; b = previsão do baseline de persistência, que "
               "repete o fechamento de hoje (no alvo retorno, equivale a prever 0).")

    st.subheader("Origem dos dados")
    st.caption(f"Fonte: {FONTE_DADOS}. O JSON registra o SHA-256 de cada arquivo usado.")
    if exp is None:
        _pendente()
    else:
        info = exp.get("ativos", {})
        origem = pd.DataFrame([{
            "Criptomoeda": a,
            "Arquivo": info[a].get("arquivo"),
            "Linhas brutas": info[a].get("linhas_brutas"),
            "Primeira data": _data_br(info[a].get("primeira_data")),
            "Última data": _data_br(info[a].get("ultima_data")),
            "Obs. úteis": info[a].get("obs_uteis"),
            "Variáveis": info[a].get("n_variaveis"),
            "SHA-256": info[a].get("sha256") or "—",
        } for a in ATIVOS if a in info])
        _tabela(origem)
        _baixar(origem, "origem_dados.csv", "dl_origem")

    st.subheader("Preço de fechamento")
    pasta_dados = PASTA_APP / "dados"
    precos = _precos(str(pasta_dados), _assinatura(pasta_dados))
    ativo_p = st.selectbox("Criptomoeda", ATIVOS, key="ativo_precos")
    if ativo_p not in precos:
        st.warning(f"Arquivo de dados ausente em dados/ para {ativo_p}.")
    else:
        _grafico(g.fig_precos(precos, ativo_p), "fig_precos")
        st.caption("Preço de fechamento em USD, usado no alvo preço e como referência do "
                   "baseline de persistência.")

    st.subheader("Configuração completa (JSON)")
    if exp is None:
        _pendente()
    else:
        st.json(exp, expanded=False)
        st.download_button("Baixar JSON",
                           data=json.dumps(exp, ensure_ascii=False, indent=2).encode("utf-8"),
                           file_name=f"experimento_{res.alvo}_h1.json",
                           mime="application/json",
                           key="dl_json")


# ------------------------------------------------------------------ principal
_FUNCOES = {
    "Visão geral": pagina_visao_geral,
    "Real × previsto": pagina_real_previsto,
    "Comparação e confiabilidade": pagina_comparacao,
    "Coeficientes e hiperparâmetros": pagina_coeficientes,
    "Metodologia e dados": pagina_metodologia,
}


def main() -> None:
    st.set_page_config(layout="wide", page_title="TCC — Regressão em criptomoedas")
    st.markdown(_CSS, unsafe_allow_html=True)
    st.sidebar.title("TCC · Criptomoedas")
    st.sidebar.caption("Regressão linear em séries diárias · resultados salvos do motor")
    pagina = st.sidebar.radio("Página", PAGINAS, key="pagina")
    alvo = _ROTULOS_ALVO[st.sidebar.radio("Alvo", list(_ROTULOS_ALVO), key="alvo")]
    res = _resultados_do_alvo(alvo)
    st.sidebar.info(AVISO_ACADEMICO)
    if res.pendencias:
        st.sidebar.warning(f"{len(res.pendencias)} arquivo(s) de resultado pendente(s).")
        with st.sidebar.expander("Ver pendências"):
            for p in res.pendencias:
                st.write(f"- {p}")
    _FUNCOES[pagina](res)


if __name__ == "__main__":
    main()
