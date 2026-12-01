"""Peças compartilhadas pelas páginas do painel (``paginas/``).

Só exibe resultados já salvos pelo motor; todo cálculo vem de ``resultados.py``.
"""
from __future__ import annotations

import html
import json
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

import graficos as g
from resultados import (
    ALVOS, ATIVOS, CONJ_TESTE, CONJ_VALIDACAO, MSG_PENDENTE, Resultados,
    ajustes_constantes, carregar_precos, carregar_resultados, fmt_br, pasta_resultados_padrao,
    previsoes_do_dia,
)
from textos import (
    AUTORES, AVISO_ACADEMICO, FONTE_DADOS, INSTITUICAO, METRICAS_DEF, ORIENTACAO,
    SUBTITULO_TCC, TITULO_TCC, VARIAVEIS, texto,
)

PASTA_APP = Path(__file__).parent
CONJUNTOS = {CONJ_VALIDACAO: "validacao", CONJ_TESTE: "teste", "Ambos": "ambos"}

CSS = f"""
<style>
.block-container {{padding-top: 3.2rem; padding-bottom: 2rem; max-width: 1280px;}}
h1, h2, h3 {{letter-spacing: -0.01em;}}
[data-testid="stMetric"] {{
    background: rgba(164, 19, 60, 0.06); border: 1px solid rgba(164, 19, 60, 0.22);
    border-left: 4px solid {g.TEMA}; border-radius: 10px; padding: 10px 14px;
}}
[data-testid="stMetricLabel"] p {{font-size: 0.85rem; opacity: 0.85;}}
[data-testid="stExpander"] summary p {{font-weight: 600;}}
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
def _carregar(pasta: str, alvo: str, assinatura: tuple) -> Resultados:  # noqa: ARG001
    return carregar_resultados(Path(pasta), alvo)


@st.cache_data(show_spinner=False)
def _precos(pasta: str, assinatura: tuple) -> dict:  # noqa: ARG001 (chave do cache)
    return carregar_precos(Path(pasta))


def resultados_do_alvo(alvo: str) -> Resultados:
    pasta = pasta_resultados_padrao()
    return _carregar(str(pasta), alvo, _assinatura(pasta / alvo))


# ------------------------------------------------------------- formatação
def pct(x) -> str:
    return fmt_br(x, casas=2, pct=True)


def simnao(v) -> str:
    return "—" if pd.isna(v) else ("sim" if bool(v) else "não")


def inteiro(v) -> str:
    return "—" if pd.isna(v) else str(int(v))


def num(v: float) -> str:
    return f"{v:g}".replace(".", ",")


def num_ou_traco(v) -> str:
    return "—" if pd.isna(v) else num(v)


def data_br(x) -> str:
    if x is None or (not isinstance(x, (str, date)) and pd.isna(x)):
        return "—"
    return pd.Timestamp(x).strftime("%d/%m/%Y")


def col(s: pd.Series, casas: int) -> pd.Series:
    return s.map(lambda v: fmt_br(v, casas))


def tabela(df, altura: int | None = None) -> None:
    if altura is None:
        st.dataframe(df, hide_index=True)
    else:
        st.dataframe(df, hide_index=True, height=altura)


def baixar(df: pd.DataFrame, arquivo: str, key: str, index: bool = False) -> None:
    st.download_button("Baixar CSV", data=df.to_csv(index=index).encode("utf-8-sig"),
                       file_name=arquivo, mime="text/csv", key=key, icon=":material/download:")


def grafico(fig, key: str, **kw):
    return st.plotly_chart(fig, key=key, **kw)


def pendente(detalhe: str | None = None) -> None:
    st.warning(MSG_PENDENTE if detalhe is None else f"{MSG_PENDENTE} ({detalhe})")


# ------------------------------------------------------------ estrutura
def cabecalho(titulo: str, intro: str, *resultados: Resultados) -> None:
    st.title(titulo)
    st.markdown(intro)
    pend = [p for r in resultados for p in r.pendencias]
    if pend:
        with st.expander(f"⚠️ {len(pend)} arquivo(s) de resultado pendente(s)", expanded=True):
            for p in pend:
                st.write(f"- {p}")


def rodape() -> None:
    st.divider()
    st.caption(f"{AVISO_ACADEMICO}  \n{TITULO_TCC}: {SUBTITULO_TCC} · {AUTORES}  \n"
               f"{ORIENTACAO} · {INSTITUICAO}  \n"
               "Tema claro ou escuro: menu ⋮ no canto superior direito → Light, Dark ou "
               "System (segue o sistema).")


# ------------------------------------------------------ encerramento
CSS_AGRADECIMENTO = """
<style>
/* 1. a página desfoca; 2. a cortina desce em duas camadas; 3. o texto surge em cascata */
@keyframes tcc-velar {from {opacity: 0;} to {opacity: 1;}}
@keyframes tcc-descer {from {transform: translateY(-100%);} to {transform: translateY(0);}}
@keyframes tcc-surgir {
    from {opacity: 0; transform: translateY(14px) scale(.96); filter: blur(6px);}
    to {opacity: 1; transform: none; filter: none;}
}
@keyframes tcc-letra {
    0% {opacity: 0; transform: translateY(.45em) rotate(4deg); filter: blur(8px);}
    60% {opacity: 1; filter: blur(0);}
    100% {opacity: 1; transform: none; filter: none;}
}
@keyframes tcc-linha {from {transform: scaleX(0);} to {transform: scaleX(1);}}
@keyframes tcc-brilho {
    0% {opacity: 0; transform: scale(.7);}
    40% {opacity: .9; transform: scale(1);}
    100% {opacity: .55; transform: scale(1.08);}
}
@keyframes tcc-respirar {from {opacity: .55; transform: scale(1.08);} to {opacity: .85; transform: scale(.96);}}
@keyframes tcc-pregas {from {opacity: 1;} to {opacity: .35;}}

.tcc-veu {  /* a página some no desfoque antes da cortina; o container não pode ter transform */
    position: fixed; inset: 0; z-index: 999997; pointer-events: none;
    background: rgba(20, 0, 8, .35); backdrop-filter: blur(5px); -webkit-backdrop-filter: blur(5px);
    animation: tcc-velar .5s ease both;
}
.tcc-cortina, .tcc-cortina-fundo {position: fixed; inset: 0 0 -10px 0; pointer-events: none;}
.tcc-cortina-fundo {
    z-index: 999998; background: #F3D6DE;
    animation: tcc-descer .85s cubic-bezier(.7, 0, .2, 1) both;
}
.tcc-cortina {
    z-index: 999999; border-bottom: 6px solid #E0446E;
    box-shadow: 0 18px 40px rgba(0, 0, 0, .35);
    background: radial-gradient(circle at 50% 30%, #BE1A4E 0%, #A4133C 42%, #4F0A1F 100%);
    animation: tcc-descer 1.05s .12s cubic-bezier(.7, 0, .2, 1) both;
}
.tcc-cortina::before {  /* pregas do tecido */
    content: ""; position: absolute; inset: 0;
    background: repeating-linear-gradient(90deg, rgba(0, 0, 0, .14) 0, rgba(255, 255, 255, .05) 3.5%,
                                          rgba(0, 0, 0, .14) 7%);
    animation: tcc-pregas 1.6s 1.1s ease both;
}
.tcc-obrigado {
    position: fixed; inset: 0; z-index: 1000000; overflow-y: auto;
    display: flex; align-items: center; justify-content: center;
    padding: 32px 16px 88px; text-align: center; color: #FFF7F9;
}
.tcc-obrigado .tcc-conteudo {position: relative; max-width: 900px;}
.tcc-obrigado .tcc-conteudo::before {  /* brilho suave atrás do "Obrigado!" */
    content: ""; position: absolute; left: 50%; top: -10%; width: 560px; height: 300px;
    margin-left: -280px; border-radius: 50%; z-index: -1; filter: blur(30px);
    background: radial-gradient(closest-side, rgba(255, 214, 226, .45), transparent);
    animation: tcc-brilho 1.4s 1.1s ease-out both, tcc-respirar 5s 2.5s ease-in-out infinite alternate;
}
.tcc-obrigado .tcc-grande {
    font-size: clamp(3rem, 10vw, 6.5rem); font-weight: 800; line-height: 1.05;
    letter-spacing: -0.02em; text-shadow: 0 6px 30px rgba(40, 0, 12, .35);
}
.tcc-obrigado .tcc-grande span {
    display: inline-block; animation: tcc-letra .7s cubic-bezier(.2, .8, .2, 1) both;
}
.tcc-obrigado .tcc-frase {
    margin-top: .6rem; font-size: clamp(1.1rem, 2.6vw, 1.6rem);
    color: rgba(255, 247, 249, .92); animation: tcc-surgir .8s 1.85s both;
}
.tcc-obrigado .tcc-linha {
    width: 96px; height: 2px; margin: 2rem auto 1.6rem; background: rgba(255, 247, 249, .55);
    animation: tcc-linha .7s 2.1s cubic-bezier(.2, .8, .2, 1) both;
}
.tcc-obrigado .tcc-titulo {
    font-size: clamp(1rem, 2vw, 1.25rem); font-weight: 600; animation: tcc-surgir .8s 2.25s both;
}
.tcc-obrigado .tcc-subtitulo {
    margin-top: .3rem; font-size: clamp(.95rem, 1.8vw, 1.1rem); font-style: italic;
    color: rgba(255, 247, 249, .88); animation: tcc-surgir .8s 2.35s both;
}
.tcc-obrigado .tcc-autores {
    margin-top: .7rem; font-size: clamp(.95rem, 1.8vw, 1.1rem); animation: tcc-surgir .8s 2.5s both;
}
.tcc-obrigado .tcc-orientacao {
    margin-top: .4rem; font-size: .95rem; color: rgba(255, 247, 249, .78);
    animation: tcc-surgir .8s 2.65s both;
}
.st-key-voltar_agradecimento {
    position: fixed; right: 24px; bottom: 20px; z-index: 1000001; width: auto !important;
    animation: tcc-surgir .6s 3s both;
}
.st-key-voltar_agradecimento button {
    background: transparent; color: #FFF7F9; border: 1px solid rgba(255, 247, 249, .55);
}
.st-key-voltar_agradecimento button:hover {
    background: rgba(255, 247, 249, .12); color: #FFFFFF; border-color: #FFFFFF;
}
@media (prefers-reduced-motion: reduce) {
    .tcc-cortina, .tcc-cortina::before, .tcc-cortina-fundo, .tcc-obrigado *,
    .tcc-obrigado .tcc-conteudo::before, .st-key-voltar_agradecimento,
    .tcc-veu {animation: none !important;}
}
</style>
"""


def _marcar_agradecimento(ligado: bool) -> None:
    """Roda antes da página: a troca de tela acontece já no primeiro rerun, sem atraso."""
    st.session_state["agradecimento"] = ligado


def tela_agradecimento() -> None:
    """Encerramento: a página desfoca, a cortina vinho desce e o agradecimento surge em cascata."""
    e = html.escape
    letras = "".join(
        f'<span style="animation-delay: {1.15 + 0.06 * i:.2f}s">{e(c)}</span>'
        for i, c in enumerate("Obrigado!"))
    st.markdown(CSS_AGRADECIMENTO, unsafe_allow_html=True)
    st.markdown(
        '<div class="tcc-veu"></div><div class="tcc-cortina-fundo"></div><div class="tcc-cortina"></div>'
        '<div class="tcc-obrigado"><div class="tcc-conteudo">'
        f'<div class="tcc-grande" role="heading" aria-label="Obrigado!">{letras}</div>'
        f'<div class="tcc-frase">{e(texto("agradecimento"))}</div>'
        '<div class="tcc-linha"></div>'
        f'<div class="tcc-titulo">{e(TITULO_TCC)}</div>'
        f'<div class="tcc-subtitulo">{e(SUBTITULO_TCC)}</div>'
        f'<div class="tcc-autores">{e(AUTORES)}</div>'
        f'<div class="tcc-orientacao">{e(ORIENTACAO)}<br>{e(INSTITUICAO)}</div>'
        '</div></div>',
        unsafe_allow_html=True,
    )
    with st.container(key="voltar_agradecimento"):
        st.button("Voltar ao painel", icon=":material/arrow_back:", key="btn_voltar",
                  on_click=_marcar_agradecimento, args=(False,))


def botao_agradecimento() -> None:
    """Botão do fim da última página que abre a tela de agradecimento."""
    st.write("")
    _, meio, _ = st.columns([1, 1, 1])
    with meio:
        st.button("Encerrar apresentação", type="primary", icon=":material/school:",
                  key="btn_agradecimento", width="stretch",
                  on_click=_marcar_agradecimento, args=(True,))


def escolher_moeda(key: str) -> str:
    """Moeda em botões; se a pessoa desmarcar, volta ao Bitcoin."""
    return st.pills("Criptomoeda", ATIVOS, default=ATIVOS[0], key=key) or ATIVOS[0]


def escolher(rotulo: str, opcoes: list[str], key: str, padrao: str | None = None) -> str:
    padrao = padrao or opcoes[0]
    return st.segmented_control(rotulo, opcoes, default=padrao, key=key) or padrao


def selo_baseline(r2_vs_baseline: float) -> dict:
    """Argumentos de ``st.metric`` para a seta: verde se bate o baseline, vinho se perde."""
    if r2_vs_baseline > 0:
        return dict(delta="bate o baseline", delta_color="green", delta_arrow="up")
    return dict(delta="perde para o baseline", delta_color="red", delta_arrow="down")


def cartoes_destaque(linha: pd.Series, alvo: str, rotulo: str) -> None:
    """Cartões de um modelo: o R² vs. baseline traz uma seta (bate ou perde do baseline)."""
    casas = ALVOS[alvo]["casas"]
    r2b = linha["R2_vs_baseline"]
    c = st.columns(4)
    c[0].metric("R² vs. baseline", pct(r2b), help=texto("ind_bate_baseline"),
                **selo_baseline(r2b))
    c[1].metric("Acurácia direcional", pct(linha["Acuracia_direcional"]),
                help=texto("ind_acuracia"))
    c[2].metric("RMSE", fmt_br(linha["RMSE"], casas))
    c[3].metric("R²", pct(linha["R2"]))
    st.caption(rotulo)


def nota_constante(prev: pd.DataFrame) -> None:
    """Explica a linha reta do Lasso e do Elastic Net, quando zeram todas as variáveis.

    Modelos constantes nos mesmos trechos aparecem numa frase só; a explicação vem uma vez.
    """
    trechos: dict[str, list[str]] = {}
    for modelo in ("Lasso", "ElasticNet"):
        aj = ajustes_constantes(prev, modelo)
        partes = []
        if aj["teste"]:
            partes.append("no teste final")
        if aj["dobras"]:
            if len(aj["dobras"]) == aj["n_dobras"]:
                partes.append("em todas as dobras da validação")
            else:
                rot = "na dobra" if len(aj["dobras"]) == 1 else "nas dobras"
                partes.append(f"{rot} {', '.join(str(d) for d in aj['dobras'])} da validação")
        if partes:
            trechos.setdefault(" e ".join(partes), []).append(modelo)
    if trechos:
        frases = [f"A previsão {'do ' + modelos[0] if len(modelos) == 1 else 'do Lasso e do ElasticNet'} "
                  f"é constante {onde}." for onde, modelos in trechos.items()]
        st.info(" ".join(frases) + " " + texto("previsao_constante"))


def tabela_dia(res: Resultados, ativo: str, dia: date) -> None:
    st.markdown(f"**Previsões do dia {data_br(dia)}**")
    tab = previsoes_do_dia(res, ativo, dia)
    if tab.empty:
        st.info("Não há previsão salva para esta data.")
        return
    casas = ALVOS[res.alvo]["casas"]
    tabela(pd.DataFrame({
        "Modelo": tab["modelo"],
        f"Real ({ALVOS[res.alvo]['unidade']})": col(tab["real"], casas),
        "Previsto": col(tab["previsto"], casas),
        "Conjunto": tab["conjunto"],
        "Dobra": tab["dobra"].map(inteiro),
        "Acertou a direção?": tab["acertou_direcao"].map(simnao),
    }))
    st.caption("A data é o dia t, e o valor previsto se refere a t+1. “Acertou a direção?” "
               "compara o movimento previsto com o real em relação ao dia t.")



# ------------------------------------------------- seções recolhíveis
def sobre_o_estudo(res: Resultados) -> None:
    with st.expander("Sobre o estudo: questão de pesquisa, dados e divisão temporal"):
        c1, c2 = st.columns(2)
        c1.markdown(f"**Questão de pesquisa** — {texto('pergunta_pesquisa')}")
        c2.markdown(f"**Objetivo** — {texto('objetivo')}")
        exp = res.experimento
        if exp is None:
            pendente()
            return
        info = exp.get("ativos", {})
        tabela(pd.DataFrame([{
            "Criptomoeda": a,
            "Desenvolvimento": (f"{data_br(info[a]['desenvolvimento']['inicio'])} a "
                                f"{data_br(info[a]['desenvolvimento']['fim'])}"),
            "Dias de desenvolvimento": info[a]["desenvolvimento"]["n"],
            "Teste final": (f"{data_br(info[a]['teste_final']['inicio'])} a "
                            f"{data_br(info[a]['teste_final']['fim'])}"),
            "Dias de teste": info[a]["teste_final"]["n"],
        } for a in ATIVOS if a in info]))
        st.caption(
            f"Teste final: últimos {fmt_br(exp.get('fracao_teste'), 0, pct=True)} da série, "
            f"separados antes de qualquer ajuste. Validação walk-forward com "
            f"{exp.get('n_dobras', '—')} dobras, gap = {exp.get('gap', '—')}, e busca de "
            f"hiperparâmetros aninhada ({exp.get('n_dobras_internas', '—')} dobras internas). "
            f"Fonte: {FONTE_DADOS}.")


def saiba_mais_dados(res: Resultados) -> None:
    with st.expander("Saiba mais: variáveis, divisão temporal e origem dos dados"):
        st.markdown("**Variáveis explicativas**")
        tabela(pd.DataFrame(VARIAVEIS))
        st.caption("Alvos: log-retorno do dia seguinte, yₜ = ln(Pₜ₊₁/Pₜ), e fechamento do "
                   "dia seguinte, yₜ = Pₜ₊₁. Um alvo nunca é usado como variável do outro.")
        exp = res.experimento
        if exp is None:
            pendente()
            return
        ativo = escolher_moeda(f"ativo_meta_{res.alvo}")
        if ativo in exp.get("ativos", {}):
            grafico(g.fig_linha_do_tempo(exp, ativo), f"fig_linha_tempo_{res.alvo}")
        info = exp.get("ativos", {})
        tabela(pd.DataFrame([{
            "Criptomoeda": a, "Arquivo": info[a].get("arquivo"),
            "Linhas": info[a].get("linhas_brutas"),
            "Primeira data": data_br(info[a].get("primeira_data")),
            "Última data": data_br(info[a].get("ultima_data")),
            "Variáveis": info[a].get("n_variaveis"),
            "SHA-256": info[a].get("sha256") or "—",
        } for a in ATIVOS if a in info]))
        pasta_dados = PASTA_APP / "dados"
        precos = _precos(str(pasta_dados), _assinatura(pasta_dados))
        if ativo in precos:
            grafico(g.fig_precos(precos, ativo), f"fig_precos_{res.alvo}")


def saiba_mais_metricas() -> None:
    with st.expander("Saiba mais: como cada métrica é calculada e como o motor funciona"):
        tabela(pd.DataFrame(METRICAS_DEF))
        st.caption("y = valor real; ŷ = previsto; b = previsão do baseline de persistência, "
                   "que repete o fechamento de hoje (no alvo retorno, equivale a prever 0).")
        st.markdown(f"**Fluxo do motor** — {texto('fluxo_motor')}")


def detalhes_hiperparametros(res: Resultados) -> None:
    hiper = res.hiperparametros
    st.markdown("**α escolhido em cada dobra da validação**")
    if hiper is None:
        pendente()
        return
    com_alpha = ["Ridge", "Lasso", "ElasticNet", "Huber"]
    for aba, modelo in zip(st.tabs(com_alpha), com_alpha):
        with aba:
            grafico(g.fig_alpha_por_dobra(hiper, modelo), f"fig_alpha_{res.alvo}_{modelo}")
    st.caption(texto("ind_alpha_limite"))
    tabela(pd.DataFrame({
        "Criptomoeda": hiper["ativo"], "Dobra": hiper["dobra"], "Modelo": hiper["modelo"],
        "α": hiper["alpha"].map(num_ou_traco), "ε": hiper["epsilon"].map(num_ou_traco),
        "l1_ratio": hiper["l1_ratio"].map(num_ou_traco),
    }), altura=260)
    baixar(hiper, f"hiperparametros_{res.alvo}_h1.csv", f"dl_hiper_{res.alvo}")
    final = res.hiperparametros_teste
    if final is not None:
        st.markdown("**Hiperparâmetros do ajuste final (usados no teste final)**")
        tabela(pd.DataFrame({
            "Criptomoeda": final["ativo"], "Modelo": final["modelo"],
            "α": final["alpha"].map(num_ou_traco), "ε": final["epsilon"].map(num_ou_traco),
            "l1_ratio": final["l1_ratio"].map(num_ou_traco),
        }), altura=260)


def detalhes_configuracao(res: Resultados) -> None:
    exp = res.experimento
    if exp is None:
        return
    st.markdown(f"**Configuração do experimento — alvo {res.alvo}**")
    st.json(exp, expanded=False)
    st.download_button("Baixar JSON",
                       data=json.dumps(exp, ensure_ascii=False, indent=2).encode("utf-8"),
                       file_name=f"experimento_{res.alvo}_h1.json", mime="application/json",
                       key=f"dl_json_{res.alvo}", icon=":material/download:")
