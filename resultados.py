"""Carga, validacao e tabelas derivadas dos resultados salvos pelo motor.

Este modulo e a unica ponte entre os arquivos de ``resultados/`` e a interface.
Nao treina nada e nao depende de scikit-learn nem de Streamlit.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

ATIVOS = ["BTC", "ETH", "SOL"]
ARQUIVOS_DADOS = {"BTC": "base_bitcoin.csv", "ETH": "base_ethereum.csv",
                  "SOL": "base_solana.csv"}
MODELOS = ["MQO", "Ridge", "Lasso", "ElasticNet", "Huber"]
BASELINE = "Baseline (persistência)"
ALVOS = {
    "retorno": {"rotulo": "Retorno do dia seguinte", "eixo": "Log-retorno diário",
                "unidade": "log-retorno", "casas": 5, "casas_mse": 6},
    "preco": {"rotulo": "Preço do dia seguinte", "eixo": "Preço de fechamento (USD)",
              "unidade": "USD", "casas": 2, "casas_mse": 2},
}
MSG_PENDENTE = "Resultado ainda não produzido: execute `python cripto_regressao.py`"

CONJ_VALIDACAO = "Validação walk-forward"
CONJ_TESTE = "Teste final"
# Variáveis em nível de preço (só entram no alvo preço); o volume fica de fora porque
# não é preço, e o dólar porque não é da moeda.
VARIAVEIS_PRECO = ["abertura", "maxima", "minima", "fechamento"]

_COLS_METRICAS = ["ativo", "modelo", "RMSE", "MAE", "R2", "R2_vs_baseline",
                  "Acuracia_direcional"]
_COLS_PREV = ["data", "ativo", "real", *MODELOS, BASELINE]
_REQUERIDAS = {
    "metricas_h1.csv": _COLS_METRICAS,
    "metricas_teste_final_h1.csv": [*_COLS_METRICAS, "escolhido"],
    "hiperparametros_h1.csv": ["dobra", "modelo", "alpha", "epsilon", "l1_ratio", "ativo"],
    "previsoes_validacao_h1.csv": [*_COLS_PREV[:2], "dobra", *_COLS_PREV[2:]],
    "previsoes_teste_final_h1.csv": _COLS_PREV,
}
_NUMERICAS = ["RMSE", "MAE", "R2", "R2_vs_baseline", "Acuracia_direcional", "real",
              "dobra", "alpha", "epsilon", "l1_ratio", *MODELOS, BASELINE]
_COLS_HIPER_FINAL = ["modelo", "alpha", "epsilon", "l1_ratio", "ativo"]
_COLS_PREVISOES_ATIVO = ["data", "conjunto", "dobra", "real", *MODELOS, BASELINE]
_COLS_DIA = ["modelo", "real", "previsto", "conjunto", "dobra", "acertou_direcao"]
_COLS_COMPARACAO = ["ativo", "modelo", "alvo_treinado", "RMSE", "R2_vs_baseline",
                    "Acuracia_direcional", "n", "n_invalidas"]
_TOL_CONSTANTE = 1e-15
_TOL_ZERO = 1e-12
MODELOS_ALPHA = ("Ridge", "Lasso", "ElasticNet", "Huber")  # alpha no limite é avaliado


def pasta_resultados_padrao() -> Path:
    env = os.environ.get("TCC_RESULTADOS")
    return Path(env) if env else Path(__file__).parent / "resultados"


@dataclass
class Resultados:
    metricas_validacao: pd.DataFrame | None = None
    metricas_teste: pd.DataFrame | None = None
    previsoes_validacao: pd.DataFrame | None = None
    previsoes_teste: pd.DataFrame | None = None
    hiperparametros: pd.DataFrame | None = None
    hiperparametros_teste: pd.DataFrame | None = None
    coeficientes: dict[str, pd.DataFrame] = field(default_factory=dict)
    experimento: dict | None = None
    pendencias: list[str] = field(default_factory=list)
    alvo: str = "retorno"


# --------------------------------------------------------------------- carga
def _ler_csv(pasta: Path, nome: str, obrigatorias: list[str], pend: list[str],
             **kw) -> pd.DataFrame | None:
    caminho = pasta / nome
    if not caminho.is_file():
        pend.append(f"{nome}: ausente")
        return None
    try:
        df = pd.read_csv(caminho, **kw)
        if not set(obrigatorias) <= set(df.columns):
            raise ValueError("colunas")
        for col in obrigatorias:
            if col in _NUMERICAS:
                df[col] = pd.to_numeric(df[col], errors="raise")
        if "data" in df.columns:
            df["data"] = pd.to_datetime(df["data"])
        return df
    except Exception:  # arquivo ilegivel ou formato inesperado
        pend.append(f"{nome}: colunas inesperadas")
        return None


def _ler_experimento(pasta: Path, pend: list[str]) -> dict | None:
    nome = "experimento_h1.json"
    caminho = pasta / nome
    if not caminho.is_file():
        pend.append(f"{nome}: ausente")
        return None
    try:
        dados = json.loads(caminho.read_text(encoding="utf-8"))
        if not {"grades", "ativos"} <= set(dados):
            raise ValueError("chaves")
        return dados
    except Exception:
        pend.append(f"{nome}: colunas inesperadas")
        return None


def _concatenar(partes: list[pd.DataFrame]) -> pd.DataFrame | None:
    return pd.concat(partes, ignore_index=True) if partes else None


def carregar_resultados(pasta: Path | None = None, alvo: str = "retorno") -> Resultados:
    """Lê ``pasta/alvo``; ``pasta`` é a raiz dos resultados, com uma subpasta por alvo."""
    raiz = Path(pasta) if pasta is not None else pasta_resultados_padrao()
    pasta = raiz / alvo
    pend: list[str] = []
    r = Resultados(alvo=alvo)
    lidos = {n: _ler_csv(pasta, n, c, pend) for n, c in _REQUERIDAS.items()}
    r.metricas_validacao = _com_mse(lidos["metricas_h1.csv"])
    r.metricas_teste = _com_mse(lidos["metricas_teste_final_h1.csv"])
    r.previsoes_validacao = lidos["previsoes_validacao_h1.csv"]
    r.previsoes_teste = lidos["previsoes_teste_final_h1.csv"]
    r.hiperparametros = lidos["hiperparametros_h1.csv"]
    finais = [_ler_csv(pasta, f"hiperparametros_teste_final_{a}_h1.csv",
                       _COLS_HIPER_FINAL, pend) for a in ATIVOS]
    r.hiperparametros_teste = _concatenar([f for f in finais if f is not None])
    for a in ATIVOS:
        coef = _ler_csv(pasta, f"coeficientes_{a}_h1.csv", MODELOS, pend,
                        index_col=0)
        if coef is not None:
            r.coeficientes[a] = coef
    r.experimento = _ler_experimento(pasta, pend)
    r.pendencias = pend
    return r


def _com_mse(df: pd.DataFrame | None) -> pd.DataFrame | None:
    if df is None:
        return None
    df = df.copy()
    df["MSE"] = df["RMSE"] ** 2
    return df


def carregar_precos(pasta_dados: Path | None = None) -> dict[str, pd.DataFrame]:
    pasta = Path(pasta_dados) if pasta_dados is not None else Path(__file__).parent / "dados"
    precos = {}
    for a in ATIVOS:
        caminho = pasta / ARQUIVOS_DADOS[a]
        if not caminho.is_file():
            continue
        try:
            df = pd.read_csv(caminho, encoding="utf-8-sig", parse_dates=["data"],
                             usecols=["data", "fechamento"])
        except Exception:
            continue
        precos[a] = df
    return precos


# ------------------------------------------------------------------ previsoes
def _prev_conjunto(res: Resultados, ativo: str, conjunto: str) -> pd.DataFrame | None:
    if conjunto == "validacao":
        df, rotulo = res.previsoes_validacao, CONJ_VALIDACAO
    else:
        df, rotulo = res.previsoes_teste, CONJ_TESTE
    if df is None:
        return None
    df = df[df["ativo"] == ativo].copy()
    df["conjunto"] = rotulo
    if "dobra" not in df.columns:
        df["dobra"] = pd.NA
    df["dobra"] = df["dobra"].astype("Int64")
    return df[_COLS_PREVISOES_ATIVO]


def previsoes_ativo(res: Resultados, ativo: str,
                    conjunto: Literal["validacao", "teste", "ambos"]) -> pd.DataFrame:
    nomes = ["validacao", "teste"] if conjunto == "ambos" else [conjunto]
    partes = [p for n in nomes if (p := _prev_conjunto(res, ativo, n)) is not None]
    if not partes:
        return pd.DataFrame(columns=_COLS_PREVISOES_ATIVO)
    return (pd.concat(partes, ignore_index=True)
            .sort_values("data", kind="stable").reset_index(drop=True))


def previsoes_do_dia(res: Resultados, ativo: str, data: date) -> pd.DataFrame:
    prev = previsoes_ativo(res, ativo, "ambos")
    linha = prev[prev["data"].dt.date == data]
    if linha.empty:
        return pd.DataFrame(columns=_COLS_DIA)
    linha = linha.iloc[0]
    registros = []
    referencia = linha[BASELINE]
    for modelo in [*MODELOS, BASELINE]:
        previsto, real = linha[modelo], linha["real"]
        acertou = (pd.NA if modelo == BASELINE
                   else bool(np.sign(previsto - referencia) == np.sign(real - referencia)))
        registros.append({"modelo": modelo, "real": real, "previsto": previsto,
                          "conjunto": linha["conjunto"], "dobra": linha["dobra"],
                          "acertou_direcao": acertou})
    return pd.DataFrame(registros, columns=_COLS_DIA)


def previsao_constante(prev: pd.DataFrame, modelo: str) -> bool:
    serie = prev[modelo].dropna()
    if serie.empty:
        return False
    return bool(serie.max() - serie.min() <= _TOL_CONSTANTE)


def ajustes_constantes(prev: pd.DataFrame, modelo: str) -> dict:
    """Onde a previsão do modelo é constante: no teste final e em quais dobras."""
    teste = prev[prev["conjunto"] == CONJ_TESTE]
    val = prev[prev["conjunto"] == CONJ_VALIDACAO]
    dobras = [int(d) for d, gr in val.groupby("dobra") if previsao_constante(gr, modelo)]
    return {"teste": bool(not teste.empty and previsao_constante(teste, modelo)),
            "dobras": dobras,
            "n_dobras": int(val["dobra"].nunique())}


# -------------------------------------------------------------------- periodos
def _d(texto: str) -> date:
    return date.fromisoformat(texto)


def faixas_periodos(experimento: dict, ativo: str) -> list[dict]:
    a = experimento["ativos"][ativo]
    dobras = sorted(a["dobras"], key=lambda d: d["dobra"])
    return [
        {"inicio": _d(a["desenvolvimento"]["inicio"]),
         "fim": _d(dobras[0]["treino_fim"]),
         "rotulo": "Treino inicial"},
        {"inicio": _d(dobras[0]["validacao_inicio"]),
         "fim": _d(dobras[-1]["validacao_fim"]),
         "rotulo": f"Validação walk-forward (dobras 1 a {len(dobras)})"},
        {"inicio": _d(a["teste_final"]["inicio"]),
         "fim": _d(a["teste_final"]["fim"]),
         "rotulo": "Teste final (usado uma única vez)"},
    ]


# ------------------------------------------------------------------ derivados
def modelo_destaque(res: Resultados, ativo: str) -> str | None:
    """Modelo escolhido na validação (coluna ``escolhido`` do teste final), se houver."""
    mt = res.metricas_teste
    if mt is not None:
        esc = mt.loc[mt["ativo"] == ativo, "escolhido"].dropna()
        if not esc.empty and esc.iloc[0] in MODELOS:
            return str(esc.iloc[0])
    return None


def evidencias_persistencia(res: Resultados, conjunto: Literal["validacao", "teste"]
                            ) -> pd.DataFrame:
    """Sinais de que o modelo de preço apenas repete o preço de hoje, por moeda e modelo.

    - ``corr_hoje``: correlação entre a previsão de amanhã e o fechamento de hoje;
    - ``peso_niveis``: fração da soma |coef| (coeficientes padronizados do ajuste final)
      que cabe às variáveis em nível de preço.
    """
    linhas = []
    for a in ATIVOS:
        prev = previsoes_ativo(res, a, conjunto)
        coef = res.coeficientes.get(a)
        for m in MODELOS:
            corr = (float(np.corrcoef(prev[m], prev[BASELINE])[0, 1])
                    if len(prev) > 1 and not previsao_constante(prev, m) else np.nan)
            peso = np.nan
            if coef is not None and m in coef.columns:
                absol = coef[m].abs()
                niveis = absol.reindex([v for v in VARIAVEIS_PRECO if v in absol.index])
                peso = float(niveis.sum() / absol.sum()) if absol.sum() > 0 else np.nan
            linhas.append({"ativo": a, "modelo": m, "corr_hoje": corr, "peso_niveis": peso})
    return pd.DataFrame(linhas, columns=["ativo", "modelo", "corr_hoje", "peso_niveis"])


def erro_relativo_movel(prev: pd.DataFrame, janela: int = 60) -> pd.DataFrame:
    """RMSE de cada modelo ÷ RMSE do baseline, numa janela móvel de ``janela`` dias.

    Abaixo de 1, o modelo errou menos que o baseline naqueles dias. ``prev`` vem de
    ``previsoes_ativo``; as primeiras ``janela - 1`` datas ficam de fora.
    """
    erro_base = ((prev[BASELINE] - prev["real"]) ** 2).rolling(janela).mean()
    tab = pd.DataFrame({"data": prev["data"], "conjunto": prev["conjunto"]})
    for m in MODELOS:
        erro = ((prev[m] - prev["real"]) ** 2).rolling(janela).mean()
        tab[m] = np.sqrt(erro / erro_base)
    return tab.iloc[janela - 1:].reset_index(drop=True)


def r2_lado_a_lado(res: Resultados, conjunto: Literal["validacao", "teste"]) -> pd.DataFrame:
    """R² e R² vs. baseline do modelo destaque de cada moeda (a "armadilha" do preço)."""
    met = res.metricas_validacao if conjunto == "validacao" else res.metricas_teste
    linhas = []
    for a in ATIVOS:
        m = modelo_destaque(res, a)
        if met is None or m is None:
            continue
        sel = met[(met["ativo"] == a) & (met["modelo"] == m)]
        if sel.empty:
            continue
        linhas.append({"ativo": a, "modelo": m, "R2": float(sel["R2"].iloc[0]),
                       "R2_vs_baseline": float(sel["R2_vs_baseline"].iloc[0])})
    return pd.DataFrame(linhas, columns=["ativo", "modelo", "R2", "R2_vs_baseline"])

def rmse_relativo_por_dobra(prev_val: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for (ativo, dobra), g in prev_val.groupby(["ativo", "dobra"]):
        def rmse(col):
            return math.sqrt(float(((g[col] - g["real"]) ** 2).mean()))
        base = rmse(BASELINE)
        linhas += [{"ativo": ativo, "dobra": int(dobra), "modelo": m,
                    "rmse_relativo": rmse(m) / base} for m in MODELOS]
    return pd.DataFrame(linhas, columns=["ativo", "dobra", "modelo", "rmse_relativo"])


def _valor(df: pd.DataFrame | None, ativo: str, modelo: str, col: str):
    if df is None:
        return np.nan
    sel = df[(df["ativo"] == ativo) & (df["modelo"] == modelo)]
    return sel[col].iloc[0] if not sel.empty else np.nan


def _alpha_no_limite(res: Resultados, ativo: str, modelo: str):
    grade = ((res.experimento or {}).get("grades", {}).get(modelo) or {}).get("alpha")
    if modelo not in MODELOS_ALPHA or not grade:
        return pd.NA
    partes = [df for df in (res.hiperparametros, res.hiperparametros_teste)
              if df is not None]
    alphas = [df[(df["ativo"] == ativo) & (df["modelo"] == modelo)]["alpha"]
              for df in partes]
    alphas = pd.concat(alphas).dropna() if alphas else pd.Series(dtype=float)
    if alphas.empty:
        return pd.NA
    return bool(np.isclose(alphas, max(grade)).any())


def _coef_zerados(res: Resultados, ativo: str, modelo: str):
    coef = res.coeficientes.get(ativo)
    if coef is None:
        return pd.NA
    return int((coef[modelo].abs() < _TOL_ZERO).sum())


def _bate(r2):
    return pd.NA if pd.isna(r2) else bool(r2 > 0)


def indicadores_confianca(res: Resultados) -> pd.DataFrame:
    linhas = []
    for a in ATIVOS:
        for m in MODELOS:
            rv = _valor(res.metricas_validacao, a, m, "R2_vs_baseline")
            rt = _valor(res.metricas_teste, a, m, "R2_vs_baseline")
            ambos = not (pd.isna(rv) or pd.isna(rt))
            linhas.append({
                "ativo": a, "modelo": m,
                "r2_base_validacao": rv, "r2_base_teste": rt,
                "bate_baseline_validacao": _bate(rv),
                "bate_baseline_teste": _bate(rt),
                "consistente": bool(np.sign(rv) == np.sign(rt)) if ambos else pd.NA,
                "acuracia_validacao": _valor(res.metricas_validacao, a, m,
                                             "Acuracia_direcional"),
                "acuracia_teste": _valor(res.metricas_teste, a, m,
                                         "Acuracia_direcional"),
                "alpha_no_limite": _alpha_no_limite(res, a, m),
                "coef_zerados": _coef_zerados(res, a, m),
            })
    return pd.DataFrame(linhas)


def _retornos_comparaveis(res: Resultados, df: pd.DataFrame, modelo: str) -> pd.DataFrame:
    """Real e previsto em log-retorno, com o preço previsto convertido em retorno implícito."""
    if res.alvo == "retorno":
        return pd.DataFrame({"real": df["real"], "previsto": df[modelo]})
    base = df[BASELINE].to_numpy(dtype=float)
    previsto = df[modelo].to_numpy(dtype=float)
    positivo = previsto > 0  # um preço previsto negativo não tem retorno implícito
    implicito = np.full(len(df), np.nan)
    implicito[positivo] = np.log(previsto[positivo] / base[positivo])
    return pd.DataFrame({"real": np.log(df["real"].to_numpy(dtype=float) / base),
                         "previsto": implicito}, index=df.index)


def comparacao_alvos(res_retorno: Resultados, res_preco: Resultados,
                     conjunto: Literal["validacao", "teste"]) -> pd.DataFrame:
    """Métricas dos dois alvos na mesma escala (log-retorno), para compará-los."""
    linhas = []
    for res in (res_retorno, res_preco):
        for a in ATIVOS:
            prev = previsoes_ativo(res, a, conjunto)
            if prev.empty:
                continue
            for m in MODELOS:
                c = _retornos_comparaveis(res, prev, m)
                validos = c.dropna()
                if validos.empty:
                    continue
                real, previsto = validos["real"], validos["previsto"]
                linhas.append({
                    "ativo": a, "modelo": m, "alvo_treinado": res.alvo,
                    "RMSE": math.sqrt(float(((real - previsto) ** 2).mean())),
                    "R2_vs_baseline": float(1 - ((real - previsto) ** 2).sum()
                                            / (real ** 2).sum()),
                    "Acuracia_direcional": float((np.sign(previsto) == np.sign(real)).mean()),
                    "n": int(len(validos)), "n_invalidas": int(len(c) - len(validos)),
                })
    return pd.DataFrame(linhas, columns=_COLS_COMPARACAO)


def resumo_automatico(res: Resultados) -> list[str]:
    """Frases geradas dos arquivos salvos; descrevem resultados sem concluir nada."""
    val, tes = res.metricas_validacao, res.metricas_teste
    if val is None or tes is None:
        return []
    frases = []
    for rotulo, df in (("Na validação walk-forward", val), ("No teste final", tes)):
        m = df[df["modelo"].isin(MODELOS)]
        acima = int((m["R2_vs_baseline"] > 0).sum())
        frases.append(f"{rotulo}, {acima} de {len(m)} combinações de moeda e modelo tiveram "
                      "erro quadrático menor que o baseline de persistência.")
    partes = []
    for a, modelo in tes.drop_duplicates("ativo").set_index("ativo")["escolhido"].items():
        linha = tes[(tes["ativo"] == a) & (tes["modelo"] == modelo)].iloc[0]
        partes.append(f"{a}: {modelo} (R² vs. baseline de "
                      f"{fmt_br(linha['R2_vs_baseline'], 2, pct=True)}, acurácia direcional de "
                      f"{fmt_br(linha['Acuracia_direcional'], 2, pct=True)})")
    frases.append("Modelo destaque de cada moeda no teste final: " + "; ".join(partes) + ".")
    return frases


# ------------------------------------------------------------------ formatacao
def fmt_br(x: float, casas: int = 4, pct: bool = False) -> str:
    if x is None or pd.isna(x):
        return "—"
    texto = f"{x * 100 if pct else x:.{casas}f}"
    if texto.startswith("-") and float(texto) == 0:
        texto = texto[1:]  # "-0,00" vira "0,00"
    texto = texto.replace(".", ",")
    return texto + "%" if pct else texto
