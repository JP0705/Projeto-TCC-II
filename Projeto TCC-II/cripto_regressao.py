"""
Motor do estudo comparativo de regressão linear em criptomoedas (TCC II).

Fluxo, para cada alvo (retorno e preço do dia seguinte) e cada moeda:
  1. leitura da base pronta em dados/ (gerada pelo projeto "base de dados")
  2. escolha das variáveis adequadas ao alvo
  3. separação do teste final pela coluna `conjunto` da base, antes de qualquer ajuste
  4. validação walk-forward EXTERNA (TimeSeriesSplit com gap = H)
  5. busca de hiperparâmetros INTERNA (GridSearchCV + TimeSeriesSplit),
     refeita dentro de cada dobra externa usando só o treino (validação aninhada)
  6. modelos: OLS, Ridge, Lasso, Elastic Net, Huber + baseline de persistência
  7. métricas: RMSE, MAE, R2, R2 vs. baseline, acurácia direcional
  8. TESTE FINAL: usado uma única vez, com os modelos ajustados no desenvolvimento

Uso:
  python cripto_regressao.py                  # tudo: 2 alvos x 3 moedas
  python cripto_regressao.py --alvo preco     # só um alvo
  python cripto_regressao.py --moeda BTC      # só uma moeda (vai para resultados_parcial/)
  python cripto_regressao.py --sem-busca      # hiperparâmetros fixos (mais rápido)
  python cripto_regressao.py --graficos       # também salva PNGs em <saída>/graficos/
  python cripto_regressao.py --saida PASTA    # outra pasta de saída
"""
import argparse
import hashlib
import json
import platform
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, HuberRegressor, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)  # alphas pequenos do Lasso

# ----------------------------------------------------------------- configuração
RAIZ = Path(__file__).resolve().parent
PASTA_DADOS = RAIZ / "dados"
PASTA_RESULTADOS = RAIZ / "resultados"
PASTA_PARCIAL = RAIZ / "resultados_parcial"

ATIVOS = {"BTC": "bitcoin", "ETH": "ethereum", "SOL": "solana"}
HORIZONTE = 1         # as bases trazem só o alvo de t+1
N_SPLITS = 5          # dobras externas (walk-forward)
N_SPLITS_INTERNO = 3  # dobras da busca de hiperparâmetros
N_JOBS = 1            # ajustes pequenos: abrir processos no Windows custa mais do que ganha
MAX_ITER = 20_000     # Lasso e Elastic Net
SEMENTE = 42
BASELINE = "Baseline (persistência)"
CORES = {"OLS": "#7f7f7f", "Ridge": "#1f77b4", "Lasso": "#d62728", "ElasticNet": "#9467bd",
         "Huber": "#2ca02c", BASELINE: "#000000"}
PREFIXO = "regressor__reg__"  # caminho até o regressor dentro do estimador

# Conforme a coluna "Adequada para" do dicionário de ../base de dados/preparar_base.py
VARIAVEIS_ESTACIONARIAS = [
    "dolar_repetido", "retorno_dolar", "retorno_log", "retorno_lag1", "retorno_lag2",
    "retorno_lag3", "retorno_lag7", "razao_mm7", "razao_mm30", "volatilidade_7d",
    "volatilidade_30d", "amplitude_dia", "var_volume", "razao_volume_mm7", "fim_de_semana",
]
VARIAVEIS_NIVEL = ["abertura", "maxima", "minima", "fechamento", "volume_usd", "dolar_brl"]
ALVOS = {
    "retorno": {"coluna": "alvo_retorno_t1", "variaveis": VARIAVEIS_ESTACIONARIAS},
    "preco": {"coluna": "alvo_fechamento_t1",
              "variaveis": VARIAVEIS_ESTACIONARIAS + VARIAVEIS_NIVEL},
}


# ---------------------------------------------------------------------- modelos
def definir_modelos():
    """
    Devolve {nome: (regressor_padrao, grade_de_hiperparametros)}.
    Os valores padrão são usados com --sem-busca; as grades, na busca.
    X e y são padronizados, então a mesma grade serve aos dois alvos. Com os dois
    padronizados, alpha = 1 zera todos os coeficientes do Lasso, o que fecha a grade
    por cima; no Elastic Net o mesmo ocorre com alpha = 1 / l1_ratio.
    """
    return {
        "OLS": (LinearRegression(), {}),
        "Ridge": (Ridge(alpha=100.0),
                  {"alpha": np.logspace(-2, 7, 19)}),
        "Lasso": (Lasso(alpha=1e-2, max_iter=MAX_ITER),
                  {"alpha": np.logspace(-5, 0, 11)}),
        "ElasticNet": (ElasticNet(alpha=1e-2, l1_ratio=0.5, max_iter=MAX_ITER),
                       {"alpha": np.logspace(-4, 1, 6),
                        "l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]}),
        "Huber": (HuberRegressor(epsilon=1.35, alpha=1e-3, max_iter=1_000),
                  {"alpha": [1e-5, 1e-3, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4],
                   "epsilon": [1.2, 1.35, 1.75]}),
    }


def montar_estimador(nome, horizonte, buscar):
    """Padronização de X e de y + regressor, com GridSearchCV se buscar=True."""
    regressor, grade = definir_modelos()[nome]
    pipe = Pipeline([("esc", StandardScaler()), ("reg", regressor)])
    modelo = TransformedTargetRegressor(regressor=pipe, transformer=StandardScaler(),
                                        check_inverse=False)
    if buscar and grade:
        cv = TimeSeriesSplit(n_splits=N_SPLITS_INTERNO, gap=horizonte)
        return GridSearchCV(modelo, {PREFIXO + k: v for k, v in grade.items()}, cv=cv,
                            scoring="neg_mean_squared_error", n_jobs=N_JOBS, refit=True)
    return modelo


def pipeline_ajustado(modelo):
    """Extrai o Pipeline treinado, com ou sem GridSearchCV."""
    final = modelo.best_estimator_ if isinstance(modelo, GridSearchCV) else modelo
    return final.regressor_


def melhores_parametros(modelo):
    if isinstance(modelo, GridSearchCV):
        return {k.replace(PREFIXO, ""): v for k, v in modelo.best_params_.items()}
    return {}


# ------------------------------------------------------------------------ dados
def arquivo_base(simbolo):
    return PASTA_DADOS / f"base_{ATIVOS[simbolo]}.csv"


def ler_base(simbolo):
    """Lê a base pronta de uma moeda, com a data como índice."""
    return pd.read_csv(arquivo_base(simbolo), encoding="utf-8-sig",
                       parse_dates=["data"], index_col="data")


def preparar_dados(base, alvo):
    """Devolve X, y e a previsão de persistência (o baseline) para o alvo."""
    config = ALVOS[alvo]
    X, y = base[config["variaveis"]], base[config["coluna"]]
    if alvo == "preco":
        referencia = base["fechamento"]
    else:
        referencia = pd.Series(0.0, index=base.index)
    return X, y, referencia.rename("referencia")


def separar_conjuntos(base):
    """Separa desenvolvimento e teste final pela coluna `conjunto` da base."""
    dev, teste = base[base["conjunto"] == "treino"], base[base["conjunto"] == "teste"]
    if len(dev) + len(teste) != len(base) or dev.empty or teste.empty:
        raise ValueError("coluna 'conjunto' deve ter apenas 'treino' e 'teste'")
    if dev.index.max() >= teste.index.min():
        raise ValueError("o conjunto de teste deve vir depois do treino")
    return dev, teste


# ----------------------------------------------------------------- avaliação
def metricas(y, pred, referencia=0.0):
    """
    `referencia` é a previsão do baseline: 0 no retorno, fechamento de t no preço.
    A direção é a do movimento em relação a ela (sobe ou desce).
    """
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    ref = np.broadcast_to(np.asarray(referencia, dtype=float), y.shape)
    return {
        "RMSE": np.sqrt(mean_squared_error(y, pred)),
        "MAE": mean_absolute_error(y, pred),
        "R2": r2_score(y, pred),
        # positivo = erro quadrático menor que o do baseline
        "R2_vs_baseline": 1 - np.sum((y - pred) ** 2) / np.sum((y - ref) ** 2),
        # no próprio baseline não há movimento previsto, então a direção não se aplica
        "Acuracia_direcional": (np.nan if np.all(pred == ref)
                                else np.mean(np.sign(pred - ref) == np.sign(y - ref))),
    }


def tabela_metricas(previsoes):
    """Métricas de cada coluna de previsão, usando a coluna do baseline como referência."""
    linhas = [{"modelo": nome, **metricas(previsoes["real"], previsoes[nome],
                                          previsoes[BASELINE])}
              for nome in previsoes.columns if nome != "real"]
    return pd.DataFrame(linhas).set_index("modelo")


def avaliar_walk_forward(X, y, referencia, horizonte, buscar):
    """
    Validação walk-forward externa; gap = horizonte evita sobreposição treino/teste.
    A busca de hiperparâmetros acontece só com os dados de treino de cada dobra.
    Devolve: tabela de métricas, previsões fora da amostra e parâmetros escolhidos.
    """
    tscv = TimeSeriesSplit(n_splits=N_SPLITS, gap=horizonte)
    nomes = list(definir_modelos())
    partes = {nome: [] for nome in nomes}
    reais, escolhidos = [], []

    for dobra, (treino, teste) in enumerate(tscv.split(X), start=1):
        X_tr, X_te = X.iloc[treino], X.iloc[teste]
        y_tr, y_te = y.iloc[treino], y.iloc[teste]
        reais.append(y_te)
        for nome in nomes:
            modelo = montar_estimador(nome, horizonte, buscar)
            modelo.fit(X_tr, y_tr)
            partes[nome].append(pd.Series(modelo.predict(X_te), index=y_te.index))
            escolhidos.append({"dobra": dobra, "modelo": nome,
                               **melhores_parametros(modelo)})

    y_real = pd.concat(reais)
    previsoes = pd.DataFrame({nome: pd.concat(p) for nome, p in partes.items()})
    previsoes[BASELINE] = referencia.reindex(previsoes.index)
    previsoes.insert(0, "real", y_real)
    return tabela_metricas(previsoes), previsoes, pd.DataFrame(escolhidos)


def avaliar_teste_final(X_dev, y_dev, X_teste, y_teste, referencia, horizonte, buscar):
    """
    Teste final: ajusta cada modelo (com busca de hiperparâmetros) em TODO o
    conjunto de desenvolvimento e avalia uma única vez no teste reservado.
    As últimas `horizonte` linhas do desenvolvimento são descartadas: o alvo
    delas olha para o período do teste (mesma ideia do gap da validação).
    """
    if horizonte > 0:
        X_dev, y_dev = X_dev.iloc[:-horizonte], y_dev.iloc[:-horizonte]

    previsoes = pd.DataFrame({"real": y_teste})
    escolhidos = []
    for nome in definir_modelos():
        modelo = montar_estimador(nome, horizonte, buscar)
        modelo.fit(X_dev, y_dev)
        previsoes[nome] = modelo.predict(X_teste)
        escolhidos.append({"modelo": nome, **melhores_parametros(modelo)})
    previsoes[BASELINE] = referencia.reindex(previsoes.index)
    return tabela_metricas(previsoes), previsoes, pd.DataFrame(escolhidos)


def coeficientes_finais(X, y, horizonte, buscar):
    """Ajusta cada modelo em todo o desenvolvimento (só para interpretar coeficientes)."""
    tabela = {}
    for nome in definir_modelos():
        modelo = montar_estimador(nome, horizonte, buscar)
        modelo.fit(X, y)
        tabela[nome] = pd.Series(pipeline_ajustado(modelo)["reg"].coef_, index=X.columns)
    return pd.DataFrame(tabela)


# ------------------------------------------------- registro do experimento
def sha256_arquivo(caminho):
    """Hash SHA-256 de um arquivo (identifica exatamente os dados usados)."""
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def dobras_walk_forward(index, horizonte):
    """Descreve as dobras da validação walk-forward (mesmo TimeSeriesSplit da avaliação)."""
    tscv = TimeSeriesSplit(n_splits=N_SPLITS, gap=horizonte)
    linhas = []
    for dobra, (treino, teste) in enumerate(tscv.split(np.arange(len(index))), start=1):
        linhas.append({
            "dobra": dobra,
            "treino_inicio": index[treino[0]], "treino_fim": index[treino[-1]],
            "validacao_inicio": index[teste[0]], "validacao_fim": index[teste[-1]],
            "n_treino": len(treino), "n_validacao": len(teste),
        })
    return pd.DataFrame(linhas)


def rotular_dobras(index, dobras):
    """Número da dobra de validação de cada data (NaN se a data não é de validação)."""
    rotulos = pd.Series(np.nan, index=index)
    for d in dobras.itertuples():
        rotulos[(index >= d.validacao_inicio) & (index <= d.validacao_fim)] = d.dobra
    return rotulos.dropna().astype(int)


def descrever_experimento(info_ativos, alvo, fracao, buscar, segundos):
    """Dicionário (serializável em JSON) com a configuração e a origem dos dados."""
    grades = {nome: {k: [float(v) for v in valores] for k, valores in grade.items()}
              for nome, (_, grade) in definir_modelos().items()}
    return {
        "executado_em": datetime.now().astimezone().isoformat(timespec="seconds"),
        "tempo_execucao_s": round(segundos, 1),
        "versoes": {"python": platform.python_version(), "numpy": np.__version__,
                    "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
        "alvo": alvo,
        "coluna_alvo": ALVOS[alvo]["coluna"],
        "variaveis": ALVOS[alvo]["variaveis"],
        "horizonte": HORIZONTE,
        "fracao_teste": float(fracao),
        "busca_hiperparametros": bool(buscar),
        "n_dobras": N_SPLITS,
        "n_dobras_internas": N_SPLITS_INTERNO,
        "gap": HORIZONTE,
        "semente": SEMENTE,
        "grades": grades,
        "ativos": info_ativos,
    }


def _data(ts):
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


def _periodo(index):
    return {"inicio": _data(index[0]), "fim": _data(index[-1]), "n": int(len(index))}


# ----------------------------------------------------------------- gráficos
def salvar(fig, pasta, nome):
    import matplotlib.pyplot as plt

    pasta.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(pasta / nome, dpi=150)
    plt.close(fig)


def grafico_rmse_relativo(res, pasta, rotulo="validação walk-forward", arq="rmse_relativo"):
    """RMSE de cada modelo dividido pelo RMSE do baseline (abaixo de 1 = melhor)."""
    import matplotlib.pyplot as plt

    rel = res.pivot(index="ativo", columns="modelo", values="RMSE")
    rel = rel.div(rel[BASELINE], axis=0).drop(columns=BASELINE)
    ax = rel.plot.bar(figsize=(9, 5), color=[CORES[c] for c in rel.columns], width=0.8)
    ax.axhline(1, color="black", lw=1, ls="--", label="baseline (persistência)")
    # eixo em torno de 1 para as diferenças ficarem visíveis (não começa em zero)
    inf, sup = float(np.nanmin(rel.values)), float(np.nanmax(rel.values))
    folga = max(0.01, 0.15 * (sup - inf))
    ax.set_ylim(min(inf, 1) - folga, max(sup, 1) + folga)
    ax.set_ylabel("RMSE relativo ao baseline")
    ax.set_xlabel("")
    ax.set_title(f"RMSE relativo ao baseline ({rotulo})\n"
                 "(abaixo da linha tracejada = o modelo bate o baseline)")
    ax.legend(ncol=6, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False)
    plt.setp(ax.get_xticklabels(), rotation=0)
    salvar(ax.figure, pasta, f"{arq}_h{HORIZONTE}.png")


def grafico_heatmap_r2(res, pasta, rotulo="validação walk-forward", arq="heatmap_r2_vs_baseline"):
    """R2 fora da amostra vs. baseline, por ativo e modelo."""
    import matplotlib.pyplot as plt

    tab = (res.pivot(index="ativo", columns="modelo", values="R2_vs_baseline")
           .drop(columns=BASELINE))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    lim = max(0.01, float(np.nanmax(np.abs(tab.values))))
    im = ax.imshow(tab.values, cmap="RdYlGn", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(tab.shape[1]), tab.columns)
    ax.set_yticks(range(tab.shape[0]), tab.index)
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            ax.text(j, i, f"{tab.values[i, j]:.3f}", ha="center", va="center", fontsize=9)
    ax.set_title(f"R² vs. baseline ({rotulo})")
    fig.colorbar(im, ax=ax, label="R² vs. baseline")
    salvar(fig, pasta, f"{arq}_h{HORIZONTE}.png")


def grafico_coeficientes(simbolo, coefs, pasta):
    """Coeficientes padronizados por modelo (o Lasso zera variáveis irrelevantes)."""
    ordem = coefs.abs().max(axis=1).sort_values().index
    ax = coefs.loc[ordem].plot.barh(figsize=(9, 8), width=0.85,
                                    color=[CORES[c] for c in coefs.columns])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(f"{simbolo}: coeficientes (variáveis padronizadas)")
    ax.set_xlabel("coeficiente")
    salvar(ax.figure, pasta, f"coeficientes_{simbolo}_h{HORIZONTE}.png")


# ----------------------------------------------------------------------- execução
def rodar_alvo(alvo, simbolos, pasta, buscar, graficos):
    """Roda todas as moedas pedidas para um alvo e grava os resultados em `pasta`."""
    inicio = time.perf_counter()
    H = HORIZONTE
    pasta.mkdir(parents=True, exist_ok=True)
    pasta_graficos = pasta / "graficos"

    metricas_todas, escolhidos_todos, teste_todas = [], [], []
    prev_val_todas, prev_teste_todas, info_ativos = [], [], {}
    fracao = 0.0
    for simbolo in simbolos:
        base = ler_base(simbolo)
        dev, teste = separar_conjuntos(base)  # o teste fica de fora de tudo até o fim
        fracao = len(teste) / len(base)
        X, y, referencia = preparar_dados(dev, alvo)
        X_teste, y_teste, ref_teste = preparar_dados(teste, alvo)

        print(f"\n=== {alvo} | {simbolo} | desenvolvimento: {len(dev)} obs | "
              f"teste final: {len(teste)} obs | busca: {'sim' if buscar else 'não'} ===",
              flush=True)
        res, previsoes, escolhidos = avaliar_walk_forward(X, y, referencia, H, buscar)
        dobras = dobras_walk_forward(X.index, H)
        prev_val_todas.append(previsoes.reset_index(names="data").assign(
            ativo=simbolo, dobra=rotular_dobras(X.index, dobras).reindex(previsoes.index).values))
        print("Validação walk-forward:")
        print(res.round(5), flush=True)

        coefs = coeficientes_finais(X, y, H, buscar)
        coefs.to_csv(pasta / f"coeficientes_{simbolo}_h{H}.csv")
        zerados = int((coefs["Lasso"].abs() < 1e-12).sum())
        print(f"Lasso zerou {zerados} de {len(coefs)} variáveis")

        # o modelo "destaque" é escolhido na validação, nunca olhando o teste final
        melhor = res.drop(index=BASELINE)["RMSE"].idxmin()
        res_t, prev_t, esc_t = avaliar_teste_final(X, y, X_teste, y_teste, ref_teste, H, buscar)
        print(f"Teste final (modelo escolhido na validação: {melhor}):")
        print(res_t.round(5), flush=True)
        prev_teste_todas.append(prev_t.reset_index(names="data").assign(ativo=simbolo))
        teste_todas.append(res_t.reset_index().assign(ativo=simbolo, escolhido=melhor))
        esc_t.reindex(columns=["modelo", "alpha", "epsilon", "l1_ratio"]).assign(
            ativo=simbolo).to_csv(
            pasta / f"hiperparametros_teste_final_{simbolo}_h{H}.csv", index=False)

        arquivo = arquivo_base(simbolo)
        info_ativos[simbolo] = {
            "arquivo": f"dados/{arquivo.name}",
            "sha256": sha256_arquivo(arquivo),
            "linhas_brutas": int(len(base)),
            "primeira_data": _data(base.index[0]),
            "ultima_data": _data(base.index[-1]),
            "obs_uteis": int(len(base)),
            "n_variaveis": int(X.shape[1]),
            "desenvolvimento": _periodo(dev.index),
            "teste_final": _periodo(teste.index),
            "dobras": [{**d, **{c: _data(d[c]) for c in
                                ("treino_inicio", "treino_fim", "validacao_inicio", "validacao_fim")}}
                       for d in dobras.astype(object).to_dict("records")],
        }
        metricas_todas.append(res.reset_index().assign(ativo=simbolo))
        escolhidos_todos.append(escolhidos.assign(ativo=simbolo))
        if graficos:
            grafico_coeficientes(simbolo, coefs, pasta_graficos)

    colunas = ["ativo", "modelo", "RMSE", "MAE", "R2", "R2_vs_baseline", "Acuracia_direcional"]
    metricas_df = pd.concat(metricas_todas)[colunas]
    metricas_df.to_csv(pasta / f"metricas_h{H}.csv", index=False)
    teste_df = pd.concat(teste_todas)[colunas + ["escolhido"]]
    teste_df.to_csv(pasta / f"metricas_teste_final_h{H}.csv", index=False)
    pd.concat(escolhidos_todos).reindex(
        columns=["dobra", "modelo", "alpha", "epsilon", "l1_ratio", "ativo"]).to_csv(
        pasta / f"hiperparametros_h{H}.csv", index=False)

    modelos_prev = ["real", *definir_modelos(), BASELINE]
    pd.concat(prev_val_todas)[["data", "ativo", "dobra", *modelos_prev]].to_csv(
        pasta / f"previsoes_validacao_h{H}.csv", index=False)
    pd.concat(prev_teste_todas)[["data", "ativo", *modelos_prev]].to_csv(
        pasta / f"previsoes_teste_final_h{H}.csv", index=False)

    if graficos:
        grafico_rmse_relativo(metricas_df, pasta_graficos)
        grafico_heatmap_r2(metricas_df, pasta_graficos)
        grafico_rmse_relativo(teste_df, pasta_graficos, rotulo="teste final",
                              arq="teste_final_rmse_relativo")
        grafico_heatmap_r2(teste_df, pasta_graficos, rotulo="teste final",
                           arq="teste_final_heatmap_r2")

    segundos = time.perf_counter() - inicio
    with open(pasta / f"experimento_h{H}.json", "w", encoding="utf-8") as f:
        json.dump(descrever_experimento(info_ativos, alvo, fracao, buscar, segundos), f,
                  ensure_ascii=False, indent=2)
    print(f"\n{alvo}: concluído em {segundos:.1f} s. Tabelas em {pasta}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Motor do estudo comparativo do TCC II")
    ap.add_argument("--alvo", choices=list(ALVOS), help="roda só este alvo")
    ap.add_argument("--moeda", choices=list(ATIVOS),
                    help="roda só esta moeda (saída em resultados_parcial/)")
    ap.add_argument("--sem-busca", action="store_true",
                    help="usa hiperparâmetros fixos em vez de GridSearchCV")
    ap.add_argument("--graficos", action="store_true", help="também salva gráficos PNG")
    ap.add_argument("--saida", type=Path, help="pasta de saída")
    args = ap.parse_args()

    if args.graficos:
        import matplotlib

        matplotlib.use("Agg")  # gera arquivos PNG sem precisar de janela

    # uma rodada parcial não pode sobrescrever os resultados completos das outras moedas
    saida = args.saida or (PASTA_PARCIAL if args.moeda else PASTA_RESULTADOS)
    simbolos = [args.moeda] if args.moeda else list(ATIVOS)
    for alvo in ([args.alvo] if args.alvo else list(ALVOS)):
        rodar_alvo(alvo, simbolos, saida / alvo, not args.sem_busca, args.graficos)


if __name__ == "__main__":
    main()
