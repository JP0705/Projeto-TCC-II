"""Textos fixos do painel.

Regras: explicam conceitos e o método, sem trazer números de resultado nem conclusões.
Os números vêm sempre dos arquivos de ``resultados/``; as conclusões são escritas pelo
grupo no texto do TCC, depois de analisar os resultados.
"""
from __future__ import annotations

AVISO_ACADEMICO = ("Trabalho acadêmico. Previsões não são garantia de comportamento "
                   "futuro nem recomendação de investimento.")

TITULO_TCC = "Motor de regressão linear para criptomoedas"
SUBTITULO_TCC = "Análise comparativa de modelos regularizados e robusto"
AUTORES = ("Carlos Alberto de Queiroz Junior · João Victor D. Pimenta · "
           "Rafael Gomes Pimentel")
ORIENTACAO = "Orientador: Prof. Me. George Mendes Marra"
INSTITUICAO = ("Centro Universitário Alves Faria – UNIALFA · Bacharelado em Engenharia de "
               "Software · Goiânia/GO · 2026")

FONTE_DADOS = ("bases preparadas pelo projeto “base de dados”, a partir de históricos do "
               "Yahoo Finance, CoinMarketCap e Investing.com (Bitcoin e Ethereum), de um "
               "arquivo histórico único (Solana) e do Banco Central, SGS série 1 (dólar)")

TEXTOS: dict[str, str] = {
    "pergunta_pesquisa": (
        "Como modelos de regressão regularizados (Ridge, Lasso, Elastic Net) e robusto "
        "(Huber) se comportam, em comparação com a regressão linear múltipla e com um "
        "baseline ingênuo, na análise do retorno diário de criptomoedas?"
    ),
    "objetivo": (
        "Desenvolver um motor de regressão em Python e usá-lo para comparar e interpretar "
        "cinco modelos lineares sob o mesmo protocolo, apresentando os resultados num painel "
        "interativo. O objetivo não é construir uma máquina de prever preços."
    ),
    "preco_vs_retorno": (
        "O R² do preço costuma ser muito alto porque o preço de hoje já é quase igual ao de "
        "amanhã; isso mede a persistência da série, não a capacidade de antecipar o "
        "movimento. Por isso os dois alvos são comparados com o mesmo baseline e, nesta "
        "tabela, na mesma escala: a previsão de preço é convertida em retorno implícito, "
        "ln(preço previsto / fechamento de hoje)."
    ),
    "intro_preco": (
        "Nesta página, os modelos foram treinados para prever o preço de fechamento de "
        "amanhã. O R² sai altíssimo, mas isso engana: o preço de amanhã já é quase igual ao "
        "de hoje, e basta repetir o preço de hoje para obter um R² igualmente alto. A "
        "pergunta certa é outra: o modelo erra menos do que essa simples repetição?"
    ),
    "armadilha": (
        "Dois sinais mostram que o modelo de preço apenas copia o preço de hoje: a previsão "
        "de amanhã anda quase colada ao fechamento de hoje (correlação próxima de 1), e a "
        "maior parte do peso dos coeficientes fica nas variáveis de nível de preço do dia "
        "(abertura, máxima, mínima e fechamento). O modelo não aprendeu o movimento do "
        "mercado, só a persistência da série."
    ),
    "intro_retorno": (
        "Aqui o alvo é o retorno de amanhã: quanto o preço sobe ou desce em relação a hoje. "
        "Assim, nenhum modelo consegue parecer bom só repetindo o preço, e o baseline de "
        "persistência equivale a prever retorno zero. É a forma correta de medir se os "
        "modelos antecipam o movimento do mercado."
    ),
    "intro_comparacao": (
        "Os cinco modelos lado a lado, nas três moedas, sempre contra o mesmo baseline de "
        "persistência. Verde indica erro menor que o baseline; vinho, erro maior."
    ),
    "como_interagir": (
        "Clique na legenda para ligar ou desligar modelos, arraste a barra de baixo ou use "
        "os botões de período para aproximar, e passe o mouse para ver os valores do dia."
    ),
    "limitacoes": (
        "Limitações do desenho do estudo: apenas o horizonte de 1 dia é analisado; o teste "
        "final tem poucas centenas de observações por moeda, o que torna frágeis diferenças "
        "pequenas de RMSE; não é aplicado teste estatístico formal de superioridade "
        "preditiva (Diebold e Mariano, 1995); o período final pode corresponder a um regime "
        "de mercado diferente; as variáveis derivam de preços, volumes e da cotação do dólar."
    ),
    "previsao_constante": (
        "A linha reta não é um erro do painel: é o resultado real do modelo. Quando, com o α "
        "escolhido, todos os coeficientes são zerados, o modelo se reduz ao intercepto (a "
        "média do alvo no treino), e a previsão fica constante naquele ajuste."
    ),
    "ind_bate_baseline": (
        "Bate o baseline? “Sim” quando o R² vs. baseline é positivo, isto é, quando o modelo "
        "comete erro quadrático menor que a previsão de persistência (o preço de amanhã é "
        "igual ao de hoje, ou seja, retorno zero). Negativo indica que ele é pior."
    ),
    "ind_consistencia": (
        "Consistência validação → teste: indica se o sinal do R² vs. baseline se mantém da "
        "validação walk-forward para o teste final. O modelo destaque é escolhido só na "
        "validação, e o teste final é reservado e usado uma única vez."
    ),
    "ind_acuracia": (
        "Acurácia direcional: fração dos dias em que o modelo acerta se o preço sobe ou desce "
        "em relação a hoje; em um acaso puro, espera-se algo próximo de 50%. Para uma "
        "previsão constante, ela apenas reflete o sinal do intercepto. O baseline não prevê "
        "movimento (“—”)."
    ),
    "ind_estabilidade": (
        "Estabilidade entre dobras: RMSE de cada modelo dividido pelo RMSE do baseline em "
        "cada dobra da validação walk-forward; abaixo de 1, o modelo errou menos que o "
        "baseline naquela dobra."
    ),
    "ind_alpha_limite": (
        "α no limite da grade: indica se o α escolhido (em alguma dobra ou no ajuste final) "
        "foi o valor máximo da grade. No Ridge e no Huber, isso indica que a busca preferiu "
        "encolher os coeficientes quase a zero. No Lasso e no Elastic Net, o máximo da grade "
        "zera todos os coeficientes, isto é, o modelo preferiu não usar nenhuma variável."
    ),
    "ind_coef_zerados": (
        "Coeficientes zerados: número de variáveis com coeficiente nulo no ajuste final. "
        "Quando todas são zeradas, o modelo se reduz ao intercepto."
    ),
    "fluxo_motor": (
        "Para cada alvo e cada moeda, o motor: lê a base pronta; escolhe as variáveis "
        "adequadas ao alvo, todas com informação até o fechamento do dia t; separa o teste "
        "final pela coluna “conjunto” da base, antes de qualquer ajuste; avalia os modelos "
        "por validação walk-forward externa, com lacuna (gap) de 1 observação e busca de "
        "hiperparâmetros aninhada (GridSearchCV com TimeSeriesSplit interno); compara com o "
        "baseline de persistência; ajusta os modelos em todo o desenvolvimento e os avalia "
        "uma única vez no teste final. Variáveis e alvo são padronizados com StandardScaler, "
        "ajustado só com o treino; os coeficientes reportados são padronizados."
    ),
    "agradecimento": "Agradecemos à banca pela atenção.",
}

# Variáveis explicativas. Números aqui são definições (janelas etc.), não resultados.
VARIAVEIS = [
    {"Grupo": "Retornos", "Alvos": "Retorno e preço",
     "Variáveis": "retorno_log, retorno_lag1, retorno_lag2, retorno_lag3, retorno_lag7",
     "Definição": "log-retorno do dia t e de 1, 2, 3 e 7 dias antes"},
    {"Grupo": "Tendência", "Alvos": "Retorno e preço", "Variáveis": "razao_mm7, razao_mm30",
     "Definição": "fechamento / média móvel de 7 e 30 dias"},
    {"Grupo": "Volatilidade", "Alvos": "Retorno e preço",
     "Variáveis": "volatilidade_7d, volatilidade_30d, amplitude_dia",
     "Definição": "desvio-padrão dos retornos em 7 e 30 dias; (máxima − mínima) / fechamento"},
    {"Grupo": "Volume", "Alvos": "Retorno e preço", "Variáveis": "var_volume, razao_volume_mm7",
     "Definição": "variação do log do volume; volume / média móvel de 7 dias"},
    {"Grupo": "Dólar", "Alvos": "Retorno e preço", "Variáveis": "retorno_dolar, dolar_repetido",
     "Definição": "log-retorno do dólar; indica cotação repetida do último dia com dado"},
    {"Grupo": "Calendário", "Alvos": "Retorno e preço", "Variáveis": "fim_de_semana",
     "Definição": "1 em sábados e domingos"},
    {"Grupo": "Níveis", "Alvos": "Só preço",
     "Variáveis": "abertura, maxima, minima, fechamento, volume_usd, dolar_brl",
     "Definição": "valores do dia t em USD (dólar em R$); fora do alvo retorno por não "
                  "serem estacionários"},
]

# y = valor real; ŷ = previsto; b = previsão do baseline de persistência.
METRICAS_DEF = [
    {"Métrica": "RMSE", "Definição": "raiz do erro quadrático médio: √média((y − ŷ)²)",
     "Leitura": "menor é melhor; mesma unidade do alvo"},
    {"Métrica": "MSE", "Definição": "erro quadrático médio: média((y − ŷ)²) = RMSE²",
     "Leitura": "menor é melhor; exibido pelo painel a partir do RMSE salvo"},
    {"Métrica": "MAE", "Definição": "erro absoluto médio: média(|y − ŷ|)",
     "Leitura": "menor é melhor; menos sensível a dias extremos"},
    {"Métrica": "R²", "Definição": "1 − Σ(y − ŷ)² / Σ(y − ȳ)², com ȳ = média do conjunto avaliado",
     "Leitura": "no retorno costuma ser baixo e pode ser negativo; no preço é inflado pela "
                "persistência"},
    {"Métrica": "R² vs. baseline", "Definição": "1 − Σ(y − ŷ)² / Σ(y − b)²",
     "Leitura": "positivo = erro menor que o baseline de persistência"},
    {"Métrica": "Acurácia direcional",
     "Definição": "fração dos dias com sinal(ŷ − b) = sinal(y − b)",
     "Leitura": "acaso puro ≈ 50%; não se aplica ao baseline"},
]


def texto(chave: str) -> str:
    return TEXTOS[chave]
