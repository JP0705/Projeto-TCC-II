# Especificação — Dashboard demonstrativo do TCC (regressão linear em criptomoedas)

Data: 03/11/2026 · Autores do TCC: Carlos Alberto de Queiroz Junior, João Victor D. Pimenta, Rafael Gomes Pimentel

## 1. Objetivo

Construir um dashboard web interativo, executado localmente no Windows, para apresentar à banca os
experimentos já realizados pelo motor de regressão do TCC. O foco é **demonstrar e explicar** o
desempenho de cada modelo e **o quanto se pode confiar em cada um**, sempre com números reais
produzidos pelo motor. O dashboard **não treina modelos**: apenas lê resultados salvos em disco.

**Critério de sucesso:** todo número exibido vem de um arquivo gerado pelo motor; o que não foi
produzido aparece explicitamente como "resultado ainda não produzido"; a apresentação funciona sem
internet; o grupo abre o dashboard com dois cliques.

## 2. Fontes e decisões de escopo

| Tema | Decisão | Origem |
|---|---|---|
| Referência principal | Documento do TCC (`TCC_Motor_de_regressao_linear.docx`) | grupo |
| Motor | `cripto_regressao.py` (versão 2) do grupo, com alterações mínimas | grupo |
| Ativos | BTC, ETH, BNB, SOL, XRP (DOGE fora: não consta no TCC nem nos dados) | TCC §1.5, §3.2 |
| Modelos | OLS, Ridge, Lasso, Huber + baseline "retorno zero" | script v2; decisão do grupo |
| Elastic Net | **Fora desta versão.** O grupo ajustará o texto do TCC depois. | decisão do grupo |
| Alvo | log-retorno de 1 dia, yₜ = ln(Pₜ₊₁/Pₜ) | TCC §3.4.2 |
| Métricas | RMSE, MAE, R², R² vs. baseline zero, acurácia direcional + MSE (= RMSE², exibido no painel) | TCC §3.6; descrição do projeto |
| Dados | `dados/{ATIVO}.csv`, Yahoo Finance, 01/01/2021 a 10/10/2026, 2.109 linhas por ativo, sem nulos | TCC §3.2; arquivos do grupo |
| Preço implícito (P̂ = P·e^ŷ) | Não incluir | decisão do grupo |
| Ajuste dentro da amostra ("treino") | Não incluir; o gráfico mostra faixas de treino inicial, validação e teste | metodologia do TCC |
| Filtros de período | Apenas aproximam o gráfico; as métricas exibidas são sempre as oficiais | decisão do grupo |

**Verificação de reprodutibilidade já feita (03/11/2026):** o motor do grupo, rodado sobre `dados/`
com scikit-learn 1.9.1, pandas 3.0.5 e NumPy 2.5.3, reproduziu os CSVs enviados pelo grupo com
diferença máxima de 1,2·10⁻⁸ (métricas de validação e de teste final, hiperparâmetros por dobra,
coeficientes de BTC e ETH). Cortes: 1.751 observações de desenvolvimento (19/02/2021 a 05/12/2025) e
308 de teste final (06/12/2025 a 09/10/2026). Tempo de execução: cerca de 30 s.

## 3. Arquitetura

```
tcc-dashboard/
├── cripto_regressao.py     motor do grupo (alterações mínimas, seção 4)
├── dados/                  BTC.csv, ETH.csv, BNB.csv, SOL.csv, XRP.csv (congelados)
├── referencia/             os 13 CSVs originais do grupo (para o teste de reprodução)
├── resultados/             gerado pelo motor (CSVs versionados; gráficos PNG não)
├── resultados.py           carregamento e validação dos resultados para o painel
├── graficos.py             funções que montam figuras Plotly (sem Streamlit)
├── textos.py               textos explicativos fixos, extraídos do TCC, com a seção de origem
├── app.py                  interface Streamlit (navegação entre páginas)
├── tests/                  pytest
├── requirements.txt
├── iniciar_dashboard.bat   inicialização no Windows
├── README.md
└── .gitignore
```

**Fluxo:** `python cripto_regressao.py` (uma vez, cerca de 30 s) → `resultados/*.csv` e
`experimento_h1.json` → `streamlit run app.py` lê `resultados/` (e, só para o gráfico de preços
da página 5.5, os CSVs de `dados/`). O painel nunca importa o scikit-learn nem chama o motor.

**Responsabilidades:**
- `resultados.py`: localiza os arquivos, valida colunas e tipos, devolve DataFrames prontos (com
  MSE = RMSE²) e uma lista de pendências ("arquivo X ausente"). Não depende de Streamlit.
- `graficos.py`: recebe DataFrames e devolve `plotly.graph_objects.Figure`. Não lê arquivos.
- `textos.py`: frases curtas que citam as conclusões do próprio TCC (ex.: §3.8.4), sem criar
  conclusões novas.
- `app.py`: layout, filtros, cache (`st.cache_data`) e botões de download. Sem cálculo científico.

## 4. Alterações no motor (`cripto_regressao.py`)

Mudanças pequenas e verificáveis, **sem mexer em variáveis, modelos, grades, divisão ou métricas**:

1. `FIM = "2026-10-10"` (reprodutibilidade, conforme o próprio README do grupo).
2. Salvar as previsões que hoje são calculadas e descartadas:
   - `resultados/previsoes_validacao_h1.csv`: `data, ativo, dobra, real, OLS, Ridge, Lasso, Huber, Baseline (zero)`.
   - `resultados/previsoes_teste_final_h1.csv`: `data, ativo, real, OLS, Ridge, Lasso, Huber, Baseline (zero)`.
   O número da dobra é registrado à parte, sem entrar no cálculo das métricas.
3. Salvar `resultados/experimento_h1.json`: data e hora da execução; versões de Python, NumPy,
   pandas e scikit-learn; ativos e tickers; período e SHA-256 de cada arquivo de `dados/`;
   horizonte, fração de teste, número de dobras externas e internas, gap; grades de
   hiperparâmetros; limites de datas por dobra (início e fim do treino e da validação) e do teste final.
4. Manter a geração de PNG e a coleta por yfinance como estão (o yfinance só é importado se faltar
   um CSV em `dados/`).

O `.gitignore` do grupo ignora `resultados/`. Passaremos a versionar os CSVs e o JSON de
`resultados/` (ignorando só `resultados/graficos/`), para que a apresentação não dependa de rodar o motor.

## 5. Páginas do dashboard

Barra lateral comum: escolha da página e aviso permanente: "Trabalho acadêmico. Previsões não são
garantia de comportamento futuro nem recomendação de investimento."

### 5.1 Visão geral
- Questão de pesquisa, objetivo e escopo (ativos, modelos, período, cortes), lidos do JSON.
- Tabela-resumo por ativo: modelo destaque (coluna `escolhido`), R² vs. baseline na validação e no
  teste final.
- Principais achados, citando o TCC (§3.8 e Considerações finais), com indicação da seção.

### 5.2 Real × previsto
- Controles: ativo; modelos (seleção múltipla, padrão = modelo destaque); conjunto (validação
  walk-forward, teste final ou ambos).
- **Filtro de período:** atalhos (teste final completo, validação completa, últimos 30, 90 e
  250 dias, série completa) e intervalo de datas personalizado, limitado às datas com previsões.
  O filtro só altera o zoom do gráfico.
- **Data específica:** escolha de um dia com previsão; tabela com o log-retorno real e a previsão
  de cada modelo, o conjunto (validação/dobra ou teste final) e o sinal (acertou a direção ou não).
- Gráfico de linhas: real (cinza) × previsto (cor do modelo), com faixas sombreadas e rotuladas
  "Treino inicial (sem previsões)", "Validação walk-forward (dobras 1 a 5)" e "Teste final (usado
  uma única vez)".
- Dispersão previsto × real com a diagonal de referência.
- Cartões com as métricas **oficiais** do conjunto escolhido (RMSE, MSE, MAE, R², R² vs. baseline,
  acurácia direcional), com o rótulo "período completo".
- Nota automática quando a previsão é constante (Lasso com todos os coeficientes nulos): explica que
  a linha reta é o resultado real do modelo e o que ela significa (TCC §3.8.2).

### 5.3 Comparação de modelos e confiabilidade
- Alternância validação / teste final.
- Mapa de calor do R² vs. baseline (ativo × modelo) e barras de RMSE relativo ao baseline
  (linha tracejada em 1).
- Tabela completa de métricas, com download.
- **Quanto dá para confiar em cada modelo**, com indicadores calculados dos arquivos salvos:
  - bate o baseline? (R² vs. zero > 0) na validação e no teste final, por ativo;
  - consistência validação → teste (o sinal do R² vs. baseline se mantém?);
  - acurácia direcional comparada com 50%;
  - estabilidade entre dobras: RMSE relativo ao baseline em cada dobra, calculado das previsões
    salvas (rotulado "derivado das previsões salvas; não consta no TCC");
  - hiperparâmetro escolhido no limite da grade (Ridge α = 1.000, Lasso α = 0,01);
  - número de coeficientes zerados (Lasso).
  Cada indicador traz uma frase explicativa de `textos.py`, sem veredito inventado.

### 5.4 Coeficientes e hiperparâmetros
- Barras de coeficientes padronizados por ativo, com seleção de modelos.
- α escolhido em cada dobra externa (Ridge, Lasso, Huber) e ε do Huber.
- Hiperparâmetros do ajuste final por ativo. Tudo com download.

### 5.5 Metodologia e dados
- Fluxo do motor (TCC §3.1), tabela de variáveis (§3.4.1), linha do tempo da divisão
  (dobras e teste final, a partir do JSON), grades (§3.5), definições das métricas (§2.5, §3.6).
- Origem dos dados: fonte, tickers, período, número de linhas, SHA-256 e data de coleta.
- Gráfico do preço de fechamento de cada ativo (a partir de `dados/`).
- Configuração completa do experimento (JSON) para consulta e download.

**Visual:** tema claro, tipografia limpa, layout largo e responsivo (colunas que se empilham em
telas estreitas). Cores dos modelos iguais às das figuras do TCC: OLS `#7f7f7f`, Ridge `#1f77b4`,
Lasso `#d62728`, Huber `#2ca02c`, baseline `#000000`, real `#999999`. Rótulos e números em
português (vírgula decimal nas tabelas exibidas; CSV exportado no formato original).

## 6. Tratamento de erros

- Arquivo de resultado ausente ou com colunas inesperadas → a seção afetada mostra "Resultado ainda
  não produzido: execute `python cripto_regressao.py`" e as demais seguem funcionando.
- Ativo ou modelo sem linhas no arquivo → aviso na seção, sem gráfico vazio enganoso.
- Datas fora do intervalo com previsões → o seletor não as oferece.
- `iniciar_dashboard.bat`: confere `py`/`python` e a versão (≥ 3.10); cria `.venv` e instala as
  dependências só na primeira vez; roda o motor apenas se `resultados/metricas_h1.csv` não existir;
  abre `http://localhost:8501`. Mensagens de erro em português, com a próxima ação.

## 7. Testes (pytest)

1. **Reprodução:** os CSVs gerados em `resultados/` batem com `referencia/` (tolerância 1·10⁻⁶).
2. **Divisão temporal:** dobras e teste final em ordem cronológica, sem sobreposição, gap = 1,
   teste final = 308 linhas por ativo, últimas H linhas do desenvolvimento descartadas no ajuste final.
3. **Sem vazamento:** alterar preços após o dia t não muda nenhuma variável do dia t.
4. **Métricas:** RMSE, MAE, R², R² vs. zero e acurácia conferidos com contas manuais em um exemplo
   pequeno; as métricas recalculadas a partir dos CSVs de previsões batem com `metricas_*.csv`.
5. **Carregamento:** `resultados.py` com arquivos completos, ausentes e corrompidos.
6. **Gráficos:** cada função de `graficos.py` devolve uma figura com as séries e rótulos esperados.
7. **Fumaça da interface:** `streamlit.testing.v1.AppTest` abre cada página sem exceção.

Nenhuma funcionalidade é dada como concluída antes de seus testes passarem.

## 8. Riscos e mitigação

- **Python 3.14 no Windows:** é recente; alguma dependência pode não ter instalador pronto. O
  `.bat` detecta falha na instalação e orienta usar Python 3.12 (`py -3.12`), que pode ser instalado
  ao lado do 3.14.
- **Ambiente de desenvolvimento sem acesso ao PyPI:** nesta sessão, Streamlit e Plotly não estão
  instalados e não podem ser baixados. Motor, `resultados.py` e testes 1 a 5 rodam aqui. Os testes 6
  e 7 e a conferência visual precisam rodar no computador do grupo (ou por esta sessão, se uma pasta
  do computador for conectada pelo app desktop do Claude). O README terá um roteiro curto de verificação.
- **Versões das bibliotecas:** o grupo pode ter versões diferentes das usadas aqui; o teste de
  reprodução acusa qualquer diferença numérica relevante.
- **Linha reta do Lasso:** pode parecer um erro para a banca; o painel a explica explicitamente.

## 9. Fora do escopo

Elastic Net, horizonte de 7 dias, teste de Diebold-Mariano, variáveis externas, preço implícito,
treinamento pelo painel, banco de dados, autenticação, hospedagem online.

## 10. Etapas de implementação (detalhadas no plano)

1. Estrutura do repositório, dados e referência; alterações do motor; testes 1 a 4.
2. `resultados.py` e teste 5.
3. `graficos.py` e teste 6.
4. `app.py` (páginas 5.1 a 5.5) e teste 7.
5. `iniciar_dashboard.bat`, `requirements.txt`, README com instruções para Windows.
