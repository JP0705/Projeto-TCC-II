# Dashboard demonstrativo do TCC — Plano de implementação

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Dashboard Streamlit local que apresenta, sem treinar nada, os resultados reais do motor de regressão do TCC (5 ativos, OLS/Ridge/Lasso/Huber + baseline), com real × previsto, comparação, confiabilidade e metodologia.

**Architecture:** O `cripto_regressao.py` do grupo continua sendo o motor; só ganha a gravação das previsões diárias e de um JSON de configuração. O painel lê `resultados/` por `resultados.py` (carga, validação e tabelas derivadas, sem Streamlit), monta figuras em `graficos.py` (Plotly, sem I/O) e exibe tudo em `app.py`.

**Tech Stack:** Python ≥ 3.10 (alvo: 3.14 no Windows), pandas, NumPy, scikit-learn (só no motor), matplotlib (só no motor), Streamlit, Plotly, pytest.

**Spec:** `docs/superpowers/specs/2026-11-03-dashboard-tcc-design.md`

## Global Constraints

- Motor: variáveis, modelos, grades, divisão e métricas **não mudam**. CSVs gerados batem com `referencia/` com tolerância `1e-6`.
- Ativos `["BTC", "ETH", "BNB", "SOL", "XRP"]`; modelos `["OLS", "Ridge", "Lasso", "Huber"]`; baseline `"Baseline (zero)"`; horizonte 1. Sem Elastic Net, sem preço implícito, sem ajuste dentro da amostra.
- `FIM = "2026-10-10"`; dados lidos de `dados/`; yfinance só é importado se faltar um CSV (não entra no `requirements.txt`).
- O painel nunca importa scikit-learn nem chama o motor. Todo número vem de `resultados/` (ou de `dados/`, só no gráfico de preços).
- MSE exibido = RMSE².
- Interface em português. Aviso fixo na barra lateral: `Trabalho acadêmico. Previsões não são garantia de comportamento futuro nem recomendação de investimento.`
- Arquivo ausente: `Resultado ainda não produzido: execute \`python cripto_regressao.py\``.
- Filtros de período só alteram o zoom; cartões de métricas usam as métricas oficiais com o rótulo `período completo`.
- Indicadores derivados das previsões levam o rótulo `derivado das previsões salvas; não consta no TCC`.
- Faixas do gráfico: `Treino inicial (sem previsões)`, `Validação walk-forward (dobras 1 a 5)`, `Teste final (usado uma única vez)`.
- Cores: OLS `#7f7f7f`, Ridge `#1f77b4`, Lasso `#d62728`, Huber `#2ca02c`, baseline `#000000`, real `#999999`.
- Caminhos sempre relativos a `Path(__file__).parent`; CSVs em UTF-8.
- **Ambiente desta sessão:** Streamlit e Plotly não estão instalados e o PyPI está inacessível. Os testes que dependem deles usam `pytest.importorskip` e são executados no computador do grupo (Tarefa 6). Nenhuma tarefa com interface é dada como concluída só por testes pulados.

## Review Focus

1. **Previsão constante (Lasso com coeficientes nulos):** a dispersão e os cartões funcionam e a nota explicativa aparece, sem divisão por zero → teste em Tarefa 3 (`previsao_constante`) e Tarefa 4 (`fig_dispersao` com previsão constante).
2. **Data sem previsão (treino inicial) na consulta por dia:** devolve tabela vazia, nunca erro → teste em Tarefa 3 (`previsoes_do_dia`).
3. **`resultados/` vazia ou parcial:** todas as páginas abrem com a mensagem de pendência → teste em Tarefa 3 (`carregar_resultados` em pasta vazia) e Tarefa 5 (AppTest com `TCC_RESULTADOS` vazio).
4. **Painel aberto a partir de outra pasta (atalho do Windows):** encontra `resultados/` mesmo assim → teste em Tarefa 3 (`monkeypatch.chdir`).
5. **Intervalo personalizado incompleto ou invertido, e "Últimos N dias" maior que o disponível:** o intervalo é corrigido e limitado às datas existentes → teste em Tarefa 3 (`normalizar_intervalo`, `intervalo_atalho`).

---

### Task 1: Repositório, dados, referência e motor original

**Files:**
- Create: `cripto_regressao.py` (cópia literal de `CRIPTO/cripto_regressao.py` do projeto)
- Create: `dados/{BTC,ETH,BNB,SOL,XRP}.csv` (de `Dados/` do projeto)
- Create: `referencia/*.csv` (os 13 CSVs de `Resultados/` do projeto; sem as imagens)
- Create: `.gitignore`, `requirements.txt`, `pyproject.toml`, `tests/conftest.py`, `tests/test_reproducao.py`

**Interfaces:**
- Produces: fixture de sessão `resultados_motor -> pathlib.Path` (pasta `resultados/` gerada numa cópia temporária do motor + `dados/`, via `subprocess.run([sys.executable, "cripto_regressao.py"], cwd=tmp, timeout=900, check=True)`); constante `RAIZ = Path(__file__).parents[1]` em `conftest.py`.

- [ ] **Step 1:** Baixar os arquivos com a ferramenta Projects (`project_read`) e gravá-los nos caminhos acima. O `cripto_regressao.py` é copiado byte a byte, sem alterações.
- [ ] **Step 2:** `.gitignore`: `__pycache__/`, `*.pyc`, `.venv/`, `resultados/graficos/`, `.pytest_cache/`. `requirements.txt`: `numpy>=1.26`, `pandas>=2.1`, `scikit-learn>=1.4`, `matplotlib>=3.8`, `streamlit>=1.40`, `plotly>=5.24`, `pytest>=8`, com um comentário dizendo que o yfinance só é necessário se faltar algum CSV em `dados/`. `pyproject.toml` com `[tool.pytest.ini_options] pythonpath = ["."]` e `testpaths = ["tests"]`.
- [ ] **Step 3:** Escrever `tests/test_reproducao.py::test_csvs_batem_com_referencia`: para cada um dos 13 nomes de `referencia/`, ler os dois CSVs; mesmo formato, colunas de texto iguais, `np.allclose(ref, ger, atol=1e-6, equal_nan=True)` nas numéricas.
- [ ] **Step 4:** Rodar `pytest tests/test_reproducao.py -v`. Esperado: PASS (o motor original já reproduz; isso fixa a linha de base antes de alterar o motor).
- [ ] **Step 5:** Commit `chore: motor original, dados e referência do grupo`.

### Task 2: Motor grava previsões e configuração

**Files:**
- Modify: `cripto_regressao.py` (constante `FIM`, funções novas e trechos de `main`)
- Test: `tests/test_motor.py`

**Interfaces:**
- Consumes: fixture `resultados_motor` (Tarefa 1).
- Produces:
  - `sha256_arquivo(caminho: Path) -> str`
  - `dobras_walk_forward(index: pd.DatetimeIndex, horizonte: int) -> pd.DataFrame` com as colunas `dobra, treino_inicio, treino_fim, validacao_inicio, validacao_fim, n_treino, n_validacao` (mesmo `TimeSeriesSplit(n_splits=N_SPLITS, gap=horizonte)` da validação)
  - `rotular_dobras(index: pd.DatetimeIndex, dobras: pd.DataFrame) -> pd.Series` (número da dobra por data de validação)
  - `descrever_experimento(info_ativos: dict, horizonte: int, fracao: float, buscar: bool) -> dict`
  - Arquivo `resultados/previsoes_validacao_h1.csv`, colunas `data, ativo, dobra, real, OLS, Ridge, Lasso, Huber, Baseline (zero)`
  - Arquivo `resultados/previsoes_teste_final_h1.csv`, colunas `data, ativo, real, OLS, Ridge, Lasso, Huber, Baseline (zero)`
  - Arquivo `resultados/experimento_h1.json`, com as chaves `executado_em, versoes{python,numpy,pandas,scikit-learn}, horizonte, fracao_teste, n_dobras, n_dobras_internas, gap, semente, inicio_coleta, fim_coleta, grades{OLS,Ridge,Lasso,Huber}` (listas de valores) e `ativos{SIMBOLO:{ticker, arquivo, sha256, linhas_brutas, primeira_data, ultima_data, obs_uteis, n_variaveis, desenvolvimento{inicio,fim,n}, teste_final{inicio,fim,n}, dobras[...]}}`. Datas no formato `YYYY-MM-DD`.

- [ ] **Step 1: Escrever os testes que falham** em `tests/test_motor.py`:
  - `test_metricas_conta_manual`: `y=[0.01,-0.02,0.03]`, `pred=[0.0,-0.01,0.01]` → RMSE `0.0141421`, MAE `0.0133333`, R2 `0.5263158`, R2_vs_zero `0.5714286`, acurácia `2/3` (`pytest.approx(rel=1e-6)`).
  - `test_sem_vazamento`: com `dados/BTC.csv`, t = 300ª data; multiplicar `close/high/low/volume` após t por 1,5 e o `retorno_btc` após t por −1; `criar_variaveis(...).loc[:t]` idêntico (`pd.testing.assert_frame_equal`).
  - `test_ajuste_final_descarta_ultimas_h`: `monkeypatch` de `montar_estimador` por um estimador falso que registra `len(X)` no `fit` e prevê zeros; `avaliar_teste_final` com 10 linhas de dev e H = 1 → registra 9.
  - `test_arquivos_novos_existem` e `test_colunas_previsoes`: os 3 arquivos novos existem com as colunas exatas acima.
  - `test_divisao_temporal` (pelo JSON): para cada ativo, `teste_final.n == 308`; `desenvolvimento.n == 1751`; `desenvolvimento.fim == "2025-12-05"`; `teste_final.inicio == "2025-12-06"`; `teste_final.fim == "2026-10-09"`; 5 dobras com `validacao_inicio − treino_fim == 2 dias` (gap = 1); dobras de validação contíguas e crescentes; soma de `n_validacao == 1455`.
  - `test_previsoes_reproduzem_metricas`: recalcular `metricas(real, previsto)` por ativo e modelo a partir dos dois CSVs de previsões → igual a `metricas_h1.csv` e `metricas_teste_final_h1.csv` com `atol=1e-12`.
  - `test_json_registra_origem`: `sha256` de cada ativo igual a `sha256_arquivo(RAIZ/"dados"/f"{s}.csv")`; `fim_coleta == "2026-10-10"`; `grades["Ridge"]["alpha"][-1] == 1000.0`; `grades["Lasso"]["alpha"][-1] == 0.01`.
- [ ] **Step 2:** Rodar `pytest tests/test_motor.py -v`. Esperado: FAIL nos testes de arquivos/JSON/divisão (os de métricas, vazamento e ajuste final já passam contra o código original).
- [ ] **Step 3: Implementar** as funções acima. Em `main`, acumular por ativo `previsoes.reset_index(names="data").assign(ativo=…, dobra=rotular_dobras(...).values)` e `prev_t.reset_index(names="data").assign(ativo=…)`; gravar os CSVs reordenando as colunas como acima; gravar o JSON com `json.dump(..., ensure_ascii=False, indent=2)`. Não alterar `avaliar_walk_forward`, `avaliar_teste_final`, `metricas`, `criar_variaveis` nem `definir_modelos`. Grades no JSON derivadas de `definir_modelos()` (sem o prefixo `reg__`, convertidas para `float`).
- [ ] **Step 4:** Rodar `pytest -v`. Esperado: tudo PASS, incluindo `test_reproducao`.
- [ ] **Step 5:** Commit `feat(motor): grava previsões diárias e configuração do experimento`.

### Task 3: `resultados.py` — carga, validação e tabelas derivadas

**Files:**
- Create: `resultados.py`
- Test: `tests/test_resultados.py`

**Interfaces:**
- Consumes: formatos de arquivo da Tarefa 2 e de `referencia/`.
- Produces:
  - Constantes `ATIVOS`, `MODELOS`, `BASELINE`, `MSG_PENDENTE = "Resultado ainda não produzido: execute \`python cripto_regressao.py\`"`
  - `pasta_resultados_padrao() -> Path`: `$TCC_RESULTADOS` ou `Path(__file__).parent / "resultados"`
  - `@dataclass Resultados`: `metricas_validacao`, `metricas_teste` (com a coluna `MSE`), `previsoes_validacao`, `previsoes_teste` (coluna `data` como datetime), `hiperparametros`, `hiperparametros_teste` (concatenação por ativo), todos `pd.DataFrame | None`; `coeficientes: dict[str, pd.DataFrame]`; `experimento: dict | None`; `pendencias: list[str]` (cada item `"<arquivo>: <motivo>"`)
  - `carregar_resultados(pasta: Path | None = None) -> Resultados` (motivos: `ausente` ou `colunas inesperadas`; nunca lança exceção por arquivo ruim)
  - `carregar_precos(pasta_dados: Path | None = None) -> dict[str, pd.DataFrame]`
  - `previsoes_ativo(res, ativo: str, conjunto: Literal["validacao","teste","ambos"]) -> pd.DataFrame` com as colunas `data, conjunto ("Validação walk-forward"|"Teste final"), dobra (NA no teste), real, <modelos>, Baseline (zero)`
  - `previsoes_do_dia(res, ativo: str, data: date) -> pd.DataFrame` com as colunas `modelo, real, previsto, conjunto, dobra, acertou_direcao` (vazia se não houver previsão; baseline com `acertou_direcao` NA)
  - `previsao_constante(prev: pd.DataFrame, modelo: str) -> bool` (`nunique` com tolerância `1e-15`)
  - `faixas_periodos(experimento: dict, ativo: str) -> list[dict]` com as chaves `inicio, fim, rotulo`, nos 3 rótulos exatos das Global Constraints (treino inicial = `primeira data útil` até `treino_fim` da dobra 1)
  - `ATALHOS = ["Teste final completo", "Validação completa", "Últimos 30 dias", "Últimos 90 dias", "Últimos 250 dias", "Série completa", "Intervalo personalizado"]`
  - `intervalo_atalho(atalho: str, prev: pd.DataFrame) -> tuple[date, date]` ("Últimos N dias" conta a partir da última data de `prev`, limitado à primeira data)
  - `normalizar_intervalo(valor, minimo: date, maximo: date) -> tuple[date, date]` (aceita tupla de 0, 1 ou 2 datas; ordena; limita a `[minimo, maximo]`)
  - `rmse_relativo_por_dobra(prev_val: pd.DataFrame) -> pd.DataFrame` com as colunas `ativo, dobra, modelo, rmse_relativo` (RMSE do modelo / RMSE do baseline na dobra)
  - `indicadores_confianca(res) -> pd.DataFrame` com as colunas `ativo, modelo, r2_zero_validacao, r2_zero_teste, bate_baseline_validacao, bate_baseline_teste, consistente, acuracia_validacao, acuracia_teste, alpha_no_limite, coef_zerados`. `consistente` = mesmo sinal de R² vs. zero nos dois conjuntos; `alpha_no_limite` = algum α escolhido (por dobra ou no ajuste final) igual ao máximo da grade do JSON (NA para OLS/Huber ou sem JSON); `coef_zerados` = número de coeficientes com |coef| < 1e-12.
  - `fmt_br(x: float, casas: int = 4, pct: bool = False) -> str` (vírgula decimal; `pct` multiplica por 100 e acrescenta `%`; NaN → `"—"`)

- [ ] **Step 1: Escrever os testes que falham** (fixture `pasta_completa` = `resultados_motor`; `pasta_vazia` = `tmp_path`):
  - `test_carrega_completo`: sem pendências; `MSE == RMSE**2`; 25 linhas em cada tabela de métricas; 5 ativos em `coeficientes`.
  - `test_pasta_vazia_lista_pendencias`: todos os campos `None`/vazios, `pendencias` não vazia, nenhuma exceção.
  - `test_arquivo_corrompido`: `metricas_h1.csv` com uma coluna a menos → `metricas_validacao is None` e pendência com `colunas inesperadas`.
  - `test_independe_da_pasta_atual`: `monkeypatch.chdir(tmp_path)` e `TCC_RESULTADOS` apontando para `pasta_completa` → carrega.
  - `test_previsoes_do_dia_sem_previsao`: data `2021-03-01` (treino inicial) → DataFrame vazio com as colunas esperadas.
  - `test_previsoes_do_dia_teste`: `2026-01-15`, BTC → 5 linhas, `conjunto == "Teste final"`, `real` igual em todas.
  - `test_lasso_constante`: `previsao_constante(previsoes_ativo(res,"BTC","teste"), "Lasso")` é `True`; para `"OLS"` é `False`.
  - `test_faixas`: 3 faixas, nos rótulos exatos e contíguas; a última termina em `2026-10-09`.
  - `test_intervalo_atalho`: "Últimos 30 dias" no teste do BTC → `(2026-09-10, 2026-10-09)`; "Últimos 250 dias" num `prev` de 100 dias → começa na primeira data.
  - `test_normalizar_intervalo`: `()` → `(min,max)`; `(d,)` → `(d,max)`; datas invertidas → ordenadas; fora da faixa → limitadas.
  - `test_indicadores_confianca`: BTC/Lasso tem `alpha_no_limite` verdadeiro e `coef_zerados == 20`; BNB/Lasso tem `bate_baseline_validacao` verdadeiro (R² vs. zero ≈ +0,0008 em `referencia/metricas_h1.csv`); OLS tem `alpha_no_limite` NA.
  - `test_rmse_relativo_por_dobra`: 5 ativos × 5 dobras × 4 modelos = 100 linhas, todas positivas.
  - `test_fmt_br`: `fmt_br(0.027194, 5) == "0,02719"`; `fmt_br(-0.0557, pct=True, casas=2) == "-5,57%"`; NaN → `"—"`.
- [ ] **Step 2:** Rodar `pytest tests/test_resultados.py -v`. Esperado: FAIL (`ModuleNotFoundError: resultados`).
- [ ] **Step 3:** Implementar `resultados.py` com as assinaturas acima, usando só pandas, NumPy, `json` e `pathlib`.
- [ ] **Step 4:** Rodar `pytest -v`. Esperado: tudo PASS.
- [ ] **Step 5:** Commit `feat: carga e validação dos resultados para o painel`.

### Task 4: `graficos.py` — figuras Plotly

**Files:**
- Create: `graficos.py`
- Test: `tests/test_graficos.py` (começa com `pytest.importorskip("plotly")`)

**Interfaces:**
- Consumes: DataFrames da Tarefa 3 (`previsoes_ativo`, `faixas_periodos`, métricas, `rmse_relativo_por_dobra`, coeficientes, hiperparâmetros, `carregar_precos`).
- Produces (todas devolvem `plotly.graph_objects.Figure`; tema `plotly_white`, legenda horizontal embaixo, rótulos em português):
  - `CORES: dict[str, str]` (Global Constraints, com a chave `"real"`)
  - `fig_real_previsto(prev, modelos: list[str], faixas: list[dict], zoom: tuple[date, date] | None, titulo: str)`: linha `real` + uma linha por modelo + `add_vrect` para cada faixa com `annotation_text=rotulo` + `xaxis.range=zoom`
  - `fig_dispersao(prev, modelo: str)`: pontos previsto × real + diagonal tracejada; limites simétricos pelo percentil 99 de |real|
  - `fig_heatmap_r2(metricas: pd.DataFrame, titulo: str)`: ativo × modelo (sem baseline), escala `RdYlGn` simétrica em 0, texto em %
  - `fig_rmse_relativo(metricas, titulo)`: barras agrupadas por ativo, linha tracejada em 1 com o texto `baseline (retorno zero)`
  - `fig_rmse_por_dobra(tabela: pd.DataFrame, ativo: str)`: linhas por modelo, eixo x = dobra
  - `fig_coeficientes(coefs: pd.DataFrame, modelos: list[str], ativo: str)`: barras horizontais agrupadas, variáveis ordenadas pelo maior |coef|
  - `fig_alpha_por_dobra(hiper: pd.DataFrame, modelo: str)`: linhas por ativo, eixo y em escala log
  - `fig_precos(precos: dict[str, pd.DataFrame], ativo: str)`: fechamento em USD
  - `fig_linha_do_tempo(experimento: dict, ativo: str)`: barras horizontais (estilo Gantt) por dobra (treino/validação) e pelo teste final

- [ ] **Step 1: Escrever os testes que falham:** um teste por função, sobre `resultados_motor` + `carregar_resultados`. Asserções: número e nomes dos traços (ex.: `fig_real_previsto` com `["Lasso","OLS"]` → nomes `{"real","Lasso","OLS"}`; 3 `layout.shapes` e anotações com os 3 rótulos exatos; `xaxis.range` igual ao `zoom`); cor de cada traço igual a `CORES[modelo]`; `fig_dispersao` com o Lasso do BTC (constante) gera a figura sem exceção e com valores finitos nos limites dos eixos; `fig_heatmap_r2` com matriz 5×4; `fig_rmse_relativo` com uma `shape` em y = 1.
- [ ] **Step 2:** Rodar `pytest tests/test_graficos.py -v`. Esperado: FAIL, ou SKIP nesta sessão (sem Plotly). Registrar SKIP no relatório da tarefa.
- [ ] **Step 3:** Implementar `graficos.py` sem ler arquivos e sem importar Streamlit.
- [ ] **Step 4:** Rodar `pytest -v` onde o Plotly estiver instalado (Tarefa 6) e conferir PASS. Nesta sessão: `python -m py_compile graficos.py` sem erro.
- [ ] **Step 5:** Commit `feat: figuras Plotly do painel`.

### Task 5: `app.py`, `textos.py` e tema visual

**Files:**
- Create: `app.py`, `textos.py`, `.streamlit/config.toml`
- Test: `tests/test_app.py` (começa com `pytest.importorskip("streamlit")`), `tests/test_textos.py`

**Interfaces:**
- Consumes: tudo de `resultados.py` (Tarefa 3) e de `graficos.py` (Tarefa 4).
- Produces:
  - `textos.TEXTOS: dict[str, dict]` com as chaves `pergunta_pesquisa, objetivo, achado_validacao, achado_hiperparametros, achado_teste_final, conclusao, lasso_constante, ind_bate_baseline, ind_consistencia, ind_acuracia, ind_estabilidade, ind_alpha_limite, ind_coef_zerados, limitacoes`. Cada valor é `{"texto": str, "secao": str}`. O texto resume fielmente a seção indicada do TCC (§1.2, §1.3.1, §3.8.1, §3.8.2, §3.8.3, Considerações finais, §3.8.4), sem números que não estejam nos arquivos e sem conclusões novas.
  - `app.py`: `PAGINAS = ["Visão geral", "Real × previsto", "Comparação e confiabilidade", "Coeficientes e hiperparâmetros", "Metodologia e dados"]`, escolhidas com `st.sidebar.radio("Página", PAGINAS, key="pagina")`; uma função `pagina_*(res)` por página; `@st.cache_data` em volta de `carregar_resultados`/`carregar_precos`; `st.set_page_config(layout="wide", page_title="TCC — Regressão em criptomoedas")`.

- [ ] **Step 1: Escrever os testes que falham:**
  - `tests/test_textos.py::test_textos_tem_secao`: todas as 14 chaves presentes, `texto` e `secao` não vazios.
  - `tests/test_app.py::test_paginas_abrem[<página>]` (parametrizado): `AppTest.from_file("app.py", default_timeout=60)`, `TCC_RESULTADOS` = `resultados_motor`, escolher a página no radio, `run()`, `not at.exception`; na página "Real × previsto", trocar o atalho para `"Últimos 30 dias"` e conferir que os valores dos cartões não mudam.
  - `test_app.py::test_sem_resultados`: `TCC_RESULTADOS` = pasta vazia → cada página roda sem exceção e mostra um `st.warning`/`st.info` contendo `Resultado ainda não produzido`.
  - `test_app.py::test_aviso_academico`: a barra lateral contém o aviso exato.
- [ ] **Step 2:** Rodar `pytest tests/test_textos.py tests/test_app.py -v`. Esperado: FAIL no `test_textos`; SKIP no `test_app` nesta sessão.
- [ ] **Step 3: Implementar as páginas** conforme a spec §5.1 a §5.5:
  - Real × previsto: controles na barra lateral (ativo, modelos com padrão = `escolhido`, conjunto, atalho, `st.date_input` com intervalo quando o atalho for "Intervalo personalizado", `st.date_input` para a data específica, com `min_value`/`max_value` = datas com previsão); cartões com `st.metric` em `fmt_br` e o rótulo `período completo`; `st.info(TEXTOS["lasso_constante"])` quando `previsao_constante`.
  - Comparação: `st.segmented_control`/`st.radio` validação × teste; tabela `indicadores_confianca` com os textos `ind_*`; gráfico por dobra com o rótulo exato de dado derivado.
  - Toda tabela com `st.download_button` (CSV no formato original, `utf-8-sig` para abrir certo no Excel).
  - Pendências: `st.warning(MSG_PENDENTE)` na seção afetada.
  - `.streamlit/config.toml`: `[theme] base="light"`, `primaryColor="#1f77b4"`; `[browser] gatherUsageStats=false`.
- [ ] **Step 4:** Rodar `pytest -v`. Esperado: `test_textos` PASS; nesta sessão, `python -m py_compile app.py textos.py` sem erro. O PASS do `test_app` é conferido na Tarefa 6.
- [ ] **Step 5:** Commit `feat: interface Streamlit do dashboard`.

### Task 6: Windows, README, resultados versionados e verificação final

**Files:**
- Create: `iniciar_dashboard.bat`, `README.md`
- Create: `resultados/*.csv`, `resultados/experimento_h1.json` (gerados pelo motor e versionados)

**Interfaces:**
- Consumes: tudo o que foi feito antes.

- [ ] **Step 1:** `iniciar_dashboard.bat` (`chcp 65001`, `cd /d "%~dp0"`):
  1. Achar o Python (`py -3` ou `python`) e exigir versão ≥ 3.10 (`-c "import sys; sys.exit(sys.version_info < (3,10))"`); senão, mensagem com o link do python.org.
  2. Se `.venv\instalado.ok` não existir: `python -m venv .venv` e `.venv\Scripts\python -m pip install -r requirements.txt`. Em caso de falha, mensagem sugerindo instalar o Python 3.12 e rodar `py -3.12 -m venv .venv`. No sucesso, criar `instalado.ok`.
  3. Se `resultados\metricas_h1.csv` não existir: rodar `.venv\Scripts\python cripto_regressao.py`.
  4. `.venv\Scripts\python -m streamlit run app.py` (abre `http://localhost:8501`); `pause` no fim para mostrar erros.
- [ ] **Step 2:** README em português: descrição; estrutura de pastas; "Como abrir no Windows" (dois cliques no `.bat`; alternativa manual com os comandos); como regerar os resultados; como rodar os testes (`.venv\Scripts\python -m pytest`); roteiro de verificação visual (5 páginas, filtros, data específica, downloads); aviso acadêmico.
- [ ] **Step 3:** Rodar `python cripto_regressao.py` na raiz, `git add resultados/*.csv resultados/experimento_h1.json` e conferir `pytest -v` (tudo PASS, com SKIP apenas nos testes de Plotly/Streamlit).
- [ ] **Step 4:** Verificação da interface onde houver Streamlit e Plotly (pasta do grupo conectada pelo app desktop, ou o grupo executando): `pytest -v` sem nenhum SKIP; abrir o painel e percorrer o roteiro do README; corrigir o que falhar e repetir.
- [ ] **Step 5:** Commit `feat: inicialização no Windows, README e resultados versionados`; gerar o `.zip` do projeto (sem `.venv` e `resultados/graficos`) e entregá-lo ao grupo.
