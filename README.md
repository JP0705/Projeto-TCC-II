# Motor de regressão linear para criptomoedas

*Análise comparativa de modelos regularizados e robusto*

Compara modelos de regressão regularizados (Ridge, Lasso e Elastic Net) e robusto (Huber) com a
regressão linear múltipla por Mínimos Quadrados Ordinários (MQO) e com um baseline ingênuo, na
análise do **retorno** diário de Bitcoin, Ethereum e Solana. O **preço** do dia seguinte entra como
comparação, para mostrar por que o R² do preço engana. Os resultados são apresentados em um painel
interativo (Streamlit + Plotly).

> **Aviso acadêmico:** os resultados descrevem o desempenho histórico dos modelos nos dados do
> estudo e não são recomendação de investimento nem garantia de comportamento futuro.

## Autores

- Carlos Alberto de Queiroz Junior
- João Victor D. Pimenta
- Rafael Gomes Pimentel

Orientador: Prof. Me. George Mendes Marra

Centro Universitário Alves Faria – UNIALFA · Bacharelado em Engenharia de Software · Goiânia/GO · 2026

## Estrutura de pastas

```
cripto_regressao.py      motor: lê as bases, treina, valida e grava os resultados
app.py                   entrada do painel Streamlit: tema e navegação; só lê resultados
paginas/                 as 3 páginas do painel
painel.py                peças compartilhadas pelas páginas (cartões, seções recolhíveis)
resultados.py            carga e validação dos resultados, tabelas derivadas
graficos.py              figuras Plotly
textos.py                textos da metodologia e avisos
dados/                   bases congeladas, copiadas de ../base de dados/modelagem/
resultados/retorno/      saídas do motor para o alvo retorno
resultados/preco/        saídas do motor para o alvo preço
tests/                   testes automatizados (pytest)
docs/                    especificações (a atual é docs/estudo-comparativo.md)
iniciar_dashboard.bat    abre o painel no Windows (dois cliques)
verificar.bat            roda os testes e grava verificacao.log
regressao_criptomoedas.ipynb   notebook de referência; não faz parte do fluxo
```

## Páginas do painel

As páginas seguem uma narrativa, escolhida nas abas do topo:

1. **Preço: a armadilha do R².** Modelos treinados para prever o preço de amanhã têm R² acima
   de 90%, mas perdem para simplesmente repetir o preço de hoje. O botão "Deslocar previsão
   1 dia" mostra que a previsão é o preço de hoje com um dia de atraso.
2. **Retorno: o treino correto.** O alvo é o retorno de amanhã, e a pergunta passa a ser se o
   modelo antecipa o movimento. O placar mostra, em janelas de 60 dias, quando cada modelo
   errou menos que o baseline; o controle deslizante mostra as previsões de um dia.
3. **Comparação dos modelos.** Um ranking em pontos (um ponto por moeda) mostra quem vence o
   baseline, nos dois alvos; seguem a comparação preço × retorno na mesma escala, os
   indicadores de confiança e um resumo gerado dos resultados.

Nos gráficos de série, clique na legenda para ligar ou desligar modelos e use a barra inferior ou
os botões 1M, 3M, 6M e Tudo para aproximar. Método, dados e detalhes técnicos ficam em seções
recolhíveis no fim de cada página.

O painel tem tema claro e escuro, ambos em vinho. Por padrão ele segue o sistema; para trocar,
use o menu ⋮ no canto superior direito (Light, Dark ou System).

## Como abrir o painel no Windows

1. Instale o Python 3.10 ou superior em <https://www.python.org/downloads/>, marcando
   "Add Python to PATH".
2. Dê dois cliques em **`iniciar_dashboard.bat`**. O navegador abre em `http://localhost:8501`.

Na primeira vez é preciso internet para instalar os pacotes. O ambiente fica em
`%USERPROFILE%\.tcc-dashboard\.venv`, fora da pasta do projeto; para reinstalar do zero, apague
essa pasta. Depois disso o painel funciona offline. Para encerrar, feche a janela preta.

## Como regenerar os resultados

```
"%USERPROFILE%\.tcc-dashboard\.venv\Scripts\python" cripto_regressao.py
```

O motor foi pensado para computadores modestos e roda em um processo só. Em um Pentium 4417U
(2 núcleos, 12 GB de RAM), o estudo completo levou cerca de 5,5 minutos. Opções:

| Opção | Efeito |
|---|---|
| `--alvo retorno` ou `--alvo preco` | roda só um alvo |
| `--moeda BTC` | roda só uma moeda e grava em `resultados_parcial/`, sem tocar em `resultados/` |
| `--sem-busca` | usa hiperparâmetros fixos (mais rápido) |
| `--graficos` | também salva PNGs em `resultados/<alvo>/graficos/` |
| `--saida PASTA` | grava em outra pasta |

Se as bases forem refeitas em `../base de dados`, copie os CSVs de `modelagem/` para `dados/` e rode
o motor de novo. O `experimento_h1.json` de cada alvo registra o SHA-256 de cada base usada e o tempo
de execução.

## Metodologia em resumo

- **Divisão:** a coluna `conjunto` da base separa o desenvolvimento (80% iniciais) do teste final
  (20% finais), usado uma única vez.
- **Validação:** walk-forward com 5 dobras e gap de 1 dia no desenvolvimento, com busca de
  hiperparâmetros aninhada (3 dobras internas).
- **Variáveis:** o alvo retorno usa só as 15 variáveis estacionárias; o alvo preço usa também os 6
  níveis (OHLC, volume e dólar). Um alvo nunca é variável do outro.
- **Escala:** variáveis e alvo são padronizados, ajustando a escala só no treino.
- **Baseline:** persistência, isto é, o preço de amanhã é igual ao de hoje (retorno zero).
- **Comparação entre alvos:** a previsão de preço é convertida em retorno implícito, para os dois
  alvos serem avaliados na mesma escala.

## Verificação (testes)

```
"%USERPROFILE%\.tcc-dashboard\.venv\Scripts\python" -m pytest -v -rs
```

Ou dois cliques em **`verificar.bat`**, que grava `verificacao.log`. Os testes leem os resultados
salvos em `resultados/`; `tests/test_reproducao.py` roda o motor de novo para o Bitcoin e confere se
os números se repetem.

## Limitações conhecidas

- O painel exibe apenas os resultados salvos; não treina nem simula modelos.
- Só o horizonte de 1 dia é analisado, pois as bases trazem apenas o alvo de t+1.
- Não há teste estatístico formal de superioridade preditiva (Diebold-Mariano).
- O painel descreve os resultados, mas não tira conclusões: elas ficam para o texto do TCC.
