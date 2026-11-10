# Especificação: estudo comparativo (novembro de 2026)

Substitui `docs/superpowers/specs/2026-11-03-dashboard-tcc-design.md`, mantida só como histórico.
O protótipo original continua intacto em `Desktop/dashbboard tcc`.

## O que mudou em relação ao protótipo

| Tema | Protótipo | Agora |
|---|---|---|
| Moedas | BTC, ETH, BNB, SOL, XRP | BTC, ETH, SOL |
| Período | 01/2021 a 10/2026 | 01/01/2021 a 30/12/2024 |
| Dados | Yahoo Finance, variáveis calculadas no motor | bases prontas de `../base de dados` |
| Alvos | só log-retorno | log-retorno e preço de fechamento do dia seguinte |
| Modelos | OLS, Ridge, Lasso, Huber | os mesmos + Elastic Net |
| Baseline | retorno zero | persistência, equivalente nos dois alvos |
| Teste final | últimos 15% | coluna `conjunto` da base (últimos 20%) |
| Escala | só X padronizado | X e y padronizados, para uma grade servir aos dois alvos |
| Grades | Ridge e Lasso paravam no limite máximo | ampliadas; no Lasso, alpha = 1 zera tudo; Huber também é avaliado no limite |
| Paralelismo | `n_jobs=-1` | `n_jobs=1`, para computadores modestos |
| Preço implícito | fora do escopo | usado para comparar os alvos na mesma escala |
| Textos do painel | conclusões e seções do TCC | conceitos; os números vêm de resumo automático |

## Regras mantidas

- Todo número exibido vem de um arquivo gerado pelo motor.
- O painel não treina modelos.
- O modelo destaque é escolhido só na validação; o teste final é usado uma única vez.
- Ajustes de grades, dobras ou variáveis se baseiam apenas na validação, nunca no teste final.

## Pendências do grupo

- Atualizar o texto do TCC: moedas, período, Elastic Net, alvo preço e baseline.
- Conferir a questão de pesquisa e o objetivo em `textos.py`, reescritos para o novo escopo.
- Escrever as conclusões a partir dos resultados.
