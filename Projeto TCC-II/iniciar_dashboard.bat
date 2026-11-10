@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
rem O ambiente fica fora do OneDrive (a sincronizacao bloqueia arquivos) e fora do AppData
rem (o Python da Microsoft Store redireciona o AppData para uma pasta virtual).
set "VENV=%USERPROFILE%\.tcc-dashboard\.venv"
echo ==============================================
echo  Dashboard do TCC - Criptomoedas
echo ==============================================

rem Usa o Python 3.12 se estiver instalado; senao o mais novo (py -3); senao "python".
set "PY="
py -3.12 -c "" >nul 2>nul
if not errorlevel 1 set "PY=py -3.12"
if not defined PY (
    py -3 -c "" >nul 2>nul
    if not errorlevel 1 set "PY=py -3"
)
if not defined PY (
    python -c "" >nul 2>nul
    if not errorlevel 1 set "PY=python"
)
if not defined PY goto :sem_python
echo Usando: %PY%

%PY% -c "import sys; sys.exit(1 if sys.version_info < (3,10) else 0)"
if errorlevel 9009 goto :sem_python
if errorlevel 1 goto :python_antigo

if exist "%VENV%\instalado.ok" goto :resultados

echo.
echo [1/3] Primeira execucao: criando ambiente e instalando pacotes.
echo       Precisa de internet e leva alguns minutos. Nao feche esta janela.
echo       O andamento fica registrado em instalacao.log, nesta pasta.
if not exist "%VENV%\Scripts\python.exe" (
    %PY% -m venv "%VENV%" > instalacao.log 2>&1
    if errorlevel 1 goto :falha_instalacao
)
"%VENV%\Scripts\python.exe" -m pip install --upgrade pip >> instalacao.log 2>&1
"%VENV%\Scripts\python.exe" -m pip install --progress-bar off -r requirements.txt >> instalacao.log 2>&1
if errorlevel 1 goto :falha_instalacao
echo ok> "%VENV%\instalado.ok"
echo       Pacotes instalados.

:resultados
if exist "resultados\retorno\metricas_h1.csv" if exist "resultados\preco\metricas_h1.csv" goto :abrir
echo.
echo [2/3] Gerando resultados com o motor (alguns minutos)...
"%VENV%\Scripts\python.exe" cripto_regressao.py
if errorlevel 1 goto :falha_motor

:abrir
echo.
echo [3/3] Abrindo o painel em http://localhost:8501
echo       Para encerrar, feche esta janela.
rem Sem este arquivo o Streamlit pede um e-mail na primeira execucao e trava aqui.
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
    mkdir "%USERPROFILE%\.streamlit" 2>nul
    > "%USERPROFILE%\.streamlit\credentials.toml" echo [general]
    >> "%USERPROFILE%\.streamlit\credentials.toml" echo email = ""
)
"%VENV%\Scripts\python.exe" -m streamlit run app.py --server.address localhost --server.headless false --browser.gatherUsageStats false
if errorlevel 1 goto :falha_streamlit
goto :fim

:sem_python
echo.
echo Python nao encontrado (ou e o atalho da Microsoft Store).
echo Instale o Python em https://www.python.org/downloads/ marcando
echo "Add Python to PATH" e abra este arquivo de novo.
goto :fim

:python_antigo
echo.
echo Python 3.10 ou superior e necessario (recomendado: 3.12). Instale em
echo https://www.python.org/downloads/ marcando "Add Python to PATH"
echo e abra este arquivo de novo.
goto :fim

:falha_instalacao
echo.
echo Falha ao instalar os pacotes. Ultimas linhas de instalacao.log:
echo ----------------------------------------------
powershell -NoProfile -Command "Get-Content -Tail 25 'instalacao.log'"
echo ----------------------------------------------
echo Envie o arquivo instalacao.log (ou um print desta janela) para analise.
goto :fim

:falha_motor
echo.
echo Falha ao gerar os resultados. Veja a mensagem acima.
goto :fim

:falha_streamlit
echo.
echo O Streamlit terminou com erro. Veja a mensagem acima.
goto :fim

:fim
echo.
pause
endlocal
