@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "VENV=%USERPROFILE%\.tcc-dashboard\.venv"
if not exist "%VENV%\Scripts\python.exe" (
    echo Ambiente nao encontrado. Execute iniciar_dashboard.bat primeiro.
    pause
    exit /b 1
)
echo Rodando os testes... aguarde.
"%VENV%\Scripts\python.exe" -m pytest -v -rs > verificacao.log 2>&1
set "RC=%errorlevel%"
echo.>> verificacao.log
echo ---- versoes ---->> verificacao.log
"%VENV%\Scripts\python.exe" --version >> verificacao.log 2>&1
"%VENV%\Scripts\python.exe" -m pip list 2>&1 | findstr /i /b "streamlit plotly pandas numpy scikit-learn" >> verificacao.log
echo.
if not "%RC%"=="0" echo ATENCAO: ha testes falhando - veja verificacao.log
findstr /b /c:"SKIPPED" verificacao.log >nul
if not errorlevel 1 echo ATENCAO: ha testes PULADOS - a interface nao foi testada, veja verificacao.log
echo Verificacao concluida: veja verificacao.log
pause
endlocal
