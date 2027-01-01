@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Preparando o ambiente Python...
    python -m venv .venv || goto erro
)
".venv\Scripts\python.exe" -c "import numpy" 2>nul || (
    echo Instalando NumPy...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto erro
)
".venv\Scripts\python.exe" src\main.py
if errorlevel 1 goto erro
exit /b 0
:erro
echo Confira a instalacao do Python 3.10 ou superior e a conexao na primeira execucao.
pause
exit /b 1
