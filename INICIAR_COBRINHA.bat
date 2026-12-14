@echo off
chcp 65001 > nul
title SnakeDonuts - Stand Unimar
color 0A

cd /d "%~dp0"
echo Iniciando SnakeDonuts...
if exist ".venv\Scripts\python.exe" (
    .venv\Scripts\python.exe SnakeDonuts\main.py
) else (
    python SnakeDonuts\main.py
)
if %errorlevel% neq 0 (
    echo.
    echo O programa foi encerrado ou encontrou um erro.
    pause
)
