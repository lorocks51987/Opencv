@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
title Instalador de Dependencias - Stand ADS Unimar Aberta
color 0B

 echo ===============================================================================
 echo       ADS UNIMAR - INSTALADOR DE DEPENDENCIAS DO STAND
 echo ===============================================================================
 echo.

pushd "%~dp0"
if errorlevel 1 goto erro_pasta
if not exist "requirements.txt" goto erro_requirements

echo [1/5] Verificando Python 3.10 de 64 bits...
if exist ".venv" goto verificar_venv

rem Prefere o launcher para nao selecionar outra versao instalada no PATH.
py -3.10 -c "import sys, struct; sys.exit(0 if sys.version_info[:2] == (3, 10) and struct.calcsize('P') == 8 else 1)" >nul 2>&1
if not errorlevel 1 goto criar_com_launcher
python -c "import sys, struct; sys.exit(0 if sys.version_info[:2] == (3, 10) and struct.calcsize('P') == 8 else 1)" >nul 2>&1
if errorlevel 1 goto erro_python

echo [2/5] Criando ambiente virtual .venv...
python -m venv ".venv"
if errorlevel 1 goto erro_criacao
goto verificar_venv

:criar_com_launcher
echo [2/5] Criando ambiente virtual .venv...
py -3.10 -m venv ".venv"
if errorlevel 1 goto erro_criacao

:verificar_venv
if not exist ".venv\Scripts\python.exe" goto erro_venv
".venv\Scripts\python.exe" -c "import sys, struct; sys.exit(0 if sys.version_info[:2] == (3, 10) and struct.calcsize('P') == 8 and sys.prefix != sys.base_prefix else 1)" >nul 2>&1
if errorlevel 1 goto erro_venv
echo [2/5] Ambiente virtual validado.
".venv\Scripts\python.exe" --version

echo.
echo [3/5] Verificando pip do ambiente virtual...
".venv\Scripts\python.exe" -m pip --version
if not errorlevel 1 goto instalar
".venv\Scripts\python.exe" -m ensurepip --upgrade
if errorlevel 1 goto erro_pip
".venv\Scripts\python.exe" -m pip --version
if errorlevel 1 goto erro_pip

:instalar
echo.
echo [4/5] Instalando as versoes definidas em requirements.txt...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r "requirements.txt"
if errorlevel 1 goto erro_instalacao

echo.
echo [5/5] Validando dependencias e APIs usadas pelo stand...
".venv\Scripts\python.exe" -m pip check
if errorlevel 1 goto erro_validacao
".venv\Scripts\python.exe" -c "import cv2, mediapipe as mp, numpy, PIL; from cvzone.HandTrackingModule import HandDetector; from virtual_painter.HandTrackingModule import handDetector; assert callable(mp.solutions.hands.Hands); assert callable(cv2.imshow); assert cv2.QRCodeEncoder_create().encode('stand-unimar').size > 0; print('OpenCV, MediaPipe, CVZone, NumPy, Pillow e QR Code: OK')"
if errorlevel 1 goto erro_validacao

color 0A
echo.
echo ===============================================================================
echo      INSTALACAO E VALIDACAO CONCLUIDAS COM SUCESSO!
echo      Abra INICIAR_STAND.bat para testar os projetos com a webcam.
echo ===============================================================================
popd
pause
exit /b 0

:erro_requirements
echo [ERRO] requirements.txt nao foi encontrado ao lado deste instalador.
goto falha

:erro_python
echo [ERRO] Python 3.10 de 64 bits nao foi encontrado.
echo Instale essa versao com o Python Launcher ou a opcao Add Python to PATH.
echo Depois execute este instalador novamente.
goto falha

:erro_criacao
echo [ERRO] Nao foi possivel criar a .venv. Confira permissoes e espaco em disco.
echo Se ficou uma .venv incompleta, renomeie essa pasta antes de tentar novamente.
goto falha

:erro_venv
echo [ERRO] A .venv existente esta incompleta ou nao usa Python 3.10 de 64 bits.
echo Feche os projetos, renomeie a pasta .venv e execute o instalador novamente.
echo O ambiente existente foi preservado.
goto falha

:erro_pip
echo [ERRO] Nao foi possivel preparar o pip da .venv.
echo Consulte a mensagem acima. Pode ser necessario reparar a instalacao do Python.
goto falha

:erro_instalacao
echo [ERRO] Falha na instalacao das dependencias. Consulte a mensagem acima.
echo Confira conexao com a internet, permissoes e espaco em disco.
goto falha

:erro_validacao
echo [ERRO] As dependencias instaladas nao passaram na validacao.
echo Consulte a mensagem acima antes de iniciar os projetos.
goto falha

:falha
color 0C
echo.
popd
pause
exit /b 1

:erro_pasta
color 0C
echo [ERRO] Nao foi possivel acessar a pasta do instalador.
pause
exit /b 1
