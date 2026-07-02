@echo off
REM ============================================================
REM  Iniciar CDI.bat  --  Arranca la app CDI (Plan de Decumulacion)
REM  Doble clic para usar. La primera vez instala todo solo.
REM ============================================================
setlocal

REM -- Ir a la carpeta donde esta este .bat (y los archivos .py) --
cd /d "%~dp0"

REM -- Nombre del entorno conda dedicado --
set ENV_NAME=cdi

REM -- Cargar conda en esta terminal --
call conda activate base 2>nul
if errorlevel 1 (
    echo.
    echo [ERROR] No se encontro conda. Abre este archivo desde un equipo con
    echo         Anaconda instalado, o ejecuta el .bat desde "Anaconda Prompt".
    echo.
    pause
    exit /b 1
)

REM -- Crear el entorno la primera vez --
call conda env list | findstr /b /c:"%ENV_NAME% " >nul
if errorlevel 1 (
    echo.
    echo === Primera vez: creando entorno "%ENV_NAME%" con Python 3.12 ===
    call conda create -y -n %ENV_NAME% python=3.12
)

REM -- Activar el entorno del proyecto --
call conda activate %ENV_NAME%

REM -- Instalar dependencias si Streamlit aun no esta --
python -c "import streamlit" 2>nul
if errorlevel 1 (
    echo.
    echo === Instalando dependencias (solo la primera vez) ===
    pip install -r requirements.txt
    echo.
    echo === Instalando navegador para exportar PDF ===
    playwright install chromium
)

REM -- Arrancar la aplicacion --
echo.
echo === Iniciando la app... se abrira en tu navegador ===
echo (Para detenerla: vuelve a esta ventana y pulsa Ctrl + C)
echo.
streamlit run app.py

pause
