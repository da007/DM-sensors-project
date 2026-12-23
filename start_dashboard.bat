@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Data Mining dashboard

if exist ".venv\Scripts\streamlit.exe" goto run

set "PY=python"
where py >nul 2>nul && set "PY=py -3"
echo Первый запуск: устанавливаю библиотеки, нужен интернет и несколько минут...
%PY% -m venv .venv
if errorlevel 1 goto error
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto error

:run
echo Дашборд откроется в браузере: http://localhost:8501
echo Чтобы остановить его, закройте это окно.
start "" /min cmd /c "timeout /t 7 >nul & start http://localhost:8501"
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless true --server.port 8501
pause
exit /b

:error
echo.
echo Не получилось установить библиотеки. Проверьте, что установлен Python 3.11 или новее
echo и есть интернет, затем запустите файл ещё раз.
pause
