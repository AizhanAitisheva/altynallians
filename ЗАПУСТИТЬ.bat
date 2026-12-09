@echo off
chcp 65001 >nul
cd /d "%~dp0"
where python >nul 2>nul || (echo Python не найден. Установите Python 3.11+ с python.org, отметив "Add Python to PATH". & pause & exit /b)
if not exist .venv\Scripts\python.exe (
  echo Создаю окружение...
  python -m venv .venv
)
.venv\Scripts\python -c "import streamlit, plotly, sklearn, statsmodels, reportlab, feedparser, bs4" >nul 2>nul
if errorlevel 1 (
  echo Устанавливаю библиотеки, 2-5 минут. Не закрывайте окно...
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\python -m pip install -r requirements.txt
  if errorlevel 1 (echo Ошибка установки. Проверьте интернет и запустите файл ещё раз. & pause & exit /b)
)
echo.
echo Запускаю дашборд. Он откроется в браузере: http://localhost:8501
echo Чтобы остановить, закройте это окно.
.venv\Scripts\python -m streamlit run app.py --server.port 8501
pause
