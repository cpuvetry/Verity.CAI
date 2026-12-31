@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Створюю віртуальне середовище...
    py -3.12 -m venv .venv || goto error
)
"%PY%" -c "import torch" 2>nul
if errorlevel 1 (
    echo Встановлюю PyTorch, це один раз...
    "%PY%" -m pip install torch || goto error
)

:menu
echo.
echo  1 - Набрати тексти з Вікіпедії
echo  2 - Навчати модель
echo  3 - Поговорити з нейромережею Verity
echo  4 - Навчати версію v3
echo  5 - Перевірити відповіді
echo  6 - Навчати нову модель v4
echo  7 - Поговорити з експериментальною v4
echo  8 - Перевірити експериментальні навчені ваги v6
echo  9 - Відкрити старий режим v5
echo  0 - Вихід
choice /c 1234567890 /n /m "Вибір: "
if errorlevel 10 exit /b
if errorlevel 9 ("%PY%" verity_v5.py & goto menu)
if errorlevel 8 ("%PY%" verity_neural.py --candidate & goto menu)
if errorlevel 7 ("%PY%" generate.py --v4 & goto menu)
if errorlevel 6 ("%PY%" train_v3.py --fresh-v4 --language-steps 1500 --dialogue-steps 200 & goto menu)
if errorlevel 5 ("%PY%" evaluate_dialogue.py & goto menu)
if errorlevel 4 ("%PY%" train_v3.py & goto menu)
if errorlevel 3 ("%PY%" verity_neural.py & goto menu)
if errorlevel 2 ("%PY%" train.py & goto menu)
"%PY%" fetch_wiki.py
goto menu

:error
echo.
echo Помилка. Перевірте, чи встановлений Python 3.12, і чи є інтернет.
pause
