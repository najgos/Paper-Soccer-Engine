@echo off
rem Uruchamia program PilkaAI (bez okna konsoli).
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo Brak srodowiska Pythona. Uruchom najpierw setup.bat
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -m pilka
