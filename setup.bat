@echo off
rem Tworzy od nowa srodowisko Pythona z PyTorch (CUDA 12.6, dziala z GTX 1060), PySide6 i pyqtgraph.
rem Wszystko (takze pamiec podreczna i pliki tymczasowe instalatora) trafia na dysk D.
cd /d "%~dp0"
set PIP_CACHE_DIR=%~dp0.cache\pip
set TMP=%~dp0.cache\tmp
set TEMP=%~dp0.cache\tmp
if not exist "%TMP%" mkdir "%TMP%"
if not exist ".venv\Scripts\python.exe" python -m venv .venv
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cu126
".venv\Scripts\python.exe" -m pip install -r requirements.txt
".venv\Scripts\python.exe" -c "import torch; print('PyTorch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'brak (CPU)')"
pause
