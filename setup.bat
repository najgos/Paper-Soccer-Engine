@echo off
rem Creates the Python environment from scratch with PyTorch (CUDA 12.6, works with a GTX 1060), PySide6 and pyqtgraph.
rem Everything (including the pip cache and installer temp files) stays in the project folder.
cd /d "%~dp0"
set PIP_CACHE_DIR=%~dp0.cache\pip
set TMP=%~dp0.cache\tmp
set TEMP=%~dp0.cache\tmp
if not exist "%TMP%" mkdir "%TMP%"
if not exist ".venv\Scripts\python.exe" python -m venv .venv
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cu126
".venv\Scripts\python.exe" -m pip install -r requirements.txt
".venv\Scripts\python.exe" -c "import torch; print('PyTorch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (CPU)')"
pause
