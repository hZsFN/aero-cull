@echo off
setlocal
set "ROOT=%~dp0"
if "%~1"=="" (
    start "" "%ROOT%.venv\Scripts\pythonw.exe" -m aero_cull.gui
) else (
    start "" "%ROOT%.venv\Scripts\pythonw.exe" -m aero_cull.gui "%~1"
)
