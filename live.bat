@echo off
rem Launch the live viewer (pfdtd-live) without a console window.
rem Usage: live.bat [<setup>/<run>] [--gpu N]   (no argument -> first config)
setlocal
set "PYTHONW=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%PYTHONW%" (
    mshta "javascript:alert('plasma_fdtd3d: .venv not found. Run uv sync first.');close()"
    exit /b 1
)
start "" "%PYTHONW%" -m plasma_fdtd3d.live %*
