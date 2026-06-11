@echo off
title NeuroDoc Launcher
echo =========================================================
echo 🚀 Launching NeuroDoc Web Dashboard...
echo =========================================================
cd /d "%~dp0"
.venv\Scripts\python.exe neurodoc.py
pause
