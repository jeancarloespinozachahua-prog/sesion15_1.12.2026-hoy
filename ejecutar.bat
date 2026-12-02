@echo off
chcp 65001 >nul
cd /d "%~dp0"
python entrenar.py
if errorlevel 1 pause & exit /b 1
python monitor.py --pruebas
pause
