@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ==========================================================
echo   ViTelex Grammarly AI Suite (Daemon + Windows Overlay)
echo ==========================================================
py -3.11 scripts\start_grammarly_suite.py %*
pause
