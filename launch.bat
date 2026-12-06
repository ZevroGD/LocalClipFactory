@echo off
setlocal
rem Portable launcher. Without arguments it opens the graphical interface. Uses bundled runtime\python.exe if present (packaged build), else system Python (dev mode).
set "LCF_HOME=%~dp0"
if exist "%~dp0runtime\python.exe" (
  "%~dp0runtime\python.exe" -m localclipfactory %*
) else (
  python -m localclipfactory %*
)
endlocal
