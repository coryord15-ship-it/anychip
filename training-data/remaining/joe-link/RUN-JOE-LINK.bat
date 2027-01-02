@echo off
title Joe Link
cd /d "%~dp0"
set "PY="
where py >nul 2>&1
if errorlevel 1 goto try_python
py -3 -c "import sys" >nul 2>&1
if errorlevel 1 goto try_python
set "PY=py -3"
goto found
:try_python
where python >nul 2>&1
if errorlevel 1 goto try_venv
python -c "import sys" >nul 2>&1
if errorlevel 1 goto try_venv
set "PY=python"
goto found
:try_venv
if not exist "D:\YourProject\gpu-driver-research\windows\venv-rocm10\Scripts\python.exe" goto no_python
set "PY=D:\YourProject\gpu-driver-research\windows\venv-rocm10\Scripts\python.exe"
"%PY%" -c "import sys" >nul 2>&1
if errorlevel 1 goto no_python
goto found
:no_python
echo.
echo  No working Python found. Tell Joe -- he will sort it out.
echo.
pause
exit /b 1
:found
echo Starting Joe Link with: %PY%
%PY% joe-link.py
echo.
echo Joe Link has stopped.
pause
