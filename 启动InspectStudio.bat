@echo off
setlocal EnableExtensions EnableDelayedExpansion
title InspectStudio - Ribbon Workbench

rem Always switch to the script directory (project root) even when double-clicked.
cd /d "%~dp0"

echo.
echo ============================================================
echo    InspectStudio - Structure Light 3D Measurement Simulator
echo ============================================================
echo.

rem ---------- 1. Locate a usable Python interpreter ----------
rem The compiled kernel pyd is cp313-specific and needs open3d / dearpygui /
rem urdf_parser_py. Probe each candidate with a real import check instead of
rem blindly trusting whatever "python" happens to be first on PATH.
set "PYEXE="

if defined INSPECT_STUDIO_PYTHON call :probe "%INSPECT_STUDIO_PYTHON%"
if not defined PYEXE if exist "%~dp0.venv\Scripts\python.exe" call :probe "%~dp0.venv\Scripts\python.exe"
if not defined PYEXE call :probe "python"
if not defined PYEXE call :probe "py -3.13"
if not defined PYEXE call :probe "C:\Users\10106\.workbuddy\binaries\python\versions\3.13.12\python.exe"
if not defined PYEXE call :probe "C:\Python313\python.exe"
if not defined PYEXE call :probe "C:\Python312\python.exe"

if not defined PYEXE goto :no_python

echo  [OK] Python: !PYEXE!

rem Run with "check" argument to verify the environment without opening the GUI.
if /i "%~1"=="check" (
    echo  [OK] Environment check passed ^(GUI not launched^).
    echo.
    exit /b 0
)

rem ---------- 2. Launch the Ribbon workbench ----------
rem Override PYTHONPATH so any injected sitecustomize shim cannot interfere.
rem The project python/ dir is added explicitly; the compiled pyd is still
rem loaded from site-packages of the selected interpreter.
set "PYTHONPATH=%~dp0python"

echo  [OK] Launching Ribbon workbench, first load may take a few seconds...
echo.

!PYEXE! -m inspect_studio run --config configs/cell.json --studio --urdf configs/demo_arm.urdf --views tracker_left tracker_right scanner_camera scanner_pointcloud --out results/studio
set "RC=!errorlevel!"

echo.
if !RC! neq 0 (
    echo  [ERROR] Program exited with code !RC!. See messages above.
) else (
    echo  [OK] Program exited normally.
)
echo.
pause
exit /b !RC!


rem ---------- Subroutine: probe interpreter dependencies ----------
:probe
set "CAND=%~1"
%CAND% -c "import inspect_core, open3d, dearpygui, urdf_parser_py" >nul 2>&1
if !errorlevel! equ 0 set "PYEXE=%CAND%"
exit /b 0


:no_python
echo  [ERROR] No usable Python environment found.
echo          Requires Python 3.13 with: inspect_core, open3d==0.20.0,
echo          dearpygui==2.3.1, urdf_parser_py.
echo          Install from the project root with:
echo            pip install -e . --no-build-isolation
echo.
pause
exit /b 1
