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
set "PYFAIL="

if defined INSPECT_STUDIO_PYTHON call :probe "%INSPECT_STUDIO_PYTHON%"
if not defined PYEXE if exist "%~dp0.venv\Scripts\python.exe" call :probe "%~dp0.venv\Scripts\python.exe"
if not defined PYEXE call :probe "python"
if not defined PYEXE call :probe "py -3.13"
if not defined PYEXE call :probe "C:\Users\10106\.workbuddy\binaries\python\versions\3.13.12\python.exe"
if not defined PYEXE call :probe "C:\Python313\python.exe"
if not defined PYEXE call :probe "C:\Python312\python.exe"

if not defined PYEXE goto :no_python

echo  [OK] Python: !PYEXE!
echo  [OK] Kernel contract: measurability / stage / simulation bindings present.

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

!PYEXE! -m inspect_studio run --config configs/studio/cell.json --studio --urdf resources/URDF/aubo_i10/aubo_i10.urdf --part configs/car_door_inner_panel.stl --views tracker_left tracker_right scanner_camera scanner_pointcloud --out results/studio
set "RC=!errorlevel!"

echo.
if !RC! equ 3 (
    echo  [PLAN] Exit 3: the plan is infeasible or a gate refused delivery.
    echo          This is a planning verdict, not a crash. Check the JSON report's
    echo          blocking_reasons and trajectory_warnings before re-planning.
) else if !RC! neq 0 (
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
rem Import success is not enough: a stale .pyd imports fine but lacks the
rem post-phase-2 bindings, and the GUI then dies deep inside the CLI with
rem AttributeError. Check the contract up front and report which candidate
rem failed and why. A CUDA-built pyd also needs cudart64_12.dll: Python 3.8+
rem ignores PATH for extension dependencies, so register the toolkit bin dirs
rem (kept in dll) before importing inspect_core.
%CAND% -c "import os; paths=[os.environ.get('CUDA_PATH','')]+[os.environ[k] for k in os.environ if k.startswith('CUDA_PATH_V')]; dll=[os.add_dll_directory(p+chr(92)+'bin') for p in paths if p and os.path.isdir(p+chr(92)+'bin')]; import inspect_core as c, open3d, dearpygui, urdf_parser_py; r = c.MeasurabilityBatchResult(); assert hasattr(r, 'all_pose_verdicts') and hasattr(r, 'classification_counts'), 'stale kernel: measurability'; assert hasattr(c, 'run_stage'), 'stale kernel: stage'; assert hasattr(c, 'build_simulation_timeline'), 'stale kernel: simulation'" >nul 2>&1
if !errorlevel! equ 0 (
    set "PYEXE=%CAND%"
    set "PYFAIL="
) else (
    set "PYFAIL=!PYFAIL!  !CAND!"
)
exit /b 0


:no_python
echo  [ERROR] No usable Python environment found.
echo          Requires Python 3.13 with: inspect_core, open3d==0.20.0,
echo          dearpygui==2.3.1, urdf_parser_py, and a kernel built from the
echo          current C++ sources.
if defined PYFAIL echo          Rejected candidates ^(missing packages or stale kernel^):!PYFAIL!
echo.
echo          FASTEST FIX: recreate the project-local venv from the project root:
echo            1^) python -m venv .venv
echo            2^) .venv\Scripts\python.exe -m pip install scikit-build-core cmake ninja pybind11
echo            3^) .venv\Scripts\python.exe -m pip install -e . --no-build-isolation
echo          This launcher picks .venv automatically once it is healthy.
echo.
echo          A common cause is an inspect_core .pyd older than cpp/:
echo            1^) build: python -m cmake --build build\skbuild --config Release --target inspect_core
echo            2^) copy build\skbuild\Release\inspect_core.cp313-win_amd64.pyd
echo               into the interpreter's Lib\site-packages
echo          Then install the Python packages from the project root with:
echo            pip install -e . --no-build-isolation
echo.
pause
exit /b 1
