#!/usr/bin/env bash
# Incremental rebuild of the inspect_core C++ kernel (Windows / Git Bash).
#
# Prerequisite: one full configure+build has been done with
#   <venv>/Scripts/python.exe -m pip install -e . --no-build-isolation --no-deps \
#       -Cbuild-dir=<repo>/build/skbuild -Ccmake.build-type=Release
# so that build/skbuild/ holds a configured CMake tree. Afterwards this script
# only recompiles what changed (≈ single TU in 20-40 s) and syncs the .pyd into
# the interpreter's site-packages, which is what `import inspect_core` loads.
#
# The project's .venv interpreter is preferred over a bare `python` on PATH so
# the .pyd always lands next to the interpreter that imports it. The MSVC
# environment is taken from the Visual Studio instance recorded in the CMake
# cache (so a VS2022 tree is never built with a VS 18 toolchain or vice versa).
#
# Usage: bash scripts/build_core.sh            # rebuild + sync
#        INSPECT_CORE_SYNC=0 bash scripts/build_core.sh   # build only
set -euo pipefail
cd "$(dirname "$0")/.."

# C: is nearly full on this machine; keep every temporary file inside the
# repository's build/ tree (E:, same as the project, git-ignored) instead of
# the old shared E:\tmp scratch directory.
TMP_DIR="$PWD/build/tmp"
mkdir -p "$TMP_DIR"
TMP_WIN="$(cygpath -w "$TMP_DIR" 2>/dev/null || echo "$TMP_DIR")"
export TMP="$TMP_WIN" TEMP="$TMP_WIN" TMPDIR="$TMP_DIR"
export PYTHONPATH=
export PATH="/c/Windows/System32:/c/Windows:$PATH"
# MSBuild's ProcessStartInfo uses a case-insensitive dictionary and throws
# ("keyword 'http_proxy', added keyword 'HTTP_PROXY'") when both spellings are
# present. pip sanitises this for its own subprocesses; a direct build does not.
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY

# A stale machine-wide CMAKE_CUDA_COMPILER (e.g. an uninstalled toolkit
# version) makes CUDA compiler detection fail. Drop it when the path does not
# exist so CMake can resolve nvcc from CUDA_PATH / PATH instead.
if [ -n "${CMAKE_CUDA_COMPILER:-}" ]; then
  if [ -f "$CMAKE_CUDA_COMPILER" ]; then
    export CMAKE_CUDA_COMPILER
  else
    echo "ignoring stale CMAKE_CUDA_COMPILER=$CMAKE_CUDA_COMPILER" >&2
    unset CMAKE_CUDA_COMPILER
  fi
fi

# Prefer the repository venv interpreter; a bare `python` on this machine may
# be a different installation without the project's build dependencies.
PYTHON="${INSPECT_STUDIO_PYTHON:-$PWD/.venv/Scripts/python.exe}"
if [ ! -x "$PYTHON" ]; then
  PYTHON="$(command -v python)"
fi
PYTHON_WIN="$(cygpath -w "$PYTHON" 2>/dev/null || echo "$PYTHON")"

BUILD_DIR="${INSPECT_CORE_BUILD_DIR:-build/skbuild}"
[ -f "$BUILD_DIR/CMakeCache.txt" ] || {
  echo "no configured tree at $BUILD_DIR; run the pip install once" >&2
  exit 2
}

cache_value() {
  sed -n "s/^$1:[^=]*=//p" "$BUILD_DIR/CMakeCache.txt" | tr -d '\r' | head -n 1
}

# MSBuild spawns cl.exe directly, so the MSVC environment has to be loaded
# first (pip/scikit-build does this itself; a bare `cmake --build` does not).
# Derive vcvars64.bat from the generator instance recorded in the CMake cache
# first, then fall back to the usual Visual Studio install locations.
VCVARS="${INSPECT_CORE_VCVARS:-}"
if [ -z "$VCVARS" ]; then
  GENERATOR_INSTANCE="$(cache_value CMAKE_GENERATOR_INSTANCE)"
  if [ -n "$GENERATOR_INSTANCE" ] && [ -f "$GENERATOR_INSTANCE/VC/Auxiliary/Build/vcvars64.bat" ]; then
    VCVARS="$GENERATOR_INSTANCE/VC/Auxiliary/Build/vcvars64.bat"
  else
    for candidate in \
      "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Auxiliary/Build/vcvars64.bat" \
      "C:/Program Files/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat" \
      "C:/Program Files/Microsoft Visual Studio/18/Community/VC/Auxiliary/Build/vcvars64.bat"; do
      if [ -f "$candidate" ]; then
        VCVARS="$candidate"
        break
      fi
    done
  fi
fi
if [ -z "$VCVARS" ] || [ ! -f "$VCVARS" ]; then
  echo "vcvars64.bat not found; set INSPECT_CORE_VCVARS" >&2
  exit 4
fi
VCVARS_WIN="$(cygpath -w "$VCVARS" 2>/dev/null || echo "$VCVARS")"
BUILD_WIN="$(cygpath -w "$PWD/$BUILD_DIR" 2>/dev/null || echo "$BUILD_DIR")"

BAT="$BUILD_DIR/_rebuild_core.bat"
printf '@echo off\r\ncall "%s" >nul\r\nif errorlevel 1 exit /b 91\r\n"%s" -m cmake --build "%s" --config Release --target inspect_core %%*\r\n' \
  "$VCVARS_WIN" "$PYTHON_WIN" "$BUILD_WIN" > "$BAT"
BUILD_LOG="$BUILD_DIR/_rebuild_core.log"
cmd //c "$(cygpath -w "$PWD/$BAT" 2>/dev/null || echo "$BAT")" > "$BUILD_LOG" 2>&1
BUILD_STATUS=$?
grep -E 'error |fatal error|inspect_core\.vcxproj ->' "$BUILD_LOG" || true
# A failed compile must never sync the previous .pyd as if it were the new
# build: report the failure and stop here.
if [ "$BUILD_STATUS" -ne 0 ]; then
  echo "build FAILED (exit $BUILD_STATUS); full log: $BUILD_LOG" >&2
  exit "$BUILD_STATUS"
fi

PYD="$BUILD_DIR/Release/inspect_core.cp313-win_amd64.pyd"
[ -f "$PYD" ] || { echo "build produced no $PYD" >&2; exit 3; }

if [ "${INSPECT_CORE_SYNC:-1}" = "1" ]; then
  SITE="$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
  DEST="$SITE/$(basename "$PYD")"
  if ! cp "$PYD" "$DEST" 2>/dev/null; then
    # Windows keeps a loaded .pyd mapped against overwrite but allows renaming
    # it. Move the mapped copy aside and put the new build under the canonical
    # name so new processes load it without stopping an open workstation.
    LOCKED="$DEST.old.$$"
    mv "$DEST" "$LOCKED" 2>/dev/null || {
      echo "cannot replace $DEST (still locked)" >&2
      exit 5
    }
    cp "$PYD" "$DEST"
    rm -f "$LOCKED" 2>/dev/null || true
    echo "note: previous .pyd was mapped by a running process; renamed aside" >&2
  fi
  echo "synced -> $DEST"
fi
# Importing the package registers the toolkit bin directory (for the dynamic
# cudart64_12.dll dependency) before inspect_core is loaded.
"$PYTHON" -c "import inspect_studio; import inspect_core as c; print('loaded', c.version(), '|', c.build_info(), '| cuda_available', c.CudaBackend.available(), '| kernel_registered', c.CudaBackend.kernel_registered())"
