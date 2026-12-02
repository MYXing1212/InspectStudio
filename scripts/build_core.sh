#!/usr/bin/env bash
# Incremental rebuild of the inspect_core C++ kernel (Windows / Git Bash).
#
# Prerequisite: one full configure+build has been done with
#   python -m pip install -e . --no-build-isolation --no-deps \
#       -Cbuild-dir=<repo>/build/skbuild -Ccmake.build-type=Release
# so that build/skbuild/ holds a configured CMake tree. Afterwards this script
# only recompiles what changed (≈ single TU in 20-40 s) and syncs the .pyd into
# the interpreter's site-packages, which is what `import inspect_core` loads.
#
# Usage: bash scripts/build_core.sh            # rebuild + sync
#        INSPECT_CORE_SYNC=0 bash scripts/build_core.sh   # build only
set -euo pipefail
cd "$(dirname "$0")/.."

# C: is nearly full on this machine; keep every temporary file on E:.
export TMP='E:\tmp' TEMP='E:\tmp' TMPDIR=/e/tmp
export PYTHONPATH=
export PATH="/c/Windows/System32:/c/Windows:$PATH"
# MSBuild's ProcessStartInfo uses a case-insensitive dictionary and throws
# ("keyword 'http_proxy', added keyword 'HTTP_PROXY'") when both spellings are
# present. pip sanitises this for its own subprocesses; a direct build does not.
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY

BUILD_DIR="${INSPECT_CORE_BUILD_DIR:-build/skbuild}"
[ -f "$BUILD_DIR/CMakeCache.txt" ] || {
  echo "no configured tree at $BUILD_DIR; run the pip install once" >&2
  exit 2
}

# MSBuild spawns cl.exe directly, so the MSVC environment has to be loaded
# first (pip/scikit-build does this itself; a bare `cmake --build` does not).
VCVARS="${INSPECT_CORE_VCVARS:-C:\\Program Files\\Microsoft Visual Studio\\18\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat}"
BAT="$BUILD_DIR/_rebuild_core.bat"
printf '@echo off\r\ncall "%s" >nul\r\nif errorlevel 1 exit /b 91\r\npython -m cmake --build "%s" --config Release --target inspect_core %%*\r\n' \
  "$VCVARS" "$(cygpath -w "$PWD/$BUILD_DIR" 2>/dev/null || echo "$BUILD_DIR")" > "$BAT"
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
  SITE="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
  cp "$PYD" "$SITE/"
  echo "synced -> $SITE/$(basename "$PYD")"
fi
python -c "import inspect_core as c; print('loaded', c.version(), '|', c.build_info())"
