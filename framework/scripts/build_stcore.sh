#!/usr/bin/env bash
# Build the native core (native/stcore/stcore.cpp) as a Python extension for the given interpreter.
#   scripts/build_stcore.sh [PYTHON]      default: .venv/bin/python, else python3
# Output: native/stcore/build/_stcore<ext suffix>, loaded by advevolve/planners/native.py.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FW="$(cd "$HERE/.." && pwd)"
PY="${1:-}"
[ -n "$PY" ] || { [ -x "$FW/.venv/bin/python" ] && PY="$FW/.venv/bin/python" || PY=python3; }
INC="$("$PY" -c 'import pybind11, sysconfig; print("-I" + pybind11.get_include(), "-I" + sysconfig.get_paths()["include"])')"
SUF="$("$PY" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
mkdir -p "$FW/native/stcore/build"
${CXX:-c++} -O3 -std=c++17 -shared -fPIC -Wall $INC "$FW/native/stcore/stcore.cpp" -o "$FW/native/stcore/build/_stcore$SUF"
echo "built $FW/native/stcore/build/_stcore$SUF"
