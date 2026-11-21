#!/usr/bin/env bash
# Davinci
# Copyright (C) 2026  Davinci Authors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
#
# Build and install davinci into a virtual environment, from a bare
# checkout, in one command:
#
#     ./build.sh                     # dev venv at ./.venv
#     ./build.sh --venv ~/env/dv     # the venv somewhere else
#     ./build.sh --coverage          # local coverage build, not in CI; same venv unless --venv
#     ./build.sh --fresh             # delete the venv and start over
#     ./build.sh --skip-deps         # rebuild davinci only; packages untouched
#     ./build.sh --test              # then run the whole suite, in parallel
#
# WHAT IT DOES, in order, stopping at the first failure and naming it:
#
#   1. toolchain   a C++20 compiler with OpenMP, zlib headers, python 3.10+
#   2. venv        created if absent, reused if present, removed only by --fresh
#   3. packages    requirements-test.txt (numpy, the engine's one run-time
#                  dependency, plus build, test and lint), then
#                  `pip check` so the graph is SATISFIED rather than quiet
#   4. clean       python/build and both generated extension sources go, ALWAYS
#                  -- setuptools does not track headers and
#                  Cython regenerates on timestamp, so a stale tree is reused
#   5. build       pip install python/ --no-build-isolation: both extensions
#                  and davinci-lyrdb2layout, compiled on all usable CPUs but one
#                  by default; DAVINCI_BUILD_JOBS=N sets a positive job count
#                  (python/_toolbuild.py decides the number)
#   6. verify      from a NEUTRAL directory, so the import cannot be satisfied
#                  by the source tree: davinci imports from the venv, and the
#                  tool is in its bin/
#
# Every step prints what it is doing and the command it runs, so a failure
# can be reproduced by hand from the log.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG="$HERE/python"

VENV="$HERE/.venv"
PYTHON="python3"
COVERAGE=0
FRESH=0
SKIP_DEPS=0
TEST=0

# usage [STATUS]: print the header comment above (from its first line to
# `set -euo pipefail`) without the comment marks, then exit with STATUS.
usage() {
    sed -n '/^# Build and install davinci/,/^set -euo/p' "${BASH_SOURCE[0]}" \
        | sed '$d; s/^# \{0,1\}//'
    exit "${1:-0}"
}

while [ $# -gt 0 ]; do
    case "$1" in
        --venv)      VENV="$(cd "$(dirname "$2")" 2>/dev/null && pwd)/$(basename "$2")" || VENV="$2"; shift 2 ;;
        --venv=*)    VENV="${1#*=}"; shift ;;
        --python)    PYTHON="$2"; shift 2 ;;
        --python=*)  PYTHON="${1#*=}"; shift ;;
        --coverage)  COVERAGE=1; shift ;;
        --fresh)     FRESH=1; shift ;;
        --skip-deps) SKIP_DEPS=1; shift ;;
        --test)      TEST=1; shift ;;
        -h|--help)   usage 0 ;;
        *) echo "build.sh: unknown option: $1" >&2; usage 2 ;;
    esac
done

say()  { printf '\n\033[1m[build] %s\033[0m\n' "$*"; }
run()  { printf '  $ %s\n' "$*"; "$@"; }
die()  { printf '\n[build] FAILED: %s\n' "$*" >&2; exit 1; }

# ------------------------------------------------------------ 1. toolchain
say "1/6 toolchain"
CXX="${CXX:-$(command -v g++ || command -v c++ || true)}"
[ -n "$CXX" ] || die "no C++ compiler found (install g++ 11+ or clang 14+, and set CXX to pick one)"
printf '  compiler: %s -- %s\n' "$CXX" "$("$CXX" --version | head -1)"
PROBE="$(mktemp -d)"
trap 'rm -rf "$PROBE"' EXIT
cat > "$PROBE/probe.cpp" <<'CPP'
#include <concepts>
#include <span>
#include <zlib.h>
#include <omp.h>
struct Point { int x; int y; };
template <std::integral T> T twice(T v) { return v + v; }
int main() {
    Point p{.x = 1, .y = 2};
    int a[2]{p.x, p.y};
    std::span<int> s(a);
    return twice(s[0]) - 2 + (zlibVersion() ? 0 : 1) + (omp_get_max_threads() > 0 ? 0 : 1);
}
CPP
if ! "$CXX" -std=c++20 -fopenmp "$PROBE/probe.cpp" -o "$PROBE/probe" -lz 2> "$PROBE/probe.err" || ! "$PROBE/probe"; then
    cat "$PROBE/probe.err" >&2
    die "the compiler cannot build a C++20 program with OpenMP and zlib. Debian/Ubuntu: apt install g++ zlib1g-dev"
fi
printf '  c++20, openmp, zlib: ok\n'
command -v "$PYTHON" > /dev/null || die "python interpreter not found: $PYTHON (use --python)"
"$PYTHON" - <<'PY' || die "python 3.10 or newer is required, with the venv module (Debian/Ubuntu: apt install python3-venv)"
import sys
assert sys.version_info >= (3, 10), sys.version
import venv, ensurepip  # noqa: F401
print("  python:", sys.version.split()[0], "at", sys.executable)
PY

# ------------------------------------------------------------------ 2. venv
say "2/6 venv: $VENV"
if [ "$FRESH" = 1 ] && [ -e "$VENV" ]; then
    [ -f "$VENV/pyvenv.cfg" ] || die "$VENV exists and is not a venv; refusing to delete it"
    run rm -rf "$VENV"
fi
if [ -x "$VENV/bin/python" ]; then
    printf '  reusing the existing environment (--fresh to start over)\n'
elif [ -e "$VENV" ]; then
    die "$VENV exists and is not a venv"
else
    run "$PYTHON" -m venv "$VENV"
fi
PY="$VENV/bin/python"
PIP="$VENV/bin/pip"
[ -x "$PIP" ] || die "the venv has no pip: $PIP"

# -------------------------------------------------------------- 3. packages
if [ "$SKIP_DEPS" = 1 ]; then
    say "3/6 packages: skipped (--skip-deps)"
else
    say "3/6 packages"
    run "$PIP" install --quiet --upgrade pip
    # THE REPO'S OWN DECLARATION -- runtime, build, test and lint in one
    # file, the same one CI installs. --no-build-isolation below means pip
    # will NOT supply Cython/setuptools/wheel for the build; this does.
    run "$PIP" install --quiet -r "$HERE/requirements-test.txt"
    run "$PIP" check
fi

# ----------------------------------------------------------------- 4. clean
say "4/6 clean"
run rm -rf "$PKG/build" "$PKG/davinci/_core.cpp" "$PKG/davinci/_kernel.cpp"

# ----------------------------------------------------------------- 5. build
JOBS="$("$PY" -c "import sys; sys.path.insert(0, '$PKG'); import _toolbuild; print(_toolbuild.default_jobs())")"
if [ "$COVERAGE" = 1 ]; then
    say "5/6 build: COVERAGE (-O0 --coverage, Cython linetrace), $JOBS compiles at a time"
else
    say "5/6 build: -O3, $JOBS compiles at a time"
fi
printf '  compiling and installing the extension and davinci-lyrdb2layout\n'
(
    cd "$PKG"
    if [ "$COVERAGE" = 1 ]; then
        export DAVINCI_COVERAGE=1
        printf '  $ DAVINCI_COVERAGE=1 %s install . --no-build-isolation\n' "$PIP"
    else
        printf '  $ %s install . --no-build-isolation\n' "$PIP"
    fi
    "$PIP" install . --no-build-isolation
)
# The tree that was just built is NOT left behind: the next build must
# start clean too, and a stale build/ is exactly the trap step 4 exists
# to stop.
run rm -rf "$PKG/build" "$PKG/davinci/_core.cpp" "$PKG/davinci/_kernel.cpp"

# ---------------------------------------------------------------- 6. verify
say "6/6 verify (from a neutral directory)"
NEUTRAL="$(mktemp -d)"
(
    cd "$NEUTRAL"
    "$PY" - <<'PY'
import sys
import davinci
assert "site-packages" in davinci.__file__, (
    "davinci did not import from the venv: %s" % davinci.__file__)
print("  davinci  ", davinci.__version__, "from", davinci.__file__)
print("  commands ", len(davinci.__all__), "public names")
import numpy
print("  numpy    ", numpy.__version__)
PY
)
rmdir "$NEUTRAL" 2> /dev/null || true
TOOL="$VENV/bin/davinci-lyrdb2layout"
[ -x "$TOOL" ] || die "davinci-lyrdb2layout is not in $VENV/bin -- the tool did not install"
# --help exits 2 by design (it is the usage path), so under pipefail the
# exit code is not the verdict; the usage text is.
TOOL_HELP="$("$TOOL" --help 2>&1 || true)"
grep -q '^usage:' <<< "$TOOL_HELP" || die "$TOOL does not run: $TOOL_HELP"
printf '  tool      %s\n' "$TOOL"
if [ "$COVERAGE" = 1 ]; then
    # Importing a --coverage build writes .gcda counters at exit, into the
    # object paths baked in at compile time -- which recreates python/build.
    # Stale counters merge into the next measurement, so they go now.
    run rm -rf "$PKG/build"
fi

# ------------------------------------------------------------------ 7. test
if [ "$TEST" = 1 ]; then
    # THE WHOLE SUITE, on the worker pool testing/conftest.py sizes to this
    # machine: about a minute, which is why it is no longer a subset.
    say "test: the whole suite, in parallel"
    (cd "$HERE" && run "$VENV/bin/pytest" testing -q -n auto)
fi

say "done"
printf '  activate:   source %s/bin/activate\n' "$VENV"
printf '  or by path: %s -c "import davinci"\n' "$PY"
printf '  tool:       %s --help\n' "$TOOL"
printf '  rebuild:    %s --skip-deps%s\n' "$0" "$([ "$COVERAGE" = 1 ] && echo ' --coverage' || true)"
