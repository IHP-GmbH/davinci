#!/usr/bin/env bash
# shellcheck disable=SC2153  # the plan's variables come from plan.sh (plan_now)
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
# Install davinci for this machine. Run it from a clone of the repository
# (or an unpacked release bundle):
#
#     ./install.sh                   # asks how (a, b or c), shows the plan, installs
#     ./install.sh --report          # the machine, its devices, what each way would install
#     ./install.sh --dry-run         # the questions and the plan; installs nothing
#
# The three ways (asked in a terminal, there is no default; --route chooses):
#   a) environment  a micromamba + conda-forge environment (~/davinci) holding
#                   everything, the compilers included; no root
#   b) system       sudo ./install.sh: the distribution's packages (the newest
#                   compiler and Python offered), checked, then the engine in a
#                   venv in /opt/davinci, its commands linked into /usr/local/bin
#   c) commands     prints the sudo commands for those packages; run them, then
#                   run ./install.sh again: it builds into a venv in ~/davinci
# A source build is compiled for this machine's CPU (-march=native).
#
# Options (all optional):
#   --route environment|system|commands   (or a|b|c)
#   --sources enabled|official|thirdparty  where b and c take packages from:
#                              the enabled repositories (default), plus the
#                              distribution's official optional ones, plus
#                              third-party ones (PPAs, Debian backports)
#   --config FILE              replay saved answers (key = value lines)
#   --save-config FILE         save the answers (a --dry-run in a terminal offers it)
#   --yes, -y                  ask nothing: route a unless --route or --config
#   --prefix DIR               the environment (default ~/davinci; /opt/davinci as root)
#   --python 3.10..3.14        the environment's Python
#   --march native|generic|NAME  the CPU a source build targets (default native)
#   --tune                     a TUNED source build: this CPU by name, link-time
#                              optimisation (its jobs from this machine's MEASURED LTO
#                              memory, installer/ltomem.py), -fno-plt and the like
#                              (DAVINCI_TUNE=1; answers unchanged; off by default)
#   --runtimes local|system|skip, --runtime NAME=CHOICE   the optional run-times
#   --wheelhouse DIR           prebuilt wheels (default ./wheels beside this)
#   --source DIR               engine checkout to build (default: this folder)
#   --link-bin DIR | --no-link where to link the commands (root: /usr/local/bin)
#   --mode user|root, --env conda|venv   older switches (root: /opt/davinci)
#   --report [--probe] | --dry-run | --help
#
# A source build needs at least 6 GiB of memory (the machine's, or its
# container's limit); with less it stops before building (exit 2).
#
# Exit status: 0 installed (or the report / dry run is done), 1 a step failed
# (the log is kept and named), 2 this machine or these options cannot work
# (no usable packages in the allowed sources, less than 6 GiB for a source
# build, ...), 3 route c printed the commands to run first.
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# The packages this script installs as root never stop at a question (tzdata,
# pulled in by software-properties-common, asks for a time zone).
export DEBIAN_FRONTEND=noninteractive
ACTION=install; YES=0; CONFIG=""; PASS=(); MODE_ARG=""; WHEELHOUSE_ARG=0; SOURCE_ARG=0
MICROMAMBA_URL=https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64
DEFAULT_CONFIG=${XDG_CONFIG_HOME:-$HOME/.config}/davinci/install.conf

say()  { printf '%s\n' "$*"; }
warn() { printf 'install.sh: %s\n' "$*" >&2; }
die()  { warn "$2"; [ -n "${LOG:-}" ] && [ -s "${LOG:-}" ] && warn "log: $LOG"; exit "$1"; }
usage() { sed -n '/^# Install davinci for/,/^set -uo/p' "$0" | sed '$d; s/^# \{0,1\}//'; }
is_root() { [ "$(id -u)" = 0 ]; }
as_root() { if is_root; then printf '%s' "$*"; else printf 'sudo %s' "$*"; fi; }

# run CMD...: print it; execute unless this is a dry run.
run() {
    printf '+ %s\n' "$*"
    [ "$ACTION" = dry-run ] && return 0
    "$@"
}

# run_sh "COMMAND LINE": a planned root command (printed, run by sh).
run_sh() {
    printf '+ %s\n' "$1"
    [ "$ACTION" = dry-run ] && return 0
    sh -c "$1"
}

parse_args() {
    while [ $# -gt 0 ]; do
        case "$1" in
            --route|--sources|--python|--march|--runtimes|--link-bin|--env|--runtime)
                [ $# -ge 2 ] || die 2 "$1 needs a value"
                PASS+=("$1" "$2"); shift ;;
            --wheelhouse|--source)
                [ $# -ge 2 ] || die 2 "$1 needs a value"
                [ "$1" = --source ] && SOURCE_ARG=1 || WHEELHOUSE_ARG=1
                PASS+=("$1" "$(realpath -m "$2")"); shift ;;
            --prefix) [ $# -ge 2 ] || die 2 "$1 needs a value"
                PASS+=(--prefix "$(realpath -m "$2")"); shift ;;
            --mode) MODE_ARG=$2; PASS+=(--mode "$2"); shift ;;
            --config) CONFIG=$2; shift ;;
            --save-config) PASS+=(--save-config "$(realpath -m "$2")"); shift ;;
            --deck) die 2 "install.sh installs Davinci only; install a rule deck afterwards with ./install_pdk.sh <deck checkout> (or: source <prefix>/activate, then pip install <deck checkout>)" ;;
            --no-link) PASS+=(--no-link) ;;
            --tune) PASS+=(--tune) ;;
            --probe) PASS+=(--probe) ;;
            --report) ACTION=report ;;
            --dry-run) ACTION=dry-run ;;
            --yes|-y) YES=1 ;;
            --help|-h) usage; exit 0 ;;
            *) die 2 "unknown option: $1 (see --help)" ;;
        esac
        shift
    done
    if [ "$MODE_ARG" = root ] && ! is_root && [ "$ACTION" = install ]; then
        die 2 "--mode root needs root: run it with sudo, or leave --mode out"
    fi
}

basics() {
    [ "$(uname -s)" = Linux ] || die 2 "only Linux is supported (this is $(uname -s))"
    [ "$(uname -m)" = x86_64 ] || die 2 "only x86-64 is supported (this is $(uname -m))"
    WORK=$(mktemp -d "${TMPDIR:-/tmp}/davinci-install.XXXXXX") || die 1 "no temporary folder"
    LOG=$WORK/install.log
    # A report or a dry run leaves nothing behind; a failed install keeps its log.
    trap '[ "$ACTION" = install ] && [ "${KEEP_WORK:-1}" = 1 ] || rm -rf "$WORK"' EXIT
    INTERACTIVE=0
    [ -t 0 ] && [ $YES = 0 ] && [ "$ACTION" != report ] && INTERACTIVE=1
    # Saved answers: --config FILE; in a terminal, the file a route c run
    # saved (or a dry run was told to save) is used without being asked for.
    if [ -z "$CONFIG" ] && [ $INTERACTIVE = 1 ] && [ -f "$DEFAULT_CONFIG" ]; then
        CONFIG=$DEFAULT_CONFIG
        say "using the answers saved in $CONFIG (to answer again: --config /dev/null)"
    fi
    [ -n "$CONFIG" ] && PASS+=(--config "$CONFIG")
    if [ $WHEELHOUSE_ARG = 0 ] && [ -d "$HERE/wheels" ]; then PASS+=(--wheelhouse "$HERE/wheels"); fi
    if [ $SOURCE_ARG = 0 ] && [ -f "$HERE/python/setup.py" ]; then PASS+=(--source "$HERE"); fi
    [ "$ACTION" = dry-run ] && PASS+=(--dry-run)
}

# The one command that adds a downloader, for this package manager.
fetcher_hint() {
    if command -v apt-get >/dev/null; then as_root "apt-get update && $(as_root apt-get install -y curl ca-certificates)"
    elif command -v dnf >/dev/null; then as_root "dnf install -y curl"
    elif command -v yum >/dev/null; then as_root "yum install -y curl"
    else printf 'install curl or wget'; fi
}

# fetch URL FILE: curl, wget, or Python's urllib (with TLS); a time limit each.
fetch() {
    if command -v curl >/dev/null; then
        run curl -fsSL --retry 3 --connect-timeout 20 --max-time 600 -o "$2" "$1"
    elif command -v wget >/dev/null; then
        run wget -q --tries=3 --timeout=60 -O "$2" "$1"
    elif [ -n "${DPY:-}" ] && "$DPY" -I -c 'import ssl' 2>/dev/null; then
        run "$DPY" -I -c 'import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' "$1" "$2"
    else
        die 2 "nothing here can download micromamba (no curl, wget or Python with TLS). Add one: $(fetcher_hint)"
    fi
}

# detector_python(): a Python 3.6+ to run the planner, before any environment.
detector_python() {
    local p
    for p in python3 /usr/libexec/platform-python python3.14 python3.13 python3.12 \
             python3.11 python3.10 python3.9 python3.8 python3.7 python3.6; do
        if command -v "$p" >/dev/null 2>&1 && \
           "$p" -I -c 'import sys; sys.exit(sys.version_info < (3, 6))' 2>/dev/null; then
            command -v "$p"; return 0
        fi
    done
    return 1
}

# bootstrap_python(): no Python at all. An install as root takes the package
# manager's; otherwise a micromamba Python in the scratch folder (its
# downloads are reused by an environment install).
bootstrap_python() {
    warn "no Python 3.6+ found; fetching one to run the hardware detection"
    if is_root && [ "$ACTION" = install ]; then
        if command -v apt-get >/dev/null; then apt-get update -q && apt-get install -y -q python3
        elif command -v dnf >/dev/null; then dnf install -y -q python3
        elif command -v yum >/dev/null; then yum install -y -q python3
        else return 1; fi
        DPY=$(detector_python)
    else
        if ! command -v curl >/dev/null && ! command -v wget >/dev/null; then
            die 2 "no Python 3.6+ to run the hardware detection, and no curl or wget to fetch one. Add one: $(fetcher_hint)"
        fi
        local saved=$ACTION ok=0
        ACTION=install
        if get_micromamba && MAMBA_ROOT_PREFIX=$WORK/mamba "$MM" create -y -q -p "$WORK/py" \
                -c conda-forge --override-channels python=3.12 >/dev/null; then
            ok=1
        fi
        ACTION=$saved
        [ $ok = 1 ] || return 1
        DPY=$WORK/py/bin/python
    fi
}

get_micromamba() {
    MM=$WORK/micromamba
    [ -x "$MM" ] && return 0
    fetch "$MICROMAMBA_URL" "$MM" && run chmod +x "$MM"
}

# plan_now [ARGS]: run the planner; source its variables.
plan_now() {
    "$DPY" -I "$HERE/installer/plan.py" plan "${PASS[@]}" "$@" --work "$WORK" \
        --out "$WORK/plan.sh" --plan-json "$WORK/plan.json"
    PLAN_RC=$?
    [ -f "$WORK/plan.sh" ] || die 2 "the planner failed (exit $PLAN_RC)"
    # shellcheck disable=SC1091
    . "$WORK/plan.sh"
}

# replan: the same answers again, after the package metadata changed.
replan() {
    local keep=("${PASS[@]}") i
    PASS=()
    for ((i = 0; i < ${#keep[@]}; i++)); do
        case "${keep[$i]}" in
            --config|--save-config) i=$((i + 1)) ;;
            *) PASS+=("${keep[$i]}") ;;
        esac
    done
    PASS+=(--config "$ANSWERS")
    plan_now > "$WORK/replan.txt"
}

confirm() {
    [ "$ACTION" = install ] && [ $INTERACTIVE = 1 ] || return 0
    local reply
    read -r -p "Install now? [Y/n] " reply
    case "$reply" in [nN]*) say "nothing installed"; KEEP_WORK=0; exit 0 ;; esac
}

# with_toolset CMD...: run with the gcc-toolset's environment when one is planned:
# its enable script when installed (it is a separate package on some
# releases), its bin/ first on PATH in any case (gcc, g++ and its binutils).
# The PATH change stays in the subshell on purpose.
# shellcheck disable=SC2030,SC2031
with_toolset() {
    if [ -n "$TOOLSET_ENABLE" ]; then
        local bin
        bin=$(dirname "$TOOLSET_ENABLE")/root/usr/bin
        if [ -f "$TOOLSET_ENABLE" ]; then
            # shellcheck disable=SC1090
            ( . "$TOOLSET_ENABLE" && PATH="$bin:$PATH" && "$@" )
        else
            ( PATH="$bin:$PATH" && "$@" )
        fi
    else
        "$@"
    fi
}

# floor_check: what a source build needs, proved on this machine (routes b, c).
floor_check() {
    say "== checking the build floor"
    [ "$ACTION" = dry-run ] && { say "+ (a C++20 + OpenMP + zlib test compile with $BUILD_CXX; Python.h and a venv for $PY_PATH)"; return 0; }
    local dir=$WORK/floor version
    mkdir -p "$dir"
    if [ "$ENGINE_KIND" = source ]; then
        cat > "$dir/probe.cpp" <<'CPP'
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
        local march=$MARCH
        [ "$march" = generic ] && march=x86-64
        if ! with_toolset "$BUILD_CXX" -std=c++20 -fopenmp -march="$march" "$dir/probe.cpp" \
                -o "$dir/probe" -lz > "$dir/compile.txt" 2>&1 || ! "$dir/probe"; then
            head -20 "$dir/compile.txt" >&2
            die 2 "$BUILD_CXX cannot build a C++20 program with OpenMP and zlib for -march=$MARCH (packages: $SYSTEM_PKGS)"
        fi
        version=$(with_toolset "$BUILD_CXX" -dumpfullversion 2>/dev/null)
        say "floor     $BUILD_CXX $version: C++20, OpenMP, zlib, -march=$MARCH: OK"
        "$PY_PATH" -I -c 'import os, sys, sysconfig; sys.exit(not os.path.exists(os.path.join(sysconfig.get_paths()["include"], "Python.h")))' \
            || die 2 "Python.h is missing for $PY_PATH: its development package is not installed (planned: $SYSTEM_PKGS)"
        say "floor     $PY_PATH: Python.h OK"
    fi
    if ! "$PY_PATH" -I -m venv "$dir/venv" > "$dir/venv.txt" 2>&1 \
            || ! "$dir/venv/bin/python" -I -m pip --version > /dev/null 2>&1; then
        head -5 "$dir/venv.txt" >&2
        die 2 "$PY_PATH cannot make a venv with pip (planned: $SYSTEM_PKGS)"
    fi
    say "floor     $PY_PATH: venv with pip OK"
}

# make_conda_env VERSION PACKAGES: create (or update) the micromamba environment.
make_conda_env() {
    get_micromamba || return 1
    export MAMBA_ROOT_PREFIX=$WORK/mamba
    local verb=create
    [ -d "$PREFIX/conda-meta" ] && verb=install
    # shellcheck disable=SC2086
    # Not -q: a failed solve or download must say why in the log.
    run "$MM" "$verb" -y -p "$PREFIX" -c conda-forge --override-channels \
        "python=$1" pip $2 || return 1
    if [ "$ACTION" = install ]; then
        mkdir -p "$PREFIX/libexec" && cp "$MM" "$PREFIX/libexec/micromamba"
    fi
}

make_venv() {
    if [ ! -x "$PREFIX/bin/python" ]; then
        run "$PY_PATH" -I -m venv "$PREFIX" || return 1
        run "$PREFIX/bin/python" -I -m pip install -q --upgrade pip || return 1
    fi
}

# epip ARGS: pip of the environment (inside conda's activation for builds).
epip() {
    if [ "$ENV_KIND" = conda ]; then
        run env MAMBA_ROOT_PREFIX="$WORK/mamba" "$MM" run -p "$PREFIX" \
            python -I -m pip --no-input "$@"
    elif [ -n "$BUILD_CXX" ]; then
        run env CC="$BUILD_CC" CXX="$BUILD_CXX" "$PREFIX/bin/python" -I -m pip --no-input "$@"
    else
        run "$PREFIX/bin/python" -I -m pip --no-input "$@"
    fi
}

# engine(): a wheel, or a source build for this CPU (pip brings numpy).
engine() {
    # The environment is ours alone: pip's warning about running as root (a
    # root install, or a container) does not apply to it.
    export PIP_DEFAULT_TIMEOUT=60 PIP_ROOT_USER_ACTION=ignore
    if [ "$ENGINE_KIND" = wheel ]; then
        epip install -q "$ENGINE_PATH" || return 1
    else
        # DAVINCI_BUILD_JOBS, when set, overrides the planned count (as for build.sh)
        local jobs=${DAVINCI_BUILD_JOBS:-$BUILD_JOBS}
        local tuned=""
        [ "${TUNE:-0}" = 1 ] && tuned=", tuned (DAVINCI_TUNE=1)"
        say "engine    building from source for -march=$MARCH$tuned with $jobs compilers"
        export DAVINCI_BUILD_JOBS=$jobs DAVINCI_MARCH=$MARCH DAVINCI_TUNE=${TUNE:-0}
        # THE TUNED BUILD'S LTO JOBS ARE MEASURED ON THIS MACHINE (installer/ltomem.py):
        # this machine's record of an earlier tuned build's LTO memory gives the jobs per
        # link for the memory available now (none yet: every usable CPU), and this build's
        # own LTO processes are measured into the record for the next one.
        # DAVINCI_LTO_JOBS, when set, decides instead.
        local meter=""
        if [ "${TUNE:-0}" = 1 ]; then
            local lto_cxx=${BUILD_CXX:-${CXX:-g++}}
            if [ -z "${DAVINCI_LTO_JOBS:-}" ]; then
                local lto_jobs
                lto_jobs=$("$DPY" -I "$HERE/installer/ltomem.py" jobs --compiler "$lto_cxx" 2>"$WORK/lto-jobs.txt") \
                    && [ -n "$lto_jobs" ] && export DAVINCI_LTO_JOBS=$lto_jobs
                say "lto       jobs per link $(cat "$WORK/lto-jobs.txt")"
            else
                say "lto       jobs per link $DAVINCI_LTO_JOBS (DAVINCI_LTO_JOBS)"
            fi
            "$DPY" -I "$HERE/installer/ltomem.py" watch --compiler "$lto_cxx" --root $$ \
                --jobs "${DAVINCI_LTO_JOBS:-0}" > "$WORK/lto-memory.txt" 2>&1 &
            meter=$!
        fi
        local built=0
        with_toolset epip install -q --log "$WORK/build.log" "$ENGINE_PATH/python" || built=1
        if [ -n "$meter" ]; then
            kill -TERM "$meter" 2>/dev/null
            wait "$meter" 2>/dev/null
            say "lto       $(tail -1 "$WORK/lto-memory.txt")"
        fi
        [ "$built" = 0 ] || return 1
    fi
    # shellcheck disable=SC2086
    [ -z "$PIP_PKGS" ] || epip install -q $PIP_PKGS || return 1
}

# system_runtimes(): run-times chosen "system" alongside a conda environment.
system_runtimes() {
    [ -n "$SYSTEM_PKGS" ] || return 0
    local cmd
    if command -v apt-get >/dev/null; then cmd="apt-get install -y -q"
    elif command -v dnf >/dev/null; then cmd="dnf install -y -q"
    elif command -v yum >/dev/null; then cmd="yum install -y -q"
    else warn "no package manager for: $SYSTEM_PKGS"; return 0; fi
    if ! is_root; then
        say "system    not root: ask your administrator to run:  $(as_root "$cmd $SYSTEM_PKGS")"
        return 0
    fi
    case "$cmd" in apt-get*) run apt-get update -q || return 1 ;; esac
    # shellcheck disable=SC2086
    run $cmd $SYSTEM_PKGS
}

finish() {
    local site tool
    EPY=$PREFIX/bin/python
    site=$("$EPY" -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])') || return 1
    local defaults=() item
    for item in "${ENGINE_ENV[@]}"; do
        defaults+=(--env-default "$item")
        # the temporary folder accepted for the engine exists from the start
        case "$item" in TMPDIR=*) mkdir -p "${item#TMPDIR=}" || return 1 ;; esac
    done
    "$EPY" -I "$HERE/installer/plan.py" preload --prefix "$PREFIX" --site "$site" "${defaults[@]}" || return 1
    # shellcheck disable=SC2016  # $PATH is for the shell that sources it
    printf 'export PATH="%s/bin:$PATH"\n' "$PREFIX" > "$PREFIX/activate"
    if [ -n "$LINK_BIN" ]; then
        mkdir -p "$LINK_BIN"
        for tool in "$PREFIX"/bin/davinci-*; do
            [ -x "$tool" ] && ln -sf "$tool" "$LINK_BIN/$(basename "$tool")"
        done
    fi
    cp "$WORK/plan.sh" "$PREFIX/install-plan.sh"
    cp "$ANSWERS" "$PREFIX/install.conf"
    [ -f "$WORK/build.log" ] && cp "$WORK/build.log" "$PREFIX/build.log"
    return 0
}

verify() {
    say "== verify"
    "$EPY" -I -c 'import davinci; print("davinci", davinci.__version__)' || return 1
    # --help prints its usage (exit 0; builds before the fix exit 2): the
    # usage text is the verdict, not the status. A missing library prints
    # the loader's error instead.
    local usage
    usage=$("$PREFIX/bin/davinci-lyrdb2layout" --help 2>&1)
    case "$usage" in
        *usage:*) say "davinci-lyrdb2layout OK" ;;
        *) printf '%s\n' "$usage" | head -3 >&2
           warn "davinci-lyrdb2layout does not run"; return 1 ;;
    esac
    # What the engine itself picks on this machine (threads, memory budget,
    # devices), recorded in the machine profile beside the install: with each
    # OpenCL device's launch facts (compute units, work-group and local
    # memory limits, vector widths, NVIDIA compute capability and warp size),
    # each CUDA device's (compute capability, launch limits, and whether its
    # kernels read pageable host memory: HMM / UVM), what the build decided
    # about the CUDA routes (its probe found nvcc and the cards: the kernels
    # compiled for them, or why not; the package's cuda-routes.txt), and the
    # device lane measured once for this build where the machine has a GPU
    # (every route it offers, in a child process; a run then starts with the
    # evidence).
    (cd "$WORK" && "$EPY" -I - "$WORK/engine.json" <<'PY'
import json
import sys
out = {}
FACTS = ("name", "compute_units", "memory_bytes", "max_alloc_bytes", "max_work_group",
         "local_memory_bytes", "preferred_int_width", "native_int_width",
         "preferred_long_width", "native_long_width", "compute_capability", "warp_size")
CUDA_FACTS = ("name", "compute_units", "memory_bytes", "compute_capability", "driver_version",
              "max_work_group", "local_memory_bytes", "warp_size", "pageable_memory_access",
              "managed_memory", "concurrent_managed_access")
try:
    import os
    import davinci
    import davinci.host as host
    import davinci.machine as machine
    record = os.path.join(os.path.dirname(davinci.__file__), "cuda-routes.txt")
    cuda_routes = open(record).read().strip() if os.path.exists(record) else "(no record)"
    print("CUDA routes: " + cuda_routes)
    profile = machine.probe(calibrate=False)
    budget = machine.resources(profile)
    out = {"version": davinci.__version__, "threads": host.resolve_threads(),
           "plan_gib": round(budget.plan_bytes / float(1 << 30), 1),
           "gpu_on": budget.gpu_on,
           "devices": [d.get("name") or d.get("key") for d in budget.usable_devices],
           "opencl": [{k: a.get(k) for k in FACTS} for a in profile.accelerators
                      if a.get("api") == "opencl"],
           "cuda": [{k: a.get(k) for k in CUDA_FACTS} for a in profile.accelerators
                    if a.get("api") == "cuda"],
           "cuda_routes": cuda_routes,
           "machine": profile.log_line, "resources": budget.log_lines}
    print(profile.log_line)
    print(budget.log_lines)
    try:
        from davinci import _cppgpu, _kernel
        if _cppgpu.uses_device() and _cppgpu._machine_has_gpu():
            _cppgpu.lane_ready()
            out["lane"] = _kernel.lane_choice()
            print(out["lane"].rstrip())
    except Exception as error:  # the measurement is information too
        out["lane"] = "(not measured: %r)" % (error,)
except Exception as error:  # the probe is information; the install stands
    out = {"error": repr(error)}
    print("(the machine probe did not run: %r)" % (error,))
with open(sys.argv[1], "w") as handle:
    json.dump(out, handle)
PY
    )
    "$DPY" -I "$HERE/installer/plan.py" profile --plan-json "$WORK/plan.json" \
        --engine-json "$WORK/engine.json" --out "$PREFIX/machine-profile.json" \
        && say "profile   $PREFIX/machine-profile.json"
    say "== done: source $PREFIX/activate"
    say "   a rule deck (optional): $HERE/install_pdk.sh --prefix $PREFIX <deck checkout>"
}

# logged FUNCTION: run it with its output into the log; die on failure.
logged() {
    { "$@"; } 2>&1 | tee -a "$LOG"
    local rc=${PIPESTATUS[0]}
    # 2: the plan proved unworkable on the way (after enabling repositories,
    # or at the floor check) -- the same status as a plan refused up front.
    [ "$rc" = 0 ] || die "$([ "$rc" = 2 ] && echo 2 || echo 1)" "the install stopped (exit $rc)"
}

install_environment() {
    system_runtimes && make_conda_env "$PY_VERSION" "$CONDA_PKGS" || return 1
    [ "$ACTION" = dry-run ] && return 0
    EPY=$PREFIX/bin/python
    engine && finish && verify
}

route_environment() {
    [ "$PLAN_RC" = 0 ] || die 2 "cannot install here: $PROBLEMS"
    confirm
    logged install_environment
}

# snapshot FILE: the repository files (with their sha256) and the installed
# packages, so a stop after enabling repositories can say what it changed.
snapshot() {
    local f
    {
        for f in /etc/apt/sources.list /etc/apt/sources.list.d/* /etc/yum.repos.d/*; do
            [ -f "$f" ] && printf 'file %s %s\n' "$(sha256sum < "$f" | cut -c1-64)" "$f"
        done
        if command -v dpkg-query > /dev/null; then
            dpkg-query -W -f='pkg ${Package}\n' 2>/dev/null
        elif command -v rpm > /dev/null; then
            rpm -qa --qf 'pkg %{NAME}\n' 2>/dev/null
        fi
    } > "$1"
}

# changed_since: what the enabling changed, and how to undo it (route b's stop).
# The plan from before the enabling names the repositories and their undo: the
# re-plan after it sees them enabled and names none.
changed_since() {
    snapshot "$WORK/after.txt"
    "$DPY" -I "$HERE/installer/plan.py" changes --before "$WORK/before.txt" \
        --after "$WORK/after.txt" --plan-json "$WORK/plan-before.json"
}

install_system() {
    local cmd
    if [ ${#REPO_CMDS[@]} -gt 0 ] && [ "$ACTION" = install ]; then
        snapshot "$WORK/before.txt" && cp "$WORK/plan.json" "$WORK/plan-before.json"
    fi
    for cmd in "${REPO_CMDS[@]}"; do run_sh "$cmd" || return 1; done
    if [ "$PKG_FAMILY" = apt ]; then run_sh "$REFRESH_CMD" || return 1; fi
    if [ "$ACTION" = install ]; then
        replan || true
        if [ "$META_KNOWN" != 1 ] || [ "$PLAN_RC" != 0 ]; then
            if [ "$META_KNOWN" != 1 ]; then warn "the package metadata cannot be read: see $WORK/replan.txt"
            else warn "cannot install here with these sources: $PROBLEMS"; fi
            [ -f "$WORK/before.txt" ] && changed_since
            return 2
        fi
    elif [ "$META_KNOWN" = 0 ]; then
        say "+ (then the package lists name the packages: compiler, zlib, Python with headers and venv)"
    fi
    [ -z "$MISSING_PKGS" ] || run_sh "$INSTALL_CMD" || return 1
    floor_check || return 2
    make_venv && { [ "$ACTION" = dry-run ] || { EPY=$PREFIX/bin/python; engine && finish && verify; }; }
}

# ask_repositories: route b lists the repositories it would enable and, in a
# terminal, asks before it touches them (--yes enables them, as asked for by
# --sources). Declined: nothing is changed.
ask_repositories() {
    [ ${#REPO_CMDS[@]} -gt 0 ] || return 0
    local name cmd reply
    say ""
    say "== route b would enable these repositories first:"
    for name in "${REPO_NAMES[@]}"; do say "  $name"; done
    for cmd in "${REPO_CMDS[@]}"; do say "  + $cmd"; done
    [ "$ACTION" = install ] && [ $INTERACTIVE = 1 ] || return 0
    read -r -p "Enable them? [y/N] " reply
    case "$reply" in
        [yY]*) return 0 ;;
        *) say "nothing changed: no repository enabled, nothing installed"; KEEP_WORK=0; exit 0 ;;
    esac
}

route_system() {
    if ! is_root && [ "$ACTION" = install ]; then
        die 2 "route b (system) installs packages: run it as root (sudo ./install.sh --route system), or use route c (--route commands) to get the commands"
    fi
    if [ "$PLAN_RC" != 0 ] && [ "$META_KNOWN" = 1 ]; then
        die 2 "route b cannot work here: $PROBLEMS$(sources_hint)"
    fi
    ask_repositories
    confirm
    logged install_system
}

# sources_hint: what else may work when packages are what is missing.
sources_hint() {
    case "$PROBLEMS" in
        *"in these sources"*) printf '. Use route a (--route environment), or wider sources (--sources official or thirdparty)' ;;
    esac
}

# print_commands: route c's commands, for the user to run as root.
print_commands() {
    local cmd
    say ""
    say "== route c: run these commands as root, then run ./install.sh again"
    for cmd in "${REPO_CMDS[@]}"; do say "  $(as_root "$cmd")"; done
    if [ "$META_KNOWN" = 0 ] || { [ ${#REPO_CMDS[@]} -gt 0 ] && [ "$PKG_FAMILY" = apt ]; }; then
        say "  $(as_root "$REFRESH_CMD")"
    fi
    if [ "$META_KNOWN" = 1 ]; then
        say "  $(as_root "$INSTALL_CMD")"
    else
        say "  (the package lists are read first: the next ./install.sh names the packages)"
    fi
}

install_commands() {
    floor_check || return 2
    make_venv && { [ "$ACTION" = dry-run ] || { EPY=$PREFIX/bin/python; engine && finish && verify; }; }
}

route_commands() {
    if [ -n "$MISSING_PKGS" ] || [ "$META_KNOWN" = 0 ] || [ ${#REPO_CMDS[@]} -gt 0 ]; then
        if [ "$PLAN_RC" != 0 ] && [ "$META_KNOWN" = 1 ]; then
            die 2 "route c cannot work here: $PROBLEMS$(sources_hint)"
        fi
        print_commands
        if [ "$ACTION" = install ]; then
            mkdir -p "$(dirname "$DEFAULT_CONFIG")" && cp "$ANSWERS" "$DEFAULT_CONFIG" \
                && say "  (your answers are saved in $DEFAULT_CONFIG: the next run asks nothing already answered)"
            KEEP_WORK=0
            exit 3
        fi
        say "+ (then, on the next run: the build floor check, a venv in $PREFIX, the engine, verify)"
        return 0
    fi
    [ "$PLAN_RC" = 0 ] || die 2 "cannot install here: $PROBLEMS"
    confirm
    logged install_commands
}

main() {
    parse_args "$@"
    basics
    DPY=$(detector_python) || bootstrap_python \
        || die 2 "no Python 3.6+ to run the hardware detection, and none could be fetched. Add one: $(as_root "$(command -v apt-get >/dev/null && echo 'apt-get install -y python3' || echo 'dnf install -y python3')")"
    if [ "$ACTION" = report ]; then
        "$DPY" -I "$HERE/installer/plan.py" report "${PASS[@]}" --work "$WORK"
        exit $?
    fi
    if [ $INTERACTIVE = 1 ]; then plan_now --interactive; else plan_now; fi
    case "$ROUTE" in
        environment) route_environment ;;
        system) route_system ;;
        commands) route_commands ;;
        *) die 2 "the planner gave no route" ;;
    esac
    if [ "$ACTION" = dry-run ]; then
        say "+ (then: the engine ($ENGINE_KIND), ${PIP_PKGS:+$PIP_PKGS, }the run-time preload, verify, the machine profile)"
        exit 0
    fi
    cp "$LOG" "$PREFIX/install.log"
    KEEP_WORK=0
}

main "$@"
