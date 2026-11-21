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
# Install davinci into ONE environment, chosen for this machine's hardware.
# Run it from an engine checkout or from an unpacked release bundle (this
# script, installer/ and wheels/). It installs Davinci only: a rule deck is
# installed from its own checkout into that environment afterwards, with
# ./install_pdk.sh <deck checkout> (optional).
#
#     ./install.sh --report             # what this machine has and would get
#     ./install.sh --dry-run            # the plan and every command, run nothing
#     ./install.sh                      # install (asks the run-time questions)
#     sudo ./install.sh --mode root     # system packages + /opt/davinci
#
# Modes. USER (the default without root): everything goes into the
# environment (default ~/davinci): Python, the engine (with numpy, its one
# run-time dependency) and any optional run-time chosen "local" (from
# conda-forge). The engine needs no GPU framework: a GPU run is the same
# C++ route plus an optional OpenCL lane, which only needs the OpenCL
# loader (the "opencl" run-time below) and the vendor's driver. ROOT: optional
# run-times chosen "system" come from the package manager, the environment
# defaults to /opt/davinci and its commands are linked into /usr/local/bin.
# Drivers are never installed: a GPU without its driver is reported.
#
# Options (all optional):
#   --mode user|root           default: root when run as root, else user
#   --prefix DIR               the environment (default ~/davinci, /opt/davinci)
#   --env auto|conda|venv      conda: a micromamba environment (default; it can
#                              hold the run-times); venv: a system Python 3.10+
#   --python 3.10..3.14        the environment's Python
#   --runtimes local|system|skip    one answer for every optional run-time
#   --runtime NAME=CHOICE      per run-time (opencl); repeatable
#   --wheelhouse DIR           prebuilt wheels (default ./wheels beside this)
#   --source DIR               engine checkout for a source build (default:
#                              this script's folder when it is a checkout)
#   --link-bin DIR | --no-link where to link the commands (root default
#                              /usr/local/bin; user: none)
#   --report | --dry-run | --yes (no questions) | --help
#
# Exit status: 0 installed (or report / dry run done), 1 a step failed (the
# log is kept and named), 2 this machine or these options cannot work.
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MODE=""; PREFIX=""; ENV_CHOICE=auto; PYV=""; RUNTIMES=""
RUNTIME_ARGS=(); WHEELHOUSE=""; SOURCE=""; LINK_BIN=""; NO_LINK=0
ACTION=install; YES=0
MICROMAMBA_URL=https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64

say()  { printf '%s\n' "$*"; }
warn() { printf 'install.sh: %s\n' "$*" >&2; }
die()  { warn "$2"; [ -n "${LOG:-}" ] && warn "log: $LOG"; exit "$1"; }
usage() { sed -n '/^# Install davinci/,/^set -uo/p' "$0" | sed '$d; s/^# \{0,1\}//'; }

# run CMD...: print it; execute unless this is a dry run.
run() {
    printf '+ %s\n' "$*"
    [ "$ACTION" = dry-run ] && return 0
    "$@"
}

parse_args() {
    while [ $# -gt 0 ]; do
        case "$1" in
            --mode) MODE=$2; shift ;;          --prefix) PREFIX=$2; shift ;;
            --env) ENV_CHOICE=$2; shift ;;     --python) PYV=$2; shift ;;
            --runtimes) RUNTIMES=$2; shift ;;
            --runtime) RUNTIME_ARGS+=(--runtime "$2"); shift ;;
            --wheelhouse) WHEELHOUSE=$2; shift ;;  --source) SOURCE=$2; shift ;;
            --deck) die 2 "install.sh installs Davinci only; install a rule deck afterwards with ./install_pdk.sh <deck checkout> (or: source <prefix>/activate, then pip install <deck checkout>)" ;;
            --link-bin) LINK_BIN=$2; shift ;;
            --no-link) NO_LINK=1 ;;            --report) ACTION=report ;;
            --dry-run) ACTION=dry-run ;;       --yes|-y) YES=1 ;;
            --help|-h) usage; exit 0 ;;
            *) die 2 "unknown option: $1 (see --help)" ;;
        esac
        shift
    done
}

# defaults(): fill what the user did not say, from the machine and the bundle.
defaults() {
    [ "$(uname -s)" = Linux ] || die 2 "only Linux is supported (this is $(uname -s))"
    [ "$(uname -m)" = x86_64 ] || die 2 "only x86-64 is supported (this is $(uname -m))"
    if [ -z "$MODE" ]; then
        if [ "$(id -u)" = 0 ]; then MODE=root; else MODE=user; fi
    fi
    if [ "$MODE" = root ] && [ "$(id -u)" != 0 ] && [ "$ACTION" = install ]; then
        die 2 "--mode root needs root: run it with sudo, or use --mode user"
    fi
    [ -n "$PREFIX" ] || { [ "$MODE" = root ] && PREFIX=/opt/davinci || PREFIX=$HOME/davinci; }
    PREFIX=$(realpath -m "$PREFIX")
    [ -n "$WHEELHOUSE" ] || { [ -d "$HERE/wheels" ] && WHEELHOUSE=$HERE/wheels; }
    [ -n "$SOURCE" ] || { [ -f "$HERE/python/setup.py" ] && SOURCE=$HERE; }
    [ "$MODE" = root ] && [ $NO_LINK = 0 ] && [ -z "$LINK_BIN" ] && LINK_BIN=/usr/local/bin
    [ $NO_LINK = 1 ] && LINK_BIN=""
    WORK=$(mktemp -d "${TMPDIR:-/tmp}/davinci-install.XXXXXX") || die 1 "no temporary folder"
    LOG=$WORK/install.log
    # A report or a dry run leaves nothing behind; a failed install keeps its log.
    trap '[ "$ACTION" = install ] || rm -rf "$WORK"' EXIT
}

# fetch URL FILE: curl or wget, with a time limit (a blocked host hangs).
fetch() {
    if command -v curl >/dev/null; then
        run curl -fsSL --retry 3 --connect-timeout 20 --max-time 600 -o "$2" "$1"
    elif command -v wget >/dev/null; then
        run wget -q --tries=3 --timeout=60 -O "$2" "$1"
    else
        die 2 "neither curl nor wget is installed: needed to download micromamba"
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
    [ -x "$PREFIX/bin/python" ] && { say "$PREFIX/bin/python"; return 0; }
    return 1
}

# bootstrap_python(): no Python at all -- root: the package manager's;
# user: a micromamba environment with Python first (the plan adds the rest).
bootstrap_python() {
    warn "no Python 3.6+ found; installing one to run the hardware detection"
    if [ "$MODE" = root ]; then
        if command -v apt-get >/dev/null; then run apt-get update -q && run apt-get install -y -q python3
        elif command -v dnf >/dev/null; then run dnf install -y -q python3
        elif command -v yum >/dev/null; then run yum install -y -q python3
        elif command -v zypper >/dev/null; then run zypper --non-interactive install python3
        elif command -v pacman >/dev/null; then run pacman -S --needed --noconfirm python
        else die 2 "no known package manager to install Python"; fi
    else
        make_conda_env "${PYV:-3.12}" ""
    fi
}

# plan(): run the planner; source its variables; stop on a problem.
plan() {
    local args=(--mode "$MODE" --prefix "$PREFIX" --env "$ENV_CHOICE")
    [ -n "$PYV" ] && args+=(--python "$PYV")
    [ -n "$RUNTIMES" ] && args+=(--runtimes "$RUNTIMES")
    [ -n "$WHEELHOUSE" ] && args+=(--wheelhouse "$WHEELHOUSE")
    [ -n "$SOURCE" ] && args+=(--source "$SOURCE")
    args+=("${RUNTIME_ARGS[@]}")
    PLAN_ARGS=("${args[@]}")
    if [ "$ACTION" = report ]; then
        "$DPY" -I "$HERE/installer/plan.py" report "${args[@]}"; exit $?
    fi
    [ -t 0 ] && [ $YES = 0 ] && [ "$ACTION" = install ] && args+=(--interactive)
    "$DPY" -I "$HERE/installer/plan.py" plan "${args[@]}" --out "$WORK/plan.sh"
    local rc=$?
    [ -f "$WORK/plan.sh" ] || die 2 "the planner failed (exit $rc)"
    # shellcheck disable=SC1091
    . "$WORK/plan.sh"
    [ $rc = 0 ] || die 2 "cannot install here: $PROBLEMS"
    say "commands  ${LINK_BIN:+linked into $LINK_BIN}${LINK_BIN:-in $PREFIX/bin}"
}

confirm() {
    [ "$ACTION" = install ] && [ -t 0 ] && [ $YES = 0 ] || return 0
    local reply
    read -r -p "Install now? [Y/n] " reply
    case "$reply" in [nN]*) say "nothing installed"; exit 0 ;; esac
}

# system_packages(): root installs them; a user gets the command to hand on.
system_packages() {
    [ -n "$SYSTEM_PKGS" ] || return 0
    # shellcheck disable=SC2086
    set -- $SYSTEM_PKGS
    local cmd
    if command -v apt-get >/dev/null; then cmd="apt-get install -y -q"
    elif command -v dnf >/dev/null; then cmd="dnf install -y -q"
    elif command -v yum >/dev/null; then cmd="yum install -y -q"
    elif command -v zypper >/dev/null; then cmd="zypper --non-interactive install"
    elif command -v pacman >/dev/null; then cmd="pacman -S --needed --noconfirm"
    else warn "no package manager for: $*"; return 0; fi
    if [ "$MODE" != root ]; then
        say "system    not root: ask your administrator to run:  sudo $cmd $*"
        return 0
    fi
    case "$cmd" in apt-get*) run apt-get update -q || return 1 ;; esac
    # shellcheck disable=SC2086
    run $cmd "$@"
}

# make_conda_env VERSION PACKAGES: create (or update) the micromamba environment.
make_conda_env() {
    local mm=$PREFIX/libexec/micromamba
    [ -x "$mm" ] || { mm=$WORK/micromamba; [ -x "$mm" ] || { fetch "$MICROMAMBA_URL" "$mm" && run chmod +x "$mm"; } || return 1; }
    export MAMBA_ROOT_PREFIX=$WORK/mamba
    local verb=create
    [ -d "$PREFIX/conda-meta" ] && verb=install
    # shellcheck disable=SC2086
    run "$mm" "$verb" -y -q -p "$PREFIX" -c conda-forge --override-channels \
        "python=$1" pip $2 || return 1
    if [ "$ACTION" = install ] && [ "$mm" != "$PREFIX/libexec/micromamba" ]; then
        mkdir -p "$PREFIX/libexec" && cp "$mm" "$PREFIX/libexec/micromamba"
    fi
    MM=$PREFIX/libexec/micromamba
}

# newest_python(): the newest Python 3.10-3.14 with venv (after root mode
# installed one).
newest_python() {
    local v
    for v in 3.14 3.13 3.12 3.11 3.10; do
        if command -v "python$v" >/dev/null && "python$v" -I -c 'import venv, ensurepip' 2>/dev/null; then
            command -v "python$v"; return 0
        fi
    done
    [ "$ACTION" = dry-run ] && { say "python3.X"; return 0; }
    warn "no Python 3.10-3.14 with venv after installing: $SYSTEM_PKGS"; return 1
}

environment() {
    if [ "$ENV_KIND" = conda ]; then
        make_conda_env "$PY_VERSION" "$CONDA_PKGS" || return 1
    elif [ ! -x "$PREFIX/bin/python" ]; then
        [ -n "$PY_PATH" ] || PY_PATH=$(newest_python) || return 1
        run "$PY_PATH" -I -m venv "$PREFIX" || return 1
        run "$PREFIX/bin/python" -I -m pip install -q --upgrade pip || return 1
    fi
    EPY=$PREFIX/bin/python
    [ "$ENGINE_KIND" = pending ] && [ "$ACTION" = install ] && { replan_engine || return 1; }
    return 0
}

# replan_engine(): the engine for the Python root mode just installed. Only the
# engine's variables are taken: the run-time choices were made and acted on.
replan_engine() {
    local version
    version=$("$EPY" -I -c 'import sys; print("%d.%d" % sys.version_info[:2])') || return 1
    "$DPY" -I "$HERE/installer/plan.py" plan "${PLAN_ARGS[@]}" --python "$version" \
        --out "$WORK/plan2.sh" >/dev/null || { warn "no engine for Python $version"; return 1; }
    eval "$(grep -E '^(ENGINE_KIND|ENGINE_PATH|BUILD_JOBS|PY_VERSION)=' "$WORK/plan2.sh")"
    say "engine    $ENGINE_KIND for Python $version: ${ENGINE_PATH##*/}"
}

# epip ARGS: pip of the environment (inside conda's activation for builds).
epip() {
    if [ "$ENV_KIND" = conda ]; then
        run env MAMBA_ROOT_PREFIX="$WORK/mamba" "$PREFIX/libexec/micromamba" run -p "$PREFIX" \
            python -I -m pip --no-input "$@"
    else
        run "$EPY" -I -m pip --no-input "$@"
    fi
}

# python_packages(): the engine (a wheel, or a source build; pip brings numpy,
# its one run-time dependency) and the pip packages of the run-times chosen
# "local" in a venv.
python_packages() {
    # The environment is ours alone: pip's warning about running as root (a
    # root-mode install, or a container) does not apply to it.
    export PIP_DEFAULT_TIMEOUT=60 PIP_ROOT_USER_ACTION=ignore
    if [ "$ENGINE_KIND" = wheel ]; then
        epip install -q "$ENGINE_PATH" || return 1
    else
        # DAVINCI_BUILD_JOBS, when set, overrides the planned count (as for build.sh)
        local jobs=${DAVINCI_BUILD_JOBS:-$BUILD_JOBS}
        say "engine    building from source with $jobs compilers (~10 min on 6 CPUs)"
        DAVINCI_BUILD_JOBS=$jobs epip install -q "$ENGINE_PATH/python" || return 1
    fi
    # shellcheck disable=SC2086
    [ -z "$PIP_PKGS" ] || epip install -q $PIP_PKGS || return 1
}

finish() {
    local site
    site=$("$EPY" -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])') || return 1
    "$EPY" -I "$HERE/installer/plan.py" preload --prefix "$PREFIX" --site "$site" || return 1
    printf 'export PATH="%s/bin:$PATH"\n' "$PREFIX" > "$PREFIX/activate"
    if [ -n "$LINK_BIN" ]; then
        local tool
        for tool in "$PREFIX"/bin/davinci-*; do
            [ -x "$tool" ] && ln -sf "$tool" "$LINK_BIN/$(basename "$tool")"
        done
    fi
    cp "$WORK/plan.sh" "$PREFIX/install-plan.sh"
}

verify() {
    say "== verify"
    "$EPY" -I -c 'import davinci; print("davinci", davinci.__version__)' || return 1
    # --help exits 2 after printing its usage; a missing library prints the
    # loader's error instead.
    local usage
    usage=$("$PREFIX/bin/davinci-lyrdb2layout" --help 2>&1)
    case "$usage" in
        *usage:*) say "davinci-lyrdb2layout OK" ;;
        *) printf '%s\n' "$usage" | head -3 >&2
           warn "davinci-lyrdb2layout does not run"; return 1 ;;
    esac
    "$EPY" -I -c 'import davinci.machine as m; print(m.probe(calibrate=False))' 2>/dev/null \
        || say "(this engine version has no machine probe)"
    say "== done: source $PREFIX/activate"
    say "   a rule deck (optional): $HERE/install_pdk.sh --prefix $PREFIX <deck checkout>"
}

main() {
    parse_args "$@"
    defaults
    DPY=$(detector_python) || { [ "$ACTION" = install ] && bootstrap_python && DPY=$(detector_python); } \
        || die 2 "no Python 3.6+ to run the hardware detection (install python3, or run with --mode user)"
    plan
    [ "$ACTION" = report ] && exit 0
    confirm
    {
        system_packages && environment && { [ "$ACTION" = dry-run ] || {
            python_packages && finish && verify; }; }
    } 2>&1 | tee "$LOG"
    local rc=${PIPESTATUS[0]}
    if [ "$ACTION" = dry-run ]; then
        say "+ (then: the engine ($ENGINE_KIND), ${PIP_PKGS:+$PIP_PKGS, }the run-time preload, verify)"
        exit 0
    fi
    [ "$rc" = 0 ] || die 1 "the install stopped (exit $rc)"
    cp "$LOG" "$PREFIX/install.log"
    rm -rf "$WORK"
}

main "$@"
