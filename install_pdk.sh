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
# Install ONE rule deck into the Davinci environment install.sh made (optional).
# The deck comes from a checkout or a wheel you already have; this script never
# clones or downloads one:
#
#     ./install_pdk.sh ../davinci_IHP_PDK          # into ~/davinci (or /opt/davinci as root)
#     ./install_pdk.sh --prefix DIR ../davinci_gf180
#     ./install_pdk.sh --dry-run ../davinci_IHP_PDK
#
# The deck is installed with the environment's own Python and nothing else
# (pip --no-deps: Davinci and numpy are already there). Its command
# (davinci-drc-<pdk>) is linked where install.sh linked Davinci's commands, if
# it did (root mode: /usr/local/bin), and its --version is printed.
#
# Options:
#   --prefix DIR               the Davinci environment (default ~/davinci, or
#                              ~/davinci-env when ~/davinci is the clone, or
#                              /opt/davinci when run as root)
#   --link-bin DIR | --no-link where to link the deck's command (default: where
#                              install.sh linked davinci-lyrdb2layout, if anywhere)
#   --dry-run                  print every command, run nothing
#   --help
#
# Exit status: 0 installed (or dry run done), 1 a step failed, 2 no Davinci
# environment there, or the options cannot work.
set -uo pipefail

PREFIX=""; DECK=""; LINK_BIN=""; NO_LINK=0; DRY=0

say()  { printf '%s\n' "$*"; }
warn() { printf 'install_pdk.sh: %s\n' "$*" >&2; }
die()  { warn "$2"; exit "$1"; }
usage() { sed -n '/^# Install ONE rule deck/,/^set -uo/p' "$0" | sed '$d; s/^# \{0,1\}//'; }

# run CMD...: print it; execute unless this is a dry run.
run() {
    printf '+ %s\n' "$*"
    [ $DRY = 1 ] && return 0
    "$@"
}

parse_args() {
    while [ $# -gt 0 ]; do
        case "$1" in
            --prefix) PREFIX=$2; shift ;;
            --link-bin) LINK_BIN=$2; shift ;;
            --no-link) NO_LINK=1 ;;
            --dry-run) DRY=1 ;;
            --help|-h) usage; exit 0 ;;
            -*) die 2 "unknown option: $1 (see --help)" ;;
            *) [ -z "$DECK" ] || die 2 "one deck at a time (got '$DECK' and '$1')"; DECK=$1 ;;
        esac
        shift
    done
    [ -n "$DECK" ] || die 2 "name the deck: a checkout folder or a wheel (see --help)"
}

# environment(): the Davinci environment install.sh made, or stop.
environment() {
    if [ -z "$PREFIX" ]; then
        [ "$(id -u)" = 0 ] && PREFIX=/opt/davinci || PREFIX=$HOME/davinci
        # install.sh uses ~/davinci-env when ~/davinci is the clone
        [ "$PREFIX" = "$HOME/davinci" ] && [ ! -f "$PREFIX/install-plan.sh" ] && [ -f "$HOME/davinci-env/install-plan.sh" ] \
            && PREFIX=$HOME/davinci-env
    fi
    PREFIX=$(realpath -m "$PREFIX")
    EPY=$PREFIX/bin/python
    [ -f "$PREFIX/install-plan.sh" ] && [ -x "$EPY" ] \
        || die 2 "no Davinci environment at $PREFIX (install Davinci first with ./install.sh, or pass --prefix)"
    "$EPY" -I -c 'import davinci' 2>/dev/null || die 2 "the environment at $PREFIX has no working davinci"
    [ $DRY = 1 ] || [ -w "$PREFIX" ] || die 2 "cannot write to $PREFIX: run as its owner (root mode: sudo)"
    say "davinci   $("$EPY" -I -c 'import davinci; print(davinci.__version__)') in $PREFIX"
}

# the_deck(): an existing checkout folder (with pyproject.toml) or wheel file.
the_deck() {
    if [ -d "$DECK" ]; then
        [ -f "$DECK/pyproject.toml" ] \
            || die 2 "$DECK has no pyproject.toml: decks 1.1.0 and newer are installable packages"
    elif [ -f "$DECK" ]; then
        case "$DECK" in *.whl) ;; *) die 2 "$DECK is not a wheel (.whl) or a checkout folder" ;; esac
    else
        die 2 "no such deck checkout or wheel: $DECK"
    fi
    DECK=$(realpath "$DECK")
    # the distribution name: a wheel's file name starts with it; a checkout's pyproject declares it
    if [ -d "$DECK" ]; then
        NAME=$(sed -n 's/^name *= *"\([^"]*\)".*/\1/p' "$DECK/pyproject.toml" | head -1)
    else
        NAME=$(basename "$DECK"); NAME=${NAME%%-*}
    fi
    [ -n "$NAME" ] || die 2 "cannot read the deck's package name from $DECK"
}

# link_target(): where install.sh linked Davinci's commands, unless overridden.
link_target() {
    [ $NO_LINK = 1 ] && { LINK_BIN=""; return; }
    [ -n "$LINK_BIN" ] && return
    local dir
    for dir in /usr/local/bin "$HOME/.local/bin"; do
        if [ "$(readlink "$dir/davinci-lyrdb2layout" 2>/dev/null)" = "$PREFIX/bin/davinci-lyrdb2layout" ]; then
            LINK_BIN=$dir; return
        fi
    done
}

main() {
    parse_args "$@"
    environment
    the_deck
    link_target
    say "deck      $NAME from $DECK"
    export PIP_DEFAULT_TIMEOUT=60 PIP_ROOT_USER_ACTION=ignore
    run "$EPY" -I -m pip install --no-input --no-deps -q "$DECK" || die 1 "the deck install failed"
    [ $DRY = 1 ] && { say "+ (then: link its command${LINK_BIN:+ into $LINK_BIN}, print its --version)"; exit 0; }
    "$EPY" -I -m pip check >/dev/null 2>&1 || warn "pip check reports a missing requirement: $("$EPY" -I -m pip check 2>&1 | head -2)"
    # the deck's own console commands, from its installed metadata
    local cmds cmd first=""
    cmds=$("$EPY" -I -c 'import importlib.metadata as m, sys
print(" ".join(e.name for e in m.distribution(sys.argv[1]).entry_points if e.group == "console_scripts"))' "$NAME") \
        || die 1 "cannot read the installed deck $NAME"
    [ -n "$cmds" ] || die 1 "the deck $NAME installs no command"
    for cmd in $cmds; do
        [ -x "$PREFIX/bin/$cmd" ] || die 1 "$PREFIX/bin/$cmd is missing after the install"
        [ -n "$LINK_BIN" ] && { run ln -sf "$PREFIX/bin/$cmd" "$LINK_BIN/$cmd" || die 1 "cannot link into $LINK_BIN"; }
        say "command   $cmd"
        "$PREFIX/bin/$cmd" --version || die 1 "$cmd --version failed"
        first=${first:-$cmd}
    done
    say "== done: source $PREFIX/activate, then $first --path=design.gds --run_dir=drc_out"
}

main "$@"
