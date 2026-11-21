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
# Add a SECOND self-hosted runner slot, dedicated to cheap "waiter" jobs.
# RUN THIS ON THE RUNNER HOST ITSELF, as the user that owns the existing
# runner.
#
# WHY THIS EXISTS
# ---------------
# The pool has exactly ONE org-level runner, shared by every davinci
# repository. `PDK regressions` dispatches each deck's `drc.yml` and then
# WAITS for it -- and both the waiter and the deck run ask for
# [self-hosted, linux, x64]. So the waiter held the only slot while
# starving the very run it was waiting for: a guaranteed deadlock, three
# legs deep, on every single run. See the `runs-on` note in
# .github/workflows/pdk_regressions.yml for the full account.
#
# The workflow now defaults to NOT waiting, which keeps it honest on a
# one-slot pool but costs the verdict: it reports that the decks were
# dispatched, not whether they passed. This script buys the verdict back.
#
# WHAT IT ADDS
# ------------
# A REPOSITORY-level runner on mabrains/davinci carrying an extra label,
# `ci-waiter`. The waiter job targets that label, so it can never occupy
# the org runner the deck runs need. The job only polls an API, so the
# second slot costs approximately no CPU and no memory -- it will not
# compete with anything else scheduled on the box.
#
# HOW TO GET A TOKEN
# ------------------
# A personal access token generally CANNOT mint one -- the REST endpoint
# needs `administration:write` and returns 403 without it. Use the web UI:
#
#     https://github.com/mabrains/davinci/settings/actions/runners/new
#
# and copy the value shown after `--token`. It expires in one hour.
#
# AFTER RUNNING THIS
# ------------------
# In .github/workflows/pdk_regressions.yml:
#   * runs-on:  [self-hosted, linux, x64, ci-waiter]
#   * WAIT:     default to 'true'
# and drop `max-parallel: 1` if you want the three legs concurrent again
# (that needs three waiter slots, so raise COUNT below to match).
#
set -euo pipefail

TOKEN="${1:-}"
if [ -z "$TOKEN" ]; then
  echo "usage: $(basename "$0") <registration-token>" >&2
  echo "get one at https://github.com/mabrains/davinci/settings/actions/runners/new" >&2
  exit 2
fi

SRC="${RUNNER_SRC:-$HOME/actions-runner}"
DST="${RUNNER_DST:-$HOME/actions-runner-waiter}"
NAME="${RUNNER_NAME:-$(hostname)-waiter}"
LABELS="${RUNNER_LABELS:-self-hosted,linux,x64,ci-waiter}"

[ -d "$SRC" ] || { echo "no existing runner at $SRC" >&2; exit 1; }
[ -d "$DST" ] && { echo "$DST already exists -- refusing to clobber" >&2; exit 1; }

# Reuse the EXISTING runner's binaries rather than downloading a release:
# this host may have no general egress, and the version that already works
# here is the version we want.
mkdir -p "$DST"
tar -C "$SRC" -cf - \
    --exclude=_work --exclude=_diag --exclude=.runner \
    --exclude=.credentials --exclude=.credentials_rsaparams \
    --exclude=.service --exclude=.path --exclude=.env . \
  | tar -C "$DST" -xf -

cd "$DST"
./config.sh --unattended --replace \
  --url "https://github.com/mabrains/davinci" \
  --token "$TOKEN" \
  --name "$NAME" \
  --labels "$LABELS" \
  --work _work

sudo ./svc.sh install "$(id -un)"
sudo ./svc.sh start
sleep 3
sudo ./svc.sh status | head -5

echo
echo "Runner '$NAME' is up with labels: $LABELS"
echo "Now set pdk_regressions.yml to runs-on [self-hosted, linux, x64, ci-waiter]"
echo "and default its 'wait' input to true."
