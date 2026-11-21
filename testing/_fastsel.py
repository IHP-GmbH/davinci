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
"""The fast subset of the suite: a pinned list, not a `-k` expression.

WHY A PINNED FILE. The whole suite takes about twenty-four minutes on
the cpu and about forty on the device, which is too long to sit in an
edit loop and too long for CI -- and a gate people route around
protects nothing. So there are two sizes of the same suite: a fast
subset that runs in under three minutes and is what CI and every
development cycle use, and the full suite, which is unchanged and runs
at a milestone and before any merge to `main`.

The subset is a FILE of test ids, committed beside the tests. It is not
a ``-k`` expression, because an expression drifts silently: it keeps
matching after the thing it meant to name has been renamed, and nobody
finds out. And it is not a marker, because a marker spread over three
and a half thousand test functions cannot be reviewed -- you cannot see
what is in the set without collecting it, and you cannot diff a change
to it.

WHAT IS PINNED IS THE FUNCTION, NOT THE CASE. An entry names a test
function; every parametrised case of that function is in the set. The
alternative -- pinning ``[case]`` ids -- puts a command in the set with
some of its cases missing, which is a gate that reports green on a
command it half ran, and it breaks every time a parameter list grows.

DRIFT IS AN ERROR, NOT A WARNING. An entry that matches nothing fails
the run and names itself. That is the whole point of pinning: a
selection that quietly stops selecting is worse than no selection,
because the gate still reports green. A rename is exactly when you want
to be told, and the fix is one line in the file.

HOW THE SET WAS CHOSEN is in the header of the file itself, with the
numbers it achieved. It is not "the fastest tests" -- it is a greedy
walk by marginal coverage per second, so that the set buys the most
lines it can inside its budget.
"""

import os

import pytest


#: The pinned list, beside this module.
SELECTION_FILE = "fast_selection.txt"


def selection_path(rootdir):
    """Where the pinned list lives.

    Parameters
    ----------
    rootdir : pathlib.Path or str
        The session rootdir -- the repository root.

    Returns
    -------
    str
        Absolute path to the selection file.
    """
    return os.path.join(str(rootdir), "testing", SELECTION_FILE)


def load(path):
    """Read the pinned list.

    Parameters
    ----------
    path : str
        Path to the selection file.

    Returns
    -------
    set of str
        Test ids, each relative to ``testing/`` and without any
        parametrisation suffix.

    Raises
    ------
    pytest.UsageError
        When the file is absent. A missing selection is not an empty
        selection and it is not the whole suite: it means the run was
        asked for a subset that does not exist, and running everything
        instead would report a fast gate that took twenty-four minutes.
    """
    if not os.path.isfile(path):
        raise pytest.UsageError(
            f"--fast asked for the pinned selection at {path}, which does "
            "not exist. The fast subset is a committed file; regenerate it "
            "rather than falling back to the whole suite."
        )
    out = set()
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.split("#", 1)[0].strip()
            if line:
                out.add(line)
    if not out:
        raise pytest.UsageError(
            f"the pinned selection at {path} names no tests")
    return out


def function_id(item, rootdir):
    """The id of an item's test FUNCTION, without its parametrisation.

    Parameters
    ----------
    item : pytest.Item
        A collected item.
    rootdir : pathlib.Path or str
        The session rootdir.

    Returns
    -------
    str
        e.g. ``unit/test_layer.py::TestArea::test_a_square``.

    Notes
    -----
    Relative to ``testing/`` rather than to the rootdir, so the file
    reads as the tree does and does not repeat ``testing/`` on every
    one of its lines.
    """
    base = os.path.join(str(rootdir), "testing") + os.sep
    path, _, rest = item.nodeid.partition("::")
    abspath = os.path.join(str(rootdir), path)
    rel = abspath[len(base):] if abspath.startswith(base) else path
    rel = rel.replace(os.sep, "/")
    rest = rest.split("[", 1)[0]
    return f"{rel}::{rest}" if rest else rel


def apply(config, items):
    """Cut the collected items down to the pinned set, in place.

    Parameters
    ----------
    config : pytest.Config
        The session config.
    items : list of pytest.Item
        Everything collected so far, filtered in place.

    Returns
    -------
    list of pytest.Item
        The items that were dropped, for the caller to report as
        deselected.

    Raises
    ------
    pytest.UsageError
        When an entry of the pinned list matched nothing, in a run
        that collected the module that entry names.

    Notes
    -----
    STALENESS IS MEASURED AGAINST WHAT WAS COLLECTED, not against what
    survives this filter, so that a cpu run does not call a device-only
    entry stale and a device run does not call a cpu-only one stale.
    """
    path = selection_path(config.rootdir)
    pinned = load(path)
    present = {}
    for item in items:
        present.setdefault(function_id(item, config.rootdir), []).append(item)
    modules = {fid.split("::", 1)[0] for fid in present}

    # ONLY WITHIN THE MODULES THIS RUN COLLECTED. `pytest
    # testing/unit/test_layer.py --fast` is a legitimate thing to type
    # while narrowing something down, and under a whole-tree rule every
    # entry naming another module would read as "stale". An entry whose
    # MODULE was never collected is outside this run's scope; an entry
    # whose module WAS collected and whose function is not in it is
    # drift, and that is the case worth failing on.
    stale = sorted(e for e in pinned - set(present)
                   if e.split("::", 1)[0] in modules)
    if stale:
        shown = "\n  ".join(stale[:20])
        more = "" if len(stale) <= 20 else f"\n  ... and {len(stale) - 20} more"
        raise pytest.UsageError(
            f"{len(stale)} entries of {path} match nothing that was "
            f"collected -- the selection has drifted from the tests:\n"
            f"  {shown}{more}\n"
            "Fix the entries (a rename) or regenerate the selection (a "
            "deletion). Do not delete the check."
        )

    keep, drop = [], []
    for item in items:
        fid = function_id(item, config.rootdir)
        # THE DEVICE PROOFS ARE NEVER CUT. testing/gpu/ is the only
        # thing in the tree that answers "did the gpu do the work" --
        # re-running the same tests on the device cannot, because a
        # silent fall back to the host gives the same answers. A fast
        # device gate without them is a fast gate that has stopped
        # asking its own question. They cost seconds; there is nothing
        # to save by dropping them, and they are not collected at all
        # in a cpu run.
        if fid.startswith("gpu/") or fid in pinned:
            keep.append(item)
        else:
            drop.append(item)
    items[:] = keep
    return drop
