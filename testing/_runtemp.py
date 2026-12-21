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
"""Where a test run writes, and the clearing of it when the run passes.

``testing/conftest.py`` imports this module first thing and calls its
two functions from its own hooks; the root is chosen, and the byte-code
cache redirected, at IMPORT time, before any test module is imported.

WHY A MODULE OF ITS OWN. It needs nothing but the standard library and
pytest, so ``testing/unit/test_run_temp.py`` can load it ALONE as a
plugin (``-p _runtemp``) in the parallel runs it starts: three
interpreters that never import the engine, instead of three that import
it with the whole conftest. The hooks at the bottom are for that use only -- the
conftest does not register this module as a plugin, it calls
:func:`choose_basetemp` and :func:`clear_run_temp` itself.
"""

import glob
import hashlib
import os
import shutil
import stat
import sys
import tempfile

import pytest

# EVERYTHING a test run writes goes here, never into the source tree:
# pytest's basetemp, byte-code caches, and any artefact a benchmark
# produces. A run therefore leaves the checkout untouched, which is
# what lets the suite run against a working tree you are also
# switching branches on.
# PER CHECKOUT, NOT PER MACHINE. pytest CLEANS its basetemp at session
# start, so two runs sharing this directory delete each other's
# fixtures mid-flight -- which is what happened on 2026-09-04 with
# seven agents, seven clones and one default path: a test failed with
# "cannot open layout" on a file another session had just removed. The
# checkout's path decides the suffix, so a second clone gets a second
# directory and DAVINCI_TEST_TMP still overrides both.
# PER USER, AND OURS ALONE. The name is predictable and the byte-code
# cache below is read from it, so on a host whose temp directory several
# users share, another user who created the folder first could plant
# byte code this run would import. The user id is in the name, and
# :func:`private_root` refuses a root this user does not own outright --
# the default and a DAVINCI_TEST_TMP alike.
_HERE = os.path.dirname(os.path.abspath(__file__))
_TAG = hashlib.sha1(_HERE.encode()).hexdigest()[:8]


def private_root(path):
    """Create a run's root folder, or accept one only another user cannot write.

    Parameters
    ----------
    path : str
        The folder; created with mode 0o700 when it does not exist.

    Returns
    -------
    str
        ``path``, checked.

    Raises
    ------
    RuntimeError
        If ``path`` is a symbolic link or not a directory, is not owned by
        this user, or is writable by its group or by others. The message
        names the folder and what is wrong with it; the fix is to remove
        it (if it is not yours, ask its owner) or to point
        DAVINCI_TEST_TMP at a folder of your own.

    Notes
    -----
    THE CHECK IS ON THE FOLDER ITSELF, with ``lstat``, after it exists: a
    link is refused whatever it points to, and a folder made by anyone
    else is refused even when its mode would let this user write. What
    the run writes below it is then out of other users' reach, so the
    folders inside it are not checked again. O(1).
    """
    try:
        os.makedirs(path, mode=0o700, exist_ok=True)
    except FileExistsError:
        pass  # a dangling link, say: the check below names it
    info = os.lstat(path)
    problem = None
    if stat.S_ISLNK(info.st_mode):
        problem = "is a symbolic link"
    elif not stat.S_ISDIR(info.st_mode):
        problem = "is not a directory"
    elif info.st_uid != os.getuid():
        problem = (f"is owned by uid {info.st_uid}, not by this user "
                   f"(uid {os.getuid()})")
    elif info.st_mode & 0o022:
        problem = (f"is writable by its group or by others "
                   f"(mode {stat.S_IMODE(info.st_mode):o})")
    if problem is not None:
        raise RuntimeError(
            f"refusing the test run's temp folder {path}: it {problem}. "
            "Another user could plant files the run would read, its byte "
            "code included. Remove it, or set DAVINCI_TEST_TMP to a folder "
            "of your own that only you can write.")
    return path


def default_root():
    """The root a run takes when DAVINCI_TEST_TMP does not name one.

    Returns
    -------
    str
        ``<system temp>/davinci-tests-<uid>-<checkout tag>``.
    """
    return os.path.join(tempfile.gettempdir(),
                        f"davinci-tests-{os.getuid()}-{_TAG}")


TEST_TMP = private_root(os.environ.get("DAVINCI_TEST_TMP", default_root()))

# Set before the test modules are imported, so their .pyc files land
# outside the repository too. Shared by the workers of a parallel run:
# a .pyc is written by rename, so concurrent writers cannot corrupt it,
# and eight workers compiling 231 modules each would be pure waste.
sys.pycache_prefix = os.path.join(TEST_TMP, "pycache")
# AND FOR EVERY INTERPRETER THE RUN STARTS: the workers of a parallel run,
# and the Python a test starts itself (a child that imports the unit
# suite's helpers, a pytest run inside a test) -- each would otherwise write
# its byte code beside the source it imports, in the tree.
os.environ["PYTHONPYCACHEPREFIX"] = sys.pycache_prefix

# A WORKER OF A PARALLEL RUN GETS ITS OWN ROOT. ``pytest -n auto`` (xdist)
# starts every worker as a fresh interpreter with PYTEST_XDIST_WORKER set
# (gw0, gw1, ...), and every worker cleans the basetemp it is handed at
# session start, builds the layout fixtures, and writes its temporary
# files there -- eight workers on one root would delete each other's
# fixtures exactly as the seven agents of 2026-09-04 did. The suffix goes
# into the ENVIRONMENT as well, because the unit and tools conftests read
# DAVINCI_TEST_TMP themselves at fixture time.
WORKER = os.environ.get("PYTEST_XDIST_WORKER")
if WORKER:
    TEST_TMP = private_root(os.path.join(TEST_TMP, WORKER))
    os.environ["DAVINCI_TEST_TMP"] = TEST_TMP

# THE BASETEMP THIS MODULE CHOSE, recorded so that the end of a passing
# run removes it -- and only it: a ``--basetemp`` the caller named is
# theirs, and a worker of a parallel run is handed one by xdist. pytest's
# own end-of-run removal never fires here, because it skips a basetemp
# that was given, and this module always gives one.
_RUN_TEMP = {}


def choose_basetemp(config):
    """Give the run a basetemp under :data:`TEST_TMP` unless one was named.

    Parameters
    ----------
    config : pytest.Config
        The session config; called from ``pytest_configure``, before
        pytest's own temp-path factory reads the option.
    """
    if not getattr(config.option, "basetemp", None):
        config.option.basetemp = os.path.join(TEST_TMP, "tmp")
        _RUN_TEMP["basetemp"] = config.option.basetemp


def _run_temp_dirs():
    """The folders this run's temporary files went into.

    Returns
    -------
    list of str
        The basetemp this module chose (which holds a parallel run's
        ``popen-gwN`` worker basetemps) and every per-worker root
        ``gwN`` under the run's root, those that exist. Never
        ``pycache``. Empty in a worker of a parallel run, which leaves
        the clearing to its controller.
    """
    if WORKER:
        return []
    dirs = [_RUN_TEMP["basetemp"]] if "basetemp" in _RUN_TEMP else []
    dirs += sorted(glob.glob(os.path.join(TEST_TMP, "gw[0-9]*")))
    return [d for d in dirs if os.path.isdir(d)]


def _tree_bytes(path):
    """Bytes held by the files under one folder.

    Parameters
    ----------
    path : str
        The folder.

    Returns
    -------
    int
        The sum of the regular files' sizes; a file that vanishes while
        it is walked counts nothing.
    """
    total = 0
    for top, _, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(top, name)).st_size
            except OSError:
                pass
    return total


def clear_run_temp(session, exitstatus):
    """Remove the run's temporary folders if it passed; keep them if not.

    Parameters
    ----------
    session : pytest.Session
        The session.
    exitstatus : int
        The status pytest arrived at.

    Notes
    -----
    THE TEMP DIRECTORY IS OFTEN RAM. On a machine whose ``/tmp`` is a
    tmpfs, a parallel run's basetemps and worker roots (about 125 MB for
    one checkout, measured) stay resident until the next run of the same checkout starts and
    pytest cleans them -- with many checkouts that was gigabytes of
    memory nobody was using. So a run that PASSED removes them as it
    ends. A run that failed, errored or collected nothing keeps them,
    because a failing test's files are what one debugs it with, and the
    line printed says where they are. ``pycache`` always stays: reusing
    it is what saves every worker compiling the test modules again.
    """
    dirs = _run_temp_dirs()
    if not dirs:
        return
    if exitstatus == 0:
        freed = sum(_tree_bytes(d) for d in dirs)
        for d in dirs:
            shutil.rmtree(d, ignore_errors=True)
        line = (f"run temp: passed -- removed {len(dirs)} folder(s), "
                f"{freed / 2**20:.1f} MiB, under {TEST_TMP}; "
                "pycache kept")
    else:
        line = ("run temp: KEPT for debugging, the run did not pass: "
                + ", ".join(dirs))
    tr = session.config.pluginmanager.get_plugin("terminalreporter")
    if tr is not None:
        tr.write_line(line, yellow=exitstatus != 0)


def pytest_configure(config):
    """As a plugin on its own (``-p _runtemp``): choose the basetemp."""
    choose_basetemp(config)


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session, exitstatus):
    """As a plugin on its own: clear a passing run's temporary files.

    ``trylast`` for the reason the conftest's hook gives: a parallel
    run's worker folders are only free once xdist has shut them down.
    """
    clear_run_temp(session, exitstatus)
