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
"""The suite's temporary folders: a passing run clears them, a failing one keeps them.

WHY THIS IS TESTED AT ALL. ``testing/conftest.py`` roots every run in a
folder of the system temp directory, which is RAM on a machine whose
``/tmp`` is a tmpfs. A clearing that silently stopped would cost memory
and fail nothing; one that cleared too much would delete the files a
failing test is debugged with, or the byte-code cache every run reuses.

HOW. Each case runs pytest in a SUBPROCESS on a one-test project, with
the suite's real ``conftest.py`` loaded as a plugin (``-p conftest``)
and ``DAVINCI_TEST_TMP`` pointing at a folder of this test's own. A
subprocess, not an in-process ``pytester`` run, because the conftest
decides its root and its worker role at IMPORT time, from the
environment -- which only a fresh interpreter gives it -- and because
``pytester``'s subprocess runner passes a ``--basetemp`` of its own,
which is exactly what the conftest must not be handed here. Both the
in-process and the parallel (``-n 2``) shape are run, since the folders
differ: a worker's basetemp is ``tmp/popen-gwN`` and its own root
``gwN``.

THE PARALLEL SHAPE LOADS ``_runtemp`` ALONE (``-p _runtemp``), the
module the conftest takes its root and its clearing from. With the
whole conftest each of its three interpreters imported torch (measured
on release 1.2.0's suite), and each worker the engine as well: the two
cases peaked at 1.3 GiB, and inside a
parallel run of the suite they broke a 6 GiB memory cap. The in-process
cases still load the whole conftest, so its wiring of ``_runtemp`` stays
under test.
"""

import glob
import os
import shutil
import stat
import subprocess
import sys

import _runtemp
import pytest

TESTING = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PASSING = (
    "def test_writes_a_file(tmp_path):\n"
    "    (tmp_path / 'left_behind.txt').write_text('x')\n")
FAILING = PASSING + "    assert False, 'this run is meant to fail'\n"

#: the in-process shape under the whole conftest; the parallel one under
#: the temp-folder plugin alone (see the module docstring)
IN_PROCESS = ("-p", "conftest")
PARALLEL = ("-p", "_runtemp", "-n", "2")


def _run_suite_conftest(tmp_path, body, *args, named_root=True):
    """Run pytest on a one-test project under the suite's own plugins.

    Parameters
    ----------
    tmp_path : pathlib.Path
        This test's own folder; the project and the run's root go in it.
    body : str
        The project's one test module.
    *args : str
        The plugin to load and any extra pytest arguments, e.g.
        ``-p conftest`` or ``-p _runtemp -n 2``.
    named_root : bool, optional
        True: ``DAVINCI_TEST_TMP`` names ``tmp_path / "root"``. False: it
        is unset, and the system temp directory (``TMPDIR``) is a folder
        of this test's own, so the DEFAULT root is taken there -- never
        the default of the run this test is part of, whose basetemp a
        child would otherwise clean.

    Returns
    -------
    tuple
        ``(proc, root)``: the finished process and the run's root, the
        folder the conftest wrote its temporary files under.

    Notes
    -----
    The child's environment drops every ``PYTEST_*`` variable: inside a
    parallel run of this suite ``PYTEST_XDIST_WORKER`` is set, and a
    child inheriting it would take itself for a worker and clear nothing.
    """
    project = tmp_path / "project"
    project.mkdir()
    (project / "test_subject.py").write_text(body, encoding="utf-8")
    (project / "pytest.ini").write_text(
        "[pytest]\naddopts = -p no:cacheprovider\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
    if named_root:
        root = tmp_path / "root"
        env["DAVINCI_TEST_TMP"] = str(root)
    else:
        system = tmp_path / "system_temp"
        system.mkdir()
        env.pop("DAVINCI_TEST_TMP", None)
        env["TMPDIR"] = str(system)
        root = system / os.path.basename(_runtemp.default_root())
    env["PYTHONPATH"] = os.pathsep.join(
        [TESTING] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", *args, str(project)],
        cwd=project, env=env, capture_output=True, text=True, timeout=600,
        check=False)
    return proc, root


def _left_behind(basetemp):
    """The files the project's test wrote that are still on disk.

    Parameters
    ----------
    basetemp : pathlib.Path
        The run's basetemp.

    Returns
    -------
    set of str
        Real paths of ``left_behind.txt`` anywhere under it -- REAL,
        because pytest also links each test's folder as ``...current``.
    """
    return {os.path.realpath(p) for p in glob.glob(
        os.path.join(basetemp, "**", "left_behind.txt"), recursive=True)}


@pytest.mark.slow
@pytest.mark.parametrize("shape", [IN_PROCESS, PARALLEL],
                         ids=["in_process", "n2"])
def test_a_passing_run_leaves_only_the_bytecode_cache(tmp_path, shape):
    proc, root = _run_suite_conftest(tmp_path, PASSING, *shape)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "run temp: passed -- removed" in proc.stdout
    assert sorted(os.listdir(root)) == ["pycache"], proc.stdout


@pytest.mark.slow
@pytest.mark.parametrize("shape", [IN_PROCESS, PARALLEL],
                         ids=["in_process", "n2"])
def test_a_failing_run_keeps_its_files_and_says_where(tmp_path, shape):
    proc, root = _run_suite_conftest(tmp_path, FAILING, *shape)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "run temp: KEPT for debugging" in proc.stdout
    assert str(root / "tmp") in proc.stdout
    assert len(_left_behind(root / "tmp")) == 1, proc.stdout
    assert (root / "pycache").is_dir()
    if shape is PARALLEL:
        # every worker's own root survives as well, not only the one
        # whose test failed
        assert {"gw0", "gw1"} <= set(os.listdir(root)), proc.stdout


def test_a_basetemp_the_caller_named_is_never_removed(tmp_path):
    named = tmp_path / "named"
    proc, root = _run_suite_conftest(
        tmp_path, PASSING, *IN_PROCESS, f"--basetemp={named}")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert len(_left_behind(named)) == 1, proc.stdout
    assert not (root / "tmp").exists()


# ------------------------------------------------ whose the root may be
#
# The root's name is predictable and the run imports byte code from it, so
# on a host whose temp directory several users share, a root someone else
# could write is refused before anything is read from it.

REFUSED = "refusing the test run's temp folder"


def test_the_default_root_is_this_users_and_private(tmp_path):
    """No DAVINCI_TEST_TMP: the root carries the uid and is made 0o700."""
    proc, root = _run_suite_conftest(tmp_path, PASSING, "-p", "_runtemp",
                                     named_root=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert f"davinci-tests-{os.getuid()}-" in root.name
    assert sorted(os.listdir(root)) == ["pycache"], proc.stdout
    assert stat.S_IMODE(os.lstat(root).st_mode) == 0o700


def test_a_symlinked_root_is_refused(tmp_path):
    """A link is refused whatever it points to, and nothing goes there."""
    target = tmp_path / "planted"
    target.mkdir(mode=0o700)
    (tmp_path / "root").symlink_to(target)
    proc, root = _run_suite_conftest(tmp_path, PASSING, "-p", "_runtemp")
    assert proc.returncode != 0, proc.stdout
    assert REFUSED in proc.stdout + proc.stderr
    assert str(root) in proc.stdout + proc.stderr
    assert "symbolic link" in proc.stdout + proc.stderr
    assert os.listdir(target) == []


def test_a_world_writable_root_is_refused(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    os.chmod(root, 0o777)
    proc, _ = _run_suite_conftest(tmp_path, PASSING, "-p", "_runtemp")
    assert proc.returncode != 0, proc.stdout
    assert REFUSED in proc.stdout + proc.stderr
    assert "mode 777" in proc.stdout + proc.stderr
    assert os.listdir(root) == []


@pytest.mark.parametrize("mode", [0o770, 0o707, 0o720, 0o702])
def test_group_or_other_write_is_refused(tmp_path, mode):
    """The check itself, in process: any write bit beyond the owner's."""
    root = tmp_path / "root"
    root.mkdir()
    os.chmod(root, mode)
    with pytest.raises(RuntimeError, match=REFUSED):
        _runtemp.private_root(str(root))


def test_a_file_in_its_place_is_refused(tmp_path):
    root = tmp_path / "root"
    root.write_text("")
    with pytest.raises(RuntimeError, match="not a directory"):
        _runtemp.private_root(str(root))


def test_a_private_root_of_ours_is_accepted_twice(tmp_path):
    """Made 0o700 when missing; accepted as it stands the next time."""
    root = str(tmp_path / "fresh")
    assert _runtemp.private_root(root) == root
    assert stat.S_IMODE(os.lstat(root).st_mode) == 0o700
    os.chmod(root, 0o755)                   # read and search are not writes
    assert _runtemp.private_root(root) == root


# ------------------------------------------------ no byte code in the tree
#
# A run leaves the tree as it found it, byte code included: the suite's own
# conftest is compiled by pytest before it can redirect anything, and a test
# may start interpreters of its own that import the suite's helpers.

CHILD_IMPORTS_A_HELPER = (
    "import os, subprocess, sys\n"
    "def test_a_child_imports_a_helper_of_the_suite():\n"
    "    assert os.environ['PYTHONPYCACHEPREFIX'] == sys.pycache_prefix\n"
    "    subprocess.run([sys.executable, '-c', 'import suite_helper'], check=True)\n")


@pytest.mark.slow
def test_a_run_leaves_no_byte_code_beside_the_suite(tmp_path):
    """A copy of the suite's plugin files, run under a pytest started WITHOUT a prefix.

    The copy stands in for ``testing/``: its conftest is loaded the way pytest loads
    the suite's (compiled and cached before its first line runs), and the project's
    test starts a child that imports a module beside it, as the unit suite's tests
    that run ``_gdsgen`` / ``_layoutgen`` in a child do. Neither may leave a
    ``__pycache__`` in the copy.
    """
    suite = tmp_path / "suite"
    shutil.copytree(os.path.join(TESTING, "hiercorpus"), suite / "hiercorpus",
                    ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("conftest.py", "_runtemp.py"):     # loop-ok: two files
        shutil.copy(os.path.join(TESTING, name), suite / name)
    (suite / "suite_helper.py").write_text("VALUE = 1\n", encoding="utf-8")
    project = tmp_path / "project"
    project.mkdir()
    (project / "test_subject.py").write_text(CHILD_IMPORTS_A_HELPER, encoding="utf-8")
    (project / "pytest.ini").write_text("[pytest]\naddopts = -p no:cacheprovider\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("PYTEST_") and k not in ("PYTHONPYCACHEPREFIX", "PYTHONDONTWRITEBYTECODE")}
    env["DAVINCI_TEST_TMP"] = str(tmp_path / "root")
    env["PYTHONPATH"] = os.pathsep.join([str(suite)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    proc = subprocess.run([sys.executable, "-m", "pytest", "-p", "conftest", str(project)],
                          cwd=project, env=env, capture_output=True, text=True, timeout=600, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    left = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("__pycache__")
                  if p.is_relative_to(suite) or p.is_relative_to(project))
    assert left == [], left
    # the byte code went where the run's root keeps it
    assert any((tmp_path / "root" / "pycache").rglob("suite_helper*.pyc"))
