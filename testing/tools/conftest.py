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
"""Fixtures for the tool tests: the binary, and something to feed it.

THE SUITE BUILDS NOTHING. The binary under test is the one
``pip install .`` compiled and put in the environment's ``bin/`` -- the
prod or the cov environment, whichever interpreter is running pytest --
because that is the program a user has. Compiling a copy here would
test something nobody installs.

The layout generators live in ``testing/unit`` and pytest only puts a
test file's OWN directory on ``sys.path``, so that directory is added
here rather than duplicating a thousand lines of format writer.
"""
import os
import subprocess
import sys
import sysconfig

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.dirname(os.path.dirname(HERE))
UNIT = os.path.join(os.path.dirname(HERE), "unit")
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

BINARY = "davinci-lyrdb2layout"


def _tmp_root(*parts):
    """A path under the run's temp root, never inside the repository."""
    import _runtemp

    path = os.path.join(_runtemp.TEST_TMP, *parts)
    os.makedirs(path, exist_ok=True)
    return path


def _installed_candidates():
    """Where ``pip install .`` puts the tool, most specific first.

    Returns
    -------
    list of str
        Paths to try; the first executable one is the binary.

    Notes
    -----
    ``setup.py`` ships it as a ``data_files`` entry for ``bin``, which the
    installer lays under the environment's data root -- the venv itself
    on POSIX, so ``<venv>/bin/``. The scripts directory is the same place
    there and is tried second for a layout where it is not. ``PATH`` is
    deliberately NOT consulted: the environment's ``bin/`` is on it only
    when the venv is activated, and a binary found anywhere else would
    be some other install's, which is exactly the substitution this
    fixture exists to refuse.
    """
    return [
        os.path.join(sysconfig.get_path("data"), "bin", BINARY),
        os.path.join(sysconfig.get_path("scripts"), BINARY),
    ]


@pytest.fixture(scope="session")
def tool():
    """Path to ``davinci-lyrdb2layout``: the one this environment installed.

    Returns
    -------
    str
        The binary.

    Notes
    -----
    INSTALLED, NOT BUILT. ``pip install .`` from ``python/`` compiles the
    tool from the one source list in ``python/_toolbuild.py`` and puts it
    beside the interpreter running these tests, so the program under
    test is the program a user runs, from the same install as the
    extension it is tested against. The tests used to compile their own
    copy into the run's temp root, from before the install shipped one;
    that tested a binary nobody installed and, under the coverage build,
    exercised an ``-O2`` copy while the instrumented one sat idle.

    ``DAVINCI_LYRDB2LAYOUT`` overrides, for a caller who wants a specific
    binary under test. A missing binary is a broken environment and is
    reported as one -- NOT A SKIP, which would report it as a smaller
    suite passing.
    """
    override = os.environ.get("DAVINCI_LYRDB2LAYOUT")
    if override:
        return override
    for candidate in _installed_candidates():
        if os.access(candidate, os.X_OK):
            return candidate
    raise RuntimeError(
        f"{BINARY} is not installed in this environment ({sys.prefix}). "
        "The tests build nothing: `pip install .` from python/ compiles "
        "and installs it, or point DAVINCI_LYRDB2LAYOUT at one.")


@pytest.fixture(scope="session")
def tool_layouts():
    """The layout fixtures, built once for this directory.

    Returns
    -------
    dict
        Fixture name to path, from ``_layoutgen.build_all``.
    """
    import _layoutgen

    return _layoutgen.build_all(_tmp_root("layouts"))


@pytest.fixture(scope="session")
def report_over_a_chunk():
    """A layout and its report with MORE MARKERS IN ONE CELL than the tool
    puts in a work item, built once for the session.

    Returns
    -------
    tuple
        ``(layout_path, report_path, n_items)``.

    Notes
    -----
    Every other fixture here is small, and for a small report ``--jobs``
    is not a variable: the tool's ``convert`` takes the serial branch for
    any cell with at most ``kChunkSpans`` markers whatever the job count
    says, so a thread-count test on those subjects compares the serial
    path with itself. This subject crosses the line, and the ordered
    splice actually runs.

    The chunk size is READ FROM THE TOOL'S SOURCE rather than copied
    here, so a change there fails this fixture loudly instead of quietly
    returning the test to the serial path.
    """
    import re

    import _gdsgen
    import davinci
    import davinci.report as report_module

    main = os.path.join(ENGINE, "src", "tools",
                        "lyrdb_to_layout_main.cpp")
    with open(main, encoding="utf-8") as fh:
        found = re.search(r"constexpr size_t kChunkSpans = (\d+)u << (\d+);",
                          fh.read())
    assert found, "kChunkSpans moved in the tool; update this fixture"
    spans = int(found.group(1)) << int(found.group(2))
    count = spans + 1024                     # two chunks, the second short

    root = _tmp_root("over_a_chunk")
    layout_path = os.path.join(root, "boxes.gds")
    report_path = os.path.join(root, "boxes.lyrdb")
    if not (os.path.exists(layout_path) and os.path.exists(report_path)):
        # A grid of 50x50 boxes on layer 1, one cell, no hierarchy: the
        # question here is the splice, not the geometry.
        body = b"".join(
            _gdsgen.boundary(1, 0, [(x, y), (x + 50, y),
                                    (x + 50, y + 50), (x, y + 50)])
            for x, y in (((i % 400) * 100, (i // 400) * 100)
                         for i in range(count)))
        with open(layout_path, "wb") as fh:
            fh.write(_gdsgen.library(_gdsgen.structure("TOP", body)))
        layout = davinci.Layout(layout_path)
        rep = report_module.report(report_path, layout, "over a chunk")
        items = rep.add_output(layout.read_layer(1, 0))
        rep.save()
        assert items == count
    return layout_path, report_path, count


@pytest.fixture
def run_tool(tool):
    """Invoke the tool and hand back the completed process.

    Returns
    -------
    callable
        ``run_tool(*args, env=None) -> subprocess.CompletedProcess``.
        Never raises on a non-zero exit -- the exit code is frequently
        what is under test.

    Notes
    -----
    ``env`` is a mapping laid OVER the inherited environment for that
    one call, and a value of ``None`` removes the variable. That is how
    a test pins or clears ``SOURCE_DATE_EPOCH`` for the tool without
    touching ``os.environ`` for every test that runs after it.
    """
    def go(*args, env=None):
        merged = None
        if env is not None:
            merged = dict(os.environ)
            for key, value in env.items():
                if value is None:
                    merged.pop(key, None)
                else:
                    merged[key] = str(value)
        return subprocess.run([tool, *[str(a) for a in args]],
                              capture_output=True, text=True, check=False,
                              env=merged)
    return go


@pytest.fixture
def report_of(tmp_path):
    """Write a .lyrdb for one layer of a layout, and return both paths.

    Returns
    -------
    callable
        ``report_of(layout_path, layer, datatype) -> (report, n_items)``.

    Notes
    -----
    Written by davinci's own LyrdbWriter, which is the only producer
    the tool has to read. Using it here means the two halves are tested
    against each other rather than against a hand-rolled idea of the
    format.
    """
    import davinci
    import davinci.report as report_module

    def go(layout_path, layer, datatype, name="r.lyrdb"):
        out = str(tmp_path / name)
        layout = davinci.Layout(layout_path)
        rep = report_module.report(out, layout, "tool test")
        count = rep.add_output(layout.read_layer(layer, datatype))
        rep.save()
        return out, count
    return go
