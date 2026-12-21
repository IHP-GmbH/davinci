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
"""A layout kept alive holds no file descriptor.

The reader maps the layout file and keeps the mapping for the layout's life;
the mapping holds the file, not the descriptor it was made from. Until 1.4.0
the descriptor stayed open as long as the layout did, so a process that kept
a few hundred layouts alive -- a worker of the parallel test run that took
every one of a thousand descriptors (``Too many open files`` in 465 tests of
one worker at the default soft limit of 1024) -- ran out, while the in-memory
caches still had their own half of the limit. Linux only, as the suite is
(``/proc/self/fd``).
"""

import os

import _gdsgen as g
import _layoutgen
import _oasisgen as oas
import davinci
import pytest

#: Layouts held at once: far more than the slack a library's own lazily
#: opened descriptors could explain, far fewer than the limit
HELD = 64


def _descriptors():
    """The descriptors this process holds now.

    Returns
    -------
    int
        Entries of ``/proc/self/fd``.
    """
    return len(os.listdir("/proc/self/fd"))


def _gds(path, k):
    """One small GDS layout, a square on layer 1/0 shifted by ``k``.

    Returns
    -------
    str
        The file written.
    """
    ring = [(k, 0), (k, 100), (k + 100, 100), (k + 100, 0)]
    return _layoutgen.write(str(path), g.library(g.structure("TOP", g.boundary(1, 0, ring))))


def _oasis(path, k):
    """One small OASIS layout, a square on layer 1/0 shifted by ``k``.

    Returns
    -------
    str
        The file written.
    """
    path.write_bytes(oas.assemble(oas.cell(name="TOP") + oas.rectangle(1, 0, k, 0, 100, 100)))
    return str(path)


@pytest.mark.parametrize("write", [_gds, _oasis], ids=["gds", "oasis"])
def test_held_layouts_hold_no_descriptor(tmp_path, write):
    """``HELD`` layouts read and kept alive leave the descriptor count where it was."""
    paths = [write(tmp_path / f"case{k}.{write.__name__[1:]}", k) for k in range(HELD)]
    # one read first: whatever the engine opens once per process is not counted
    first = davinci.Layout(paths[0], top_cell="TOP")
    assert first.read_layer(1, 0).size == 1
    before = _descriptors()
    # opening a layout maps its file for the layout's life (the layers read later borrow
    # their bytes from it); the layers themselves are not held, their caches are another budget
    held = [davinci.Layout(p, top_cell="TOP") for p in paths]
    grown = _descriptors() - before
    # a few for whatever a library opens on its own; a descriptor per layout is HELD more
    assert grown < HELD // 4, (before, grown)
    assert held[-1].read_layer(1, 0).size == 1
