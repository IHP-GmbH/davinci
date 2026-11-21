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
"""``davinci.heap``: freed heap returned after the commands that freed a lot.

What is pinned: the allocator is asked only after a command that ran long
enough, trimmed only past the floor, and both every public command's scope
and the C++ route's commands ask it when they finish. The memory figures
themselves are the deck runs'; a unit test cannot
make glibc keep or return a page on demand.
"""

import time

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import _cppcmds, cmdscope, heap
from davinci.settings import settings


MIB = 1 << 20


def _fake_process(monkeypatch, sizes):
    """Replace the resident-size read and the trim with recorders.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        The patcher.
    sizes : list of int
        Resident sizes the reads return, in order.

    Returns
    -------
    list
        One ``"trim"`` per trim the code ran.
    """
    reads = iter(sizes)
    trims = []
    monkeypatch.setattr(heap, "_resident_bytes", lambda: next(reads))
    monkeypatch.setattr(heap, "_TRIM", lambda: trims.append("trim"))
    monkeypatch.setattr(heap, "_BASELINE", 0)
    return trims


def test_the_resident_size_is_read():
    """The gate reads this process's real resident size."""
    held = np.ones(4 * MIB)                       # 32 MiB, touched
    assert heap._resident_bytes() >= held.nbytes


def test_no_trim_below_the_floor(monkeypatch):
    """Growth under the floor leaves the heap and the counters alone."""
    trims = _fake_process(monkeypatch, [100 * MIB])
    before = heap.trim_stats()
    assert heap.release_freed_heap(floor=200 * MIB) == 0
    assert not trims and heap.trim_stats() == before


def test_growth_past_the_floor_trims_and_moves_the_baseline(monkeypatch):
    """A trim is counted with what it returned; the next growth is
    measured from where the trim left the process."""
    trims = _fake_process(monkeypatch, [900 * MIB, 300 * MIB, 500 * MIB])
    before = heap.trim_stats()
    assert heap.release_freed_heap(floor=256 * MIB) == 600 * MIB
    after = heap.trim_stats()
    assert trims == ["trim"]
    assert after["trims"] == before["trims"] + 1
    assert after["released"] == before["released"] + 600 * MIB
    assert heap.release_freed_heap(floor=256 * MIB) == 0   # 500 - 300
    assert trims == ["trim"]


def test_the_baseline_follows_a_shrinking_process(monkeypatch):
    """Memory returned on its own lowers the point growth counts from."""
    trims = _fake_process(monkeypatch, [600 * MIB, 600 * MIB])
    monkeypatch.setattr(heap, "_BASELINE", 800 * MIB)
    assert heap.release_freed_heap(floor=256 * MIB) == 0
    assert heap._BASELINE == 600 * MIB and not trims


def test_a_real_trim_runs():
    """With no floor the engine's own malloc_trim binding runs."""
    before = heap.trim_stats()
    assert heap.release_freed_heap(floor=-(1 << 62)) >= 0
    assert heap.trim_stats()["trims"] == before["trims"] + 1


def test_a_short_command_is_never_checked(monkeypatch):
    """Under the minimum duration the process is not even read."""
    trims = _fake_process(monkeypatch, [])
    assert heap.after_command(time.perf_counter()) == 0
    assert not trims


def test_a_long_command_is_checked(monkeypatch):
    """Past the minimum duration the growth is read, and trimmed past
    the floor."""
    trims = _fake_process(monkeypatch, [heap._TRIM_FLOOR, 0])
    started = time.perf_counter() - 2 * heap._MIN_COMMAND_S
    assert heap.after_command(started) == heap._TRIM_FLOOR
    assert trims == ["trim"]


def _record_checks(monkeypatch, module):
    """Record every command scope ``module`` closes, and every heap check.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        The patcher.
    module : module
        ``davinci._cppcmds``.

    Returns
    -------
    tuple of list
        ``(closed, checked)``: scopes ``module`` closed, and the
        ``started`` times the outermost scopes handed to the heap check.
    """
    closed, checked = [], []
    leave = module.leave_command

    def recording_leave(started):
        closed.append(started)
        leave(started)

    monkeypatch.setattr(module, "leave_command", recording_leave)
    monkeypatch.setattr(cmdscope, "after_command", checked.append)
    return closed, checked


def test_every_public_command_asks_when_it_finishes(monkeypatch, tmp_path):
    """A public command's own scope (``cmdscope.install``) ends with the check."""
    checked = []
    monkeypatch.setattr(cmdscope, "after_command", checked.append)
    metal = _box_layout(tmp_path / "box.gds").read_layer(1, 0)
    assert metal.area() > 0
    assert checked
    assert all(isinstance(t, float) for t in checked)


@pytest.mark.host
def test_a_routed_command_asks_when_it_finishes(monkeypatch, tmp_path):
    """The C++ route's commands end with the same check."""
    monkeypatch.setattr(settings, "device", "cpu")
    closed, checked = _record_checks(monkeypatch, _cppcmds)
    metal = _box_layout(tmp_path / "box.gds").read_layer(1, 0)
    metal.sized(0.01)
    assert closed and checked
    assert all(isinstance(t, float) for t in checked)


def _box_layout(path):
    """Write one 1 x 1 um box on 1/0 and open it.

    Parameters
    ----------
    path : pathlib.Path
        Where the GDS goes.

    Returns
    -------
    davinci.Layout
        The opened layout.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    top.shapes(layout.layer(1, 0)).insert(kdb.Box(0, 0, 1000, 1000))
    layout.write(str(path))
    return davinci.Layout(str(path))
