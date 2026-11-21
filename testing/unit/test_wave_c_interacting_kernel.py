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
"""The merged interacting / not_interacting forms are one whole-layer selection.

Many small receivers against a few huge argument polygons (an octagon-grown
merged region with thousands of vertices, as a latch-up rule grows its taps)
are answered by the geometry core's whole-layer ``Region.interacting``, not by
the per-group relation; the answer equals klayout.db's, flat and hierarchical,
and a tenfold larger case stays within a generous multiple of the time.
"""

import time

import klayout.db as kdb
import pytest

import davinci
from davinci import _kernel
from davinci.settings import settings
from hiercorpus.compare import kl_snapshot, snapshot

PITCH = 3000


@pytest.fixture(autouse=True)
def native_route(monkeypatch):
    """The CPU route, eager, deep fixtures kept deep; the settings restored afterwards."""
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "flat_ratio_force_flattening", 0.999999)


def _box(i, j):
    """Receiver (i, j): a small box on even columns, a large one (reaching the next column's grown tap) on odd ones."""
    side = 2900 if i % 2 else 400
    return kdb.Box(i * PITCH, j * PITCH, i * PITCH + side, j * PITCH + side)


def _scene(path, side, form):
    """`side` x `side` receiver boxes (layer 1) against taps grown by an octagon into a few huge polygons (layer 2).

    Taps on every second column and the lower half of the rows, grown by an
    octagon until a column's taps merge: a few long polygons of many vertices.
    Narrow receivers meet one of them, wide ones two, receivers above the
    grown rows none. ``form="hier"`` places the two receiver cells as arrays.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    receivers, argument = layout.layer(1, 0), layout.layer(2, 0)
    boxes = kdb.Region()
    for i in range(side):  # loop-ok: fixture
        for j in range(side):  # loop-ok: fixture
            boxes.insert(_box(i, j))
    if form == "hier":
        for parity in (0, 1):  # loop-ok: two receiver cells
            cell = layout.create_cell(f"RX{parity}")
            cell.shapes(receivers).insert(_box(parity, 0))
            top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(), kdb.Vector(2 * PITCH, 0),
                                         kdb.Vector(0, PITCH), (side - parity + 1) // 2, side))
    else:
        top.shapes(receivers).insert(boxes)
    taps = kdb.Region()
    for i in range(0, side, 2):  # loop-ok: fixture
        for j in range(side // 2):  # loop-ok: fixture
            taps.insert(kdb.Box(i * PITCH + 1500, j * PITCH + 1500, i * PITCH + 1700, j * PITCH + 1700))
    grown = taps.sized(1600, 1600, 1).merged()
    top.shapes(argument).insert(grown)
    layout.write(str(path))
    return boxes, grown


def _refuse(*args, **kwargs):
    """The per-group relation must not answer the merged form."""
    raise AssertionError("the merged interacting form reached the per-group relation")


@pytest.mark.parametrize("form", ("flat", "hier"))
@pytest.mark.parametrize("negate", (False, True))
def test_huge_argument_matches_klayout(tmp_path, form, negate, monkeypatch):
    """Receivers touching, overlapping or missing a many-vertex grown argument: klayout.db's selection."""
    path = tmp_path / "huge.gds"
    receivers, argument = _scene(path, 24, form)
    assert max(p.num_points() for p in argument.each()) > 60  # loop-ok: check
    layout = davinci.Layout(str(path))
    mine, theirs = layout.read_layer(1, 0), layout.read_layer(2, 0)
    monkeypatch.setattr(_kernel, "port_p3_relation", _refuse)
    got = mine.not_interacting(theirs) if negate else mine.interacting(theirs)
    want = receivers.not_interacting(argument) if negate else receivers.interacting(argument)
    assert 0 < want.count() < receivers.count()
    assert snapshot(got, properties=False, merged=True) == kl_snapshot(want, merged=True)


@pytest.mark.parametrize("counts", ((1, 1), (2,)))
def test_counted_form_matches_klayout(tmp_path, counts, monkeypatch):
    """The count window is the whole-layer call's too: receivers meeting one, or two or more, argument polygons."""
    path = tmp_path / "counted.gds"
    receivers, argument = _scene(path, 16, "flat")
    layout = davinci.Layout(str(path))
    mine, theirs = layout.read_layer(1, 0), layout.read_layer(2, 0)
    monkeypatch.setattr(_kernel, "port_p3_relation", _refuse)
    got = mine.interacting(theirs, *counts)
    want = receivers.interacting(argument, *counts)
    assert 0 < want.count() < receivers.count()
    assert snapshot(got, properties=False, merged=True) == kl_snapshot(want, merged=True)


@pytest.mark.performance
def test_tenfold_scene_stays_near_linear(tmp_path):
    """Ten times the receivers and argument vertices: at most 40 times the time (the per-group form was quadratic)."""
    def timed(side):
        path = tmp_path / f"scale{side}.gds"
        _scene(path, side, "flat")
        layout = davinci.Layout(str(path))
        mine, theirs = layout.read_layer(1, 0), layout.read_layer(2, 0)
        mine.interacting(theirs).size  # noqa: B018 -- warm the merged views
        start = time.perf_counter()
        mine.not_interacting(theirs).size  # noqa: B018
        return time.perf_counter() - start

    small, large = timed(40), timed(126)
    assert large < 40 * max(small, 1e-3)
