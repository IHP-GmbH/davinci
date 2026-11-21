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
"""Deep ``inside`` / ``not_inside``: the no-shared-area exit before the resolve.

A receiver copy with area that lies inside the argument shares area with
one of the argument's copies. So when the deep ``and`` of the two
(answered in the cells by the compiled lift) is empty, no copy is inside:
``inside`` keeps nothing and ``not_inside`` keeps every row, and the
resolve of the combined operand is never run. Otherwise the per-frame
containment answers as before.

Every answer is compared with klayout.db on the flattened layout; the
resolve and the per-frame call are counted (patched to fail where they
must not run), on int32 (GDS) and int64 (OASIS past int32) coordinates.
"""

import klayout.db as kdb
import pytest

import davinci
from davinci import _cppresolve, _kernel

from test_wave_c_strict_deep_inside import _clean_deep, _klayout_receiver, _layout, _rings


@pytest.fixture(autouse=True)
def native(monkeypatch):
    """One thread, deep layers kept deep, the lift taking small pairs.

    The lift declines pairs of fewer than ``LIFT_MIN_COPIES`` placed copies
    (250,000: below it the per-copy routes answer sooner, and the resolve
    then runs as before); these layouts are far smaller, so the bar is lowered.
    """
    monkeypatch.setattr(davinci.settings, "threads", 1)
    monkeypatch.setattr(davinci.settings, "flat_ratio_force_flattening", 0.99)
    monkeypatch.setattr(_cppresolve, "LIFT_MIN_COPIES", 0)


@pytest.fixture()
def counted(monkeypatch):
    """Count the resolves, the per-frame calls and the deep ``and`` lifts."""
    calls = {"resolved": 0, "framed": 0, "lifted": 0}
    real_resolved, real_framed, real_lifted = _cppresolve.resolved, _kernel.port_p3_deep_inside, _cppresolve.lifted

    def resolved(*args, **kwargs):
        calls["resolved"] += 1
        return real_resolved(*args, **kwargs)

    def framed(*args, **kwargs):
        calls["framed"] += 1
        return real_framed(*args, **kwargs)

    def lifted(*args, **kwargs):
        calls["lifted"] += 1
        return real_lifted(*args, **kwargs)

    monkeypatch.setattr(_cppresolve, "resolved", resolved)
    monkeypatch.setattr(_kernel, "port_p3_deep_inside", framed)
    monkeypatch.setattr(_cppresolve, "lifted", lifted)
    return calls


def _apart_layout(tmp_path, width):
    """Receivers in LEAF and an argument that never shares area with any image.

    The argument (2/0) sits beside the receivers, touching some along an
    edge or at a corner (touching shares no area), in LEAF and in the top
    cell; LEAF is placed turned, mirrored and as an array.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    leaf = layout.create_cell("LEAF")
    r, a = layout.layer(1, 0), layout.layer(2, 0)
    for box in ((10, 10, 40, 40), (60, 10, 140, 40), (200, 200, 260, 260), (400, 400, 600, 600)):
        leaf.shapes(r).insert(kdb.Box(*box))
    for box in ((41, 0, 59, 50), (261, 261, 300, 300), (0, 700, 100, 800)):   # 1 dbu clear of the grown receivers
        leaf.shapes(a).insert(kdb.Box(*box))
    leaf.shapes(layout.layer(3, 0)).insert(kdb.Box(3000, 0, 3010, 10))
    top = layout.create_cell("TOP")
    for k, trans in enumerate((kdb.Trans(0, False, 0, 0), kdb.Trans(1, False, 10000, 0),
                               kdb.Trans(2, True, 20000, 0))):
        top.insert(kdb.CellInstArray(leaf.cell_index(), trans))
    top.insert(kdb.CellInstArray(leaf.cell_index(), kdb.Trans(0, False, 30000, 0),
                                 kdb.Vector(5000, 0), kdb.Vector(0, 5000), 2, 2))
    top.shapes(a).insert(kdb.Box(29000, -1000, 29990, 20000))     # near the array, sharing no area
    if width == 64:
        top.shapes(layout.layer(99, 0)).insert(kdb.Box(1 << 30, 0, (1 << 30) + 10, 10))
    path = tmp_path / ("apart.oas" if width == 64 else "apart.gds")
    layout.write(str(path))
    return path, layout, top


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("negate", [False, True])
def test_no_shared_area_answers_without_a_resolve(tmp_path, counted, monkeypatch, width, negate):
    """No copy shares area: the answer comes from the lift alone and equals klayout.db."""
    path, layout, top = _apart_layout(tmp_path, width)
    opened = davinci.Layout(str(path))
    if width == 64:
        opened.read_layer(99, 0)
    a = _clean_deep(opened)
    b = opened.read_layer(2, 0)

    def refused(*args, **kwargs):
        raise AssertionError("resolved although no copy shares area")

    monkeypatch.setattr(_cppresolve, "resolved", refused)
    got = a.not_inside(b) if negate else a.inside(b)
    assert counted["lifted"] >= 1 and counted["framed"] == 0
    ra = _klayout_receiver(layout, top)
    rb = kdb.Region(top.begin_shapes_rec(layout.layer(2, 0)))
    want = ra.not_inside(rb) if negate else ra.inside(rb)
    # The answer is a selection of the receiver's stored rows (every row or
    # none), as the per-frame route answers rows that agree everywhere; its
    # projection is the receiver's own when every row is kept.
    from davinci._cppfilters import deep_clean_owner
    source = deep_clean_owner(a)
    assert got.size == (source.size if negate else 0)
    assert (((_rings(source) if negate else kdb.Region()) ^ want).is_empty())
    assert want.is_empty() != negate


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("negate", [False, True])
def test_shared_area_still_resolves_and_equals_klayout(tmp_path, counted, width, negate):
    """Copies that share area keep the per-frame containment; the answer equals klayout.db."""
    path, layout, top = _layout(tmp_path, width)
    opened = davinci.Layout(str(path))
    if width == 64:
        opened.read_layer(99, 0)
    a = _clean_deep(opened)
    b = opened.read_layer(2, 0)
    got = a.not_inside(b) if negate else a.inside(b)
    assert counted["lifted"] >= 1 and counted["resolved"] >= 1 and counted["framed"] >= 1
    ra = _klayout_receiver(layout, top)
    rb = kdb.Region(top.begin_shapes_rec(layout.layer(2, 0)))
    want = ra.not_inside(rb) if negate else ra.inside(rb)
    assert (_rings(got) ^ want).is_empty()
    assert not want.is_empty()
