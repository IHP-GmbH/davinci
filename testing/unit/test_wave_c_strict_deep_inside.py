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
"""Deep ``inside`` / ``not_inside`` answered per resolution frame.

The receiver's and the argument's rows are resolved together; the argument's
copies are merged per frame and joined to the subject copies by frame, and the
exact containment predicate runs on those pairs. Every case is compared with
klayout.db on the flattened layout; a route counter proves the compiled
per-frame call answered, and a torn row (inside in one placement only) must
come back as the fork that projects to the flat answer.
"""

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import _kernel


@pytest.fixture(autouse=True)
def native(monkeypatch):
    """The compiled route, one thread, deep layers kept deep."""
    monkeypatch.setattr(davinci.settings, "threads", 1)
    monkeypatch.setattr(davinci.settings, "flat_ratio_force_flattening", 0.99)   # every layer deep


@pytest.fixture()
def framed_calls(monkeypatch):
    """Count the compiled per-frame calls."""
    calls = []
    real = _kernel.port_p3_deep_inside

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)
    monkeypatch.setattr(_kernel, "port_p3_deep_inside", counted)
    return calls


def _box(*c):
    return kdb.Polygon(kdb.Box(*c))


OCTAGON = kdb.Polygon([kdb.Point(*p) for p in (
    (300, 0), (700, 0), (1000, 300), (1000, 700), (700, 1000), (300, 1000), (0, 700), (0, 300))])


def _layout(tmp_path, width):
    """Receivers and arguments split over cells, placed turned, mirrored and arrayed.

    ``LEAF`` holds receivers (1/0); the argument (2/0) is partly in ``LEAF``,
    partly in ``PAD`` -- a receiver lies inside only the UNION of the two in
    some placements, so the argument must be merged per frame -- and one
    placement of ``LEAF`` sits where its receivers are not covered: those rows
    are inside in some images only (torn).
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    leaf = layout.create_cell("LEAF")
    pad = layout.create_cell("PAD")
    r, a = layout.layer(1, 0), layout.layer(2, 0)
    for polygon in (_box(10, 10, 40, 40), _box(60, 10, 140, 40), _box(200, 200, 260, 260),
                    _box(400, 400, 600, 600), _box(-50, 400, 50, 600), _box(2000, 0, 2040, 40)):
        leaf.shapes(r).insert(polygon)
    for polygon in (_box(0, 0, 100, 50), OCTAGON):
        leaf.shapes(a).insert(polygon)
    pad.shapes(a).insert(_box(100, 0, 300, 300))
    leaf.shapes(layout.layer(3, 0)).insert(_box(3000, 0, 3010, 10))    # the union's second operand
    top = layout.create_cell("TOP")
    for k, trans in enumerate((kdb.Trans(0, False, 0, 0), kdb.Trans(1, False, 10000, 0),
                               kdb.Trans(2, True, 20000, 0))):
        top.insert(kdb.CellInstArray(leaf.cell_index(), trans))
        top.insert(kdb.CellInstArray(pad.cell_index(), trans))
    top.insert(kdb.CellInstArray(leaf.cell_index(), kdb.Trans(0, False, 30000, 0),
                                 kdb.Vector(5000, 0), kdb.Vector(0, 5000), 2, 2))
    top.insert(kdb.CellInstArray(leaf.cell_index(), kdb.Trans(3, False, 50000, 0)))  # no PAD here: torn rows
    top.shapes(a).insert(_box(1990, -10, 2050, 50))     # covers the last receiver of the first placement only
    if width == 64:
        top.shapes(layout.layer(99, 0)).insert(kdb.Box(1 << 30, 0, (1 << 30) + 10, 10))
    path = tmp_path / ("deep_inside.oas" if width == 64 else "deep_inside.gds")
    layout.write(str(path))
    return path, layout, top


def _clean_deep(opened):
    """The receiver as the deep route's union kept in its cells (a clean deep owner).

    The receiver this route serves, as in release 1.2.0 (measured: 1.2.0 sends
    ``a.sized(d) | c`` to its deep containment and ``read.merged()`` to the
    flat one, and so does this engine): a union, answered in the cells, of a
    deep-generated layer (caravel PL.6's corner layers) -- here the receiver
    grown by 1 dbu -- and a second deep layer.
    """
    from davinci._cppfilters import deep_clean_owner

    union = opened.read_layer(1, 0).sized(0.001) | opened.read_layer(3, 0)
    assert deep_clean_owner(union) is not None, "the union did not stay in its cells"
    return union


def _klayout_receiver(layout, top):
    """klayout's form of :func:`_clean_deep`: layer 1/0 grown by 1 dbu, with 3/0, merged."""
    grown = kdb.Region(top.begin_shapes_rec(layout.layer(1, 0))).sized(1)
    return (grown + kdb.Region(top.begin_shapes_rec(layout.layer(3, 0)))).merged()


def _rings(layer):
    """A layer's flat projection as a klayout region (projection allowed for the read)."""
    was = davinci.settings.flat_ratio_force_flattening
    davinci.settings.flat_ratio_force_flattening = 0.0
    try:
        x, y, sizes, off = layer.as_flat()._host_row_vertices()
    finally:
        davinci.settings.flat_ratio_force_flattening = was
    region = kdb.Region()
    for n, at in zip(sizes.tolist(), off.tolist()):  # loop-ok: answer rows
        region.insert(kdb.Polygon([kdb.Point(int(x[k]), int(y[k])) for k in range(at, at + n)]))
    return region


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("negate", [False, True])
def test_deep_inside_per_frame_equals_klayout(tmp_path, framed_calls, width, negate):
    """The deep answer projects to klayout's on the flattened layout."""
    path, layout, top = _layout(tmp_path, width)
    opened = davinci.Layout(str(path))
    if width == 64:
        opened.read_layer(99, 0)
    a = _clean_deep(opened)
    b = opened.read_layer(2, 0)
    got = a.not_inside(b) if negate else a.inside(b)
    assert framed_calls, "the per-frame compiled call did not answer"
    ra = _klayout_receiver(layout, top)
    rb = kdb.Region(top.begin_shapes_rec(layout.layer(2, 0)))
    want = ra.not_inside(rb) if negate else ra.inside(rb)
    assert (_rings(got) ^ want).is_empty()
    assert not want.is_empty()


def test_rows_agreeing_everywhere_stay_a_reference(tmp_path, framed_calls):
    """Without a torn row the answer is the receiver's own rows (a selection)."""
    layout = kdb.Layout()
    leaf = layout.create_cell("LEAF")
    leaf.shapes(layout.layer(1, 0)).insert(kdb.Box(10, 10, 20, 20))
    leaf.shapes(layout.layer(1, 0)).insert(kdb.Box(200, 10, 220, 20))
    leaf.shapes(layout.layer(2, 0)).insert(kdb.Box(0, 0, 100, 100))
    leaf.shapes(layout.layer(3, 0)).insert(kdb.Box(500, 500, 510, 510))
    top = layout.create_cell("TOP")
    for k in range(3):  # loop-ok: placements
        top.insert(kdb.CellInstArray(leaf.cell_index(), kdb.Trans(k, False, 1000 * k, 0)))
    path = tmp_path / "agree.gds"
    layout.write(str(path))
    opened = davinci.Layout(str(path))
    a = _clean_deep(opened)
    got = a.inside(opened.read_layer(2, 0))
    assert framed_calls
    assert got.size == 1                    # the one stored row inside in every placement
    x, y, sizes, _off = got._host_row_vertices()   # a reference: the stored row, in LEAF's frame
    assert sorted(zip(x.tolist(), y.tolist())) == [(9, 9), (9, 21), (21, 9), (21, 21)]   # grown by 1 dbu
    want = _klayout_receiver(layout, top).inside(kdb.Region(top.begin_shapes_rec(layout.layer(2, 0))))
    assert want.count() == 3                # three placements of that row, nothing else


def test_kernel_validates_its_columns():
    """Mismatched columns are refused before any C++ work."""
    with pytest.raises(ValueError, match="column lengths"):
        _kernel.port_p3_deep_inside(np.zeros(4), np.zeros(3), [4], [0], [0], 1)
    with pytest.raises(ValueError, match="tile"):
        _kernel.port_p3_deep_inside(np.zeros(4), np.zeros(4), [5], [0], [0], 1)


def _rings_with_boxes(centres, boxes_each, points=400, radius=100_000):
    """``len(centres)`` large argument rings (regular ``points``-gons), each holding ``boxes_each`` subject boxes.

    Returns the kernel's columns, subject copies first: (x, y, sizes, frame, pid, subject_rows).
    """
    xs, ys, sizes, pid = [], [], [], []
    k = 0
    for cx in centres:  # loop-ok: fixture
        for b in range(boxes_each):  # loop-ok: fixture
            bx, by = cx + (b % 20) * 4000 - 40_000, (b // 20) * 4000 - 40_000
            xs += [bx, bx + 100, bx + 100, bx]
            ys += [by, by, by + 100, by + 100]
            sizes.append(4)
            pid.append(k)
            k += 1
    for j, cx in enumerate(centres):  # loop-ok: fixture
        angles = np.arange(points) * (2 * np.pi / points)
        xs += [int(round(cx + radius * np.cos(t))) for t in angles]
        ys += [int(round(radius * np.sin(t))) for t in angles]
        sizes.append(points)
        pid.append(k + j)
    return (np.array(xs, dtype=np.int64), np.array(ys, dtype=np.int64), sizes, [0] * len(sizes), pid, k)


def test_a_rings_cut_flags_are_built_once_however_many_copies_it_meets():
    """1.2.0 built the merged argument's cut flags once per operand; built per pair, a big ring met by
    thousands of copies was sorted thousands of times (caravel_18100002's PL.6: 114 s for 95,863 pairs)."""
    for centres, boxes_each in (([0], 40), ([0], 400), ([0, 500_000], 400)):  # loop-ok: three scenes
        x, y, sizes, frame, pid, subjects = _rings_with_boxes(centres, boxes_each)
        builds = _kernel.port_p3_inside_cut_flag_builds()
        pairs = _kernel.port_p3_inside_exact_pairs()
        copies, passing = _kernel.port_p3_deep_inside(x, y, sizes, frame, pid, subjects)
        assert len(passing) == subjects == len(centres) * boxes_each  # every box inside its ring
        assert _kernel.port_p3_inside_exact_pairs() - pairs == subjects
        assert _kernel.port_p3_inside_cut_flag_builds() - builds == len(centres)


def test_frames_scope_the_join():
    """A subject copy is never paired with an argument ring of another frame."""
    # one subject copy in frame 0; the covering argument copy only in frame 1
    x = np.array([10, 20, 20, 10, 0, 100, 100, 0], dtype=np.int64)
    y = np.array([10, 10, 20, 20, 0, 0, 100, 100], dtype=np.int64)
    sizes, pid = [4, 4], [0, 1]
    copies, passing = _kernel.port_p3_deep_inside(x, y, sizes, [0, 1], pid, 1)
    assert copies.tolist() == [0] and passing.tolist() == []
    copies, passing = _kernel.port_p3_deep_inside(x, y, sizes, [1, 1], pid, 1)
    assert copies.tolist() == [0] and passing.tolist() == [0]
