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
"""A via layer on the C++ route: its merge and its bounding-box filters.

A via layer projects to millions of squares, many of them the same square
placed twice by stacked via cells. Two things the route did per square are
checked here against KLayout 0.30.9 and against a frozen answer:

- THE MERGE answers a cluster that one of its rectangles covers with that
  rectangle, without a union (``bridge/exact.cpp``, ``covering_rectangle``).
  Only a cluster of positive rectangles qualifies: an L-shaped member inside
  the covering box goes to the union, and so does a cluster no member covers.
- THE BBOX FILTERS (``with_bbox_min`` ... ``without_bbox_height``) measure
  the merged polygons in C++ (``Region.extent_rows``) instead of copying them
  into product columns first.
"""

import numpy as np
import pytest

import davinci
from davinci import _cppcmds, _kernel, cpproute
from davinci.settings import settings

# THE ROUTE IS THE HOST: it answers on a CPU run only, so a device trace
# judges every test here by design rather than as a dropped device.
pytestmark = pytest.mark.host

KEY = 1 << 16
VIA = (1, 0)
EMPTY = (2, 0)
PITCH = 410


@pytest.fixture(autouse=True)
def _a_cpu_run():
    """Every test on a CPU run, the session's device afterwards.

    Yields
    ------
    None
        Nothing.
    """
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


def _rect(x0, y0, x1, y1):
    """A rectangle as a ring of four points."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _via_layout(path):
    """Write the via scene with KLayout and return the path.

    Returns
    -------
    str
        The GDS path.

    Notes
    -----
    - a 3 x 3 array of 190 squares placed TWICE at one spot, and once more
      through a second cell holding the same square (stacked via cells):
      every square three times over;
    - a 190 square inside a 600 square (covered, different sizes) and two
      190 squares that abut (merged into 380 x 190, no member covers);
    - an L inside a 1000 square: the box covers it but it is not a
      rectangle, so the cluster is the union's;
    - a plus of two crossing bars, a 1000 donut with a 400 hole, and a
      190 x 260 bar placed a quarter turn round (width and height trade).
    """
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    li = layout.layer(*VIA)
    layout.layer(*EMPTY)
    square = layout.create_cell("V")
    square.shapes(li).insert(kdb.Box(0, 0, 190, 190))
    stacked = layout.create_cell("STACK")
    stacked.insert(kdb.CellInstArray(square.cell_index(), kdb.Trans()))
    array = kdb.CellInstArray(square.cell_index(), kdb.Trans(kdb.Point(0, 0)),
                              kdb.Vector(PITCH, 0), kdb.Vector(0, PITCH), 3, 3)
    top.insert(array)
    top.insert(array)
    top.insert(kdb.CellInstArray(stacked.cell_index(), kdb.Trans(), kdb.Vector(PITCH, 0),
                                 kdb.Vector(0, PITCH), 3, 3))
    bar = layout.create_cell("BAR")
    bar.shapes(li).insert(kdb.Box(0, 0, 190, 260))
    top.insert(kdb.CellInstArray(bar.cell_index(), kdb.Trans(kdb.Trans.R90, kdb.Vector(9000, 0))))
    rings = [
        _rect(3000, 0, 3600, 600), _rect(3200, 200, 3390, 390),
        _rect(4000, 0, 4190, 190), _rect(4190, 0, 4380, 190),
        _rect(5000, 0, 6000, 1000),
        [(5100, 100), (5500, 100), (5500, 300), (5300, 300), (5300, 700), (5100, 700)],
        _rect(7000, 300, 8000, 500), _rect(7400, 0, 7600, 800),
    ]
    for ring in rings:  # loop-ok: fixture
        top.shapes(li).insert(kdb.Polygon([kdb.Point(x, y) for x, y in ring]))
    donut = kdb.Polygon(kdb.Box(10000, 0, 11000, 1000))
    donut.insert_hole(kdb.Box(10300, 300, 10700, 700))
    top.shapes(li).insert(donut)
    layout.write(path)
    return path


@pytest.fixture(name="via_gds")
def fixture_via_gds(tmp_path):
    """The via scene's GDS path."""
    return _via_layout(str(tmp_path / "vias.gds"))


def _kl_region(path):
    """The via layer as KLayout reads it, flat.

    Notes
    -----
    The shapes are INSERTED, i.e. copied: a region built on the iterator
    reads the layout lazily, and the layout does not outlive this call.
    """
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.read(path)
    top = layout.top_cell()
    region = kdb.Region()
    region.insert(top.begin_shapes_rec(layout.layer(*VIA)))
    return region


def _to_kl(rings):
    """A ring stream ``(x, y, sizes)`` as a KLayout region, unmerged."""
    import klayout.db as kdb

    x, y, sizes = rings
    region = kdb.Region()
    region.merged_semantics = False
    at = 0
    for size in sizes.tolist():  # loop-ok: fixture
        region.insert(kdb.Polygon([kdb.Point(int(x[k]), int(y[k]))
                                   for k in range(at, at + size)]))
        at += size
    return region


def _same_rings(got, want):
    """Assert two regions hold the same paths, vertex for vertex, in order."""
    for g, w, what in zip(got.rings(), want.rings(), ("x", "y", "sizes")):
        assert np.array_equal(g, w), what


class TestACoveredClusterIsItsRectangle:
    """The span merge answers a covered cluster without a union, exactly."""

    def test_the_merge_is_klayouts(self, via_gds):
        layer = davinci.Layout(via_gds).read_layer(*VIA)
        merged = _cppcmds._bridged_region(layer, KEY)
        kl = _kl_region(via_gds).merged()
        ours = _to_kl(merged.rings())
        ours.merged_semantics = True
        assert (ours ^ kl).is_empty()
        # 9 squares, the covered pair, the abutting pair, the L in its
        # square, the plus, the donut, the bar
        assert merged.count() == kl.count() == 15

    def test_duplicates_and_covered_squares_answer_the_covering_ring(self):
        # three copies of one square, a small square in a big one: the answer
        # is the merge of the covering rings alone, path for path
        rings = [_rect(0, 0, 190, 190)] * 3 + [_rect(1000, 0, 1600, 600),
                                               _rect(1200, 200, 1390, 390)]
        alone = [_rect(0, 0, 190, 190), _rect(1000, 0, 1600, 600)]

        def stream(of):
            x = np.array([p[0] for r in of for p in r], dtype=np.int32)
            y = np.array([p[1] for r in of for p in r], dtype=np.int32)
            return x, y, np.full(len(of), 4, dtype=np.int64)

        _same_rings(_kernel.Region.from_spans(KEY, *stream(rings)),
                    _kernel.Region.from_spans(KEY, *stream(alone)))

    @pytest.mark.parametrize("inner, want", [
        # NEGATIVE CONTROLS: a member that is not a rectangle, and a cluster
        # no member covers, still go to the union
        ([(100, 100), (500, 100), (500, 300), (300, 300), (300, 700), (100, 700)],
         1000 * 1000),
        (_rect(900, 400, 1300, 600), 1000 * 1000 + 300 * 200),
    ], ids=["an_L_inside", "sticking_out"])
    def test_the_union_answers_the_rest(self, inner, want):
        rings = [_rect(0, 0, 1000, 1000), inner]
        x = np.array([p[0] for r in rings for p in r], dtype=np.int32)
        y = np.array([p[1] for r in rings for p in r], dtype=np.int32)
        sizes = np.array([len(r) for r in rings], dtype=np.int64)
        got = _kernel.Region.from_spans(KEY, x, y, sizes)
        assert got.count() == 1 and int(got.area()) == want


# Each window the deck spells: the exact form, and two-bound windows with
# an open side; microns.
WINDOWS = [(0.19,), (0.19, None), (None, 0.2), (0.18, 0.39), (0.26,)]
FILTERS = [f"{form}_bbox_{side}" for form in ("with", "without")  # loop-ok: names
           for side in ("min", "max", "width", "height")]


def _kl_filter(region, name, window):
    """KLayout 0.30.9's answer to one bbox filter on a merged region."""
    form, _, side = name.split("_", 2)
    dbu_window = [None if v is None else round(v * 1000) for v in window]
    method = getattr(region, f"with_bbox_{side}")
    return method(*dbu_window, form == "without")


def _ours(path, name, window):
    """One bbox filter of ``via - empty``, as a KLayout region.

    Returns
    -------
    tuple
        ``(region, measured_in_place)``: the answer, and whether the
        receiver was still without product columns once it was answered.
    """
    layout = davinci.Layout(path)
    receiver = layout.read_layer(*VIA) - layout.read_layer(*EMPTY)
    answer = getattr(receiver, name)(*window)
    in_place = (not isinstance(receiver, cpproute.CppLayer)
                or object.__getattribute__(receiver, "_rings") is None)
    x, y, sizes, _off = answer.row_vertices()
    return _to_kl((np.asarray(x), np.asarray(y), np.asarray(sizes))), in_place


@pytest.mark.parametrize("window", WINDOWS, ids=str)
@pytest.mark.parametrize("name", FILTERS)
def test_a_bbox_filter_is_klayouts_and_the_bodys(via_gds, name, window):
    kl = _kl_filter(_kl_region(via_gds), name, window)
    ours, in_place = _ours(via_gds, name, window)
    ours.merged_semantics = True
    assert (ours ^ kl).is_empty()
    assert ours.count() == kl.count()
    # the receiver's merged polygons were measured where they lie: no
    # product columns were made of them
    assert in_place


def _matches(request, got):
    """Whether an answer equals the frozen join (see ``_frozen``)."""
    from _frozen import Frozen

    got, want = Frozen(__file__).expect(request, got)
    return got == want


def _joined(path):
    """The Vian rule's ``without_bbox_min(v).join(without_bbox_max(v))``, routed.

    Returns
    -------
    tuple
        ``(rows, receiver, joined)``: the join's rows as ring tuples in
        row order, the receiver, and the join.
    """
    layout = davinci.Layout(path)
    receiver = layout.read_layer(*VIA) - layout.read_layer(*EMPTY)
    first, second = receiver.without_bbox_min(0.19), receiver.without_bbox_max(0.19)
    joined = first.join(second)
    x, y, sizes, _off = joined.row_vertices()
    x, y = np.asarray(x).tolist(), np.asarray(y).tolist()
    rows, at = [], 0
    for size in np.asarray(sizes).tolist():  # loop-ok: fixture
        rows.append(tuple(zip(x[at:at + size], y[at:at + size])))
        at += size
    return rows, receiver, joined


def test_two_selections_sharing_rows_join_without_the_owners_columns(request, via_gds):
    # the two selections share the 600 square, the L's square, the plus and
    # the donut (the second adds the abutting pair and the bar): the join is
    # both sides' rows, the shared ones twice, as the body answers (its join,
    # frozen) -- and the receiver's rows are never copied into columns
    before = dict(cpproute._FALLEN)
    got, receiver, joined = _joined(via_gds)
    # row for row, vertex for vertex, in the same order
    assert _matches(request, got) and len(got) == 4 + 6
    assert dict(cpproute._FALLEN) == before
    assert isinstance(joined, cpproute.CppLayer)
    assert object.__getattribute__(receiver, "_rings") is None


def _rows_of(layer):
    """A layer's rows as ring tuples, in row order."""
    x, y, sizes, _off = layer.row_vertices()
    x, y = np.asarray(x).tolist(), np.asarray(y).tolist()
    rows, at = [], 0
    for size in np.asarray(sizes).tolist():  # loop-ok: fixture
        rows.append(tuple(zip(x[at:at + size], y[at:at + size])))
        at += size
    return rows


@pytest.mark.parametrize("empty_first", [True, False])
def test_a_selection_of_no_row_joins_as_the_other_side(request, via_gds, monkeypatch,
                                                       empty_first):
    # OpenTestChip's Vian rule: without_bbox_min(v) keeps no via, and the join
    # is without_bbox_max(v)'s rows -- the body's answer (frozen), without the
    # owner registered as columns to make it
    layout = davinci.Layout(via_gds)
    receiver = layout.read_layer(*VIA) - layout.read_layer(*EMPTY)
    none, some = receiver.with_bbox_min(5.0), receiver.without_bbox_max(0.19)
    assert none.size == 0 and some.size == 6
    registered = []
    real = cpproute._register_rows
    monkeypatch.setattr(cpproute, "_register_rows",
                        lambda *a: registered.append(a) or real(*a))
    before = dict(cpproute._FALLEN)
    layout = davinci.Layout(via_gds)
    receiver = layout.read_layer(*VIA) - layout.read_layer(*EMPTY)
    none, some = receiver.with_bbox_min(5.0), receiver.without_bbox_max(0.19)
    joined = none.join(some) if empty_first else some.join(none)
    assert dict(cpproute._FALLEN) == before
    assert joined.is_ref and registered == []
    assert _matches(request, _rows_of(joined))


def test_two_disjoint_selections_stay_the_bodys_reference(via_gds):
    # Disjoint index sets stay references on the native route too.
    layout = davinci.Layout(via_gds)
    receiver = layout.read_layer(*VIA) - layout.read_layer(*EMPTY)
    small = receiver.with_bbox_max(0.19)
    large = receiver.with_bbox_min(0.6, None)
    before = cpproute._FALLEN["join"]
    joined = small.join(large)
    assert cpproute._FALLEN["join"] == before
    assert joined.is_ref and joined.size == small.size + large.size == 9 + 4


def test_the_window_is_routed_not_fallen(via_gds):
    layout = davinci.Layout(via_gds)
    receiver = layout.read_layer(*VIA) - layout.read_layer(*EMPTY)
    before = dict(cpproute._FALLEN)
    picked = receiver.without_bbox_min(0.19)
    assert dict(cpproute._FALLEN) == before
    assert isinstance(picked, cpproute.CppLayer) and picked.is_ref
    # the covered pair and the donut are 600 and 1000 squares, the abutting
    # pair 380 x 190 -- all but the nine vias, the bar, and the abutting pair
    assert picked.size == 15 - 9 - 1 - 1
