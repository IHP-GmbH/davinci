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
"""``A - B`` and ``A & B`` with a B that frames A merge only the rows across B's outline.

The IHP sealring table subtracts the chip boundary (one polygon round the
whole design) from every polygon layer, and intersects the metals with the
seal ring (one polygon whose hole is the die). Every row's box meets the box
of such a B, so a split by boxes alone reaches every row and the whole layer
is merged. On the C++ route (``Region.split_spans_by_reach`` with ``op``)
a row whose box meets a box of B but no edge of B lies wholly inside B or
wholly apart from it: inside, it is all of ``A & B`` and nothing of
``A - B``; apart, the reverse. Only the rows across the outline are merged.

Held here, against KLayout 0.30.9 and against the whole merge: the same
point set for ``-`` and ``&`` with a boundary octagon, a seal ring with its
hole, a sloped partner, a partner too long to walk; rows touching the
outline at an edge or a corner, rows with holes, rows written both ways, at
both column widths; which rows are far, merged, or kept as they stand; and
on the route, every reader of the answer reads the whole merge's polygons.
"""

import numpy as np
import pytest

import klayout.db as kdb

import davinci
import davinci.report as report_module
from davinci import _cppcmds, _kernel
from davinci.settings import settings

KEY = 8 << 16

pytestmark = pytest.mark.host


def _rect(x0, y0, x1, y1):
    """An axis-aligned box as a ring of four vertices (counter-clockwise)."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _octagon(cx, cy, r, c):
    """An octagon of half-width ``r``, its corners cut by ``c`` (counter-clockwise)."""
    return [(cx - r + c, cy - r), (cx + r - c, cy - r), (cx + r, cy - r + c), (cx + r, cy + r - c),
            (cx + r - c, cy + r), (cx - r + c, cy + r), (cx - r, cy + r - c), (cx - r, cy - r + c)]


def _rows(seed, sloped=True):
    """A field of rows round and across the partners' outlines.

    Parameters
    ----------
    seed : int
        The scatter.
    sloped : bool, optional
        False keeps every row a box (a rectilinear scene).

    Returns
    -------
    list of list of tuple
        Bars of a mesh spanning the field (so every partner cuts them),
        boxes, octagons and sloped bars scattered over it and beyond, a box
        touching the boundary along an edge and one at a corner, and a third
        of the rings written clockwise.
    """
    rnd = np.random.default_rng(seed)
    rings = []
    for k in range(8):  # loop-ok: fixture
        rings.append(_rect(-1000, k * 1500, 13000, k * 1500 + 200))
        rings.append(_rect(k * 1500, -1000, k * 1500 + 200, 13000))
    for _ in range(400):  # loop-ok: fixture
        x, y = (int(v) for v in rnd.integers(-1500, 13000, 2))
        kind = rnd.random() if sloped else 0.0
        if kind < 0.6:
            rings.append(_rect(x, y, x + int(rnd.integers(30, 400)), y + int(rnd.integers(30, 400))))
        elif kind < 0.8:
            rings.append(_octagon(x, y, int(rnd.integers(80, 200)), 40))
        else:
            rings.append([(x, y), (x + 120, y), (x + 520, y + 290), (x + 400, y + 290)])
    # touching the boundary octagon's bottom edge from inside, and its
    # lower-left cut corner's end at a vertex
    rings.append(_rect(5000, 0, 5300, 300))
    rings.append(_rect(800, 0, 1000, 200))
    return [ring[::-1] if k % 3 == 0 else ring for k, ring in enumerate(rings)]  # loop-ok: fixture


def _sealring(cx, cy, r, c, width):
    """An octagonal ring: the outer octagon and the inner one as its hole (a keyhole-free path pair)."""
    return [_octagon(cx, cy, r, c), _octagon(cx, cy, r - width, c)[::-1]]


#: Partners: name -> rings (merged before use; a reversed ring is a hole).
PARTNERS = {
    "boundary_octagon": [_octagon(6000, 6000, 6000, 800)],
    "seal_ring": _sealring(6000, 6000, 6000, 800, 600),
    "sloped_triangle": [[(-500, -500), (12800, 300), (2000, 12900)]],
    # rectilinear: with box rows, every answer is exact
    "boundary_box": [_rect(0, 0, 12000, 12000)],
    "frame": [_rect(0, 0, 12000, 12000), _rect(600, 600, 11400, 11400)[::-1]],
}
RECTILINEAR = ("boundary_box", "frame")


def _stream(rings, dtype):
    """``(x, y, sizes)`` columns of ``rings`` at ``dtype``."""
    xs = np.array([p[0] for r in rings for p in r], dtype=dtype)
    ys = np.array([p[1] for r in rings for p in r], dtype=dtype)
    sizes = np.array([len(r) for r in rings], dtype=np.int64)
    return xs, ys, sizes


def _product_stream(rings, dtype):
    """The stream as the product holds it: rings reversed (clockwise outers)."""
    return _stream([r[::-1] for r in rings], dtype)


def _kl_region(x, y, sizes):
    """A KLayout region over a ring stream, each ring taken raw."""
    region = kdb.Region()
    at = 0
    for n in sizes.tolist():  # loop-ok: test oracle
        pts = [kdb.Point(int(px), int(py)) for px, py in zip(x[at:at + n], y[at:at + n])]
        region.insert(kdb.SimplePolygon(pts, True))
        at += n
    return region


def _kl_rings(rings):
    """A KLayout region over plain rings, each raw."""
    return _kl_region(*_stream(rings, np.int64))


def _kl_partner(rings):
    """A KLayout region over a partner: an outer ring and the holes after it."""
    poly = kdb.Polygon([kdb.Point(x, y) for x, y in rings[0]])
    for hole in rings[1:]:  # loop-ok: fixture
        poly.insert_hole([kdb.Point(x, y) for x, y in hole])
    return kdb.Region(poly)


def _merged_partner(rings):
    """The partner as a merged flat-engine region, its holes kept.

    Each polygon goes in as one keyhole ring (KLayout's simple-polygon
    form of it): a hole given as a ring of its own would be read as
    material and filled.
    """
    kl = _kl_partner(rings)
    xs, ys, sizes = [], [], []
    for poly in kl.each():  # loop-ok: fixture
        pts = list(poly.to_simple_polygon().each_point())
        xs += [p.x for p in pts]
        ys += [p.y for p in pts]
        sizes.append(len(pts))
    region = _kernel.Region.from_rings(KEY, np.array(xs, np.int64), np.array(ys, np.int64),
                                       np.array(sizes, np.int64), merge=True)
    assert region.exact_area() == sum(p.area() for p in kl.each())
    return region


def _kl_of(region):
    """A KLayout region over a flat-engine region's polygons."""
    return _kl_region(*region.rings())


def _within_a_dbu(ours, theirs):
    """Whether two point sets differ by nothing wider than a dbu per edge (sloped crossings)."""
    return (ours ^ theirs).sized(-1).is_empty()


class TestThePlacedSplitIsTheBoolean:
    """``op="not"`` / ``op="and"`` placed by the outline, against KLayout and the whole merge."""

    @pytest.mark.parametrize("dtype", [np.int32, np.int64])
    @pytest.mark.parametrize("partner", sorted(PARTNERS))
    @pytest.mark.parametrize("seed", [3, 17])
    def test_the_same_point_set_as_klayout(self, seed, partner, dtype):
        rectilinear = partner in RECTILINEAR
        rows = _rows(seed, sloped=not rectilinear)
        b = _merged_partner(PARTNERS[partner])
        a_kl, b_kl = _kl_rings(rows), _kl_partner(PARTNERS[partner])
        stream = _product_stream(rows, dtype)
        whole = _kernel.Region.from_spans(KEY, *stream)
        got_not = _kernel.Region.split_spans_by_reach(KEY, *stream, b, len(rows), op="not")
        assert got_not is not None
        rows_not, view_not = got_not
        assert view_not is None
        assert _within_a_dbu(_kl_of(rows_not), a_kl - b_kl)
        assert _within_a_dbu(_kl_of(rows_not), _kl_of(whole.boolean_split(b, "not")[0]))
        rows_and, view_and = _kernel.Region.split_spans_by_reach(KEY, *stream, b, len(rows), op="and")
        whole_and = whole.boolean_split(b, "and")[0]
        assert _within_a_dbu(_kl_of(rows_and), a_kl & b_kl)
        assert _within_a_dbu(_kl_of(rows_and), _kl_of(whole_and))
        if rectilinear:
            # Exact where no crossing needs rounding. With sloped rows the
            # whole merge rounds the crossings of A's own rows to the grid
            # once, where a row kept as it stands is re-merged with the
            # pieces later: within a dbu, as the split by boxes already is.
            assert (_kl_of(rows_not) ^ (a_kl - b_kl)).is_empty()
            assert (_kl_of(rows_and) ^ (a_kl & b_kl)).is_empty()
        # rows lie wholly inside every one of these partners, so `&` answers
        # them unmerged
        assert view_and is False

    def test_rows_are_merged_only_across_the_outline(self):
        """Which rows go where, against a hand count by KLayout's own predicates."""
        rows = _rows(5, sloped=False)
        partner = PARTNERS["seal_ring"]
        b = _merged_partner(partner)
        b_kl = _kl_partner(partner)
        outline = b_kl.edges()
        across, inside, apart = [], [], []
        for ring in rows:  # loop-ok: test oracle
            xs, ys = [p[0] for p in ring], [p[1] for p in ring]
            box = kdb.Region(kdb.Box(min(xs), min(ys), max(xs), max(ys)))
            if not outline.interacting(box).is_empty():
                across.append(ring)
            elif not (box & b_kl).is_empty():
                inside.append(ring)
            else:
                apart.append(ring)
        assert across and inside and apart
        # without op nothing is placed: every row a partner box meets is reached
        _far, reached = _kernel.Region.split_spans_by_reach(KEY, *_product_stream(rows, np.int64), b, len(rows))
        assert (_kl_of(reached) ^ _kl_rings(across + inside + [
            r for r in apart if min(p[0] for p in r) <= 12000 and max(p[0] for p in r) >= 0
            and min(p[1] for p in r) <= 12000 and max(p[1] for p in r) >= 0])).is_empty()
        rows_not, _ = _kernel.Region.split_spans_by_reach(
            KEY, *_product_stream(rows, np.int64), b, len(across), op="not")
        # limited to the rows across: the split is taken, so nothing else was merged
        assert rows_not is not None
        assert _kernel.Region.split_spans_by_reach(
            KEY, *_product_stream(rows, np.int64), b, len(across) - 1, op="not") is None
        merged_across = _kernel.Region.from_spans(KEY, *_product_stream(across, np.int64))
        expected = _kl_rings(apart) + _kl_of(merged_across.boolean_split(b, "not")[0])
        assert (_kl_of(rows_not) ^ expected).is_empty()
        rows_and, view = _kernel.Region.split_spans_by_reach(
            KEY, *_product_stream(rows, np.int64), b, len(across), op="and")
        assert view is False
        expected = _kl_rings(inside) + _kl_of(merged_across.boolean_split(b, "and")[0])
        assert (_kl_of(rows_and) ^ expected).is_empty()

    def test_a_path_too_long_to_walk_merges_its_rows(self):
        """A partner of more than 4,096 vertices: its rows are merged, still exact."""
        n = 6000
        angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        circle = [(int(6000 + 7000 * np.cos(t)), int(6000 + 7000 * np.sin(t))) for t in angles]
        rows = _rows(9)
        b = _merged_partner([circle])
        stream = _product_stream(rows, np.int64)
        rows_and, view = _kernel.Region.split_spans_by_reach(KEY, *stream, b, len(rows), op="and")
        assert view is not False, "no row is placed inside a path that is not walked"
        a_kl, b_kl = _kl_rings(rows), _kl_partner([circle])
        assert _within_a_dbu(_kl_of(rows_and), a_kl & b_kl)
        rows_not, _ = _kernel.Region.split_spans_by_reach(KEY, *stream, b, len(rows), op="not")
        assert _within_a_dbu(_kl_of(rows_not), a_kl - b_kl)

    def test_rows_with_holes_go_with_their_hull(self):
        """A clockwise stream (holes as rings after their hull): a framed row inside B keeps its hole."""
        frame = [_rect(3000, 3000, 5000, 5000)[::-1], _rect(3500, 3500, 4500, 4500)]
        outside = [_rect(-3000, -3000, -2000, -2000)[::-1], _rect(-2800, -2800, -2200, -2200)]
        across = [_rect(-200, 5000, 400, 5600)[::-1], _rect(-100, 5100, 300, 5500)]
        rings = frame + outside + across
        b = _merged_partner(PARTNERS["boundary_octagon"])
        xs, ys, sizes = _stream(rings, np.int64)
        a = _kernel.Region.from_spans(KEY, xs, ys, sizes, clockwise=True)
        a_kl = _kl_of(a)
        b_kl = _kl_partner(PARTNERS["boundary_octagon"])
        rows_and, view = _kernel.Region.split_spans_by_reach(KEY, xs, ys, sizes, b, 6, clockwise=True, op="and")
        assert view is False
        assert (_kl_of(rows_and) ^ (a_kl & b_kl)).is_empty()
        rows_not, _ = _kernel.Region.split_spans_by_reach(KEY, xs, ys, sizes, b, 6, clockwise=True, op="not")
        assert (_kl_of(rows_not) ^ (a_kl - b_kl)).is_empty()


def _write_layout(path, partner, sloped=True):
    """A deep layout: the rows in a cell placed upright and mirrored, the partner at top (8/29).

    Returns
    -------
    tuple of kdb.Region
        A and B as KLayout reads them, flat.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    drw, res = layout.layer(8, 0), layout.layer(8, 29)
    top, cell = layout.create_cell("TOP"), layout.create_cell("ROWS")
    for ring in _rows(13, sloped=sloped):  # loop-ok: fixture
        cell.shapes(drw).insert(kdb.SimplePolygon([kdb.Point(x, y) for x, y in ring], True))
    top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(0, False, 0, 0)))
    top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(0, True, 0, 12000)))
    # the partner region held while its polygons are inserted (iterating a
    # temporary region inserted nothing of a box partner)
    b_kl = _kl_partner(PARTNERS[partner])
    top.shapes(res).insert(b_kl)
    layout.write(str(path))
    a_kl = kdb.Region(top.begin_shapes_rec(drw))
    a_kl.merge()
    b_kl.merge()
    return a_kl, b_kl


def _canonical(x, y, sizes):
    """Each row as KLayout writes the polygon it outlines, sorted."""
    out, at = [], 0
    for n in sizes.tolist():  # loop-ok: test oracle
        ring = kdb.Polygon([kdb.Point(int(a), int(b)) for a, b in zip(x[at:at + n], y[at:at + n])], True)
        out += [str(p) for p in kdb.Region(ring).merged().each()]
        at += n
    return sorted(out)


@pytest.fixture(name="routed")
def _routed(monkeypatch):
    """The C++ route, deep, the split taken from a few rows on."""
    before = settings.mode, settings.device
    settings.mode, settings.device = "deep", "cpu"
    monkeypatch.setattr(_cppcmds, "_SPLIT_MIN_ROWS", 16)
    yield monkeypatch
    settings.mode, settings.device = before


class TestTheRouteAnswers:
    """``drw - boundary`` / ``drw & seal`` on the route: KLayout's polygons, A never merged whole."""

    @pytest.mark.parametrize("partner", ["boundary_octagon", "seal_ring", "boundary_box", "frame"])
    def test_every_reader_reads_klayouts_polygons(self, routed, tmp_path, partner):
        """Rectilinear rows: the report items, ``size`` and the rows are KLayout's polygons, exactly.

        The whole merge covers the same point set but may list two pieces
        that touch at one point (a box partner's corner) as two polygons,
        where KLayout and the merged view of the split's parts have one.
        """
        gds = tmp_path / "outline.gds"
        a_kl, b_kl = _write_layout(gds, partner, sloped=False)
        # written as _canonical writes a row
        reference = {op: sorted(str(q) for p in region.each() for q in kdb.Region(p).merged().each())
                     for op, region in (("not", a_kl - b_kl), ("and", a_kl & b_kl))}
        readers = []
        for min_rows in (16, 1 << 40):  # loop-ok: two routes
            routed.setattr(_cppcmds, "_SPLIT_MIN_ROWS", min_rows)
            layout = davinci.Layout(str(gds))
            drw, res = layout.read_layer(8, 0), layout.read_layer(8, 29)
            answers = {"not": drw - res, "and": drw & res}
            if min_rows == 16:
                assert drw._handle is None, "the split never merges A whole"
                assert answers["and"]._split and answers["not"]._split
            rdb = report_module.report(str(tmp_path / f"r{min_rows}.lyrdb"), layout, "t")
            got = {}
            for op, answer in answers.items():  # loop-ok: two answers
                items = rdb.add_output(answer, category=op)
                got[op] = (items, int(answer.size), _canonical(*(np.asarray(c) for c in answer._cpp_rings())))
            readers.append(got)
        for op in ("not", "and"):  # loop-ok: two answers
            items, size, polygons = readers[0][op]
            assert items == size == len(reference[op])
            assert polygons == reference[op]
            whole = kdb.Region([kdb.Polygon.from_s(text) for text in readers[1][op][2]])
            assert (whole ^ kdb.Region([kdb.Polygon.from_s(text) for text in polygons])).is_empty()

    @pytest.mark.parametrize("partner", ["boundary_octagon", "seal_ring", "sloped_triangle"])
    def test_sloped_rows_within_a_dbu_of_klayout(self, routed, tmp_path, partner):
        """Sloped rows: the merged answer within a dbu of KLayout's and of the whole merge's."""
        gds = tmp_path / "sloped.gds"
        a_kl, b_kl = _write_layout(gds, partner)
        views = []
        for min_rows in (16, 1 << 40):  # loop-ok: two routes
            routed.setattr(_cppcmds, "_SPLIT_MIN_ROWS", min_rows)
            layout = davinci.Layout(str(gds))
            drw, res = layout.read_layer(8, 0), layout.read_layer(8, 29)
            views.append([_kl_region(*(np.asarray(c) for c in answer._cpp_rings()))
                          for answer in (drw - res, drw & res)])
        for got, whole, expected in zip(views[0], views[1], (a_kl - b_kl, a_kl & b_kl)):  # loop-ok: two
            assert _within_a_dbu(got, expected)
            assert _within_a_dbu(got, whole)
            assert got.count() == whole.count()


class TestTheRoutedArea:
    """``area()`` of a route layer: the C++ sum of its merged region, the other path's number.

    The other path is ``area()`` with ``_cppcmds._AREA_FROM_REGION`` off.
    """

    def test_the_same_number_as_the_other_path(self, routed, tmp_path):
        """Rectilinear rows: the C++ sum is the other path's number, exactly."""
        gds = tmp_path / "area.gds"
        _write_layout(gds, "seal_ring", sloped=False)
        answers = []
        for in_cpp in (True, False):  # loop-ok: two routes
            routed.setattr(_cppcmds, "_AREA_FROM_REGION", in_cpp)
            layout = davinci.Layout(str(gds))
            drw, res = layout.read_layer(8, 0), layout.read_layer(8, 29)
            joined = drw | res
            cut = drw - res
            kept = drw & res
            answers.append([(a.value, a.dimension, a.dbu, a.microns)
                            for a in (joined.area(), cut.area(), kept.area())])
        assert answers[0] == answers[1]
        assert all(value > 0 for value, *_ in answers[0])

    def test_sloped_rows_no_further_from_klayout_than_the_other_path(self, routed, tmp_path):
        """Sloped rows: merges may round crossings of A's own rows differently.

        Measured on this scene: KLayout 0.30.9 ``(a + b).merged().area()``
        100,897,912 dbu^2, the C++ sum 100,897,796, release 1.2.0's Python
        body's 100,897,610. Neither is exact; the C++ sum is never further
        off than the other path's.
        """
        gds = tmp_path / "area.gds"
        a_kl, b_kl = _write_layout(gds, "seal_ring", sloped=True)
        expected = ((a_kl + b_kl).merged().area(), (a_kl - b_kl).area(), (a_kl & b_kl).area())
        answers = []
        for in_cpp in (True, False):  # loop-ok: two routes
            routed.setattr(_cppcmds, "_AREA_FROM_REGION", in_cpp)
            layout = davinci.Layout(str(gds))
            drw, res = layout.read_layer(8, 0), layout.read_layer(8, 29)
            answers.append([a.area().value for a in (drw | res, drw - res, drw & res)])
        for ours, other, kl in zip(answers[0], answers[1], expected):  # loop-ok: three
            assert abs(ours - kl) <= abs(other - kl)
            assert abs(ours - kl) <= 1e-5 * kl

    def test_native_area_and_its_filter_ignore_retired_route_switches(self, routed, tmp_path):
        """Both scalar and window forms are native and agree under either switch."""
        from davinci.cpproute import _ROUTED

        gds = tmp_path / "area.gds"
        _write_layout(gds, "frame", sloped=False)
        results = []
        for in_cpp in (True, False):  # loop-ok: two routes
            routed.setattr(_cppcmds, "_AREA_FROM_REGION", in_cpp)
            layout = davinci.Layout(str(gds))
            drw = layout.read_layer(8, 0)
            before = _ROUTED["area"]
            total = drw.area()
            read_routed = _ROUTED["area"] - before
            cut = drw - layout.read_layer(8, 29)
            filtered = cut.area(0.01, None)
            results.append((total.value, int(filtered.size), cut.area().value, read_routed))
        assert results[0][:3] == results[1][:3]
        assert results[0][3] == results[1][3] == 1
        assert results[0][0] >= results[0][2] > 0
