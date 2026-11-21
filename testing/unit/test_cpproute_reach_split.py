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
"""``A - B`` and ``A & B`` with a small B merge only the rows of A that B reaches.

A connectivity layer is ``metal_drw - metal_res``: millions of metal rows,
a power mesh tying most of them into a few giant clusters, against a
resistor marker of one or two polygons. Merging the whole metal layer to
subtract one polygon cost basilisk (deep) 3,015 s. A row whose box meets no
polygon box of B shares no point with B, so on the C++ route
(``Region.split_spans_by_reach``) such a FAR row passes into ``A - B`` as it
stands and contributes nothing to ``A & B``; only the rows B reaches are
merged and cut.

Held here, against KLayout 0.30.9 and against the whole-merge answer: the
same point set for ``-`` and ``&`` -- a mesh whose rows the partner cuts
through, a partner touching one mesh bar, one touching a row only along an
edge or at a corner, a partner with a hole that frames rows, a sloped
partner over sloped rows, rows written in both windings (mirrored
placements), a self-crossing row -- at both column widths; the far rows are
exactly the rows no partner box meets; ``&``'s answer is merged and ``-``'s
merged view (built from its rows on first read) has the polygons of the
whole merge's; the split declines above its reach limit, for an empty
partner and for a small layer, and the layer is then read once.

``-``'s answer holds PARTS -- the far rows as they stand, then the pieces --
which overlap and repeat where A's rows do; every reader of rows (the
report's ``output``, ``size``, ``sizes``, the columns, a row-index
``select``, a ``join`` of the answer) reads what the whole merge answers,
KLayout's polygons, flat and deep, while the connectivity reads the parts
and never builds their merge.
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
    """An octagon of half-width ``r``, its corners cut by ``c``."""
    return [(cx - r + c, cy - r), (cx + r - c, cy - r), (cx + r, cy - r + c), (cx + r, cy + r - c),
            (cx + r - c, cy + r), (cx - r + c, cy + r), (cx - r, cy + r - c), (cx - r, cy - r + c)]


def _mesh_rows(seed, bow_tie=True):
    """Rows of a mesh with satellites, in both windings, and one self-crossing row.

    The bow tie is left out of a written layout (``bow_tie=False``): the
    reader drops a ring of zero signed area, which KLayout keeps as two
    triangles -- a reader convention, not this command's.

    Returns
    -------
    list of list of tuple
        Rings: horizontal and vertical bars that cross into one cluster,
        boxes and octagons near them, sloped bars, a bow tie, and a third of
        the rings written clockwise (as a mirrored placement projects them).
    """
    rnd = np.random.default_rng(seed)
    rings = []
    for k in range(12):  # loop-ok: fixture
        rings.append(_rect(0, k * 1000, 12000, k * 1000 + 200))
        rings.append(_rect(k * 1000, 0, k * 1000 + 200, 12000))
    for _ in range(300):  # loop-ok: fixture
        x, y = (int(v) for v in rnd.integers(0, 11500, 2))
        kind = rnd.random()
        if kind < 0.6:
            rings.append(_rect(x, y, x + int(rnd.integers(30, 400)), y + int(rnd.integers(30, 400))))
        elif kind < 0.8:
            rings.append(_octagon(x, y, int(rnd.integers(80, 200)), 40))
        else:
            rings.append([(x, y), (x + 120, y), (x + 520, y + 290), (x + 400, y + 290)])
    if bow_tie:
        rings.append([(5100, 5100), (5500, 5500), (5500, 5100), (5100, 5500)])
    return [ring[::-1] if k % 3 == 0 else ring for k, ring in enumerate(rings)]  # loop-ok: fixture


#: Partners: name -> rings (merged before use).
PARTNERS = {
    "one_box_on_a_bar": [_rect(3050, 2900, 3150, 3300)],
    # along a bar's end edge, and at another bar's corner only
    "edge_and_corner_touch": [_rect(12000, 1050, 12500, 1150), _rect(12000, 11200, 12400, 11600)],
    "frame_with_hole": [[(1500, 1500), (4500, 1500), (4500, 4500), (1500, 4500), (1500, 1500),
                         (2500, 2500), (2500, 3500), (3500, 3500), (3500, 2500), (2500, 2500)]],
    "sloped_triangle": [[(7000, 7000), (9100, 7300), (7600, 9050)]],
    "over_the_bow_tie": [_rect(5200, 5000, 5300, 5600)],
}


def _stream(rings, dtype):
    """``(x, y, sizes)`` columns of ``rings`` at ``dtype``."""
    xs = np.array([p[0] for r in rings for p in r], dtype=dtype)
    ys = np.array([p[1] for r in rings for p in r], dtype=dtype)
    sizes = np.array([len(r) for r in rings], dtype=np.int64)
    return xs, ys, sizes


def _product_stream(rings, dtype):
    """The stream as the product holds it: rings reversed (clockwise outers)."""
    return _stream([r[::-1] for r in rings], dtype)


def _merged(rings):
    """A merged flat-engine region of ``rings``."""
    return _kernel.Region.from_rings(KEY, *_stream(rings, np.int64), merge=True)


def _kl_region(x, y, sizes):
    """A KLayout region over a product ring stream, each ring taken raw."""
    region = kdb.Region()
    at = 0
    for n in sizes.tolist():  # loop-ok: test oracle
        pts = [kdb.Point(int(px), int(py)) for px, py in zip(x[at:at + n], y[at:at + n])]
        region.insert(kdb.SimplePolygon(pts, True))
        at += n
    return region


def _kl_of(region):
    """A KLayout region over a flat-engine region's polygons."""
    return _kl_region(*region.rings())


def _kl_rings(rings):
    """A KLayout region over plain rings, each raw."""
    return _kl_region(*_stream(rings, np.int64))


def _within_a_dbu(ours, theirs):
    """Whether two point sets differ by nothing wider than a dbu per edge.

    The XOR is opened by one dbu (shrunk, then whatever survives is a
    difference): a sloped edge crossing the partner's edge between grid
    points lands on the grid one way here and another way in KLayout, and
    the raw XOR keeps that as a sliver a dbu thin.
    """
    return (ours ^ theirs).sized(-1).is_empty()


def _box_of(ring):
    xs, ys = [p[0] for p in ring], [p[1] for p in ring]
    return min(xs), min(ys), max(xs), max(ys)


class TestTheSplitIsTheBooleanOverAll:
    """``far rows + (reached - B)`` and ``reached & B`` against KLayout 0.30.9."""

    @pytest.mark.parametrize("dtype", [np.int32, np.int64])
    @pytest.mark.parametrize("partner", sorted(PARTNERS))
    @pytest.mark.parametrize("seed", [5, 11])
    def test_the_same_point_set_as_klayout(self, seed, partner, dtype):
        rows = _mesh_rows(seed)
        b = _merged(PARTNERS[partner])
        got = _kernel.Region.split_spans_by_reach(KEY, *_product_stream(rows, dtype), b, len(rows))
        assert got is not None
        far, reached = got
        a_kl, b_kl = _kl_rings(rows), _kl_rings(PARTNERS[partner])
        # the route's own whole merge of the same stream
        whole = _kernel.Region.from_spans(KEY, *_product_stream(rows, dtype))
        pieces, _view = reached.boolean_split(b, "not")
        ours_not = _kl_of(far) + _kl_of(pieces)
        assert _within_a_dbu(ours_not, a_kl - b_kl)
        # The whole merge's answer is within a dbu of it too, not vertex for
        # vertex: that merge rounds the crossings of A's own sloped rows to
        # the grid, where the far rows are kept as drawn.
        assert _within_a_dbu(ours_not, _kl_of(whole.boolean_split(b, "not")[0]))
        pieces, _view = reached.boolean_split(b, "and")
        assert _within_a_dbu(_kl_of(pieces), a_kl & b_kl)
        whole_and = whole.boolean_split(b, "and")[0]
        assert (_kl_of(pieces) ^ _kl_of(whole_and)).is_empty()
        assert pieces.count() == whole_and.count()
        # the one-call form: the same point sets (it places rows by B's
        # outline, so a row in the frame's hole is far there, not reached)
        stream = _product_stream(rows, dtype)
        rows_not, view_not = _kernel.Region.split_spans_by_reach(KEY, *stream, b, len(rows), op="not")
        assert view_not is None
        assert (_kl_of(rows_not) ^ ours_not).is_empty()
        rows_and, _view = _kernel.Region.split_spans_by_reach(KEY, *stream, b, len(rows), op="and")
        assert (_kl_of(rows_and) ^ _kl_of(pieces)).is_empty()
        with pytest.raises(ValueError):
            _kernel.Region.split_spans_by_reach(KEY, *stream, b, len(rows), op="or")

    @pytest.mark.parametrize("partner", sorted(PARTNERS))
    def test_far_rows_are_the_rows_no_partner_box_meets(self, partner):
        rows = _mesh_rows(7)
        boxes = [_box_of(r) for r in PARTNERS[partner]]

        def meets(ring):
            x0, y0, x1, y1 = _box_of(ring)
            return any(x0 <= bx1 and bx0 <= x1 and y0 <= by1 and by0 <= y1
                       for bx0, by0, bx1, by1 in boxes)

        far_expected = [r for r in rows if not meets(r)]
        far, reached = _kernel.Region.split_spans_by_reach(
            KEY, *_product_stream(rows, np.int64), _merged(PARTNERS[partner]), len(rows))
        assert far.count() == len(far_expected)
        # each far row is its ring as given, positive (outer, no merge)
        assert (_kl_of(far) ^ _kl_rings(far_expected)).is_empty()
        assert (_kl_of(reached) ^ _kl_rings([r for r in rows if meets(r)])).is_empty()
        assert reached.count() > 0

    def test_declines_above_its_reach_limit(self):
        rows = _mesh_rows(3)
        b = _merged(PARTNERS["one_box_on_a_bar"])
        stream = _product_stream(rows, np.int64)
        assert _kernel.Region.split_spans_by_reach(KEY, *stream, b, 0) is None
        assert _kernel.Region.split_spans_by_reach(KEY, *stream, b, len(rows)) is not None

    def test_a_malformed_stream_is_refused(self):
        b = _merged(PARTNERS["one_box_on_a_bar"])
        xs, ys, sizes = _product_stream(_mesh_rows(3), np.int64)
        with pytest.raises(ValueError):
            _kernel.Region.split_spans_by_reach(KEY, xs, ys, sizes + 1, b, 10)


class TestABigClusterLessManyPolygons:
    """A merged cluster of thousands of polygons less hundreds of B polygons, one task per A polygon."""

    @staticmethod
    def _scene(seed):
        # 10,000 octagons (not rectangles: a rectangle is sorted before the
        # clusters) in a 100 x 100 field, and a frame round them whose box
        # puts every one of them in one cluster
        rows = [_octagon(60 + 120 * i, 60 + 120 * j, 50, 15) for i in range(100) for j in range(100)]
        rows.append([(-500, -500), (12500, -500), (12500, 12500), (-500, 12500), (-500, -500),
                     (-300, -300), (-300, 12300), (12300, 12300), (12300, -300), (-300, -300)])
        rnd = np.random.default_rng(seed + 100)
        partner = []
        for _ in range(110):  # loop-ok: fixture
            x, y = (int(v) for v in rnd.integers(-600, 12400, 2))
            partner.append(_rect(x, y, x + int(rnd.integers(20, 300)), y + int(rnd.integers(20, 300))))
        partner.append([(6000, 6000), (6800, 6350), (6100, 6900)])
        return rows, partner

    @pytest.mark.parametrize("op", ["not", "and"])
    @pytest.mark.parametrize("seed", [21, 22])
    def test_klayout_and_the_few_b_tasks_agree(self, seed, op):
        rows, partner = self._scene(seed)
        a = _kernel.Region.from_spans(KEY, *_product_stream(rows, np.int64))
        b = _merged(partner)
        assert b.count() > 64 and a.count() > 64 * b.count()
        pieces, _view = a.boolean_split(b, op)
        a_kl, b_kl = _kl_rings(rows), _kl_rings(partner)
        assert _within_a_dbu(_kl_of(pieces), (a_kl - b_kl) if op == "not" else (a_kl & b_kl))
        # the oracle: B in chunks of at most 64 polygons, each the few-B split
        x, y, sizes = b.rings()
        starts = np.concatenate([[0], np.cumsum(sizes)])
        chunks = []
        for at in range(0, len(sizes), 50):  # loop-ok: test oracle
            stop = min(at + 50, len(sizes))
            chunks.append(_kernel.Region.from_rings(
                KEY, x[starts[at]:starts[stop]], y[starts[at]:starts[stop]], sizes[at:stop], merge=True))
        if op == "not":
            oracle = a
            for chunk in chunks:  # loop-ok: test oracle
                oracle = oracle.boolean_split(chunk, "not")[0].merged()
            assert (_kl_of(pieces) ^ _kl_of(oracle)).is_empty()
        else:
            got = kdb.Region()
            for chunk in chunks:  # loop-ok: test oracle
                got += _kl_of(a.boolean_split(chunk, "and")[0])
            assert (_kl_of(pieces) ^ got).is_empty()


def _write_layout(path, partner):
    """A deep layout: the mesh rows in a cell placed upright, mirrored and turned, and B at top.

    Returns
    -------
    kdb.Layout
        The layout written to ``path``.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    drw, res = layout.layer(8, 0), layout.layer(8, 29)
    top, mesh = layout.create_cell("TOP"), layout.create_cell("MESH")
    for ring in _mesh_rows(13, bow_tie=False):  # loop-ok: fixture
        mesh.shapes(drw).insert(kdb.SimplePolygon([kdb.Point(x, y) for x, y in ring], True))
    top.insert(kdb.CellInstArray(mesh.cell_index(), kdb.Trans(0, False, 0, 0)))
    top.insert(kdb.CellInstArray(mesh.cell_index(), kdb.Trans(0, True, 0, -500)))
    top.insert(kdb.CellInstArray(mesh.cell_index(), kdb.Trans(1, False, 30000, 0)))
    for ring in PARTNERS[partner]:  # loop-ok: fixture
        top.shapes(res).insert(kdb.Polygon([kdb.Point(x, y) for x, y in ring]))
    top.shapes(res).insert(kdb.Box(29000, 5000, 29100, 5200))  # on the turned copy's bar
    layout.write(str(path))
    return layout


#: A third layer (9/1) for a join: over a mesh crossing, exactly a far
#: duplicated row of A, and far from everything.
THIRD = [_rect(4950, 4950, 5300, 5100), _rect(23000, 23000, 23400, 23400), _rect(50000, 50000, 50300, 50300)]


def _write_overlapping(path, deep):
    """A mesh, rows overlapping and repeated, corner touches; B on the mesh and inside a row.

    Returns
    -------
    tuple of kdb.Region
        A, B and the third layer (``THIRD``) as KLayout reads them, flat.
    """
    rnd = np.random.default_rng(7)
    rings = []
    for k in range(10):  # loop-ok: fixture
        rings += [_rect(0, k * 1000, 10000, k * 1000 + 200), _rect(k * 1000, 0, k * 1000 + 200, 10000)]
    for _ in range(200):  # loop-ok: fixture
        x, y = (int(v) for v in rnd.integers(0, 9500, 2))
        w, h = (int(v) for v in rnd.integers(40, 400, 2))
        rings.append(_rect(x, y, x + w, y + h))
        if rnd.random() < 0.3:
            rings.append(_rect(x + 10, y + 10, x + w + 10, y + h + 10))  # an overlapping twin
        if rnd.random() < 0.1:
            rings.append(_rect(x, y, x + w, y + h))  # an exact duplicate
    rings += [_rect(20000, 20000, 20500, 20500), _rect(20500, 20500, 21000, 21000),  # a far corner touch
              _rect(23000, 23000, 23400, 23400), _rect(23000, 23000, 23400, 23400),
              _rect(26000, 26000, 27000, 27000)]
    partner = [_rect(3050, 2900, 3150, 3300),  # on the mesh; two boxes meeting at a corner in a row
               _rect(26200, 26200, 26500, 26500), _rect(26500, 26500, 26800, 26800)]
    layout = kdb.Layout()
    layout.dbu = 0.001
    drw, res, third = layout.layer(8, 0), layout.layer(8, 29), layout.layer(9, 1)
    top = layout.create_cell("TOP")
    holder = layout.create_cell("A") if deep else top
    for ring in rings:  # loop-ok: fixture
        holder.shapes(drw).insert(kdb.SimplePolygon([kdb.Point(x, y) for x, y in ring], True))
    if deep:
        top.insert(kdb.CellInstArray(holder.cell_index(), kdb.Trans(0, False, 0, 0)))
        top.insert(kdb.CellInstArray(holder.cell_index(), kdb.Trans(0, True, 0, -300)))
        top.insert(kdb.CellInstArray(holder.cell_index(), kdb.Trans(1, False, 40000, 0)))
    for ring in partner:  # loop-ok: fixture
        top.shapes(res).insert(kdb.Polygon([kdb.Point(x, y) for x, y in ring]))
    for ring in THIRD:  # loop-ok: fixture
        top.shapes(third).insert(kdb.Polygon([kdb.Point(x, y) for x, y in ring]))
    layout.write(str(path))
    a_kl, b_kl, c_kl = kdb.Region(), kdb.Region(), kdb.Region()
    a_kl.insert(top.begin_shapes_rec(drw))  # copied now: the layout dies with this call
    b_kl.insert(top.begin_shapes_rec(res))
    c_kl.insert(top.begin_shapes_rec(third))
    return a_kl, b_kl, c_kl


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


def _answer_kl(layer):
    """A KLayout region over an answer's rows."""
    return _kl_region(*(np.asarray(c) for c in layer._cpp_rings()))


class TestTheRouteAnswers:
    """``drw - res`` / ``drw & res`` on the route: KLayout's point set, A never merged."""

    @pytest.mark.parametrize("partner", sorted(PARTNERS))
    def test_not_and_and_against_klayout_and_the_whole_merge(self, routed, tmp_path, partner):
        gds = tmp_path / "split.gds"
        kl = _write_layout(gds, partner)
        top = kl.top_cell()
        a_kl = kdb.Region(top.begin_shapes_rec(kl.layer(8, 0)))
        b_kl = kdb.Region(top.begin_shapes_rec(kl.layer(8, 29)))

        layout = davinci.Layout(str(gds))
        drw, res = layout.read_layer(8, 0), layout.read_layer(8, 29)
        not_split = drw - res
        and_split = drw & res
        assert drw._handle is None, "the split never merges A"
        assert not_split._mhandle is False, "the difference's rows are unmerged"
        assert _within_a_dbu(_answer_kl(not_split), a_kl - b_kl)
        assert _within_a_dbu(_answer_kl(and_split), a_kl & b_kl)

        # the whole merge's answers: the same polygons in the merged views
        routed.setattr(_cppcmds, "_SPLIT_MIN_ROWS", 1 << 40)
        again = davinci.Layout(str(gds))
        drw2, res2 = again.read_layer(8, 0), again.read_layer(8, 29)
        not_whole, and_whole = drw2 - res2, drw2 & res2
        assert drw2._handle is not None
        view_split, view_whole = not_split._cpp_region(), not_whole._cpp_region()
        assert view_split.count() == view_whole.count()
        assert (_kl_of(view_split) ^ _kl_of(view_whole)).is_empty()
        assert (_answer_kl(not_split) ^ _answer_kl(not_whole)).is_empty()
        assert and_split._cpp_region().count() == and_whole._cpp_region().count()
        assert sorted(np.asarray(and_split._cpp_rings()[2]).tolist()) == \
            sorted(np.asarray(and_whole._cpp_rings()[2]).tolist())

    def test_an_empty_partner_reads_the_whole_merge_once(self, routed, tmp_path):
        gds = tmp_path / "empty.gds"
        _write_layout(gds, "one_box_on_a_bar")
        layout = davinci.Layout(str(gds))
        drw, nothing = layout.read_layer(8, 0), layout.read_layer(8, 77)
        answer = drw - nothing
        assert drw._handle is not None
        assert answer._handle is drw._handle

    def test_a_small_layer_keeps_the_whole_merge(self, routed, tmp_path):
        routed.setattr(_cppcmds, "_SPLIT_MIN_ROWS", 1 << 40)
        gds = tmp_path / "small.gds"
        _write_layout(gds, "one_box_on_a_bar")
        layout = davinci.Layout(str(gds))
        drw, res = layout.read_layer(8, 0), layout.read_layer(8, 29)
        calls = []
        real = _cppcmds._flat_rows

        def counted(layer, *args, **kwargs):
            calls.append(layer)
            return real(layer, *args, **kwargs)

        routed.setattr(_cppcmds, "_flat_rows", counted)
        answer = drw - res
        assert drw._handle is not None and answer._mhandle is not False
        assert len(calls) == 2, "one read per operand: A's rows read for the test are merged, not read again"

    @pytest.mark.parametrize("deep", [False, True])
    def test_every_reader_of_rows_reads_the_whole_merges_rows(self, routed, tmp_path, deep):
        """``(big - small).output()``: the report, ``size``, ``sizes``, the columns and ``select``.

        And a join of the answer: ``(big - small).join(third)`` lists the
        answer's merged polygons and the third layer's, never the parts.
        """
        gds = tmp_path / "rows.gds"
        a_kl, b_kl, c_kl = _write_overlapping(gds, deep)
        reference = sorted(str(p) for p in (a_kl - b_kl).each())
        joined_reference = sorted(reference + [str(p) for p in c_kl.each()])
        readers = []
        for min_rows in (16, 1 << 40):  # loop-ok: two routes
            routed.setattr(_cppcmds, "_SPLIT_MIN_ROWS", min_rows)
            layout = davinci.Layout(str(gds))
            answer = layout.read_layer(8, 0) - layout.read_layer(8, 29)
            assert bool(answer._split) == (min_rows == 16)
            rdb = report_module.report(str(tmp_path / f"r{min_rows}.lyrdb"), layout, "t")
            items = rdb.add_output(answer, category="X")
            size, sizes = int(answer.size), sorted(np.asarray(answer.sizes).tolist())
            x, y, row_sizes, _ = answer.row_vertices()
            polygons = _canonical(*(np.asarray(c) for c in (x, y, row_sizes)))
            picked = answer.select(np.arange(0, size, 2))
            joined = answer.join(layout.read_layer(9, 1))
            joined_items = rdb.add_output(joined, category="J")
            jx, jy, j_sizes, _ = joined.row_vertices()
            joined_polygons = _canonical(*(np.asarray(c) for c in (jx, jy, j_sizes)))
            readers.append((items, size, sizes, polygons, int(picked.size),
                            joined_items, int(joined.size), joined_polygons))
        assert readers[0] == readers[1]
        items, size, _, polygons, _, joined_items, joined_size, joined_polygons = readers[0]
        assert items == size == len(reference)
        assert polygons == reference
        assert joined_items == joined_size == len(joined_reference)
        assert joined_polygons == joined_reference

    def test_the_connectivity_never_merges_the_split_answer(self, routed, tmp_path):
        gds = tmp_path / "nets.gds"
        _write_overlapping(gds, False)
        layout = davinci.Layout(str(gds))
        res = layout.read_layer(8, 29)
        con = layout.read_layer(8, 0) - res
        conn = layout.connectivity()
        conn.connect(con, res)
        # the nets of another layer, as the deck asks for the NWell's: the
        # extraction reads every registered layer's rows
        nets = conn.nets(res)
        assert len(set(nets.net_ids.tolist())) >= 1
        assert con._split and con._mhandle is False, "the nets read the parts"

    def test_the_nets_of_the_split_answer(self, routed, tmp_path):
        """The connectivity reads rows: the split answer conducts as the merged one."""
        gds = tmp_path / "nets.gds"
        _write_layout(gds, "frame_with_hole")
        counts = []
        for min_rows in (16, 1 << 40):  # loop-ok: two routes
            routed.setattr(_cppcmds, "_SPLIT_MIN_ROWS", min_rows)
            layout = davinci.Layout(str(gds))
            res = layout.read_layer(8, 29)
            con = layout.read_layer(8, 0) - res
            conn = layout.connectivity()
            conn.connect(con, res)
            nets = conn.nets(con)
            counts.append(len(set(nets.net_ids.tolist())))
        assert counts[0] == counts[1] > 1
