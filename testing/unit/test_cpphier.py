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
"""The hierarchical driver on the C++ route (``davinci._cpphier``) against KLayout.

One planted via hierarchy (layer 1/0) whose every stored row is, in every
placement, its own merged polygon -- through every way a cut layer gets
there on a real chip:

  VIA   a 190 nm square, a 220 nm square, a 190 x 1000 nm bar
  BAR   one 190 x 1500 nm bar, placed only TURNED (R90 / R270): its x
        extent is its stored height in every image
  STACK VIA twice on one spot (a TIE: two identical records) and a square
        of its own on VIA's 190 nm square (a TWIN of an own row and a
        placed one)
  TOP   VIA upright, R90, mirrored, M90; a 6 x 5 array of VIA; the same
        array again (a tie of two arrays); an SREF on one member of it (a
        twin from another item); STACK; BAR twice; a square of its own

and a far seal ring (39/0) that overlaps nothing. Every command is held to
KLayout 0.30.9's flat answer on the merged layer, polygon for polygon
(vertex sets); the hierarchical answer is
held to be the one taken (a :class:`~davinci._cpphier.HierCppLayer` over
stored rows, its flat region never built). Then the cases that must leave
the hierarchy: a placement whose squares ABUT a neighbour's (a crossing),
a seal over one via (an overlap), and a bar placed both upright and turned
under a width window that tells the two apart -- each answered by the flat
route, still KLayout's answer.

THE HOST IS THEIR SUBJECT (the C++ route computes on the host).
"""

import numpy as np
import pytest

import davinci
from davinci import _cpphier, _kernel, cpproute
from davinci.settings import settings

pytestmark = pytest.mark.host

VIA, SEAL = (1, 0), (39, 0)


@pytest.fixture(autouse=True)
def _cpp_route(monkeypatch):
    """The C++ route on a CPU run, the router's size floor off.

    Yields
    ------
    None
        Nothing; the session's route, device and router afterwards.
    """
    before = settings.device
    settings.device = "cpu"
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    was = _cpphier.set_enabled(True)
    yield
    _cpphier.set_enabled(was)
    settings.device = before


def _cell(layout, name, boxes):
    """A cell holding boxes on the via layer."""
    import klayout.db as kdb

    cell = layout.create_cell(name)
    for x0, y0, x1, y1 in boxes:  # loop-ok: fixture
        cell.shapes(layout.layer(*VIA)).insert(kdb.Box(x0, y0, x1, y1))
    return cell


#: A 1 um octagon with 300 nm chamfers: a simple polygon that is not a box.
OCTAGON = [(300, 0), (700, 0), (1000, 300), (1000, 700), (700, 1000), (300, 1000), (0, 700), (0, 300)]


def _planted(path, abut=False, seal_over=False, bar_upright=False, octagon_touch=False,
             seal_frame=None):
    """Write the planted via hierarchy of the module docstring.

    Parameters
    ----------
    path : str
        The GDS file to write.
    abut : bool, optional
        Add a VIA placed 190 nm right of another: their 190 nm squares
        abut (a crossing).
    seal_over : bool, optional
        Put a seal box over one placed via square.
    bar_upright : bool, optional
        Also place BAR upright, so the cell occurs in both axis classes.
    octagon_touch : bool, optional
        Put a square of TOP's on the upright octagon's right edge.
    seal_frame : {None, "square", "chamfered"}, optional
        Add a seal ring around everything: a frame with a hole.
    """
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.dbu = 0.001
    via = _cell(layout, "VIA", [(0, 0, 190, 190), (600, 0, 820, 220), (1200, 0, 1390, 1000)])
    bar = _cell(layout, "BAR", [(0, 0, 190, 1500)])
    stack = _cell(layout, "STACK", [(0, 0, 190, 190)])
    stack.insert(kdb.CellInstArray(via.cell_index(), kdb.Trans(0, 0)))
    stack.insert(kdb.CellInstArray(via.cell_index(), kdb.Trans(0, 0)))
    top = _cell(layout, "TOP", [(-5000, -5000, -4810, -4810)])

    def place(cell, trans, **lattice):
        if lattice:
            top.insert(kdb.CellInstArray(cell.cell_index(), trans, kdb.Vector(lattice["cx"], 0),
                                         kdb.Vector(0, lattice["ry"]), lattice["n"], lattice["m"]))
        else:
            top.insert(kdb.CellInstArray(cell.cell_index(), trans))

    place(via, kdb.Trans(0, 0))
    place(via, kdb.Trans(kdb.Trans.R90, 10000, 0))
    place(via, kdb.Trans(kdb.Trans.M0, 0, 10000))
    place(via, kdb.Trans(kdb.Trans.M90, 10000, 10000))
    place(via, kdb.Trans(20000, 0), cx=3000, ry=2000, n=6, m=5)
    place(via, kdb.Trans(20000, 0), cx=3000, ry=2000, n=6, m=5)
    place(via, kdb.Trans(23000, 2000))
    place(stack, kdb.Trans(0, 30000))
    place(bar, kdb.Trans(kdb.Trans.R90, 40000, 0))
    place(bar, kdb.Trans(kdb.Trans.R270, 45000, 0))
    octagon = layout.create_cell("OCT")
    octagon.shapes(layout.layer(*VIA)).insert(kdb.Polygon([kdb.Point(x, y) for x, y in OCTAGON]))
    place(octagon, kdb.Trans(60000, 0))
    place(octagon, kdb.Trans(kdb.Trans.R90, 60000, 5000))
    if octagon_touch:
        top.shapes(layout.layer(*VIA)).insert(kdb.Box(61000, 300, 61190, 490))
    if bar_upright:
        place(bar, kdb.Trans(50000, 0))
    if abut:
        place(via, kdb.Trans(190, 40000))
        place(via, kdb.Trans(0, 40000))
    seal = layout.layer(*SEAL)
    top.shapes(seal).insert(kdb.Box(-90000, -90000, -80000, 90000))
    if seal_frame:
        # a seal ring: one polygon with a hole around everything, its box the
        # whole chip; chamfered corners when asked
        c = 5000 if seal_frame == "chamfered" else 0
        outer = [(-200000 + c, -200000), (200000 - c, -200000), (200000, -200000 + c), (200000, 200000 - c),
                 (200000 - c, 200000), (-200000 + c, 200000), (-200000, 200000 - c), (-200000, -200000 + c)]
        frame = kdb.Polygon([kdb.Point(px, py) for px, py in outer])
        frame.insert_hole(kdb.Box(-150000, -150000, 150000, 150000))
        top.shapes(seal).insert(frame)
    if seal_over:
        top.shapes(seal).insert(kdb.Box(23100, 2100, 23300, 2300))
    layout.write(path)


def _klayout(path, run):
    """KLayout 0.30.9's answer on the merged via layer, as sorted boxes.

    Parameters
    ----------
    path : str
        The layout.
    run : callable
        ``run(via_region, seal_region) -> Region``.

    Returns
    -------
    list of tuple
        The answer's merged polygons, each its sorted hull vertices (none
        of the fixtures' answers has a hole).
    """
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.read(path)
    top = layout.top_cell()
    via = kdb.Region(top.begin_shapes_rec(layout.layer(*VIA)))
    seal = kdb.Region(top.begin_shapes_rec(layout.layer(*SEAL)))
    got = run(via, seal).merged()
    polygons = []
    for poly in got.each():  # loop-ok: fixture
        assert poly.holes() == 0
        polygons.append(tuple(sorted((p.x, p.y) for p in poly.each_point_hull())))
    return sorted(polygons)


def _ours(layer):
    """Our answer as its flat merged polygons, each its sorted vertices."""
    region = cpproute.CppLayer.adopt(layer)._cpp_region()
    x, y, sizes = region.rings()
    out = []
    start = 0
    for n in sizes.tolist():  # loop-ok: fixture
        xs, ys = x[start:start + n].tolist(), y[start:start + n].tolist()
        out.append(tuple(sorted(zip(xs, ys))))
        start += n
    return sorted(out)


def _open(path):
    """The planted layout's via and seal reads."""
    layout = davinci.Layout(path)
    return layout, layout.read_layer(*VIA), layout.read_layer(*SEAL)


def _hier_rows(layer):
    """The stored rows a hierarchical answer holds; None if it is not one."""
    if not isinstance(layer, _cpphier.HierCppLayer):
        return None
    return layer._hier_rows()


def _flat_built(layer):
    """Whether a hierarchical layer has built its flat region."""
    return _cpphier._HANDLE_SLOT.__get__(layer, cpproute.CppLayer) is not None


#: (our command on the via layer less the seal, KLayout's on the merged via
#: layer); lengths in microns for ours, dbu for KLayout's.
CASES = {
    "squares": (lambda v: v.squares(), lambda r: r.squares()),
    "non_squares": (lambda v: v.non_squares(), lambda r: r.non_squares()),
    "without_bbox_min": (lambda v: v.without_bbox_min(0.19),
                         lambda r: r.with_bbox_min(190, True)),
    "with_bbox_min_window": (lambda v: v.with_bbox_min(0.2, None),
                             lambda r: r.with_bbox_min(200, None, False)),
    "without_bbox_max": (lambda v: v.without_bbox_max(0.19),
                         lambda r: r.with_bbox_max(190, True)),
    "with_bbox_max_window": (lambda v: v.with_bbox_max(0.19, 0.5),
                             lambda r: r.with_bbox_max(190, 500, False)),
    # windows that VIA's bar passes or fails alike upright and turned (VIA
    # occurs both ways); BAR occurs only turned and is measured so
    "with_bbox_width_window": (lambda v: v.with_bbox_width(0.15, 1.1),
                               lambda r: r.with_bbox_width(150, 1100, False)),
    "without_bbox_height": (lambda v: v.without_bbox_height(0.22),
                            lambda r: r.with_bbox_height(220, True)),
    "with_area": (lambda v: v.with_area(0.0361),
                  lambda r: r.with_area(36100, False)),
    "without_area_window": (lambda v: v.without_area(0.04, 0.1),
                            lambda r: r.with_area(40000, 100000, True)),
}


class TestTheAudit:
    """The merge audit's verdict on the planted layer and its variants."""

    def test_the_planted_layer_is_isolated(self, tmp_path):
        path = str(tmp_path / "vias.gds")
        _planted(path)
        layout, via, _seal = _open(path)
        audit = _cpphier._audit_of(via)
        assert audit is not None
        stats = audit.impl.stats()
        assert audit.impl.isolated and stats["crossings"] == 0
        # the two arrays and STACK's two VIAs are ties; STACK's own square and
        # the member SREF are twins
        assert stats["ties"] >= 2 and stats["twins"] >= 2
        assert stats["rows"] == 7 and stats["non_rect_rows"] == 0 and stats["plain_rows"] == 1

    def test_a_square_on_the_octagon_is_a_crossing(self, tmp_path):
        path = str(tmp_path / "oct.gds")
        _planted(path, octagon_touch=True)
        _layout, via, _seal = _open(path)
        audit = _cpphier._audit_of(via)
        # the octagon and the square on it go flat; TOP's other square, twin
        # of nothing, stays
        assert audit is not None and audit.impl.stats()["crossings"] >= 1
        flat = set(np.flatnonzero(audit.dirty).tolist())
        assert flat and all(audit.kinds[r] in (1, 2) for r in flat)
        assert len(flat) == 2

    def test_a_self_touching_ring_goes_flat(self, tmp_path, monkeypatch):
        import klayout.db as kdb

        monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1.0)
        path = str(tmp_path / "bow.gds")
        layout = kdb.Layout()
        layout.dbu = 0.001
        top = layout.create_cell("TOP")
        # two squares meeting at (100, 100), drawn as one ring
        ring = [(0, 0), (100, 0), (100, 100), (200, 100), (200, 200), (100, 200), (100, 100), (0, 100)]
        top.shapes(layout.layer(*VIA)).insert(
            kdb.SimplePolygon([kdb.Point(x, y) for x, y in ring], True))
        layout.write(path)
        _l, via, _s = _open(path)
        audit = _cpphier._audit_of(via)
        assert audit is not None and audit.impl.stats()["non_rect_rows"] == 1
        assert audit.dirty.tolist() == [True]

    def test_abutting_squares_are_a_crossing(self, tmp_path):
        path = str(tmp_path / "abut.gds")
        _planted(path, abut=True)
        _layout, via, _seal = _open(path)
        # VIA's three rows cross in the abutting pair, STACK's own square is
        # their twin: most of the layer would go flat, which the router
        # declines at the default share
        assert _cpphier._audit_of(via) is None
        assert _cpphier.route_counts()["refused"].get("too much goes flat", 0) >= 1

    def test_a_lone_triangle_is_taken(self, tmp_path):
        import klayout.db as kdb

        path = str(tmp_path / "tri.gds")
        layout = kdb.Layout()
        layout.dbu = 0.001
        top = layout.create_cell("TOP")
        top.shapes(layout.layer(*VIA)).insert(
            kdb.Polygon([kdb.Point(0, 0), kdb.Point(100, 0), kdb.Point(0, 100)]))
        layout.write(path)
        _l, via, seal = _open(path)
        audit = _cpphier._audit_of(via)
        assert audit is not None and audit.impl.stats()["plain_rows"] == 1
        got = (via - seal).with_area(0.005)
        assert _hier_rows(got) is not None and len(_hier_rows(got)) == 1
        assert _ours(got) == _klayout(path, lambda v, s: (v - s).with_area(5000, False))

    @pytest.mark.parametrize("b_square, clean", [
        ((0, 0, 100, 100), True),        # B draws A's square: every member pair a twin
        ((100, 0, 200, 100), False),     # B's member k abuts A's member k
        ((900, 0, 1000, 100), False),    # B's member k abuts A's member k + 1
    ])
    def test_two_arrays_on_one_lattice(self, tmp_path, monkeypatch, b_square, clean):
        """Two AREFs of different cells on one lattice: searched per lattice offset.

        Member i of one and member i + k of the other meet the same way for
        every i, so the search costs a few offsets, not 40 x 40 member
        pairs, and the twin pair is kept once; a crossing at offset 0 or -1
        is still found.
        """
        import klayout.db as kdb

        monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1.0)
        path = str(tmp_path / "lattice.gds")
        layout = kdb.Layout()
        layout.dbu = 0.001
        first = _cell(layout, "A", [(0, 0, 100, 100)])
        second = _cell(layout, "B", [b_square])
        top = layout.create_cell("TOP")
        for cell in (first, second):  # loop-ok: two
            top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(0, 0), kdb.Vector(1000, 0),
                                         kdb.Vector(0, 1000), 40, 40))
        layout.write(path)
        _l, via, seal = _open(path)
        audit = _cpphier._audit_of(via)
        stats = audit.impl.stats()
        assert stats["item_pairs"] < 40, stats
        assert (stats["crossings"] == 0) == clean and audit.impl.isolated == clean
        if clean:
            assert stats["twins"] >= 1
        assert _ours((via - seal).squares()) == _klayout(path, lambda v, s: (v - s).squares())

    def test_the_audit_columns_are_views(self, tmp_path):
        """No Python copy of the C++ columns; the views keep the audit alive."""
        import gc

        path = str(tmp_path / "vias.gds")
        _planted(path)
        _layout, via, _seal = _open(path)
        audit = _cpphier._audit_of(via)
        boxes, dirty = audit.impl.row_boxes(), audit.impl.row_dirty()
        for column in (boxes, dirty, audit.impl.row_kinds(), audit.impl.row_area2()):  # loop-ok: four
            assert not column.flags.owndata and not column.flags.writeable
        assert audit.cells is _cpphier._AUDITS[id(via)][1].cells
        want = boxes.copy()
        del audit
        _cpphier._AUDITS.clear()
        gc.collect()
        assert (boxes == want).all() and dirty.shape == (7,)

    def test_the_cache_lets_a_read_go(self, tmp_path):
        """The cache holds a read weakly: a dropped read takes its audit with it."""
        import gc

        path = str(tmp_path / "vias.gds")
        _planted(path)
        _layout, via, _seal = _open(path)
        assert _cpphier._audit_of(via) is not None
        key = id(via)
        assert _cpphier._AUDITS[key][0]() is via
        del via, _seal, _layout
        gc.collect()
        # the cache held the only reference to the audit
        assert key not in _cpphier._AUDITS

    def test_the_axis_classes(self, tmp_path):
        path = str(tmp_path / "vias.gds")
        _planted(path)
        _layout, via, _seal = _open(path)
        audit = _cpphier._audit_of(via)
        by_rows = sorted(set(audit.axes[audit.cells].tolist()))
        # TOP and STACK upright (1), BAR only turned (2), VIA both ways (3)
        assert by_rows == [1, 2, 3]


class TestTheAnswersAreKLayouts:
    """Each routed command against KLayout 0.30.9, hierarchical where it may be."""

    @pytest.mark.parametrize("case", sorted(CASES))
    def test_the_command(self, tmp_path, case):
        ours, theirs = CASES[case]
        path = str(tmp_path / "vias.gds")
        _planted(path)
        _layout, via, seal = _open(path)
        kept = via - seal
        assert _hier_rows(kept) is not None
        got = ours(kept)
        rows = _hier_rows(got)
        assert rows is not None, f"{case} left the hierarchy"
        assert not _flat_built(got) and not _flat_built(kept)
        assert _ours(got) == _klayout(path, lambda v, s: theirs(v - s))

    def test_the_bar_is_measured_turned(self, tmp_path):
        """BAR occurs only turned: its x extent is its stored height, 1.5 um."""
        path = str(tmp_path / "vias.gds")
        _planted(path)
        _layout, via, seal = _open(path)
        got = (via - seal).with_bbox_width(1.5)
        assert _hier_rows(got) is not None
        want = _klayout(path, lambda v, s: (v - s).with_bbox_width(1500, False))
        assert _ours(got) == want
        # exactly the two turned bars
        assert len(want) == 2
        assert all(max(p[0] for p in poly) - min(p[0] for p in poly) == 1500 for poly in want)

    def test_join_and_the_empty_and(self, tmp_path):
        path = str(tmp_path / "vias.gds")
        _planted(path)
        _layout, via, seal = _open(path)
        kept = via - seal
        both = kept.without_bbox_min(0.19).join(kept.without_bbox_max(0.19))
        assert _hier_rows(both) is not None
        assert _ours(both) == _klayout(
            path, lambda v, s: (v - s).with_bbox_min(190, True) + (v - s).with_bbox_max(190, True))
        none = via & seal
        assert _hier_rows(none) is not None and len(_hier_rows(none)) == 0
        assert _ours(none) == []

    @pytest.mark.parametrize("frame", ["square", "chamfered"])
    def test_a_seal_ring_around_everything_is_apart(self, tmp_path, frame):
        """The frame's box holds the whole chip; its cover boxes hold nothing."""
        path = str(tmp_path / "frame.gds")
        _planted(path, seal_frame=frame)
        _layout, via, seal = _open(path)
        kept = via - seal
        assert _hier_rows(kept) is not None
        assert _ours(kept.squares()) == _klayout(path, lambda v, s: (v - s).squares())
        assert _ours(via & seal) == [] == _klayout(path, lambda v, s: v & s)

    def test_the_cover_boxes_hold_the_frame(self):
        """Every point of a chamfered frame is in some cover box; the hole in none."""
        outer = [(5, 0), (95, 0), (100, 5), (100, 95), (95, 100), (5, 100), (0, 95), (0, 5)]
        # the hole keyholed into the ring as a merged region writes it
        ring = outer[:1] + [(20, 20), (20, 80), (80, 80), (80, 20), (20, 20)] + outer[:1] + outer[1:][::-1]
        x = np.array([p[0] for p in ring], dtype=np.int64)
        y = np.array([p[1] for p in ring], dtype=np.int64)
        boxes = _cpphier._cover_boxes(x, y, np.array([len(ring)], dtype=np.int64))

        def covered(px, py):
            return bool(np.any((boxes[:, 0] <= px) & (px <= boxes[:, 2])
                               & (boxes[:, 1] <= py) & (py <= boxes[:, 3])))

        assert all(covered(px, py) for px, py in ((10, 50), (50, 10), (90, 50), (50, 90), (3, 5), (97, 95)))
        assert not covered(50, 50)

    def test_the_whole_layer_is_klayouts_merge(self, tmp_path):
        path = str(tmp_path / "vias.gds")
        _planted(path)
        _layout, via, seal = _open(path)
        assert _ours(via - seal) == _klayout(path, lambda v, s: v - s)


class TestWhatLeavesTheHierarchy:
    """The cases the flat route answers -- still KLayout's answer."""

    def test_a_crossing_layer_stays_flat(self, tmp_path):
        path = str(tmp_path / "abut.gds")
        _planted(path, abut=True)
        _layout, via, seal = _open(path)
        kept = via - seal
        assert _hier_rows(kept) is None
        assert _ours(kept.squares()) == _klayout(path, lambda v, s: (v - s).squares())

    @pytest.mark.parametrize("case", sorted(CASES))
    def test_crossed_rows_go_flat_alone(self, tmp_path, monkeypatch, case):
        """The abutting VIA pair crosses: VIA's rows and their twins go flat."""
        monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1.0)
        ours, theirs = CASES[case]
        path = str(tmp_path / "abut.gds")
        _planted(path, abut=True, octagon_touch=True)
        _layout, via, seal = _open(path)
        kept = via - seal
        rows = _hier_rows(kept)
        assert rows is not None and kept._hpart is not None
        # BAR and the far TOP square stay stored; VIA, STACK, the octagon and
        # the square on it go flat
        assert len(rows) == 2
        got = ours(kept)
        assert _hier_rows(got) is not None
        assert _ours(got) == _klayout(path, lambda v, s: theirs(v - s))

    def test_an_empty_partner_leaves_the_flat_part_unbuilt(self, tmp_path, monkeypatch):
        """``via - empty`` hands the view back with its flat part still to
        build; the first command that reads the part builds it, once, and
        the answers are KLayout's."""
        from davinci._cpphier_parts import PendingPart

        monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1.0)
        path = str(tmp_path / "abut.gds")
        _planted(path, abut=True, octagon_touch=True)
        layout, via, _seal = _open(path)
        kept = via - layout.read_layer(99, 0)
        assert _hier_rows(kept) is not None
        assert isinstance(object.__getattribute__(kept, "_hpart_held"), PendingPart)
        assert _ours(kept.non_squares()) == _klayout(path, lambda v, s: v.non_squares())
        part = object.__getattribute__(kept, "_hpart_held")
        assert part is not None and not isinstance(part, PendingPart)
        assert kept._hpart is part
        assert _ours(kept) == _klayout(path, lambda v, s: v)

    def test_the_flat_part_is_merged_once_per_read(self, tmp_path, monkeypatch):
        """Every command makes a new view of the read; the read's flat part is
        merged ONCE (W324: a merge count) and every later view takes the merged
        region from the read's audit, each answer KLayout's. A view that
        forgets its part leaves the others' alone, and the region goes with
        the read."""
        import gc
        import weakref

        from davinci import _cpphier_parts

        monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1.0)
        path = str(tmp_path / "abut.gds")
        _planted(path, abut=True, octagon_touch=True)
        _layout, via, seal = _open(path)
        before = _cpphier_parts.part_counts()
        views = []
        for case in ("squares", "non_squares", "with_area", "without_bbox_min"):  # loop-ok: four commands
            ours, theirs = CASES[case]
            kept = via - seal
            assert kept._hpart is not None
            views.append(kept)
            assert _ours(ours(kept)) == _klayout(path, lambda v, s, theirs=theirs: theirs(v - s)), case
        after = _cpphier_parts.part_counts()
        assert after["merged"] - before["merged"] == 1
        assert after["reused"] - before["reused"] == 3
        # the merged region is the read's audit's (the route layer's source,
        # as hier_view audits it); each answer's part is its own
        source = object.__getattribute__(via, "_source") if isinstance(via, cpproute.CppLayer) else via
        audit = weakref.ref(_cpphier._audit_of(source))
        del source
        assert audit().part_region is not None
        parts = [view._hpart for view in views]
        parts[0].forget()
        assert _ours(views[1]) == _klayout(path, lambda v, s: v - s)
        assert _ours(via - seal) == _klayout(path, lambda v, s: v - s)
        del via, seal, _layout, views, parts, kept
        gc.collect()
        assert audit() is None

    def test_kept_parts_go_past_their_share_of_the_memory_box(self, tmp_path, monkeypatch):
        """The kept parts' budget is the process's memory box over PART_SHARE, not a fixed number: with a
        box too small for two parts, keeping a second read's part releases the first (least recently used),
        and the first read's next reader merges it again -- each answer still KLayout's."""
        from davinci import _cpphier_parts, placement

        monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1.0)
        path = str(tmp_path / "abut.gds")
        _planted(path, abut=True, octagon_touch=True)
        reads = [_open(path) for _ in range(2)]  # loop-ok: two reads of one file, two audits

        def audit_of(via):
            source = object.__getattribute__(via, "_source") if isinstance(via, cpproute.CppLayer) else via
            return _cpphier._audit_of(source)

        ours, theirs = CASES["squares"]
        first = ours(reads[0][1] - reads[0][2])
        assert audit_of(reads[0][1]).part_region is not None
        assert _cpphier_parts._part_budget() == placement._memory_box_bytes() // _cpphier_parts.PART_SHARE
        # a share as large as the box: a budget of one byte, too small for two parts
        monkeypatch.setattr(_cpphier_parts, "PART_SHARE", placement._memory_box_bytes())
        second = ours(reads[1][1] - reads[1][2])
        assert audit_of(reads[1][1]).part_region is not None  # the newest stays
        assert audit_of(reads[0][1]).part_region is None  # the older went past the budget
        merged = _cpphier_parts.part_counts()["merged"]
        again = ours(reads[0][1] - reads[0][2])
        assert _cpphier_parts.part_counts()["merged"] == merged + 1
        want = _klayout(path, lambda v, s: theirs(v - s))
        assert _ours(first) == _ours(second) == _ours(again) == want

    def test_crossed_rows_and_a_seal_over_them(self, tmp_path, monkeypatch):
        """A seal over a flat row is the flat part's boolean; the rest stays."""
        monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1.0)
        path = str(tmp_path / "abutseal.gds")
        _planted(path, abut=True, seal_over=True)
        _layout, via, seal = _open(path)
        kept = via - seal
        assert _hier_rows(kept) is not None
        assert _ours(kept) == _klayout(path, lambda v, s: v - s)
        assert _ours(kept.non_squares()) == _klayout(path, lambda v, s: (v - s).non_squares())
        assert _ours(via & seal) == _klayout(path, lambda v, s: v & s)

    def test_an_overlapping_seal_is_a_partial_boolean(self, tmp_path):
        # the seal covers one placed via square: that row goes flat (the
        # flat boolean cuts it), every other row stays stored
        path = str(tmp_path / "over.gds")
        _planted(path, seal_over=True)
        _layout, via, seal = _open(path)
        kept = via - seal
        rows = _hier_rows(kept)
        assert rows is not None and 0 < rows.shape[0] < _hier_rows(via - seal.sized(-50.0)).shape[0]
        assert _ours(kept.non_squares()) == _klayout(path, lambda v, s: (v - s).non_squares())
        assert _ours(kept) == _klayout(path, lambda v, s: v - s)

    def test_an_overlapping_seal_without_partials_is_the_flat_boolean(self, tmp_path):
        path = str(tmp_path / "over.gds")
        _planted(path, seal_over=True)
        _layout, via, seal = _open(path)
        was = _cpphier.set_partial_enabled(False)
        try:
            kept = via - seal
            assert _hier_rows(kept) is None
            assert _ours(kept.non_squares()) == _klayout(path, lambda v, s: (v - s).non_squares())
        finally:
            _cpphier.set_partial_enabled(was)

    def test_a_bar_both_ways_under_a_telling_window(self, tmp_path):
        path = str(tmp_path / "both.gds")
        _planted(path, bar_upright=True)
        _layout, via, seal = _open(path)
        got = (via - seal).with_bbox_width(1.5)
        assert _hier_rows(got) is None
        want = _klayout(path, lambda v, s: (v - s).with_bbox_width(1500, False))
        assert _ours(got) == want and len(want) == 2

    def test_a_flat_part_keeps_its_kissing_corner_hole(self, tmp_path, monkeypatch):
        """A 3 x 3 diagonal lattice of squares meeting at corners encloses a hole.

        The members cross, so they go flat and merge into one polygon whose
        hole is bounded at its four corners by squares that only kiss there;
        a bar placed twice far away stays stored. The answer's flat region,
        stored rows and flat part side by side, must keep that hole.
        """
        import klayout.db as kdb

        monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1.0)
        path = str(tmp_path / "kiss.gds")
        layout = kdb.Layout()
        layout.dbu = 0.001
        lattice = _cell(layout, "H", [(0, 0, 100, 100)])
        bar = _cell(layout, "R", [(0, 0, 100, 300)])
        top = layout.create_cell("TOP")
        top.insert(kdb.CellInstArray(lattice.cell_index(), kdb.Trans(9000, 0),
                                     kdb.Vector(100, 100), kdb.Vector(100, -100), 3, 3))
        top.insert(kdb.CellInstArray(bar.cell_index(), kdb.Trans(-5000, 0)))
        top.insert(kdb.CellInstArray(bar.cell_index(), kdb.Trans(-3000, 0)))
        top.shapes(layout.layer(*SEAL)).insert(kdb.Box(-90000, -90000, -80000, 90000))
        layout.write(path)
        _layout, via, seal = _open(path)
        got = (via - seal).non_squares()
        assert _hier_rows(got) is not None and len(_hier_rows(got)) == 1
        assert got._hpart is not None
        region = cpproute.CppLayer.adopt(got)._cpp_region()
        layout = kdb.Layout()
        layout.read(path)
        want = kdb.Region(layout.top_cell().begin_shapes_rec(layout.layer(*VIA))).non_squares().merged()
        # the lattice's squares enclose holes; a filled one is extra area
        assert sum(p.holes() for p in want.each()) >= 1
        assert region.area() == want.area() == 9 * 100 * 100 + 2 * 100 * 300
        # two subsets whose flat parts both hold the lattice's polygon, joined
        kept = via - seal
        both = kept.non_squares().join(kept.with_area(0.01, None))
        assert _hier_rows(both) is not None and both._hpart is not None
        assert cpproute.CppLayer.adopt(both)._cpp_region().area() == want.area()

    def test_the_switch(self, tmp_path):
        path = str(tmp_path / "vias.gds")
        _planted(path)
        _layout, via, seal = _open(path)
        _cpphier.set_enabled(False)
        kept = via - seal
        assert _hier_rows(kept) is None
        assert _ours(kept.squares()) == _klayout(path, lambda v, s: (v - s).squares())


def test_the_audit_binding_refuses_a_short_keep(tmp_path):
    path = str(tmp_path / "vias.gds")
    _planted(path)
    _layout, via, _seal = _open(path)
    audit = _cpphier._audit_of(via)
    with pytest.raises(ValueError):
        audit.impl.placed_rows_touching(np.zeros((1, 4), dtype=np.int64),
                                        np.zeros(1, dtype=np.uint8))
    assert isinstance(audit.impl, _kernel.HierMergeAudit)


def test_a_generated_layer_is_never_audited(tmp_path):
    # Layer.from_rings writes a zero variant column (rows in the top's frame):
    # read as a cell's rows they would be placed with that cell every time
    from davinci.layer import Layer

    path = str(tmp_path / "vias.gds")
    _planted(path)
    _layout, via, _seal = _open(path)
    made = Layer.from_rings(via, np.array([0, 0, 10, 10], dtype=np.int32),
                            np.array([0, 10, 10, 0], dtype=np.int32),
                            np.array([4], dtype=np.int64))
    assert _cpphier._deep_polygon_read(via)
    assert not _cpphier._deep_polygon_read(made)
