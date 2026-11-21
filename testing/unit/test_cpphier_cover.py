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
"""Booleans of an ABUTTING layer at stored size (``davinci._cpphier_cover``) against KLayout.

A planted standard-cell block. Cell INV draws on the active layer (1/0):
a bottom and a top rail and an n-strip, each spanning the cell's width so
that neighbours ABUT (the n-strip reaches 50 nm past both sides, so it
OVERLAPS its neighbour's: a shape crossing the cell boundary), and a
p-island inside; its implant (14/0) covers the p-island. TAP is a smaller
cell of its own. The block places them the ways a placer does:

  ROW   INV in a 4-member array, abutting side by side
  TOP   ROW in a 2 x 3 array (rows abut rows: the rails merge), ROW again
        mirrored below them, INV turned R90 and R180 apart, TAP twice --
        once under an implant box of the top cell that cuts it, once apart

So the active layer's audit finds most images in crossings and the router
declines the read; the cover route answers its booleans. Every answer is
held to KLayout 0.30.9's flat answer, merged, polygon for polygon; the
route taken is held to be the cover (a :class:`HierCoverLayer`) whose
merged region a boolean never builds.

THE HOST IS THEIR SUBJECT (the C++ route computes on the host).
"""

import numpy as np
import pytest

import davinci
from davinci import _cpphier, _cpphier_cover, cpproute
from davinci.settings import settings

pytestmark = pytest.mark.host

ACTIV, PSD, NSDB, NWELL = (1, 0), (14, 0), (7, 21), (31, 0)


@pytest.fixture(autouse=True)
def _cpp_route(monkeypatch):
    """The C++ route on a CPU run, the router's size floor off.

    Yields
    ------
    None
        Nothing; the session's route, device and switches afterwards.
    """
    before = settings.device
    settings.device = "cpu"
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    was = _cpphier.set_enabled(True)
    was_cover = _cpphier_cover.set_cover_enabled(True)
    yield
    _cpphier_cover.set_cover_enabled(was_cover)
    _cpphier.set_enabled(was)
    settings.device = before


def _boxes(layout, cell, layer, boxes):
    """Insert boxes on one layer of a cell."""
    import klayout.db as kdb

    for x0, y0, x1, y1 in boxes:  # loop-ok: fixture
        cell.shapes(layout.layer(*layer)).insert(kdb.Box(x0, y0, x1, y1))


def _butted(layout, top, name, psd_right, y):
    """A row of four butted taps: each cell's own implant cuts its active.

    Parameters
    ----------
    layout, top : klayout.db objects
        The layout and its top cell.
    name : str
        The cell's name.
    psd_right : int
        The implant's right edge: 1000 keeps it in the cell, past 1000 it
        overlaps the next tap's active (a cut that differs by image).
    y : int
        Where the row goes.
    """
    import klayout.db as kdb

    tap = layout.create_cell(name)
    _boxes(layout, tap, ACTIV, [(0, 0, 1000, 400)])
    _boxes(layout, tap, PSD, [(500, -100, psd_right, 500)])
    top.insert(kdb.CellInstArray(tap.cell_index(), kdb.Trans(kdb.Trans.R0, 0, y),
                                 kdb.Vector(1000, 0), kdb.Vector(0, 0), 4, 1))
    # the same row mirrored, abutting from below
    top.insert(kdb.CellInstArray(tap.cell_index(), kdb.Trans(kdb.Trans.M0, 0, y),
                                 kdb.Vector(1000, 0), kdb.Vector(0, 0), 4, 1))


def _block(path, inv_well=False, top_well=None, cut_tap=True, butted=None):
    """Write the planted standard-cell block of the module docstring.

    Parameters
    ----------
    path : str
        The GDS file to write.
    inv_well : bool, optional
        Draw a well (31/0) over INV's upper half, abutting its neighbours'
        as a standard cell's does, and one over TAP's turned image.
    top_well : tuple, optional
        A box of the top cell on the well layer.
    butted : int, optional
        Add rows of butted taps (:func:`_butted`) with this implant edge.
    cut_tap : bool, optional
        Put the top cell's implant box across one TAP placement.
    """
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.dbu = 0.001
    inv = layout.create_cell("INV")
    _boxes(layout, inv, ACTIV, [(0, 0, 1000, 300), (0, 1700, 1000, 2000),
                                (-50, 500, 1050, 900), (200, 1100, 800, 1500)])
    _boxes(layout, inv, PSD, [(100, 1000, 900, 1600)])
    if inv_well:
        _boxes(layout, inv, NWELL, [(-50, 1000, 1050, 2050)])
    tap = layout.create_cell("TAP")
    _boxes(layout, tap, ACTIV, [(0, 0, 400, 400), (100, 400, 300, 800)])
    row = layout.create_cell("ROW")
    row.insert(kdb.CellInstArray(inv.cell_index(), kdb.Trans(0, 0),
                                 kdb.Vector(1000, 0), kdb.Vector(0, 0), 4, 1))
    top = layout.create_cell("TOP")
    top.insert(kdb.CellInstArray(row.cell_index(), kdb.Trans(0, 0),
                                 kdb.Vector(4000, 0), kdb.Vector(0, 2000), 2, 3))
    # a mirrored row abutting the array from below (its rails meet theirs)
    top.insert(kdb.CellInstArray(row.cell_index(), kdb.Trans(kdb.Trans.M0, 0, 0)))
    top.insert(kdb.CellInstArray(inv.cell_index(), kdb.Trans(kdb.Trans.R90, 12000, 0)))
    top.insert(kdb.CellInstArray(inv.cell_index(), kdb.Trans(kdb.Trans.R180, 14000, 3000)))
    top.insert(kdb.CellInstArray(tap.cell_index(), kdb.Trans(kdb.Trans.R0, 9000, -5000)))
    top.insert(kdb.CellInstArray(tap.cell_index(), kdb.Trans(kdb.Trans.R270, 11000, -5000)))
    if cut_tap:
        _boxes(layout, top, PSD, [(8900, -4800, 9500, -4300)])
    _boxes(layout, top, NSDB, [(15000, 5000, 15500, 5500)])
    if inv_well:
        _boxes(layout, top, NWELL, [(10900, -5600, 11600, -4900)])
    if top_well is not None:
        _boxes(layout, top, NWELL, [top_well])
    if butted is not None:
        _butted(layout, top, "BTAP", butted, -10000)
    layout.write(path)


def _klayout(path, run):
    """KLayout 0.30.9's flat answer, merged, as sorted vertex tuples.

    Parameters
    ----------
    path : str
        The layout.
    run : callable
        ``run(regions) -> Region``, ``regions`` keyed by layer.

    Returns
    -------
    list of tuple
        Each merged polygon's sorted hull vertices (no answer has a hole).
    """
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.read(path)
    top = layout.top_cell()
    regions = {key: kdb.Region(top.begin_shapes_rec(layout.layer(*key)))
               for key in (ACTIV, PSD, NSDB, NWELL)}  # loop-ok: four layers
    polygons = []
    for poly in run(regions).merged().each():  # loop-ok: fixture
        assert poly.holes() == 0
        polygons.append(tuple(sorted((p.x, p.y) for p in poly.each_point_hull())))
    return sorted(polygons)


def _ours(layer):
    """Our answer's flat merged polygons, each its sorted vertices."""
    region = cpproute.CppLayer.adopt(layer)._cpp_region()
    x, y, sizes = region.rings()
    out, start = [], 0
    for n in sizes.tolist():  # loop-ok: fixture
        out.append(tuple(sorted(zip(x[start:start + n].tolist(), y[start:start + n].tolist()))))
        start += n
    return sorted(out)


def _open(path):
    """The block's reads, keyed by layer."""
    layout = davinci.Layout(path)
    return layout, {key: layout.read_layer(*key) for key in (ACTIV, PSD, NSDB, NWELL)}  # loop-ok: four


def _is_cover(layer):
    """Whether an answer is a cover whose merged region is not built yet."""
    return isinstance(layer, _cpphier_cover.HierCoverLayer) \
        and _cpphier._HANDLE_SLOT.__get__(layer, cpproute.CppLayer) is None


#: (ours on the reads, KLayout's on the flat regions), the deck's own shapes.
CASES = {
    "a - b": (lambda r: r[ACTIV] - r[PSD], lambda k: k[ACTIV] - k[PSD]),
    "a & b": (lambda r: r[ACTIV] & r[PSD], lambda k: k[ACTIV] & k[PSD]),
    "a - b.join(c)": (lambda r: r[ACTIV] - r[PSD].join(r[NSDB]),
                      lambda k: k[ACTIV] - (k[PSD] + k[NSDB])),
    "(a & b) - c": (lambda r: (r[ACTIV] & r[PSD]) - r[NSDB],
                    lambda k: (k[ACTIV] & k[PSD]) - k[NSDB]),
    "(a - b) & w": (lambda r: (r[ACTIV] - r[PSD]) & r[NWELL],
                    lambda k: (k[ACTIV] - k[PSD]) & k[NWELL]),
    "(a - b) - w": (lambda r: (r[ACTIV] - r[PSD]) - r[NWELL],
                    lambda k: (k[ACTIV] - k[PSD]) - k[NWELL]),
}


class TestTheCoverRoute:
    """Each boolean is KLayout's, and stays at stored size."""

    def test_the_read_abuts(self, tmp_path):
        path = str(tmp_path / "block.gds")
        _block(path)
        _layout, reads = _open(path)
        assert _cpphier._audit_of(reads[ACTIV]) is None
        audit = _cpphier.audit_entry(reads[ACTIV])
        assert audit is not None and audit.abutting

    @pytest.mark.parametrize("case", sorted(CASES))
    def test_the_boolean(self, tmp_path, case):
        path = str(tmp_path / "block.gds")
        # INV's own well: its top rail inside it in every image, the rest
        # outside; TAP's turned image inside the top cell's
        _block(path, inv_well=True)
        _layout, reads = _open(path)
        ours, theirs = CASES[case]
        got = ours(reads)
        assert _is_cover(got), type(got).__name__
        assert _ours(got) == _klayout(path, theirs)

    def test_the_kept_rows_and_the_cut_tap(self, tmp_path):
        path = str(tmp_path / "block.gds")
        _block(path)
        _layout, reads = _open(path)
        n_activ = reads[ACTIV] - reads[PSD]
        p_activ = reads[ACTIV] & reads[PSD]
        # INV's p-island is inside its implant in every image, its rails and
        # n-strip outside; the cut TAP image sends TAP's rows flat
        assert n_activ._ctable["sizes"].size == 3 and p_activ._ctable["sizes"].size == 1
        assert n_activ._cpart is not None and p_activ._cpart is not None
        assert _ours(n_activ) == _klayout(path, lambda k: k[ACTIV] - k[PSD])
        assert _ours(p_activ) == _klayout(path, lambda k: k[ACTIV] & k[PSD])

    def test_an_empty_partner(self, tmp_path):
        path = str(tmp_path / "block.gds")
        _block(path)
        _layout, reads = _open(path)
        same = reads[ACTIV] - reads[NWELL]
        none = reads[ACTIV] & reads[NWELL]
        assert _is_cover(same) and _is_cover(none)
        assert none.is_empty() and not same.is_empty()
        assert _ours(same) == _klayout(path, lambda k: k[ACTIV] - k[NWELL])

    def test_a_partner_cutting_everything_takes_the_flat_route(self, tmp_path):
        path = str(tmp_path / "block.gds")
        # a well through the middle of every row: every row has images on
        # both sides, so most would go flat
        _block(path, top_well=(-20000, 1000, 40000, 7001))
        _layout, reads = _open(path)
        got = reads[ACTIV] & reads[NWELL]
        assert not isinstance(got, _cpphier_cover.HierCoverLayer)
        assert _ours(got) == _klayout(path, lambda k: k[ACTIV] & k[NWELL])

    def test_the_switch(self, tmp_path):
        path = str(tmp_path / "block.gds")
        _block(path)
        _layout, reads = _open(path)
        _cpphier_cover.set_cover_enabled(False)
        got = reads[ACTIV] - reads[PSD]
        assert not isinstance(got, _cpphier_cover.HierCoverLayer)
        assert _ours(got) == _klayout(path, lambda k: k[ACTIV] - k[PSD])

    def test_the_nets_read_the_images_unmerged(self, tmp_path):
        path = str(tmp_path / "block.gds")
        _block(path)
        _layout, reads = _open(path)
        n_activ = reads[ACTIV] - reads[PSD]
        rows = cpproute.rows_for_nets(n_activ)
        # every kept image and the part's pieces, as rows; merged, the cover
        assert int(rows._handle.count()) > len(_ours(n_activ))
        assert _ours(rows) == _klayout(path, lambda k: k[ACTIV] - k[PSD])

    def test_a_forgotten_read_leaves_its_cover_whole(self, tmp_path):
        path = str(tmp_path / "block.gds")
        _block(path)
        _layout, reads = _open(path)
        n_activ = reads[ACTIV] - reads[PSD]
        reads[ACTIV].forget()
        assert _ours(n_activ) == _klayout(path, lambda k: k[ACTIV] - k[PSD])
        assert n_activ.forget() is not None


class TestACutTakenInItsCell:
    """A row cut by its own cell's implant is answered once, in the cell."""

    @pytest.mark.parametrize("case", ["a - b", "a & b", "a - b.join(c)", "(a & b) - c"])
    def test_a_butted_tap(self, tmp_path, case):
        path = str(tmp_path / "block.gds")
        _block(path, butted=1000)
        _layout, reads = _open(path)
        before = _cpphier.route_counts()["hier"].get("cover rows in cells", 0)
        ours, theirs = CASES[case]
        got = ours(reads)
        assert _is_cover(got), type(got).__name__
        assert _cpphier.route_counts()["hier"]["cover rows in cells"] > before
        assert _ours(got) == _klayout(path, theirs)

    @pytest.mark.parametrize("case", ["a - b", "a & b"])
    def test_an_implant_reaching_the_next_tap_goes_flat(self, tmp_path, case):
        path = str(tmp_path / "block.gds")
        # each tap's implant overlaps the next tap's active by 100 nm: the
        # cut differs by image (the row's last tap has no neighbour)
        _block(path, butted=1100)
        _layout, reads = _open(path)
        before = _cpphier.route_counts()["hier"].get("cover rows in cells", 0)
        ours, theirs = CASES[case]
        got = ours(reads)
        assert _cpphier.route_counts()["hier"].get("cover rows in cells", 0) == before
        assert _ours(got) == _klayout(path, theirs)

    def test_the_in_cell_switch(self, tmp_path):
        path = str(tmp_path / "block.gds")
        _block(path, butted=1000)
        _layout, reads = _open(path)
        _cpphier_cover.set_cover_enabled(True, in_cell=False)
        try:
            got = reads[ACTIV] & reads[PSD]
        finally:
            _cpphier_cover.set_cover_enabled(True, in_cell=True)
        assert _ours(got) == _klayout(path, lambda k: k[ACTIV] & k[PSD])


def _tangled(path):
    """The block with an implant whose images abut, overlap, nest and have a hole.

    On top of :func:`_block` (INV's own implant, the butted taps'): a top
    implant box overlapping two INV images' implants and their p-islands
    half-way, a box nested inside it, an implant ring (a box with a hole)
    over TAP's square, and one box straddling the first row's n-strips.
    """
    import klayout.db as kdb

    _block(path, inv_well=True, butted=1000)
    layout = kdb.Layout()
    layout.read(path)
    top = layout.top_cell()
    psd = layout.layer(*PSD)
    _boxes(layout, top, PSD, [(500, 1050, 1500, 1550), (700, 1200, 900, 1400),
                              (2600, 450, 3100, 950)])
    ring = kdb.Polygon(kdb.Box(8800, -5200, 9600, -4400))
    # the hole reaches past TAP's square, so no answer has a hole of its own
    ring.insert_hole(kdb.Box(9050, -5100, 9350, -4650))
    top.shapes(psd).insert(ring)
    layout.write(path)


class TestAPartnerAsItsPlacedImages:
    """The partner related image by image, never merged: abutting, overlapping, nested, holed."""

    @pytest.mark.parametrize("case", sorted(CASES))
    @pytest.mark.parametrize("stored", [True, False])
    def test_the_boolean(self, tmp_path, case, stored):
        path = str(tmp_path / "tangled.gds")
        _tangled(path)
        _layout, reads = _open(path)
        _cpphier_cover.set_cover_enabled(True, stored_partner=stored)
        try:
            before = _cpphier.route_counts()["hier"].get("cover partner placed", 0)
            ours, theirs = CASES[case]
            got = ours(reads)
            placed = _cpphier.route_counts()["hier"].get("cover partner placed", 0) - before
        finally:
            _cpphier_cover.set_cover_enabled(True, stored_partner=True)
        assert _ours(got) == _klayout(path, theirs)
        assert (placed > 0) == (stored and isinstance(got, _cpphier_cover.HierCoverLayer))

    def test_the_partner_is_never_merged(self, tmp_path):
        path = str(tmp_path / "tangled.gds")
        _tangled(path)
        _layout, reads = _open(path)
        got = reads[ACTIV] - reads[PSD].join(reads[NSDB])
        assert _is_cover(got)
        # the reads' merged regions were never built for the boolean
        for key in (PSD, NSDB):  # loop-ok: two
            assert cpproute._set_slot(reads[key], "_handle") is None
        assert _ours(got) == _klayout(path, lambda k: k[ACTIV] - (k[PSD] + k[NSDB]))


def test_the_union_relate_counts_every_ring(tmp_path):
    """Nested and overlapping rings: inside their union, never decided by the nearest edge."""
    from davinci import _kernel, _cpphier_tables

    path = str(tmp_path / "block.gds")
    _block(path)
    layout, reads = _open(path)
    core = reads[ACTIV]._layout
    placements = _cpphier_tables.placement_columns(core, _cpphier_tables.variant_codes(core))
    table = _cpphier_cover._read_table(reads[ACTIV])
    rows = {key: table[key] for key in ("x", "y", "sizes", "cell")}  # loop-ok: four
    index = _kernel.HierMergeAudit(placements, rows, threads=1)
    # one big box over everything, a box inside it, and one overlapping its edge:
    # a first-crossing test would read the nested box's left edge as "outside"
    boxes = [(-30000, -30000, 30000, 30000), (5000, -6000, 29000, 29000), (25000, -40000, 40000, 40000)]
    x = np.array([v for x0, y0, x1, y1 in boxes for v in (x0, x0, x1, x1)], dtype=np.int64)  # loop-ok: three
    y = np.array([v for x0, y0, x1, y1 in boxes for v in (y0, y1, y1, y0)], dtype=np.int64)  # loop-ok: three
    sizes = np.full(3, 4, dtype=np.int64)
    bits = index.relate_images(x, y, sizes, threads=1, wound=True, unmerged=True)
    # every image is inside the union (some cut by the inner box's edges);
    # those left of the inner box would read "outside" by the nearest edge
    assert not np.any(bits & 2) and np.any(bits & 1)
    first = index.relate_images(x, y, sizes, threads=1, wound=True)
    assert np.any(first & 2)
    with pytest.raises(ValueError):
        index.relate_images(x, y, sizes, threads=1, unmerged=True)


def _block_index(tmp_path):
    """The planted block's active read: its placements, row table and a fresh index over it."""
    from davinci import _kernel, _cpphier_tables

    path = str(tmp_path / "block.gds")
    _block(path)
    _layout, reads = _open(path)
    core = reads[ACTIV]._layout
    placements = _cpphier_tables.placement_columns(core, _cpphier_tables.variant_codes(core))
    table = _cpphier_cover._read_table(reads[ACTIV])
    rows = {key: table[key] for key in ("x", "y", "sizes", "cell")}  # loop-ok: four
    return reads, placements, table, _kernel.HierMergeAudit(placements, rows, threads=1)


def _boxes_rings(boxes, dtype):
    """Clockwise rings of boxes, as a ring stream of one width."""
    x = np.array([v for x0, y0, x1, y1 in boxes for v in (x0, x0, x1, x1)], dtype=dtype)  # loop-ok: fixture
    y = np.array([v for x0, y0, x1, y1 in boxes for v in (y0, y1, y1, y0)], dtype=dtype)  # loop-ok: fixture
    return x, y, np.full(len(boxes), 4, dtype=np.int64)


#: Boxes over the block that cut some images, hold some, and miss others.
_REGION = [(-30000, -30000, 3000, 30000), (5000, 500, 29000, 1400), (25000, -40000, 40000, 40000)]


class TestARegionBuiltOnce:
    """``ImageRegion``: one grid, related to several row sets, read at the rings' own width."""

    @pytest.mark.parametrize("unmerged", [False, True])
    def test_it_answers_as_the_call_that_builds_its_own(self, tmp_path, unmerged):
        from davinci import _kernel

        _reads, _placements, _table, index = _block_index(tmp_path)
        wide = index.relate_images(*_boxes_rings(_REGION, np.int64), threads=1, wound=True, unmerged=unmerged)
        assert np.any(wide & 1) and np.any(wide & 2) and np.any(wide & 4)
        region = _kernel.ImageRegion(*_boxes_rings(_REGION, np.int32), threads=2, wound=True,
                                     unmerged=unmerged)
        assert region.unmerged == unmerged
        for threads in (1, 3):  # loop-ok: the region serves call after call
            assert np.array_equal(index.relate_to(region, threads=threads), wide)

    def test_pieces_asked_as_boxes_answer_as_their_own_index(self, tmp_path):
        """A query box on the rows' index == the piece as a row of an index of its own."""
        from davinci import _kernel

        _reads, placements, table, index = _block_index(tmp_path)
        boxes = index.row_boxes()
        # two pieces of every row: its left half and a sliver along its top
        mid = (boxes[:, 0] + boxes[:, 2]) // 2
        pieces = np.concatenate([np.stack([boxes[:, 0], boxes[:, 1], mid, boxes[:, 3]], axis=1),
                                 np.stack([boxes[:, 0], np.maximum(boxes[:, 3] - 10, boxes[:, 1]), boxes[:, 2],
                                           boxes[:, 3]], axis=1)])
        of_row = np.concatenate([np.arange(boxes.shape[0])] * 2).astype(np.int64)
        x, y, sizes = _boxes_rings([tuple(b) for b in pieces.tolist()], np.int64)  # loop-ok: fixture
        own = _kernel.HierMergeAudit(placements, {"x": x, "y": y, "sizes": sizes,
                                                  "cell": table["cell"][of_row]}, threads=1)
        for unmerged in (False, True):  # loop-ok: both forms
            region = _kernel.ImageRegion(*_boxes_rings(_REGION, np.int64), wound=True, unmerged=unmerged)
            # shuffled: the answer comes back in the order asked
            order = np.random.default_rng(7).permutation(of_row.shape[0])
            got = index.relate_to(region, threads=2, query_rows=of_row[order], query_boxes=pieces[order])
            expected = own.relate_to(region, threads=1)[order]
            assert np.array_equal(got, expected)
            assert np.any(expected & 1) and np.any(expected & 2) and np.any(expected & 4)

    def test_a_query_box_outside_its_row_is_refused(self, tmp_path):
        from davinci import _kernel

        _reads, _placements, _table, index = _block_index(tmp_path)
        region = _kernel.ImageRegion(*_boxes_rings(_REGION, np.int64), wound=True)
        box = index.row_boxes()[0].copy()
        box[2] += 1
        with pytest.raises(ValueError):
            index.relate_to(region, query_rows=np.array([0]), query_boxes=box.reshape(1, 4))
        with pytest.raises(ValueError):
            index.relate_to(region, query_rows=np.array([index.row_boxes().shape[0]]), query_boxes=box.reshape(1, 4))

    def test_a_span_past_32_bits_is_refused(self):
        from davinci import _kernel

        with pytest.raises(ValueError):
            _kernel.ImageRegion(*_boxes_rings([(0, 0, 10, 10), (1 << 33, 0, (1 << 33) + 10, 10)], np.int64),
                                wound=True, unmerged=True)
        # the whole int32 range spans 2^32 - 1: taken
        region = _kernel.ImageRegion(*_boxes_rings([(-(1 << 31), 0, -(1 << 31) + 10, 10),
                                                    ((1 << 31) - 11, 0, (1 << 31) - 1, 10)], np.int32),
                                     wound=True, unmerged=True)
        assert region.unmerged


def test_the_audits_of_a_layout_share_one_placement_table(tmp_path):
    """One table per layout, held by the audits; an audit over it answers as one with its own."""
    from davinci import _kernel, _cpphier_tables

    reads, placements, table, own = _block_index(tmp_path)
    core = reads[ACTIV]._layout
    shared = _cpphier_tables.placement_table(core, placements)
    assert _cpphier_tables.placement_table(core, placements) is shared
    rows = {key: table[key] for key in ("x", "y", "sizes", "cell")}  # loop-ok: four
    first = _kernel.HierMergeAudit(placements, rows, threads=1, placements=shared)
    psd = _cpphier_cover._read_table(reads[PSD])
    second = _kernel.HierMergeAudit(placements, {key: psd[key] for key in ("x", "y", "sizes", "cell")},  # loop-ok
                                    threads=1, placements=shared)
    del shared  # the audits hold the table, and the layout's cache finds it while they live
    assert _cpphier_tables.placement_table(core, placements) is not None
    assert _cpphier_tables._PLACEMENT_TABLES[id(core)]() is not None
    region = _kernel.ImageRegion(*_boxes_rings(_REGION, np.int64), wound=True)
    assert np.array_equal(first.relate_to(region), own.relate_to(region))
    assert np.array_equal(first.row_dirty(), own.row_dirty())
    assert second.row_boxes().shape[0] == psd["sizes"].shape[0]
    # a table of other placements is refused
    fewer = {key: (value[:-1] if key.startswith("s_") else value) for key, value in placements.items()}  # loop-ok
    with pytest.raises(ValueError):
        _kernel.HierMergeAudit(placements, rows, threads=1, placements=_kernel.PlacementTable(fewer))


def test_a_read_is_related_on_its_own_audit(tmp_path, monkeypatch):
    """The receiver read's audit is the relate's index: no second index of the placements is built."""
    path = str(tmp_path / "tangled.gds")
    _tangled(path)
    _layout, reads = _open(path)
    built = []
    real = _cpphier_cover._rows_index
    monkeypatch.setattr(_cpphier_cover, "_rows_index", lambda *a: built.append(1) or real(*a))
    got = reads[ACTIV] - reads[PSD].join(reads[NSDB])
    assert _is_cover(got)
    assert not built
    assert _ours(got) == _klayout(path, lambda k: k[ACTIV] - (k[PSD] + k[NSDB]))


def _join_rows(layer):
    """A route join answer's rows as host columns ``(x, y, sizes)``."""
    x, y, sizes = layer._handle.rings()
    return np.asarray(x), np.asarray(y), np.asarray(sizes)


def _same_as_klayout(layer, path, run):
    """Whether our merged answer XOR KLayout 0.30.9's is empty (answers with holes too)."""
    import klayout.db as kdb

    x, y, sizes = cpproute.CppLayer.adopt(layer)._cpp_region().rings()
    ours, start = kdb.Region(), 0
    for n in sizes.tolist():  # loop-ok: fixture
        ours.insert(kdb.Polygon([kdb.Point(int(a), int(b)) for a, b in  # loop-ok: fixture
                                 zip(x[start:start + n].tolist(), y[start:start + n].tolist())]))
        start += n
    layout = kdb.Layout()
    layout.read(path)
    top = layout.top_cell()
    regions = {key: kdb.Region(top.begin_shapes_rec(layout.layer(*key)))
               for key in (ACTIV, PSD, NSDB, NWELL)}  # loop-ok: four layers
    return (ours ^ run(regions)).is_empty()


class TestAJoinOfReadsBuildsItsRowsWhenRead:
    """``psd.join(nsd_block)`` of two reads neither of which is a view: the route's join, rows built when read.

    The tangled block's implant abuts, and its one nsd_block box is too
    little reuse for an audit: the deck's own n-Activ partner on a
    standard-cell block.
    """

    @pytest.fixture(autouse=True)
    def _reuse(self, monkeypatch):
        """The top cell's lone box is refused an audit (two images a row needed).

        Yields
        ------
        None
            Nothing; the deferred join on afterwards.
        """
        monkeypatch.setattr(_cpphier, "MIN_REUSE", 2)
        yield
        cpproute.set_join_deferred(True)

    def test_a_cover_never_builds_the_rows(self, tmp_path):
        path = str(tmp_path / "tangled.gds")
        _tangled(path)
        _layout, reads = _open(path)
        joined = reads[PSD].join(reads[NSDB])
        assert isinstance(joined, cpproute.JoinedRows) and not joined.rows_built()
        got = reads[ACTIV] - joined
        assert _is_cover(got)
        # the boolean related the join's operands: its rows were never read
        assert not joined.rows_built()
        assert _ours(got) == _klayout(path, lambda k: k[ACTIV] - (k[PSD] + k[NSDB]))

    @pytest.mark.parametrize("chain", [False, True])
    def test_the_rows_are_the_joins_built_at_once(self, tmp_path, chain):
        path = str(tmp_path / "tangled.gds")
        _tangled(path)
        answers = []
        for deferred in (True, False):  # loop-ok: the A/B pair
            cpproute.set_join_deferred(deferred)
            _layout, reads = _open(path)
            joined = reads[PSD].join(reads[NSDB])
            if chain:
                joined = joined.join(reads[NWELL])
            assert isinstance(joined, cpproute.JoinedRows) == deferred
            if deferred:
                # a chain is held as its leaves, never its intermediate rows
                assert len(joined._joperands) == (3 if chain else 2) and not joined.rows_built()
            answers.append((_join_rows(joined), joined.size, _ours(joined)))
        (rows, size, merged), (rows_now, size_now, merged_now) = answers
        assert all(np.array_equal(a, b) for a, b in zip(rows, rows_now))  # loop-ok: three columns
        assert size == size_now and merged == merged_now
        assert _same_as_klayout(joined, path, (lambda k: k[PSD] + k[NSDB] + k[NWELL]) if chain
                                else (lambda k: k[PSD] + k[NSDB]))

    def test_the_operands_are_held_until_the_answer_goes(self, tmp_path):
        from davinci.layer import _kept_view

        path = str(tmp_path / "tangled.gds")
        _tangled(path)
        _layout, reads = _open(path)
        joined = reads[PSD].join(reads[NSDB])
        # the deck's idiom: the operands forgotten before the join is read
        reads[PSD].forget()
        reads[NSDB].forget()
        assert _same_as_klayout(joined, path, lambda k: k[PSD] + k[NSDB])
        other = reads[PSD].join(reads[NSDB])
        assert _kept_view(reads[PSD])
        assert other.forget() is True and not other.rows_built()
        assert other._joperands is None
        del joined
        assert not _kept_view(reads[PSD])


def test_an_abutting_read_asked_for_a_view_keeps_only_its_verdict(tmp_path):
    """Asked whether it is a view, an abutting read keeps only the answer; a boolean's receiver builds its audit."""
    path = str(tmp_path / "tangled.gds")
    _tangled(path)
    _layout, reads = _open(path)
    psd = object.__getattribute__(reads[PSD], "_source")
    assert _cpphier._audit_of(psd) is None
    assert _cpphier._AUDITS[id(psd)][1] is _cpphier._ABUTTING
    # asked again, the verdict answers: nothing is audited again
    assert _cpphier._audit_of(psd) is None
    got = reads[PSD] - reads[NWELL]
    audit = _cpphier._AUDITS[id(psd)][1]
    assert audit is not _cpphier._ABUTTING and audit.abutting and audit.impl is not None
    assert _cpphier.audit_entry(psd) is audit
    assert _same_as_klayout(got, path, lambda k: k[PSD] - k[NWELL])


CONT, METAL = (6, 0), (8, 0)


def _wired(path):
    """The block, its contacts and a top-level strap (the nets' stack).

    Contacts sit on INV's bottom rail, its n-strip and its p-island (which
    ``activ - psd`` removes), on TAP's square, and one in the top cell on
    the turned INV's n-strip; a top-level strap joins the first row's two
    left INVs' rail contacts and the R180 INV's strip contact.
    """
    import klayout.db as kdb

    _block(path, inv_well=True, butted=1000)
    layout = kdb.Layout()
    layout.read(path)
    cells = {layout.cell(i).name: layout.cell(i) for i in range(layout.cells())}  # loop-ok: fixture
    _boxes(layout, cells["INV"], CONT, [(100, 100, 200, 200), (400, 600, 500, 700),
                                        (400, 1200, 500, 1300)])
    _boxes(layout, cells["TAP"], CONT, [(100, 100, 200, 200)])
    _boxes(layout, cells["BTAP"], CONT, [(100, 100, 200, 200), (800, 100, 900, 200)])
    _boxes(layout, cells["TOP"], CONT, [(11300, 400, 11400, 500)])
    # the R180 INV at (14000, 3000): its strip's contact lands at (13500..13600, 2300..2400)
    _boxes(layout, cells["TOP"], METAL, [(100, 100, 1200, 200), (1100, 100, 1200, 2400),
                                         (1100, 2300, 13600, 2400)])
    layout.write(path)


def _per_net(answer):
    """A ``nets`` answer as a sorted list of nets, each its merged polygons.

    Parameters
    ----------
    answer : Layer
        ``Connectivity.nets(layer)``.

    Returns
    -------
    list of tuple
        Per net, the sorted vertex tuples of its merged flat polygons --
        a partition compared without its numbering.
    """
    import klayout.db as kdb

    from davinci import cppnets

    # the flat rings the C++ extraction answers for it, each with its net
    x, y, sizes, nets = (cppnets._host(c) for c in cppnets._ANSWERS[answer]._rings())  # loop-ok: four
    nets = nets.tolist()
    groups, start = {}, 0
    for n, net in zip(sizes.tolist(), nets):  # loop-ok: fixture
        xs, ys = x[start:start + n].tolist(), y[start:start + n].tolist()
        points = [kdb.Point(int(a), int(b)) for a, b in zip(xs, ys)]  # loop-ok: fixture
        groups.setdefault(net, kdb.Region()).insert(kdb.Polygon(points))
        start += n
    out = []
    for region in groups.values():  # loop-ok: fixture
        out.append(tuple(sorted(tuple(sorted((p.x, p.y) for p in poly.each_point_hull()))
                                for poly in region.merged().each())))  # loop-ok: fixture
    return sorted(out)


def _nets_of(path, cover):
    """The stack's nets on contacts and on ``activ - psd``, the cover on or off."""
    _cpphier_cover.set_cover_enabled(cover)
    layout = davinci.Layout(path)
    activ, psd, cont, metal = (layout.read_layer(*key) for key in (ACTIV, PSD, CONT, METAL))  # loop-ok: four
    n_activ = activ - psd
    c = layout.connectivity()
    c.connect(cont, n_activ)
    c.connect(cont, metal)
    got = {"cont": _per_net(c.nets(cont)), "n_activ": _per_net(c.nets(n_activ))}
    return got, n_activ


class TestTheNetsOfACover:
    """The connectivity places a cover's stored rows itself: never its merge."""

    def test_the_nets_are_the_flat_routes(self, tmp_path):
        path = str(tmp_path / "wired.gds")
        _wired(path)
        on, n_activ = _nets_of(path, True)
        assert isinstance(n_activ, _cpphier_cover.HierCoverLayer)
        # the deep stack read the cover's rows: its merged region was never built
        assert _is_cover(n_activ)
        off, plain = _nets_of(path, False)
        assert not isinstance(plain, _cpphier_cover.HierCoverLayer)
        assert on == off
        # the strap joins three contacts of three images into one net
        assert max(len(net) for net in on["cont"]) >= 3

    def test_the_cover_answers_per_copy(self, tmp_path):
        path = str(tmp_path / "wired.gds")
        _wired(path)
        _cpphier_cover.set_cover_enabled(True)
        layout = davinci.Layout(path)
        activ, psd, cont = (layout.read_layer(*key) for key in (ACTIV, PSD, CONT))  # loop-ok: three
        n_activ = activ - psd
        c = layout.connectivity()
        c.connect(cont, n_activ)
        answer = c.nets(n_activ)
        # every copy carries a net, and touching copies share one: each net's
        # merge is whole merged polygons, together KLayout's answer
        merged = sorted(poly for net in _per_net(answer) for poly in net)  # loop-ok: fixture
        assert _is_cover(n_activ)
        assert merged == _klayout(path, lambda k: k[ACTIV] - k[PSD])

    def test_a_stack_of_flat_layers_places_the_cover_too(self, tmp_path):
        """Beside a top-cell strap alone, the cover still goes to the deep stack: its images never concatenated."""
        path = str(tmp_path / "wired.gds")
        _wired(path)
        got = {}
        for cover in (True, False):  # loop-ok: the A/B pair
            _cpphier_cover.set_cover_enabled(cover)
            layout = davinci.Layout(path)
            activ, psd, metal = (layout.read_layer(*key) for key in (ACTIV, PSD, METAL))  # loop-ok: three
            n_activ = activ - psd
            c = layout.connectivity()
            c.connect(n_activ, metal)
            got[cover] = (_per_net(c.nets(n_activ)), _per_net(c.nets(metal)))
            # cover off, both layers are flat: the flat extraction
            assert c._deep == cover
            assert _is_cover(n_activ) == cover
        _cpphier_cover.set_cover_enabled(True)
        assert got[True] == got[False]
        # the strap joins the first row's two left INVs' rails
        assert any(len(net) >= 2 for net in got[True][0])  # loop-ok: nets

    def test_a_stack_grown_by_connect_answers_the_cover_per_copy(self, tmp_path, monkeypatch):
        """An extraction extended by a later ``connect`` answers as a fresh one: the cover per copy."""
        from davinci import cppnets

        path = str(tmp_path / "wired.gds")
        _wired(path)
        extended = []
        real = cppnets.extend_stack_nets

        def counted(*args):
            """The real extension, recorded."""
            answer = real(*args)
            extended.append(answer is not None)
            return answer

        monkeypatch.setattr(cppnets, "extend_stack_nets", counted)
        got, raw = {}, {}
        for staged in (True, False):  # loop-ok: the A/B pair
            layout = davinci.Layout(path)
            activ, psd, cont, metal = (layout.read_layer(*key) for key in (ACTIV, PSD, CONT, METAL))  # loop-ok: four
            n_activ = activ - psd
            c = layout.connectivity()
            c.connect(cont, n_activ)
            if staged:
                c.extract()  # the stack below, extended by the next connect
            c.connect(cont, metal)
            c.extract()
            # the extraction itself, value for value: labels, torn rows, copy nets
            raw[staged] = (c._n_nets, [np.asarray(lab) for lab in c._labels],  # loop-ok: layers
                           np.asarray(c._copies["torn"]), np.asarray(c._copies["comp"]))
            got[staged] = {key: _per_net(c.nets(layer)) for key, layer in  # loop-ok: three
                           (("cont", cont), ("n_activ", n_activ), ("metal", metal))}
            assert _is_cover(n_activ)
        assert extended == [True]
        assert raw[True][0] == raw[False][0]
        assert len(raw[True][1]) == len(raw[False][1])
        for mine, theirs in zip(raw[True][1], raw[False][1]):  # loop-ok: layers
            np.testing.assert_array_equal(mine, theirs)
        np.testing.assert_array_equal(raw[True][2], raw[False][2])
        np.testing.assert_array_equal(raw[True][3], raw[False][3])
        assert got[True] == got[False]


@pytest.mark.parametrize("second", ["and", "not", "not nsdb", "not twice"])
def test_asking_a_cover_whether_it_is_deep_leaves_its_region_unbuilt(tmp_path, second):
    """``g = activ - psd`` a cover, then a boolean over it: g's merged region stays unbuilt.

    Parameters
    ----------
    tmp_path : pathlib.Path
        pytest's scratch directory.
    second : str
        The boolean over the cover.

    Notes
    -----
    Before a boolean answers, the route asks whether its operands could be
    deep (``_cppcmds._deep_source``); a cover's ``_handle`` is a property
    that builds its merged region, so asking through the attribute built
    it for every such boolean -- the answer unchanged, the region held.
    The answer must still be KLayout's.
    """
    import davinci._cppcmds as cppcmds

    path = str(tmp_path / "tangled.gds")
    _tangled(path)
    _layout, reads = _open(path)
    g = reads[ACTIV] - reads[PSD]
    assert _is_cover(g)
    assert cppcmds._deep_source(g) is None           # noqa: SLF001
    assert _is_cover(g), "asking whether the cover is deep built its region"
    ours, theirs = {
        "and": (lambda r: g & r[NWELL], lambda k: (k[ACTIV] - k[PSD]) & k[NWELL]),
        "not": (lambda r: g - r[NWELL], lambda k: (k[ACTIV] - k[PSD]) - k[NWELL]),
        "not nsdb": (lambda r: g - r[NSDB], lambda k: (k[ACTIV] - k[PSD]) - k[NSDB]),
        "not twice": (lambda r: (g - r[NSDB]) - r[NWELL],
                      lambda k: ((k[ACTIV] - k[PSD]) - k[NSDB]) - k[NWELL]),
    }[second]
    got = ours(reads)
    assert _is_cover(g), "the boolean over the cover built its region"
    assert _same_as_klayout(got, path, theirs)


def test_the_cover_counts_its_rows_flat(tmp_path):
    path = str(tmp_path / "block.gds")
    _block(path)
    _layout, reads = _open(path)
    before = _cpphier.route_counts()["hier"].get("cover not", 0)
    got = reads[ACTIV] - reads[PSD]
    assert _cpphier.route_counts()["hier"]["cover not"] == before + 1
    assert got._ctable["sizes"].size == 3 and np.all(got._ctable["sizes"] == 4)
