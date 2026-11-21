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
"""``sized`` on a DEEP receiver, on the C++ route, against KLayout 0.30.9.

THE ROUTE SIZES A DEEP RECEIVER FRAME BY FRAME: every stored ring is
lifted into the frame of its halo group (rings that meet, or whose boxes
the growth would bring together, share one frame), each frame is merged
and sized once in its own coordinates, and the answer stays a deep layer.
Each case here is a hierarchy where getting the frames wrong shows:

- ``orient``: one cell placed in all eight orientations and arrayed; its
  L, 30-degree triangle and octagon round differently per orientation if
  a frame is sized in the wrong one;
- ``meet``: two cells whose boxes are 150 dbu apart across the cell
  boundary, side by side, one turned, and arrayed at that pitch -- grown
  74 they stay apart, grown 75 they abut, 76 they fuse;
- ``split``: a bar cut in two at a cell boundary, one end in the top, and
  an L whose arm is the parent's own shape, placed plain, mirrored and
  arrayed -- SHRUNK, where sizing each piece in its own cell cuts the bar;
- ``tips``: two diamonds in two cells whose 90-degree tips face each
  other 250 dbu apart -- farther than a +100 growth's halo of 200, so in
  two frames -- grown +100 in square mode, which pushes each tip out by
  100 sqrt 2: the grown rows of the two frames OVERLAP;
- ``magnified``: a placement at 2x, which rescales the distance per
  image, and ``off_quarter``: a placement at 45 degrees. Their affected
  images are projected locally and sized as the route's flat twin,
  without counting a refusal when the body answers.

Every case also holds a 4x4 array of a decoy cell, so the product keeps
the layer deep. The answers are held to KLayout 0.30.9's DEEP ``sized``
on the same file, merged: the XOR must be EMPTY (not merely within a dbu)
and the polygon counts equal. KLayout's deep answer equals its flat one
on every case here.

THE ROWS ARE NOT FUSED ACROSS FRAMES IN GENERAL. Where every grown corner
stays inside its ring's box grown by the offset, rings of different
frames never meet after the growth and the raw rows are the merged
polygons; that is asserted case by case. Where a miter reaches beyond the
offset (``tips``) two frames' rows overlap, as KLayout's deep rows do;
the area is still exact, and the later commands, which merge first,
count what KLayout's flat answer counts.
"""

import numpy as np
import pytest

import _gdsgen as g
import _layoutgen

import davinci
from davinci.settings import settings

# THE ROUTE IS THE HOST: the C++ commands have no device path.
pytestmark = pytest.mark.host

_MODES = ("diamond_limit", "octagon_limit", "square_limit", "acute_limit",
          "no_limit")


@pytest.fixture(autouse=True)
def _cpp_on_cpu():
    """Every test on the C++ route of a CPU run, the session's afterwards.

    Yields
    ------
    None
        Nothing.
    """
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


@pytest.fixture(autouse=True)
def _shrink_per_frame(monkeypatch):
    """A shrink of an unmerged read stays on the per-frame route, which this
    file is about; the tests of the merge-first shrink switch it back on."""
    from davinci import _cppfilters

    monkeypatch.setattr(_cppfilters, "_SHRINK_MERGES_READ", False)


def _poly(layer, pts):
    """A BOUNDARY on ``layer``/0 through ``pts`` (dbu)."""
    return g.boundary(layer, 0, list(pts))


def _rect(x0, y0, x1, y1):
    """A rectangle's corners."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


_DECOY = g.structure("DECOY", _poly(1, _rect(0, 0, 300, 300)))
_DECOYS = g.aref("DECOY", -200000, -200000, 4, 4, 5000, 5000)

_OCTAGON = [(400, 0), (1000, 0), (1400, 400), (1400, 1000), (1000, 1400),
            (400, 1400), (0, 1000), (0, 400)]


def _orient():
    """One cell in all eight orientations, and arrayed mirrored at 90."""
    cell = g.structure("C", _poly(1, [(0, 0), (2000, 0), (2000, 600),
                                      (700, 600), (700, 1800), (0, 1800)])
                       + _poly(1, [(3000, 0), (5000, 0), (5000, 1155)])
                       + _poly(1, [(x + 6000, y + 100) for x, y in _OCTAGON]))
    top = b"".join(
        g.sref("C", 20000 * k + 3000, 3000, reflect=k >= 4,
               angle=90.0 * (k % 4) if k % 4 else None)
        for k in range(8))  # loop-ok: eight placements
    top += g.aref("C", 0, 40000, 3, 2, 12000, 12000, reflect=True, angle=90.0)
    return g.library(_DECOY + cell + g.structure("TOP", top + _DECOYS))


def _meet():
    """Two cells 150 dbu apart across their boundary: plain, turned, arrayed."""
    a = g.structure("A", _poly(1, _rect(0, 0, 1000, 1000)))
    b = g.structure("B", _poly(1, _rect(0, 0, 1000, 600)))
    top = (g.sref("A", 0, 0) + g.sref("B", 1150, 200)
           + g.sref("A", 10000, 0) + g.sref("B", 10600, 1150, angle=90.0)
           + g.aref("B", 30000, 0, 3, 3, 1150, 750))
    return g.library(_DECOY + a + b + g.structure("TOP", top + _DECOYS))


def _split():
    """A bar and an L cut across cells and the parent, placed three ways."""
    left = g.structure("LEFT", _poly(1, _rect(0, 0, 1000, 400)))
    right = g.structure("RIGHT", _poly(1, _rect(1000, 0, 2000, 400))
                        + _poly(1, [(2000, 0), (2600, 0), (2600, 1300),
                                    (2300, 1300), (2300, 400), (2000, 400)]))
    pair = g.structure("PAIR", g.sref("LEFT", 0, 0) + g.sref("RIGHT", 0, 0)
                       + _poly(1, _rect(2300, 1300, 2600, 2500)))
    top = (g.sref("PAIR", 0, 0)
           + g.sref("PAIR", 10000, 0, reflect=True, angle=180.0)
           + g.aref("PAIR", 20000, 0, 2, 2, 4000, 4000)
           + _poly(1, _rect(-300, 0, 0, 400)))
    return g.library(_DECOY + left + right + pair
                     + g.structure("TOP", top + _DECOYS))


def _tips():
    """Two diamonds in two cells, their right / left tips 250 dbu apart."""
    a = g.structure("TA", _poly(1, [(0, 500), (500, 0), (1000, 500),
                                    (500, 1000)]))
    b = g.structure("TB", _poly(1, [(0, 400), (400, 0), (800, 400),
                                    (400, 800)]))
    top = g.sref("TA", 0, 0) + g.sref("TB", 1250, 100)
    return g.library(_DECOY + a + b + g.structure("TOP", top + _DECOYS))


def _magnified():
    """A cell placed plain and at 2x."""
    cell = g.structure("M", _poly(1, _rect(0, 0, 1000, 500)))
    top = g.sref("M", 0, 0) + g.sref("M", 10000, 0, mag=2.0)
    return g.library(_DECOY + cell + g.structure("TOP", top + _DECOYS))


def _off_quarter():
    """A cell placed plain and turned 45 degrees."""
    cell = g.structure("Q", _poly(1, _rect(0, 0, 1000, 500)))
    top = g.sref("Q", 0, 0) + g.sref("Q", 10000, 0, angle=45.0)
    return g.library(_DECOY + cell + g.structure("TOP", top + _DECOYS))


_CASES = {"orient": _orient, "meet": _meet, "split": _split,
          "tips": _tips, "magnified": _magnified,
          "off_quarter": _off_quarter}


def _write(tmp_path, name):
    """The case's GDS, written; its path."""
    return _layoutgen.write(str(tmp_path / f"{name}.gds"), _CASES[name]())


def _klayout_deep(path, dx, dy, mode):
    """KLayout 0.30.9's DEEP ``sized`` of layer 1/0, flattened and merged.

    Returns
    -------
    klayout.db.Region
        The answer in the top's coordinates.
    """
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.read(path)
    top = layout.top_cell()
    store = kdb.DeepShapeStore()       # held: the deep regions live in it
    deep = kdb.Region(top.begin_shapes_rec(layout.layer(1, 0)), store)
    code = _MODES.index(mode)
    got = deep.sized(dx, dy, code) if dx != dy else deep.sized(dx, code)
    got.flatten()
    answer = kdb.Region(list(got.each())).merged()
    del got, deep, store
    return answer


def _as_region(layer):
    """Our answer's flat projection as a merged KLayout region."""
    import klayout.db as kdb

    flat = layer.flatten()
    x, y = np.asarray(flat.x), np.asarray(flat.y)
    sizes = np.asarray(flat.sizes)
    out = kdb.Region()
    for end, size in zip(np.cumsum(sizes), sizes):  # loop-ok: a few rings
        out.insert(kdb.Polygon([kdb.Point(int(a), int(b)) for a, b in
                                zip(x[end - size:end], y[end - size:end])],
                               True))
    return out.merged()


def _sized_on_the_route(path, dx, dy, mode):
    """Layer 1/0 of ``path`` sized on the route; the answer and the counts.

    Returns
    -------
    tuple
        ``(answer, routed, refusals)``: the deep answer, how many ``sized``
        calls the route answered itself, and the SIZE_REFUSALS it added.
    """
    from davinci._cppfilters import SIZE_REFUSALS
    from davinci.cpproute import route_counts

    layer = davinci.Layout(path).read_layer(1, 0)
    routed = route_counts()["cpp"].get("sized", 0)
    refused = dict(SIZE_REFUSALS)
    args = (dx / 1000, dy / 1000) if dx != dy else (dx / 1000, mode)
    got = layer.sized(*args)
    added = {k: v - refused.get(k, 0) for k, v in SIZE_REFUSALS.items()
             if v != refused.get(k, 0)}
    return got, route_counts()["cpp"].get("sized", 0) - routed, added


def _assert_klayouts(path, got, dx, dy, mode, fused=True):
    """``got`` is KLayout's deep answer exactly: empty XOR, equal counts.

    With ``fused`` its raw projection also holds one ring per merged
    polygon: no two frames' rows meet in any placement. That holds where
    every grown corner stays inside its ring's box grown by the offset,
    which is every case but ``tips``; it is not a property of the route.
    """
    want = _klayout_deep(path, dx, dy, mode)
    ours = _as_region(got)
    assert (ours ^ want).area() == 0
    assert ours.count() == want.count()
    if fused:
        assert int(np.asarray(got.flatten().sizes).size) == want.count()


_ORIENT = ([(60, 60, m) for m in _MODES] + [(-40, -40, m) for m in _MODES])


@pytest.mark.parametrize("dx,dy,mode", _ORIENT)
def test_every_orientation_sizes_in_its_own_frame(tmp_path, dx, dy, mode):
    """A frame sized once in its own coordinates reads right through every
    quarter turn and mirror: KLayout's deep answer to the dbu. (Release
    1.2.0's Python per-orientation pass answered octagon and acute growth
    here within a dbu, not exactly.)"""
    path = _write(tmp_path, "orient")
    got, routed, refused = _sized_on_the_route(path, dx, dy, mode)
    assert (routed, refused) == (1, {})
    assert got._deep_rows                            # noqa: SLF001
    _assert_klayouts(path, got, dx, dy, mode)


@pytest.mark.parametrize("dx,dy,mode", [(74, 74, "square_limit"),
                                        (75, 75, "square_limit"),
                                        (76, 76, "square_limit"),
                                        (100, 100, "square_limit"),
                                        (75, 75, "diamond_limit"),
                                        (76, 76, "octagon_limit")])
def test_shapes_meeting_across_cells_fuse_in_one_frame(tmp_path, dx, dy,
                                                       mode):
    """Grown 74 the two cells' boxes stay apart (two rows), 75 they abut,
    76 they fuse -- across the cell boundary, a turned placement and an
    array's pitch: the halo grouping puts them in one frame."""
    path = _write(tmp_path, "meet")
    got, routed, refused = _sized_on_the_route(path, dx, dy, mode)
    assert (routed, refused) == (1, {})
    assert got._deep_rows                            # noqa: SLF001
    _assert_klayouts(path, got, dx, dy, mode)


@pytest.mark.parametrize("dx,dy,mode", [(-100, -100, "square_limit"),
                                        (-100, -100, "diamond_limit"),
                                        (-100, -100, "octagon_limit"),
                                        (-150, -150, "no_limit"),
                                        (-50, -120, "square_limit"),
                                        (100, 100, "square_limit")])
def test_a_polygon_cut_across_cells_shrinks_whole(tmp_path, dx, dy, mode):
    """The bar is whole in its frame before it is shrunk: sizing each piece
    in its own cell would cut it at the boundary (and the L's arm, in the
    parent, would part from its foot)."""
    path = _write(tmp_path, "split")
    got, routed, refused = _sized_on_the_route(path, dx, dy, mode)
    assert (routed, refused) == (1, {})
    assert got._deep_rows                            # noqa: SLF001
    _assert_klayouts(path, got, dx, dy, mode)


def _klayout_flat(path, d, mode):
    """KLayout 0.30.9's FLAT ``sized`` of layer 1/0 (isotropic ``d``)."""
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.read(path)
    flat = kdb.Region(layout.top_cell().begin_shapes_rec(layout.layer(1, 0)))
    return flat.sized(d, _MODES.index(mode))


def test_rows_of_two_frames_overlap_and_later_commands_merge(tmp_path):
    """The two tips are farther apart than the halo, so in two frames; the
    square-mode miter carries each 141 dbu out and the grown rows overlap
    by ~33 dbu. The answer's area is still exact, and ``width`` / ``space``
    on it count what KLayout's FLAT answer counts -- they merge first."""
    path = _write(tmp_path, "tips")
    got, routed, refused = _sized_on_the_route(path, 100, 100,
                                               "square_limit")
    assert (routed, refused) == (1, {})
    assert got._deep_rows                            # noqa: SLF001
    _assert_klayouts(path, got, 100, 100, "square_limit", fused=False)
    # THE CASE HOLDS OVERLAPPING ROWS: one more raw row than merged polygons
    # (the two tips' rows are one polygon merged), as in KLayout's deep rows.
    want = _klayout_deep(path, 100, 100, "square_limit")
    assert int(np.asarray(got.flatten().sizes).size) == want.count() + 1
    flat = _klayout_flat(path, 100, "square_limit")
    width = flat.width_check(300).count()
    assert width > 0                                 # the neck is ~33 wide
    assert got.width(0.3).count() == width
    assert got.space(0.1).count() == flat.space_check(100).count()


def test_an_anisotropic_offset_where_the_axes_survive(tmp_path):
    """``split`` turns its pair only by 180 degrees and the x-axis mirror,
    which keep dx along x: the anisotropic offset is answered."""
    path = _write(tmp_path, "split")
    got, routed, refused = _sized_on_the_route(path, 80, 30, "square_limit")
    assert (routed, refused) == (1, {})
    _assert_klayouts(path, got, 80, 30, "square_limit")


def _assert_flat_sized(path, got, dx, dy, mode):
    """Compare a synthetic deep answer with this route's sized flat twin.

    Inputs are a layout path, its sized answer and database-unit offsets;
    the assertion compares merged polygons and exact XOR area, using only
    the fixture's few projected rows.
    """
    layer = davinci.Layout(path).read_layer(1, 0)
    rows = layer.flatten()
    flat = type(layer).from_rings(layer, rows.x, rows.y, rows.sizes)
    args = (dx / 1000, dy / 1000) if dx != dy else (dx / 1000, mode)
    want = _as_region(flat.sized(*args))
    ours = _as_region(got)
    assert (ours ^ want).area() == 0
    assert ours.count() == want.count()
    assert want.count() > 0


def test_an_anisotropic_offset_under_a_quarter_turn_is_sized_as_the_flat_layout(tmp_path):
    """Axis-swapping images get top-frame offsets without a refusal count."""
    path = _write(tmp_path, "orient")
    got, _routed, refused = _sized_on_the_route(path, 50, 120, "square_limit")
    assert refused == {}
    _assert_flat_sized(path, got, 50, 120, "square_limit")


@pytest.mark.parametrize("d", [50, -50])
def test_a_magnified_placement_is_sized_as_the_flat_layout(tmp_path, d):
    """Magnified images use flat distances, including shrink, with no refusal."""
    path = _write(tmp_path, "magnified")
    got, _routed, refused = _sized_on_the_route(path, d, d, "square_limit")
    assert refused == {}
    _assert_flat_sized(path, got, d, d, "square_limit")


def test_a_placement_off_the_quarter_turn_is_sized_as_the_flat_layout(tmp_path):
    """An off-quarter image is rounded once before sizing, with no refusal."""
    path = _write(tmp_path, "off_quarter")
    got, _routed, refused = _sized_on_the_route(path, 50, 50, "square_limit")
    assert refused == {}
    _assert_flat_sized(path, got, 50, 50, "square_limit")


def test_a_raw_receiver_sizes_natively_without_merging_its_inputs(tmp_path):
    """Raw deep polygons retain the reference's individual sizing semantics."""
    import klayout.db as kdb
    from davinci.cpproute import route_counts

    path = _write(tmp_path, "meet")
    drawing = kdb.Layout()
    drawing.read(path)
    want = kdb.Region(drawing.top_cell().begin_shapes_rec(drawing.layer(1, 0)))
    want.merged_semantics = False
    want = want.sized(76)
    layer = davinci.Layout(path).read_layer(1, 0).raw()
    routed = route_counts()["cpp"].get("sized", 0)
    got = layer.sized(0.076)
    assert (_as_region(got) ^ want.merged()).is_empty()
    assert route_counts()["cpp"].get("sized", 0) == routed + 1


def _held_read(path):
    """Layer 1/0 of ``path`` with its merged route region built and held.

    ``area()`` of a read merges it on the route, as the density table's
    ``(drawn | filler) - slit`` does before its slit rule shrinks ``drawn``.
    """
    from davinci._cppcmds import _held_region

    layer = davinci.Layout(path).read_layer(1, 0)
    layer.area()
    assert _held_region(layer) is not None
    return layer


def _klayout_opened(path, d, mode):
    """KLayout 0.30.9's DEEP ``sized(-d).sized(d)`` of 1/0, flat and merged."""
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.read(path)
    store = kdb.DeepShapeStore()
    deep = kdb.Region(layout.top_cell().begin_shapes_rec(layout.layer(1, 0)),
                      store)
    code = _MODES.index(mode)
    got = deep.sized(-d, code).sized(d, code)
    got.flatten()
    answer = kdb.Region(list(got.each())).merged()
    del got, deep, store
    return answer


_HELD_SHRINKS = ([("split", -100, -100, m) for m in _MODES]
                 + [("orient", -40, -40, m) for m in _MODES]
                 + [("split", -50, -120, "square_limit"),
                    ("meet", -100, -100, "square_limit")])


@pytest.mark.parametrize("case,dx,dy,mode", _HELD_SHRINKS)
def test_a_shrink_of_a_held_region_is_sized_from_it(tmp_path, case, dx, dy,
                                                    mode, monkeypatch):
    """A SHRINK OF A DEEP READ WHOSE MERGED REGION IS HELD is sized from that
    region: the answer is flat (no frame rows), KLayout's deep answer exactly,
    and the per-frame route's answer polygon for polygon -- the bar cut
    across cells, the L whose arm is the parent's, every orientation and
    corner mode, sloped edges included."""
    from davinci import _cppfilters
    from davinci.cpproute import route_counts

    path = _write(tmp_path, case)
    args = (dx / 1000, dy / 1000) if dx != dy else (dx / 1000, mode)
    layer = _held_read(path)
    routed = route_counts()["cpp"].get("sized", 0)
    got = layer.sized(*args)
    assert route_counts()["cpp"].get("sized", 0) == routed + 1
    assert not got._deep_rows                        # noqa: SLF001
    _assert_klayouts(path, got, dx, dy, mode)
    monkeypatch.setattr(_cppfilters, "_SHRINK_FROM_HELD", False)
    per_frame = _held_read(path).sized(*args)
    assert per_frame._deep_rows                      # noqa: SLF001
    assert (_as_region(got) ^ _as_region(per_frame)).area() == 0
    assert _as_region(got).count() == _as_region(per_frame).count()


@pytest.mark.parametrize("case,d,mode", [("split", 100, "square_limit"),
                                         ("split", 150, "no_limit"),
                                         ("orient", 40, "octagon_limit"),
                                         ("meet", 100, "square_limit")])
def test_the_opening_of_a_held_read_is_klayouts(tmp_path, case, d, mode):
    """The slit rule's ``sized(-d).sized(d)`` on a held read: the shrink from
    the held region, the growth on that flat answer -- KLayout's deep opening
    exactly, polygon for polygon."""
    path = _write(tmp_path, case)
    got = _held_read(path).sized(-d / 1000, mode).sized(d / 1000, mode)
    want = _klayout_opened(path, d, mode)
    ours = _as_region(got)
    assert (ours ^ want).area() == 0
    assert ours.count() == want.count()


@pytest.mark.parametrize("case,dx,dy,mode", _HELD_SHRINKS)
def test_a_shrink_of_an_unmerged_read_merges_it_first(tmp_path, case, dx, dy,
                                                      mode, monkeypatch):
    """A SHRINK OF A DEEP READ NO COMMAND HAS MERGED YET merges the read and
    is sized from that region: the answer is flat, KLayout's deep answer
    exactly, the per-frame route's answer polygon for polygon, and the read's
    region stays held for the commands after it."""
    from davinci import _cppfilters
    from davinci._cppcmds import _held_region

    monkeypatch.setattr(_cppfilters, "_SHRINK_MERGES_READ", True)
    path = _write(tmp_path, case)
    args = (dx / 1000, dy / 1000) if dx != dy else (dx / 1000, mode)
    layer = davinci.Layout(path).read_layer(1, 0)
    assert _held_region(layer) is None
    got = layer.sized(*args)
    assert not got._deep_rows                        # noqa: SLF001
    assert _held_region(layer) is not None
    _assert_klayouts(path, got, dx, dy, mode)
    monkeypatch.setattr(_cppfilters, "_SHRINK_MERGES_READ", False)
    per_frame = davinci.Layout(path).read_layer(1, 0).sized(*args)
    assert per_frame._deep_rows                      # noqa: SLF001
    assert (_as_region(got) ^ _as_region(per_frame)).area() == 0
    assert _as_region(got).count() == _as_region(per_frame).count()


@pytest.mark.parametrize("case,d,mode", [("split", 100, "square_limit"),
                                         ("orient", 40, "octagon_limit"),
                                         ("meet", 100, "square_limit")])
def test_the_opening_of_an_unmerged_read_is_klayouts(tmp_path, case, d, mode,
                                                     monkeypatch):
    """The wide-line rules' ``sized(-d).sized(d)`` as the first command on a
    read: merged, shrunk from the region, grown flat -- KLayout's deep
    opening exactly."""
    from davinci import _cppfilters

    monkeypatch.setattr(_cppfilters, "_SHRINK_MERGES_READ", True)
    path = _write(tmp_path, case)
    layer = davinci.Layout(path).read_layer(1, 0)
    got = layer.sized(-d / 1000, mode).sized(d / 1000, mode)
    want = _klayout_opened(path, d, mode)
    ours = _as_region(got)
    assert (ours ^ want).area() == 0
    assert ours.count() == want.count()


def test_a_shrink_of_a_generated_deep_layer_stays_per_frame(tmp_path,
                                                            monkeypatch):
    """Only a READ is merged for its shrink: a generated deep layer (a deep
    growth's answer) is shrunk frame by frame, and still KLayout's."""
    from davinci import _cppfilters

    monkeypatch.setattr(_cppfilters, "_SHRINK_MERGES_READ", True)
    path = _write(tmp_path, "meet")
    grown = davinci.Layout(path).read_layer(1, 0).sized(0.076, "square_limit")
    assert grown._deep_rows                          # noqa: SLF001
    got = grown.sized(-0.076, "square_limit")
    assert got._deep_rows                            # noqa: SLF001
    want = _klayout_opened_reversed(path, 76, "square_limit")
    ours = _as_region(got)
    assert (ours ^ want).area() == 0


def _klayout_opened_reversed(path, d, mode):
    """KLayout 0.30.9's DEEP ``sized(d).sized(-d)`` (a closing) of 1/0, merged."""
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.read(path)
    store = kdb.DeepShapeStore()
    deep = kdb.Region(layout.top_cell().begin_shapes_rec(layout.layer(1, 0)),
                      store)
    code = _MODES.index(mode)
    got = deep.sized(d, code).sized(-d, code)
    got.flatten()
    answer = kdb.Region(list(got.each())).merged()
    del got, deep, store
    return answer


def test_a_growth_of_a_held_region_stays_per_frame(tmp_path):
    """Only a shrink reads the held region: a growth reaches between frames
    and later deep commands read its hierarchy, so it stays deep."""
    path = _write(tmp_path, "meet")
    got = _held_read(path).sized(0.076, "square_limit")
    assert got._deep_rows                            # noqa: SLF001
    _assert_klayouts(path, got, 76, 76, "square_limit")


def test_the_answer_is_one_row_per_frame_image(tmp_path):
    """THE HIERARCHY IS KEPT: the eight placed images of ``orient``'s cell
    are one frame, sized once -- the answer holds that cell's three rows,
    not the 3 x 14 of its placements."""
    path = _write(tmp_path, "orient")
    got, _routed, _refused = _sized_on_the_route(path, -40, -40,
                                                 "square_limit")
    # Three rows of C, one of the decoy, each stored once in its own frame.
    assert int(got.size) == 4
