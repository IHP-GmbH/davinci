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
"""A join of an audited via read with other layers, against KLayout.

The planted hierarchy of ``test_cpphier_partial`` (vias 1/0, an other layer
2/0), read as a JOIN -- the decks' ``activ.join(gatpoly).join(cont)``. Under
a join an image sharing an edge or a corner with the other layer merges
with it, so the classes differ from the boolean's:

  absorbed (inside, the union drops them):   A's s1 in every placement; E;
                                             TOP's twin of s2 (inside where
                                             s2's image goes flat)
  stored (apart, not even touching):         C, D (in the frame's hole), G
  flat (cut, touching, or mixed placements): s2, s3, F, H (an edge shared),
                                             I (equal to a 2/0 box)
  the audit's flat part (a crossing):        J

The router's reuse floor is set between the layers' (vias 5.4 images a
row, 2/0 2.7, 3/0 1): only the vias are audited, the others are flat.

A third layer (3/0) sets separation partners beside stored, flat and
absorbed images. Every merged answer is held to KLayout 0.30.9's flat one
(area for area; pair for pair), and the join's ROWS to the route's own.

THE HOST IS THEIR SUBJECT (the C++ route computes on the host).
"""

import tracemalloc

import numpy as np
import pytest
from test_cpphier_partial import OTHER, VIA, _pairs, _pairs_kl, _planted

import davinci
from davinci import _cpphier, _cpphier_join, _kernel, cpproute
from davinci.settings import settings

pytestmark = pytest.mark.host

THIRD = (3, 0)


@pytest.fixture(autouse=True)
def _cpp_route(monkeypatch):
    """The C++ route on a CPU run, the router's floors off, everything on.

    Yields
    ------
    None
        Nothing; the session's route, device and switches afterwards.
    """
    before = settings.device
    settings.device = "cpu"
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 4)
    monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1.0)
    was = (_cpphier.set_enabled(True), _cpphier.set_distance_enabled(True),
           _cpphier.set_partial_enabled(True))
    yield
    _cpphier.set_partial_enabled(was[2])
    _cpphier.set_distance_enabled(was[1])
    _cpphier.set_enabled(was[0])
    settings.device = before


def _planted_with_partners(path):
    """The partial booleans' hierarchy plus 3/0 partners near C, D's frame, G, H, J and an absorbed s1."""
    import klayout.db as kdb

    _planted(path)
    layout = kdb.Layout()
    layout.read(path)
    third = layout.layer(*THIRD)
    shapes = layout.top_cell().shapes(third)
    for box in ((50300, 0, 50500, 190),      # beside C's R0 image (stored)
                (54700, 0, 54800, 190),      # beside C's R90 image
                (71100, -200, 71300, 200),   # beside the frame (the part)
                (85300, -50, 85400, 250),    # beside G (stored)
                (90500, 0, 90600, 190),      # beside H + its 2/0 box (flat)
                (100500, 0, 100600, 190),    # beside J's crossing (the audit's part)
                (-300, -400, 300, -250)):    # beside A's own 2/0 box (s1 absorbed)
        shapes.insert(kdb.Box(*box))
    layout.write(path)


def _region_kl(path, spec):
    """KLayout's merged flat region of one layer of the planted layout."""
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.read(path)
    region = kdb.Region(layout.top_cell().begin_shapes_rec(layout.layer(*spec)))
    region.merge()
    return region


def _as_region(layer):
    """Our layer's merged view as a KLayout region (keyholed rings merged)."""
    import klayout.db as kdb

    x, y, sizes = cpproute.CppLayer.adopt(layer)._cpp_region().rings()
    out, start = kdb.Region(), 0
    for n in sizes.tolist():  # loop-ok: fixture
        out.insert(kdb.Polygon([kdb.Point(int(a), int(b))  # loop-ok: fixture
                                for a, b in zip(x[start:start + n], y[start:start + n])]))
        start += n
    out.merge()
    return out


def _open(path):
    """Our via, other and third reads."""
    layout = davinci.Layout(path)
    return layout.read_layer(*VIA), layout.read_layer(*OTHER), layout.read_layer(*THIRD)


def _rows(layer):
    """A layer's rows as a sorted list of rings (each its vertex tuple)."""
    x, y, sizes = cpproute.CppLayer.adopt(layer)._cpp_stream()
    out, start = [], 0
    for n in sizes.tolist():  # loop-ok: fixture
        out.append(tuple(zip(x[start:start + n].tolist(), y[start:start + n].tolist())))
        start += n
    return sorted(out)


@pytest.mark.parametrize("order", ["via first", "other first"])
def test_a_join_keeps_the_images_apart_stored(tmp_path, order):
    path = str(tmp_path / "join.gds")
    _planted_with_partners(path)
    via, other, _third = _open(path)
    before = _cpphier.route_counts()["hier"].get("join rows flat", 0)
    got = via.join(other) if order == "via first" else other.join(via)
    assert isinstance(got, _cpphier.HierCppLayer), _cpphier.route_counts()["refused"]
    # s2, s3, F, H and I go flat; C, D, G stay stored -- related when read
    assert got._hier_rows().shape[0] == 3
    assert _cpphier.route_counts()["hier"]["join rows flat"] - before == 5
    assert _cpphier._HANDLE_SLOT.__get__(got, cpproute.CppLayer) is None
    want = _region_kl(path, VIA) + _region_kl(path, OTHER)
    assert (_as_region(got) ^ want.merged()).is_empty()
    assert _cpphier._HANDLE_SLOT.__get__(got, cpproute.CppLayer) is None, "the rows were never built"


def test_a_joins_rows_and_count_are_the_routes(tmp_path):
    path = str(tmp_path / "join.gds")
    _planted_with_partners(path)
    via, other, third = _open(path)
    got = third.join(via).join(other)
    assert isinstance(got, _cpphier.HierCppLayer)
    _cpphier.set_partial_enabled(False)
    via, other, third = _open(path)
    route = third.join(via).join(other)
    assert not isinstance(route, _cpphier.HierCppLayer)
    assert got.size == route.size
    assert _rows(got) == _rows(route)
    assert not got.is_empty()


@pytest.mark.parametrize("deferred", [True, False])
@pytest.mark.parametrize("cells", [None, 1, 8])
@pytest.mark.parametrize("tile", [3, 1_000_000])
def test_separation_of_a_join_answers_klayouts_pairs(tmp_path, monkeypatch, tile, cells, deferred):
    # the decks' GFil.d: (activ + gatpoly + cont + ...).separation(filler);
    # a tile gathers every image (cells None) or those in the grid cells,
    # `cells` halos a side, that a partner reaches -- in runs of cells.
    # Deferred, the join's images near the partner go to the check beside
    # the other operand's rows; related at the join, the stored ones tile
    monkeypatch.setattr(_cpphier, "TILE_IMAGES", tile)
    monkeypatch.setattr(_cpphier, "_TILE_CELLS", [cells is not None])
    monkeypatch.setattr(_cpphier, "CELL_HALOS", cells or 8)
    monkeypatch.setattr(_cpphier_join, "_DEFER_RELATE", [deferred])
    path = str(tmp_path / "join.gds")
    _planted_with_partners(path)
    via, other, third = _open(path)
    joined = other.join(via)
    assert isinstance(joined, _cpphier.HierCppLayer)
    counter = "separation near the partner" if deferred else "separation tiled"
    before = _cpphier.route_counts()["hier"].get(counter, 0)
    got = joined.separation(third, 0.35, metric=davinci.euclidean)
    assert _cpphier.route_counts()["hier"][counter] == before + 1, _cpphier.route_counts()["refused"]
    union = (_region_kl(path, VIA) + _region_kl(path, OTHER)).merged()
    want = union.separation_check(_region_kl(path, THIRD), 350)
    assert want.count() >= 6, "the fixture plants violations"
    assert _pairs(got) == _pairs_kl(want)


def _meets(a, b):
    """Which closed boxes of ``a`` meet which of ``b``: an ``(n, m)`` bool."""
    return ((a[:, None, 0] <= b[None, :, 2]) & (b[None, :, 0] <= a[:, None, 2])
            & (a[:, None, 1] <= b[None, :, 3]) & (b[None, :, 1] <= a[:, None, 3]))


@pytest.mark.parametrize("seed", range(40))
def test_the_reached_cells_meet_every_image_a_grown_partner_meets(seed):
    # random tiles, halos and boxes, coordinates often on a cell line or a
    # dbu either side: an image meeting the grown tile and a grown partner
    # box meets a returned box, and every returned box lies in the grown tile
    rng = np.random.default_rng(seed)
    halo = int(rng.integers(1, 400))
    grow = int(rng.integers(1, halo + 1))
    side = _cpphier.CELL_HALOS * halo
    x0, y0 = (int(v) for v in rng.integers(-50_000, 50_000, 2))
    tile = (x0, y0, x0 + int(rng.integers(1, 12 * side)), y0 + int(rng.integers(1, 12 * side)))
    grown = np.array([[x0 - halo, y0 - halo, tile[2] + halo, tile[3] + halo]], dtype=np.int64)

    def boxes(n, largest):
        corner = rng.integers(grown[0, :2] - 3 * side, grown[0, 2:] + 3 * side, (n, 2))
        snap = rng.random((n, 2)) < 0.4
        lined = grown[0, :2] + (corner - grown[0, :2]) // side * side + rng.integers(-1, 2, (n, 2))
        corner = np.where(snap, lined, corner)
        return np.concatenate((corner, corner + rng.integers(0, largest, (n, 2))), axis=1).astype(np.int64)

    partners = boxes(40, int(rng.choice([3, side, 20 * side])))
    partners = partners[_meets(partners, grown)[:, 0]]
    if partners.shape[0] == 0:
        partners = grown.copy()
    # random images, and one on each grown partner box (so some must come)
    images = np.concatenate((boxes(3000, int(rng.choice([1, halo, side]))), partners + (-grow, -grow, grow, grow)))
    query = _cpphier._reached_cells(partners, tile, halo, grow)
    assert np.all((query[:, :2] >= grown[0, :2]) & (query[:, 2:] <= grown[0, 2:])
                  & (query[:, :2] <= query[:, 2:]))
    need = _meets(images, grown)[:, 0] & _meets(images, partners + (-grow, -grow, grow, grow)).any(axis=1)
    assert need.any()
    assert not np.any(need & ~_meets(images, query).any(axis=1))


@pytest.mark.parametrize("seed", range(40))
def test_the_painted_zone_meets_every_box_a_grown_box_meets(seed):
    # random grown boxes and query boxes, corners often on a cell line or a
    # dbu either side, some queries far outside the grid, a coarse grid
    # (wide cells) or a fine one: a query meeting a grown box is never missed
    # (the zone is the near join's native P7Zone, built as the join builds it)
    rng = np.random.default_rng(seed)
    grid_side = int(rng.choice([3, 64, 4096]))
    grow = int(rng.integers(0, 400))
    side = max(1, grow)

    def boxes(n, spread, largest):
        corner = rng.integers(-spread, spread, (n, 2))
        snap = rng.random((n, 2)) < 0.4
        corner = np.where(snap, corner // side * side + rng.integers(-1, 2, (n, 2)), corner)
        return np.concatenate((corner, corner + rng.integers(0, largest, (n, 2))), axis=1).astype(np.int64)

    partners = boxes(int(rng.integers(1, 60)), 40 * side, int(rng.choice([1, side, 20 * side])))
    queries = np.concatenate((boxes(3000, 80 * side, int(rng.choice([1, side, 10 * side]))),
                              partners + (-grow, -grow, grow, grow),
                              np.array([[-10**9, -10**9, -10**9 + 5, -10**9 + 5]], dtype=np.int64)))
    zone = _kernel.P7Zone(partners, grow, grid_side)
    need = _meets(queries, partners + (-grow, -grow, grow, grow)).any(axis=1)
    got = zone.meets(queries)
    assert need.any() and not got[-1]
    assert not np.any(need & ~got)
    assert not _kernel.P7Zone(np.zeros((0, 4), dtype=np.int64), grow, grid_side).meets(queries).any()


def test_the_reached_cells_cost_no_more_for_larger_partner_boxes():
    # a merged net or a plate spans every cell of the tile: the cells are
    # painted, so 2,000 such boxes over a 417 x 417 grid cost the grid, not
    # 2,000 x 417^2 cell entries (17.5 M entries, +664 MB for 100 of them)
    tile, halo = (0, 0, 1_000_000, 1_000_000), 300
    stripes = np.array([[0, y, 1_000_000, y + 10] for y in range(0, 1_000_000, 7_200)] * 10, dtype=np.int64)
    plates = np.tile(np.array([[0, 0, 1_000_000, 1_000_000]], dtype=np.int64), (2_000, 1))
    tracemalloc.start()
    try:
        runs = _cpphier._reached_cells(stripes, tile, halo, halo)
        whole = _cpphier._reached_cells(plates, tile, halo, halo)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 16 << 20
    # every third grid row is reached (a stripe per three 2,400-dbu cells),
    # one run along each; a plate reaches every cell: the grown tile, once
    assert runs.shape[0] == 139 and np.all(runs[:, 0] == -halo) and np.all(runs[:, 2] == 1_000_000 + halo)
    assert whole.tolist() == [[-halo, -halo, 1_000_000 + halo, 1_000_000 + halo]]


def test_a_join_chain_and_its_boolean(tmp_path):
    # a stored row apart from the first operand meets the second; a boolean
    # on the answer reads it merged
    path = str(tmp_path / "join.gds")
    _planted_with_partners(path)
    via, other, third = _open(path)
    chain = other.join(via).join(third)
    assert isinstance(chain, _cpphier.HierCppLayer)
    kl_via, kl_other, kl_third = (_region_kl(path, s) for s in (VIA, OTHER, THIRD))  # loop-ok: three
    union = (kl_via + kl_other + kl_third).merged()
    assert (_as_region(chain) ^ union).is_empty()
    sliced = chain - other.sized(-0.05)
    assert ((_as_region(sliced)) ^ (union - kl_other.sized(-50))).is_empty()


def _hier_count(name):
    """One of the hierarchical route's answer counters."""
    return _cpphier.route_counts()["hier"].get(name, 0)


def test_a_join_chain_relates_nothing_until_read(tmp_path):
    # each further join waits with the others -- nothing related, no part
    # built -- and the first read relates them all at once, to the union
    # the joins make one by one
    path = str(tmp_path / "join.gds")
    _planted_with_partners(path)
    via, other, third = _open(path)
    absorbed = _hier_count("join absorbed")
    chain = other.join(via).join(third)
    assert isinstance(chain, _cpphier_join._DeferredHierJoin)
    assert len(chain._waiting()) == 2
    assert _hier_count("join absorbed") == absorbed
    kl_via, kl_other, kl_third = (_region_kl(path, s) for s in (VIA, OTHER, THIRD))  # loop-ok: three
    assert (_as_region(chain) ^ (kl_via + kl_other + kl_third).merged()).is_empty()
    assert chain._waiting() == () and _hier_count("join absorbed") == absorbed + 1
    # the rows and the count are the route's, as at every join
    _cpphier.set_partial_enabled(False)
    via, other, third = _open(path)
    route = other.join(via).join(third)
    _cpphier.set_partial_enabled(True)
    assert chain.size == route.size and _rows(chain) == _rows(route)


def test_a_join_related_at_every_step_is_the_same_union(tmp_path, monkeypatch):
    path = str(tmp_path / "join.gds")
    _planted_with_partners(path)
    answers = []
    for deferred in (True, False):  # loop-ok: the two forms
        monkeypatch.setattr(_cpphier_join, "_DEFER_RELATE", [deferred])
        via, other, third = _open(path)
        chain = other.join(via).join(third)
        assert isinstance(chain, _cpphier_join._DeferredHierJoin) == deferred
        answers.append(_as_region(chain))
    assert (answers[0] ^ answers[1]).is_empty()


@pytest.mark.parametrize("metric", ["euclidean", "square", "projection"])
def test_a_separation_of_a_deferred_join_relates_nothing(tmp_path, metric):
    # only the images near the partner go to the check, beside the other
    # operand's rows; the join stays unrelated for any later command
    import klayout.db as kdb

    path = str(tmp_path / "join.gds")
    _planted_with_partners(path)
    via, other, third = _open(path)
    joined = other.join(via).join(other.sized(0.01))
    assert isinstance(joined, _cpphier_join._DeferredHierJoin)
    absorbed, gathered = _hier_count("join absorbed"), _hier_count("join images gathered")
    operand_rows = _hier_count("join operand rows gathered")
    got = joined.separation(third, 0.35, metric=getattr(davinci, metric))
    assert _hier_count("join absorbed") == absorbed and len(joined._waiting()) == 2
    layout = kdb.Layout()
    layout.read(path)
    every_image = kdb.Region(layout.top_cell().begin_shapes_rec(layout.layer(*VIA))).count()
    assert 0 < _hier_count("join images gathered") - gathered < every_image
    # and only the operands' rows near the partner
    every_row = sum(len(_rows(layer)) for layer in joined._waiting())  # loop-ok: two
    assert 0 < _hier_count("join operand rows gathered") - operand_rows < every_row
    union = (_region_kl(path, VIA) + _region_kl(path, OTHER).sized(10)).merged()
    metrics = {"euclidean": kdb.Metrics.Euclidian, "square": kdb.Metrics.Square,
               "projection": kdb.Metrics.Projection}[metric]
    want = union.separation_check(_region_kl(path, THIRD), 350, False, metrics)
    assert want.count() >= 6, "the fixture plants violations"
    assert _pairs(got) == _pairs_kl(want)


def test_a_separation_from_an_empty_partner_gathers_nothing(tmp_path):
    path = str(tmp_path / "join.gds")
    _planted_with_partners(path)
    layout = davinci.Layout(path)
    via, other, nothing = (layout.read_layer(*s) for s in (VIA, OTHER, (99, 0)))  # loop-ok: three
    joined = other.join(via)
    gathered = _hier_count("join images gathered")
    assert len(joined.separation(nothing, 0.35, metric=davinci.euclidean)) == 0
    assert _hier_count("join images gathered") == gathered and joined._waiting()


def _sloped_crossing(path):
    """A sloped edge (2/0) whose one end a partner (3/0) comes near, crossed off the grid by a via far from it.

    The 2/0 triangle's edge runs from (0, 0) to (20000, 13001); the
    partner box sits 105 dbu above it near the origin; four far 2/0 boxes
    no partner reaches. One via image
    (1/0, a 100 dbu square) crosses the edge near x 15,000 -- the crossing
    points lie between grid points -- and five more lie far off.
    """
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.dbu = 0.001
    via_layer, other_layer, third_layer = (layout.layer(*s) for s in (VIA, OTHER, THIRD))  # loop-ok: three
    top = layout.create_cell("TOP")
    top.shapes(other_layer).insert(kdb.Polygon([kdb.Point(0, 0), kdb.Point(20000, 13001),
                                                kdb.Point(20000, 0)]))
    for k in range(4):  # loop-ok: fixture -- rows no partner reaches, so the check merges near it alone
        top.shapes(other_layer).insert(kdb.Box(30000 + 1000 * k, -5000, 30500 + 1000 * k, -4500))
    top.shapes(third_layer).insert(kdb.Box(100, 300, 300, 500))
    cell = layout.create_cell("V")
    cell.shapes(via_layer).insert(kdb.Box(0, 0, 100, 100))
    top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(14950, 9700)))
    top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(40000, 0), kdb.Vector(1000, 0),
                                 kdb.Vector(0, 1000), 5, 1))
    layout.write(path)


def test_an_image_crossing_a_reached_sloped_edge_goes_to_the_check(tmp_path, monkeypatch):
    # no via comes near the partner, but one crosses the sloped edge the
    # partner reaches: the check's merge rounds that crossing, so the image
    # goes with the edge -- the pairs are the related join's and KLayout's
    path = str(tmp_path / "sloped.gds")
    _sloped_crossing(path)
    answers = []
    for deferred in (True, False):  # loop-ok: the two forms
        monkeypatch.setattr(_cpphier_join, "_DEFER_RELATE", [deferred])
        layout = davinci.Layout(path)
        via, other, third = (layout.read_layer(*s) for s in (VIA, OTHER, THIRD))  # loop-ok: three
        joined = other.join(via)
        assert isinstance(joined, _cpphier.HierCppLayer), _cpphier.route_counts()["refused"]
        gathered = _hier_count("join images gathered")
        answers.append(_pairs(joined.separation(third, 0.35, metric=davinci.euclidean)))
        if deferred:
            assert _hier_count("join images gathered") - gathered == 1
    import klayout.db as kdb

    # the regions read from a layout held here: a one-polygon region is not
    # copied out of its layout by a merge
    kl = kdb.Layout()
    kl.read(path)
    region = {s: kdb.Region(kl.top_cell().begin_shapes_rec(kl.layer(*s))) for s in (VIA, OTHER, THIRD)}  # loop-ok: three
    want = (region[VIA] + region[OTHER]).merged().separation_check(region[THIRD], 350)
    assert want.count() >= 1
    assert answers[0] == answers[1] == _pairs_kl(want)


FOURTH = (4, 0)


def test_an_operand_row_crossing_a_reached_sloped_edge_goes_to_the_check(tmp_path, monkeypatch):
    # a 4/0 box far from the partner crosses the sloped 2/0 edge the partner
    # reaches, off the grid (the edge's y at x 8,000 is 5,200.4): it goes to
    # the check with that edge, the far 2/0 boxes do not, and the pairs are
    # the related join's and KLayout's. The join is the decks' shape,
    # activ.join(gatpoly).join(cont): the first join's rows are streamed
    # read by read, never built
    import klayout.db as kdb

    path = str(tmp_path / "sloped.gds")
    _sloped_crossing(path)
    kl = kdb.Layout()
    kl.read(path)
    kl.top_cell().shapes(kl.layer(*FOURTH)).insert(kdb.Box(7950, 5150, 8050, 5250))
    kl.write(path)
    answers = []
    for deferred in (True, False):  # loop-ok: the two forms
        monkeypatch.setattr(_cpphier_join, "_DEFER_RELATE", [deferred])
        layout = davinci.Layout(path)
        via, other, third, fourth = (layout.read_layer(*s) for s in (VIA, OTHER, THIRD, FOURTH))  # loop-ok: four
        route_join = other.join(fourth)
        assert isinstance(route_join, cpproute.JoinedRows)
        joined = route_join.join(via)
        assert isinstance(joined, _cpphier_join._DeferredHierJoin) == deferred
        gathered = _hier_count("join operand rows gathered")
        answers.append(_pairs(joined.separation(third, 0.35, metric=davinci.euclidean)))
        if deferred:
            # the triangle the partner reaches, and the 4/0 box crossing it
            assert _hier_count("join operand rows gathered") - gathered == 2
            assert not route_join.rows_built()
    region = {s: kdb.Region(kl.top_cell().begin_shapes_rec(kl.layer(*s)))  # loop-ok: four
              for s in (VIA, OTHER, THIRD, FOURTH)}
    want = (region[VIA] + region[OTHER] + region[FOURTH]).merged().separation_check(region[THIRD], 350)
    assert want.count() >= 1
    assert answers[0] == answers[1] == _pairs_kl(want)


def test_a_route_join_is_related_operand_by_operand(tmp_path):
    # the decks' activ.join(gatpoly).join(cont): the first join is the
    # route's, and the vias are related to each of its operands
    path = str(tmp_path / "join.gds")
    _planted_with_partners(path)
    via, other, third = _open(path)
    flat_pair = other.join(third)
    assert not isinstance(flat_pair, _cpphier.HierCppLayer)
    assert len(_cpphier._join_pieces(flat_pair)) == 2
    got = flat_pair.join(via)
    assert isinstance(got, _cpphier.HierCppLayer)
    kl_via, kl_other, kl_third = (_region_kl(path, s) for s in (VIA, OTHER, THIRD))  # loop-ok: three
    union = (kl_via + kl_other + kl_third).merged()
    assert (_as_region(got) ^ union).is_empty()
    pairs = got.separation(other.sized(-0.05), 0.2, metric=davinci.euclidean)
    want = union.separation_check(kl_other.sized(-50), 200)
    assert _pairs(pairs) == _pairs_kl(want)


def _forget_case(path, case):
    """Run one forget-before-read scenario; the answer's (size, rows)."""
    via, other, third = _open(path)
    if case == "partial":
        p = via - third
        j = p.join(other)
        p.forget()
    elif case == "route join":
        x = other.join(third)
        j = via.join(x)
        x.forget()
    else:  # a leaf of a route join, forgotten before the join that relates it
        s = other.sized(0.01)
        x = s.join(third)
        s.forget()
        j = via.join(x)
    return j.size, _rows(j), _as_region(j)


@pytest.mark.parametrize("case", ["partial", "route join", "leaf"])
def test_forgotten_operands_leave_a_join_answer_whole(tmp_path, case):
    # a deck may forget an operand before the answer's rows are first read;
    # the answer still reads them, as the route's join (which copied them) does
    path = str(tmp_path / "join.gds")
    _planted_with_partners(path)
    got = _forget_case(path, case)
    _cpphier.set_partial_enabled(False)
    want = _forget_case(path, case)
    _cpphier.set_partial_enabled(True)
    assert got[0] == want[0]
    assert got[1] == want[1]
    assert (got[2] ^ want[2]).is_empty()


@pytest.mark.parametrize("order", ["answer forgotten", "answers collected"])
def test_an_operand_forgotten_while_held_goes_with_the_last_answer(tmp_path, order):
    # the decks' idiom: x = a.join(b); x.output(..); a.forget(); b.forget();
    # x.forget(). The operand's forget waits while an answer reads it and is
    # made when the last one goes -- forgotten (a forgotten layer is never
    # collected: the program's cache key keeps it) or collected
    import gc

    path = str(tmp_path / "join.gds")
    _planted_with_partners(path)
    via, other, _third = _open(path)
    grown = other.sized(0.01)
    answers = [via.join(grown), via.join(grown)]
    assert all(isinstance(a, _cpphier.HierCppLayer) for a in answers)  # loop-ok: two
    want = answers[0].size
    assert grown.forget() is None, "held: the answers still read it"
    assert _cpphier._still_valid(grown)
    assert answers[1].size == want, "an answer reads the held operand"
    first = answers.pop(0)
    if order == "answer forgotten":
        first.forget()
    del first
    gc.collect()
    assert _cpphier._still_valid(grown), "one answer still reads it"
    last = answers.pop()
    if order == "answer forgotten":
        last.forget()
    del last
    gc.collect()
    assert not _cpphier._still_valid(grown), "the deferred forget is made"
    assert id(grown) not in _cpphier._JOIN_HOLDS
    assert _cpphier._still_valid(via) and not _cpphier.defer_forget(via)


def test_a_join_chain_holds_no_intermediate_answer(tmp_path):
    # the chain's leaves are remembered weakly; an intermediate answer the
    # deck drops is gone
    import gc
    import weakref

    path = str(tmp_path / "join.gds")
    _planted_with_partners(path)
    _via, other, third = _open(path)
    grown = other.sized(0.01)
    mid = other.join(third)
    gone = weakref.ref(mid)
    chain = mid.join(grown)
    del mid
    gc.collect()
    assert gone() is None
    assert len(_cpphier._join_pieces(chain)) == 3
    grown.forget()
    # a forgotten leaf: the chain is related as the union it made
    assert _cpphier._join_pieces(chain) == [chain]


def test_the_other_audited_operand_is_tried(tmp_path, monkeypatch):
    # when the view of the operand that would stay stored refuses, the other
    # audited operand stays stored instead of the route joining everything
    path = str(tmp_path / "join.gds")
    _planted_with_partners(path)
    via, other, _third = _open(path)
    # a second audited operand: a stored subset of the same read
    subset = via - other.sized(-5.0)
    assert isinstance(subset, _cpphier.HierCppLayer)
    assert _cpphier._audit_for_view(cpproute.CppLayer.adopt(via)) is not None
    real = _cpphier.hier_view
    tried = []

    def first_refuses(layer):
        tried.append(layer)
        return None if len(tried) == 1 else real(layer)

    monkeypatch.setattr(_cpphier, "hier_view", first_refuses)
    got = via.join(subset)
    assert len(tried) == 2 and tried[0] is not tried[1]
    assert isinstance(got, _cpphier.HierCppLayer)
    assert (_as_region(got) ^ _region_kl(path, VIA).merged()).is_empty()


def test_the_switch_gives_the_routes_join(tmp_path):
    path = str(tmp_path / "join.gds")
    _planted_with_partners(path)
    _cpphier.set_partial_enabled(False)
    via, other, _third = _open(path)
    got = via.join(other)
    assert not isinstance(got, _cpphier.HierCppLayer)


def test_touching_is_a_cut_in_the_closed_test(tmp_path):
    # H shares an edge with a 2/0 box, I equals one: outside / inside for a
    # boolean, touching for a join; the grid is the same for every team
    path = str(tmp_path / "join.gds")
    _planted_with_partners(path)
    via, other, _third = _open(path)
    audit = _cpphier._audit_of(via)
    x, y, sizes = cpproute.region_of(other).rings()
    open_bits = audit.impl.relate_images(x, y, sizes, threads=1)
    closed_bits = audit.impl.relate_images(x, y, sizes, threads=1, touching=True)
    assert np.array_equal(closed_bits, audit.impl.relate_images(x, y, sizes, threads=4, touching=True))
    assert np.array_equal(open_bits, audit.impl.relate_images(x, y, sizes, threads=4))
    moved = np.flatnonzero(open_bits != closed_bits)
    # H (outside -> touching) and I (inside -> touching) only
    assert moved.shape[0] == 2
    assert set(open_bits[moved].tolist()) == {1, 2}
    assert set(closed_bits[moved].tolist()) == {4}


@pytest.mark.parametrize("touching", [False, True])
def test_a_keyhole_cut_line_is_no_boundary(tmp_path, touching):
    # a merged region exports a hole as a keyhole: its cut line is drawn
    # twice, once each way, through the region's interior. TOP's own via
    # square lies on one, inside the region: it is inside, not cut
    path = str(tmp_path / "join.gds")
    _planted_with_partners(path)
    via, _other, _third = _open(path)
    audit = _cpphier._audit_of(via)
    ring = [(23000, 2100), (23000, 3000), (24500, 3000), (24500, 1500), (23000, 1500),
            (23000, 2100), (24000, 2100), (24000, 2050), (24200, 2050), (24200, 2150),
            (24000, 2150), (24000, 2100)]
    x = np.array([p[0] for p in ring], dtype=np.int64)  # loop-ok: fixture
    y = np.array([p[1] for p in ring], dtype=np.int64)  # loop-ok: fixture
    bits = audit.impl.relate_images(x, y, np.array([len(ring)], dtype=np.int64), touching=touching)
    boxes = audit.boxes
    top_row = int(np.flatnonzero((boxes[:, 0] == 23500) & (boxes[:, 1] == 2000)
                                 & (boxes[:, 2] == 23690) & (boxes[:, 3] == 2190))[0])
    assert bits[top_row] == 1


def _sloped_holes(path):
    """A metal plate (2/0) with two holes side by side, vias (1/0) placed inside it near them.

    The left hole has a sloped right edge, (250, -170) to (260, 250); the
    right hole's leftmost vertex is (1850, -150), so a keyhole cut from it
    leftward meets that edge at x = 250.48 -- between grid points.
    """
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.dbu = 0.001
    via_layer, metal_layer = layout.layer(*VIA), layout.layer(*OTHER)
    top = layout.create_cell("TOP")
    holes = kdb.Region()
    holes.insert(kdb.Polygon([kdb.Point(-150, -150), kdb.Point(250, -170),
                              kdb.Point(260, 250), kdb.Point(-180, 230)]))
    holes.insert(kdb.Box(1850, -150, 2250, 250))
    for polygon in (kdb.Region(kdb.Box(-2000, -2000, 4000, 2000)) - holes).each():  # loop-ok: fixture
        top.shapes(metal_layer).insert(polygon)
    cell = layout.create_cell("V")
    cell.shapes(via_layer).insert(kdb.Box(0, 0, 100, 100))
    top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(400, 0), kdb.Vector(2000, 0),
                                 kdb.Vector(0, 2000), 2, 1))
    layout.write(path)


@pytest.mark.parametrize("metric", ["euclidean", "projection"])
def test_a_join_part_keeps_a_sloped_hole_edge_whole(tmp_path, monkeypatch, metric):
    # a merged region's ring export lands the right hole's keyhole cut on
    # the left hole's sloped edge ROUNDED to (250, -150): a join part built
    # from that export bent the edge there, and the enclosed pair's partner
    # part started at x 250 where KLayout and the flat route have 251. The
    # part now streams the plate as the read stored it
    import klayout.db as kdb

    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    monkeypatch.setattr(_cpphier, "OTHER_BUDGET", 0)
    path = str(tmp_path / "holes.gds")
    _sloped_holes(path)
    answers = []
    for partial in (True, False):  # loop-ok: the two routes
        _cpphier.set_partial_enabled(partial)
        layout = davinci.Layout(path)
        via, metal = layout.read_layer(*VIA), layout.read_layer(*OTHER)
        joined = metal.join(metal)
        assert isinstance(joined, _cpphier.HierCppLayer) == partial
        answers.append(_pairs(via.enclosed(joined, 0.2, metric=getattr(davinci, metric))))
    _cpphier.set_partial_enabled(True)
    want = _region_kl(path, VIA).enclosed_check(
        _region_kl(path, OTHER), 200, False,
        kdb.Metrics.Euclidian if metric == "euclidean" else kdb.Metrics.Projection)
    assert want.count() >= 1, "the fixture plants a pair on the sloped edge"
    assert answers[0] == answers[1] == _pairs_kl(want)


def test_an_elongated_other_is_refused_before_its_grid_is_made(tmp_path, monkeypatch):
    # square bins over a strip 1 dbu tall and 2^28 wide would number about
    # 600,000 for 4,000 edges: the edge grid refuses past four bins an edge
    # (before allocating any), and the boolean keeps the flat route. (The
    # span stays inside the reader's int32 window: a wider one promotes the
    # run to int64 after the vias were read.)
    import klayout.db as kdb

    from test_cpphier_partial import _polygons, _polygons_kl

    line_spec = (4, 0)
    path = str(tmp_path / "line.gds")
    _planted(path)
    layout = kdb.Layout()
    layout.read(path)
    shapes = layout.top_cell().shapes(layout.layer(*line_spec))
    for k in range(1000):  # loop-ok: fixture
        shapes.insert(kdb.Box(k << 18, 0, (k << 18) + 1, 1))  # the first lies on a via image
    layout.write(path)
    ours = davinci.Layout(path)
    via, line = ours.read_layer(*VIA), ours.read_layer(*line_spec)
    audit = _cpphier._audit_of(via)
    assert audit is not None
    x, y, sizes = cpproute.region_of(line).rings()
    with pytest.raises(ValueError, match="too many bins"):
        audit.impl.relate_images(x, y, sizes)
    monkeypatch.setattr(_cpphier, "OTHER_BUDGET", 0)  # past the disjointness test: relate
    before = _cpphier.route_counts()["refused"].get("partial boolean: other not related", 0)
    got = via & line
    assert _cpphier.route_counts()["refused"]["partial boolean: other not related"] == before + 1
    want = _region_kl(path, VIA) & _region_kl(path, line_spec)
    assert want.count() >= 1
    assert _polygons(got) == _polygons_kl(want)
