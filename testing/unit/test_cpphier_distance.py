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
"""``space`` and ``enclosed`` on the hierarchical context pass, against KLayout.

A planted via hierarchy (1/0, the rule 220 nm for space, 10 nm for the
metal's enclosure) built so that a pair's answer depends on where the
placement sits -- every way the context pass can get it wrong:

* a foreign square at d - 1, d and d + 1 from three placements of one
  cell (three contexts: a pair, no pair, no pair);
* a pair between two placements of one cell, at d - 1 (and d, d + 1);
* placements turned R90 / R180 / R270 and mirrored M0 / M90 with a
  neighbour beside them;
* an array whose members are 210 nm apart (every member pairs with its
  neighbours, by lattice class) and one whose members are far apart but
  one corner member has an intruder;
* a pair between a cell's own square and its child's (the core);
* a pair a third shape SHIELDS in one placement and not in another;
* an octagon (a simple polygon, not a box) near a square, corner to
  corner;
* a tie (a cell placed twice on one spot) and a twin (one square drawn
  by two cells) next to a neighbour;
* squares that abut (a crossing: those rows go flat) beside clean ones.

Each answer is held to KLayout 0.30.9's flat check on the merged layer
(``space_check`` / ``enclosed_check``) pair for pair, and to the flat
route's on the same build; and each is held to have been answered by
the context pass.

THE HOST IS THEIR SUBJECT (the C++ route computes on the host).
"""

import pytest

import davinci
from davinci import _cpphier
from davinci.settings import settings

pytestmark = pytest.mark.host

VIA, METAL = (1, 0), (2, 0)
SPACE, ENCLOSURE = 220, 10


@pytest.fixture(autouse=True)
def _cpp_route(monkeypatch):
    """The C++ route on a CPU run, the router's floors off.

    Yields
    ------
    None
        Nothing; the session's route, device and switches afterwards.
    """
    before = settings.device
    settings.device = "cpu"
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1.0)
    was = _cpphier.set_enabled(True)
    was_distance = _cpphier.set_distance_enabled(True)
    yield
    _cpphier.set_distance_enabled(was_distance)
    _cpphier.set_enabled(was)
    settings.device = before


def _boxes(layout, cell, layer, boxes):
    """Insert boxes on a layer of a cell."""
    import klayout.db as kdb

    for x0, y0, x1, y1 in boxes:  # loop-ok: fixture
        cell.shapes(layout.layer(*layer)).insert(kdb.Box(x0, y0, x1, y1))


def _place(parent, child, trans, lattice=None):
    """Place a cell (an array when ``lattice`` = (cx, ry, n, m))."""
    import klayout.db as kdb

    if lattice is None:
        parent.insert(kdb.CellInstArray(child.cell_index(), trans))
        return
    cx, ry, n, m = lattice
    parent.insert(kdb.CellInstArray(child.cell_index(), trans, kdb.Vector(cx, 0),
                                    kdb.Vector(0, ry), n, m))


def _planted(path, crossing=False, seal=None, kissing=False):
    """Write the planted hierarchy of the module docstring.

    Parameters
    ----------
    path : str
        The GDS file to write.
    crossing : bool, optional
        Add a cell whose square abuts its neighbour placement's (those
        rows go flat) 100 nm from a clean square.
    kissing : bool, optional
        Add holes bounded by squares that meet only at corners: a 3 x 3
        diagonal lattice of 100 nm via squares (they cross and go flat, one
        polygon around four 100 nm holes), and a 3 x 3 diagonal lattice of
        1 um metal squares with a via in a metal pad, 5 nm short, inside
        one of its holes.
    seal : {None, "corner", "ell"}, optional
        On the via layer, as a seal ring draws it: ``"corner"`` a 45-degree
        bar abutting a square (they go flat; one loose polygon whose box
        holds nothing else), 150 nm from a clean square; ``"ell"`` two bars
        abutting in an L along two sides of everything (they go flat; one
        loose polygon whose box holds every via).
    """
    import klayout.db as kdb

    t = kdb.Trans
    layout = kdb.Layout()
    layout.dbu = 0.001
    via = layout.create_cell("V")
    _boxes(layout, via, VIA, [(0, 0, 190, 190)])
    framed = layout.create_cell("VM")  # V in its parent's metal, 9 nm short
    _boxes(layout, framed, METAL, [(-9, -9, 199, 199)])
    _place(framed, via, t(0, 0))
    pair = layout.create_cell("PAIR")  # two own squares 210 apart: the core
    _boxes(layout, pair, VIA, [(0, 0, 190, 190), (400, 0, 590, 190)])
    nest = layout.create_cell("NEST")  # an own square 150 from its child's
    _boxes(layout, nest, VIA, [(340, 0, 530, 190)])
    _place(nest, via, t(0, 0))
    shield = layout.create_cell("SH")  # 200 apart: a bar between hides the pair
    _boxes(layout, shield, VIA, [(0, 0, 190, 190), (390, 0, 580, 190)])
    octagon = layout.create_cell("OCT")
    octagon.shapes(layout.layer(*VIA)).insert(kdb.Polygon([kdb.Point(x, y) for x, y in (
        (300, 0), (700, 0), (1000, 300), (1000, 700), (700, 1000), (300, 1000), (0, 700), (0, 300))]))
    top = layout.create_cell("TOP")
    # one cell, three contexts: a foreign square at d - 1, d, d + 1
    for k, gap in enumerate((SPACE - 1, SPACE, SPACE + 1)):  # loop-ok: fixture
        _place(top, via, t(k * 5000, 0))
        _boxes(layout, top, VIA, [(k * 5000 + 190 + gap, 0, k * 5000 + 380 + gap, 190)])
    # two placements of one cell, at d - 1, d and d + 1
    for k, gap in enumerate((SPACE - 1, SPACE, SPACE + 1)):  # loop-ok: fixture
        _place(top, via, t(k * 5000, 5000))
        _place(top, via, t(k * 5000 + 190 + gap, 5000))
    # turned and mirrored placements, a neighbour 100 nm right of each
    for k, code in enumerate((t.R90, t.R180, t.R270, t.M0, t.M90)):  # loop-ok: fixture
        trans = t(code, 20000 + k * 5000, 0)
        _place(top, pair, trans)
        bb = pair.bbox().transformed(trans)
        _boxes(layout, top, VIA, [(bb.right + 100, bb.bottom, bb.right + 290, bb.bottom + 190)])
    # arrays: members 210 apart; members far apart with one corner intruded
    _place(top, via, t(0, 20000), (400, 400, 4, 3))
    _place(top, via, t(10000, 20000), (1000, 1000, 4, 3))
    _boxes(layout, top, VIA, [(13190 + 120, 22000, 13380 + 120, 22190)])
    _place(top, nest, t(0, 30000))
    _place(top, nest, t(t.M0, 5000, 30000))
    # the shielded pair: a bar between in one placement only
    _place(top, shield, t(0, 40000))
    _place(top, shield, t(5000, 40000))
    _boxes(layout, top, VIA, [(240, 40000, 340, 40190)])
    # an octagon and a square off its chamfer: 177 nm to the chamfer, 206
    # corner to corner
    _place(top, octagon, t(0, 50000))
    _boxes(layout, top, VIA, [(900, 51050, 1090, 51240)])
    # a tie (V twice on one spot) and a twin (TOP draws V's square too), each
    # next to a neighbour 100 nm away
    _place(top, via, t(10000, 50000))
    _place(top, via, t(10000, 50000))
    _place(top, via, t(15000, 50000))
    _boxes(layout, top, VIA, [(15000, 50000, 15190, 50190), (10290, 50000, 10480, 50190),
                              (15290, 50000, 15480, 50190)])
    # metal: TOP's around three vias at the enclosure - 1, = and + 1 (one
    # turned); VM's own metal around V, placed upright and mirrored
    for k, margin in enumerate((ENCLOSURE - 1, ENCLOSURE, ENCLOSURE + 1)):  # loop-ok: fixture
        _place(top, via, t(t.R90 if k % 2 else t.R0, 30000 + k * 5000, 50000))
        x0 = 30000 + k * 5000 - (190 if k % 2 else 0)
        _boxes(layout, top, METAL, [(x0 - margin, 50000 - margin, x0 + 190 + margin, 50190 + margin)])
    _place(top, framed, t(50000, 50000))
    _place(top, framed, t(t.M90, 55000, 50000))
    if crossing:
        abut = layout.create_cell("AB")
        _boxes(layout, abut, VIA, [(0, 0, 190, 190)])
        _place(top, abut, t(0, 60000))
        _place(top, abut, t(190, 60000))
        _boxes(layout, top, VIA, [(480, 60000, 670, 60190)])
    if seal == "corner":
        bar = [(70000, 0), (70300, 0), (75000, 4700), (75000, 5000)]
        top.shapes(layout.layer(*VIA)).insert(kdb.Polygon([kdb.Point(x, y) for x, y in bar]))
        _boxes(layout, top, VIA, [(75000, 4700, 75500, 5200), (75650, 4700, 75840, 4890)])
    if seal == "ell":
        _boxes(layout, top, VIA, [(-3000, -3000, 80000, -2700), (-3000, -2700, -2700, 80000)])
    if kissing:
        diagonal = (kdb.Vector(1, 1), kdb.Vector(1, -1))
        small = layout.create_cell("KV")
        _boxes(layout, small, VIA, [(0, 0, 100, 100)])
        top.insert(kdb.CellInstArray(small.cell_index(), t(90000, 0),
                                     diagonal[0] * 100, diagonal[1] * 100, 3, 3))
        large = layout.create_cell("KM")
        _boxes(layout, large, METAL, [(0, 0, 1000, 1000)])
        top.insert(kdb.CellInstArray(large.cell_index(), t(90000, 10000),
                                     diagonal[0] * 1000, diagonal[1] * 1000, 3, 3))
        # the hole (91000, 10000)-(92000, 11000): a pad in it, a via in the pad
        _boxes(layout, top, METAL, [(91400, 10400, 91600, 10600)])
        _place(top, via, t(91405, 10405))
    layout.write(path)


def _edge(e):
    """A KLayout edge as (x1, y1, x2, y2)."""
    return (e.p1.x, e.p1.y, e.p2.x, e.p2.y)


def _klayout(path, check, whole_edges=False):
    """KLayout 0.30.9's flat answer on the merged layers, as a sorted pair list.

    Parameters
    ----------
    path : str
        The layout.
    check : {"space", "enclosed"}
        The check.
    whole_edges : bool, optional
        ``space`` reporting whole edges.

    Returns
    -------
    list of tuple
        ``(first edge, second edge)``; for ``space`` the two in order.

    Notes
    -----
    Both regions are MERGED first, as ours are: on an unmerged region
    whose shapes overlap, ``space_check`` also pairs the overlapping
    originals' edges.
    """
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.read(path)
    top = layout.top_cell()
    via = kdb.Region(top.begin_shapes_rec(layout.layer(*VIA)))
    via.merge()
    if check == "space":
        got = via.space_check(SPACE, whole_edges)
    else:
        metal = kdb.Region(top.begin_shapes_rec(layout.layer(*METAL)))
        metal.merge()
        got = via.enclosed_check(metal, ENCLOSURE)
    out = [(_edge(p.first), _edge(p.second)) for p in got.each()]  # loop-ok: fixture
    return _normal(out, check == "space")


def _normal(pairs, symmetric):
    """Pairs sorted; a symmetric pair's two edges in order."""
    return sorted(tuple(sorted(p)) if symmetric else tuple(p) for p in pairs)  # loop-ok: fixture


def _ours(answer, symmetric):
    """An edge-pair layer as a sorted pair list (as :func:`_normal`)."""
    a = answer.edge_pair_array
    columns = (a.a_x1, a.a_y1, a.a_x2, a.a_y2, a.b_x1, a.b_y1, a.b_x2, a.b_y2)
    cols = [c.tolist() for c in columns]  # loop-ok: eight
    rows = list(zip(*cols))
    return _normal([(r[:4], r[4:]) for r in rows], symmetric)  # loop-ok: fixture


def _run(path, check, derived=False):
    """Our ``space`` / ``enclosed`` on the deck's form (``via - seal``).

    Parameters
    ----------
    derived : bool, optional
        ``enclosed`` against a derived layer (the metal joined with an
        empty read: no stored rows of its own), as the decks' Cnt.c.

    Returns
    -------
    Layer
        The edge-pair answer.
    """
    layout = davinci.Layout(path)
    via = layout.read_layer(*VIA) - layout.read_layer(39, 0)
    if check == "space":
        return via.space(SPACE / 1000, metric=davinci.euclidean)
    metal = layout.read_layer(*METAL)
    if derived:
        metal = metal.join(layout.read_layer(3, 0))
    return via.enclosed(metal, ENCLOSURE / 1000, metric=davinci.euclidean)


@pytest.mark.parametrize("crossing", [False, True])
@pytest.mark.parametrize("check", ["space", "enclosed"])
def test_the_pass_answers_klayouts_pairs(tmp_path, check, crossing):
    path = str(tmp_path / "vias.gds")
    _planted(path, crossing=crossing)
    before = _cpphier.route_counts()["hier"].get(check, 0)
    got = _ours(_run(path, check), check == "space")
    assert _cpphier.route_counts()["hier"].get(check, 0) == before + 1, \
        _cpphier.route_counts()["refused"]
    want = _klayout(path, check)
    assert want, "the fixture plants violations"
    assert got == want


@pytest.mark.parametrize("seal, taken", [("corner", True), ("ell", False)])
def test_a_seal_rings_polygons(tmp_path, monkeypatch, seal, taken):
    """A diagonal corner bar is taken; an L whose box is the chip keeps the flat route.

    The budget is cut to the fixture's scale: the L's box meets all of its
    ~60 images, the corner bar's one.
    """
    monkeypatch.setattr(_cpphier, "TOUCH_BUDGET", 10)
    path = str(tmp_path / "vias.gds")
    _planted(path, seal=seal)
    before = _cpphier.route_counts()["hier"].get("space", 0)
    got = _ours(_run(path, "space"), True)
    assert (_cpphier.route_counts()["hier"].get("space", 0) == before + 1) == taken
    assert got == _klayout(path, "space")


def test_enclosed_leaves_the_flat_part_to_itself(tmp_path, monkeypatch):
    """The L that space refuses: enclosed answers the clean rows on the pass and the L flat."""
    import klayout.db as kdb

    monkeypatch.setattr(_cpphier, "TOUCH_BUDGET", 10)
    path = str(tmp_path / "vias.gds")
    _planted(path, seal="ell")
    # metal over the L's corner too, 5 nm short on one side: the flat part's own pairs
    layout = kdb.Layout()
    layout.read(path)
    layout.top_cell().shapes(layout.layer(*METAL)).insert(kdb.Box(-3005, -3010, 1000, -2690))
    layout.write(path)
    before = _cpphier.route_counts()["hier"].get("enclosed", 0)
    got = _ours(_run(path, "enclosed"), False)
    assert _cpphier.route_counts()["hier"].get("enclosed", 0) == before + 1
    want = _klayout(path, "enclosed")
    assert any(p[0][1] < 0 for p in want), "the L has pairs of its own"
    assert got == want


def test_enclosed_by_a_derived_layer(tmp_path):
    """No stored rows to read: the derived layer's flat region is foreign to every via."""
    path = str(tmp_path / "vias.gds")
    _planted(path, crossing=True)
    before = _cpphier.route_counts()["hier"].get("enclosed", 0)
    got = _ours(_run(path, "enclosed", derived=True), False)
    assert _cpphier.route_counts()["hier"].get("enclosed", 0) == before + 1
    assert got == _klayout(path, "enclosed")


@pytest.mark.parametrize("check, derived", [("space", False), ("enclosed", False), ("enclosed", True)])
def test_a_hole_bounded_by_kissing_corners(tmp_path, check, derived):
    """A hole whose corners are squares meeting at a point stays a hole.

    ``space``: the via lattice is the flat part, handed to the pass as rows
    of the top cell -- the pairs across each 100 nm hole are KLayout's.
    ``enclosed`` against the derived metal: the pad in the lattice's hole
    stays a polygon of its own, so the via's 5 nm pairs are KLayout's.
    """
    path = str(tmp_path / "vias.gds")
    _planted(path, kissing=True)
    before = _cpphier.route_counts()["hier"].get(check, 0)
    got = _ours(_run(path, check, derived=derived), check == "space")
    assert _cpphier.route_counts()["hier"].get(check, 0) == before + 1, \
        _cpphier.route_counts()["refused"]
    want = _klayout(path, check)
    assert any(min(p[0][0], p[0][2]) >= 90000 for p in want), "the fixture plants pairs there"
    assert got == want


def test_a_large_derived_layer_keeps_the_flat_route(tmp_path, monkeypatch):
    monkeypatch.setattr(_cpphier, "OTHER_BUDGET", 1)
    path = str(tmp_path / "vias.gds")
    _planted(path, crossing=True)
    before = _cpphier.route_counts()["refused"].get("enclosed: derived other too large", 0)
    got = _ours(_run(path, "enclosed", derived=True), False)
    assert _cpphier.route_counts()["refused"].get("enclosed: derived other too large", 0) == before + 1
    assert got == _klayout(path, "enclosed")


@pytest.mark.parametrize("check", ["space", "enclosed"])
def test_the_read_itself_takes_the_pass(tmp_path, check):
    """``via.enclosed(metal)`` on the read as read (the decks' Vn.c), not a subset."""
    path = str(tmp_path / "vias.gds")
    _planted(path, crossing=True)
    layout = davinci.Layout(path)
    via = layout.read_layer(*VIA)
    before = _cpphier.route_counts()["hier"].get(check, 0)
    if check == "space":
        got = via.space(SPACE / 1000, metric=davinci.euclidean)
    else:
        got = via.enclosed(layout.read_layer(*METAL), ENCLOSURE / 1000, metric=davinci.euclidean)
    assert _cpphier.route_counts()["hier"].get(check, 0) == before + 1
    assert _ours(got, check == "space") == _klayout(path, check)


@pytest.mark.parametrize("check", ["space", "enclosed"])
def test_the_pass_answers_the_flat_routes_pairs(tmp_path, check):
    path = str(tmp_path / "vias.gds")
    _planted(path, crossing=True)
    hier = _ours(_run(path, check), check == "space")
    _cpphier.set_distance_enabled(False)
    flat = _ours(_run(path, check), check == "space")
    assert hier == flat


@pytest.mark.parametrize("crossing", [False, True])
def test_the_device_lane_answers_the_pass_problems(tmp_path, crossing):
    """A GPU run sends the pass's problems to the device lane; the pairs stay.

    With the threshold at one edge every problem of the pass that the lane
    takes goes there (on any OpenCL device, a CPU one included); the answer
    must still be KLayout's and the CPU pass's, and the lane must have
    answered some problem wherever the machine has a device.
    """
    from davinci import _cppgpu, _kernel

    path = str(tmp_path / "vias.gds")
    _planted(path, crossing=crossing)
    on_cpu = _ours(_run(path, "space"), True)
    ready, _reason = _kernel.lane_configure(allow_cpu_device=True)
    before_device, before_calls = settings.device, _kernel.lane_counters()["calls"]
    threshold, switch = settings.gpu_distance_min_edges, settings.gpu
    # the GPU path, named: a CPU session runs with the gpu switch "off"
    settings.device, settings.gpu_distance_min_edges, settings.gpu = "gpu", 1, "on"
    try:
        on_lane = _ours(_run(path, "space"), True)
    finally:
        settings.device, settings.gpu_distance_min_edges, settings.gpu = before_device, threshold, switch
    assert on_lane == on_cpu == _klayout(path, "space")
    assert (_kernel.lane_counters()["calls"] > before_calls) == (ready and _cppgpu.lane_ready())


def _blobs_placed_twice(path, seed, rotation, mirror):
    """Write merged rectilinear blobs in one cell, placed twice in TOP, both turned as asked.

    The blobs (bars of random length, merged: notches, U shapes, combs)
    make markers between two edges of one polygon, the ones whose shield
    verdict depends on which part leads. The two placements are far apart
    and share one orientation: the shapes the pass keeps in the cell form
    problems with one order frame, the placements' (the pass lifts most of
    the blobs into TOP, whose problem is in the layout's own frame).

    Parameters
    ----------
    path : str
        The GDS file to write.
    seed : int
        The scene's seed.
    rotation : int
        Quarter turns (``kdb.Trans`` rotation code 0-3).
    mirror : bool
        Mirrored about the x axis before the turn.
    """
    import random

    import klayout.db as kdb

    rng = random.Random(seed)
    layout = kdb.Layout()
    layout.dbu = 0.001
    cell, top = layout.create_cell("C"), layout.create_cell("TOP")
    blobs = kdb.Region()
    for _ in range(400):  # loop-ok: fixture
        x, y = rng.randrange(20000), rng.randrange(20000)
        if rng.random() < 0.5:
            blobs.insert(kdb.Box(x, y, x + rng.randrange(80, 300), y + rng.randrange(600, 2500)))
        else:
            blobs.insert(kdb.Box(x, y, x + rng.randrange(600, 2500), y + rng.randrange(80, 300)))
    blobs.merge()
    cell.shapes(layout.layer(*VIA)).insert(blobs)
    for x in (100000, 200000):  # loop-ok: two
        _place(top, cell, kdb.Trans(rotation, mirror, x, 50000))
    layout.write(path)


def _lane_problems(path):
    """``space`` on the pass, on a CPU run and on a GPU run from one edge.

    Returns
    -------
    tuple
        ``(CPU pairs, GPU-run pairs, problems the device lane answered)``.
    """
    from davinci import _kernel

    before = _cpphier.route_counts()["hier"].get("space", 0)
    on_cpu = _ours(_run(path, "space"), True)
    calls = _kernel.lane_counters()["calls"]
    before_device, threshold, switch = settings.device, settings.gpu_distance_min_edges, settings.gpu
    # the GPU path, named: a CPU session runs with the gpu switch "off"
    settings.device, settings.gpu_distance_min_edges, settings.gpu = "gpu", 1, "on"
    try:
        on_lane = _ours(_run(path, "space"), True)
    finally:
        settings.device, settings.gpu_distance_min_edges, settings.gpu = before_device, threshold, switch
    assert _cpphier.route_counts()["hier"].get("space", 0) == before + 2
    return on_cpu, on_lane, _kernel.lane_counters()["calls"] - calls


@pytest.mark.parametrize("rotation,mirror", [(1, False), (2, False), (1, True)], ids=["R90", "R180", "M45"])
def test_a_turned_cell_keeps_its_problems_on_the_host(tmp_path, rotation, mirror):
    """The device lane takes a pass problem only in the layout's own frame.

    The lane settles a one-polygon marker's leading part in the layout's
    frame; the CPU pass settles it in the frame of the cell's placements.
    A cell placed in one orientation that is turned or mirrored gives its
    problems one frame that is not the layout's: they stay on the host.
    The same scene placed R0 sends those problems to the lane too, so the
    turned scene's lane answers fewer problems (wherever the machine has an
    OpenCL device), and both answers are the CPU pass's.
    """
    from davinci import _cppgpu, _kernel

    ready, _reason = _kernel.lane_configure(allow_cpu_device=True)
    answered = []
    for name, (turn, mirrored) in (("r0", (0, False)), ("turned", (rotation, mirror))):  # loop-ok: two
        path = str(tmp_path / f"{name}.gds")
        _blobs_placed_twice(path, 7, turn, mirrored)
        on_cpu, on_lane, calls = _lane_problems(path)
        assert len(on_cpu) > 0 and on_lane == on_cpu
        answered.append(calls)
    if ready and _cppgpu.lane_ready():
        assert answered[1] < answered[0], answered
    else:
        assert answered == [0, 0]


def test_the_band_is_needed(tmp_path):
    """The failure proof: without the contexts, the foreign pairs are missed."""
    from davinci import _kernel

    path = str(tmp_path / "vias.gds")
    _planted(path)
    layout = davinci.Layout(path)
    view = _cpphier.hier_view(_cpphier.CppLayer.adopt(layout.read_layer(*VIA)))
    hier, rows = view._hier_subject_rows()
    empty = {k: v[:0] for k, v in rows.items()}
    answers = []
    for band in (True, False):  # loop-ok: two
        hp = _kernel.HierTwoLayer(hier, rows, empty, SPACE + 1, use_band=band, partners=True)
        answers.append(len(hp.space(float(SPACE))[0]))
    assert answers[0] == len(_klayout(path, "space")) and answers[1] < answers[0]


def _comb(path, members):
    """Write two arrays of squares beside a comb, one array mirrored.

    The comb's bottom edge runs straight 100 nm above the first array (every
    member pairs with it); its left end is a 45-degree chamfer and its
    right end climbs at a 3:10 slope past the last members (sloped
    partners, kept whole). The second array, mirrored (M0), sits 110 nm
    below the first, with a bar 200 nm below it. Members that see the same
    local geometry share one context; the comb's other 2,000 edges are
    beyond every window.
    """
    import klayout.db as kdb

    t = kdb.Trans
    layout = kdb.Layout()
    layout.dbu = 0.001
    via = layout.create_cell("V")
    _boxes(layout, via, VIA, [(0, 0, 190, 190)])
    top = layout.create_cell("TOP")
    _place(top, via, t(0, 0), (400, 400, members, 1))
    _place(top, via, t(t.M0, 0, -110), (400, 400, members, 1))
    span = members * 400
    pts = [(-200, 390), (-100, 290), (span - 1000, 290), (span, 590), (span, 1290)]
    teeth = 500
    step = (span + 200) // teeth
    for k in range(teeth, 0, -1):  # loop-ok: fixture
        x = -200 + k * step
        pts += [(x, 1290), (x, 3290), (x - step // 2, 3290), (x - step // 2, 1290)]
    pts += [(-200, 1290)]
    top.shapes(layout.layer(*VIA)).insert(kdb.Polygon([kdb.Point(x, y) for x, y in pts]))
    _boxes(layout, top, VIA, [(-500, -700, span + 500, -500)])
    layout.write(path)


def test_a_near_partner_is_held_as_its_edges_in_reach(tmp_path):
    """A many-vertex partner beside an array: its local edges, one context per view.

    Held whole, the comb made one context per member that faces it; held as
    its edges in reach (the straight ones cut to the cell's clip box), the
    members that see one straight edge share a context and only the
    members at the sloped end differ. The pairs are KLayout's and the flat
    route's.
    """
    from davinci import _kernel

    members = 200
    path = str(tmp_path / "comb.gds")
    _comb(path, members)
    layout = davinci.Layout(path)
    view = _cpphier.hier_view(_cpphier.CppLayer.adopt(layout.read_layer(*VIA)))
    hier, rows = view._hier_subject_rows(SPACE + 1)
    empty = {k: v[:0] for k, v in rows.items()}
    hp = _kernel.HierTwoLayer(hier, rows, empty, SPACE + 1, partners=True)
    assert hp.exact
    contexts = hp.stats()["contexts"]
    assert contexts <= 16, contexts  # 2 * 200 members facing the comb or each other
    want = _klayout(path, "space")
    assert len(want) > 3 * members, "every member pairs with the comb and its neighbours"
    before = _cpphier.route_counts()["hier"].get("space", 0)
    got = _ours(_run(path, "space"), True)
    assert _cpphier.route_counts()["hier"].get("space", 0) == before + 1, \
        _cpphier.route_counts()["refused"]
    assert got == want
    _cpphier.set_distance_enabled(False)
    assert _ours(_run(path, "space"), True) == want


def test_whole_edges_keep_a_partners_edges_whole(tmp_path):
    """``whole_edges`` reads whole edges: the pass keeps its partners' edges uncut."""
    from davinci import _kernel

    path = str(tmp_path / "comb.gds")
    _comb(path, 40)
    layout = davinci.Layout(path)
    via = layout.read_layer(*VIA) - layout.read_layer(39, 0)
    before = _cpphier.route_counts()["hier"].get("space", 0)
    got = _ours(via.space(SPACE / 1000, metric=davinci.euclidean, whole_edges=True), True)
    assert _cpphier.route_counts()["hier"].get("space", 0) == before + 1, \
        _cpphier.route_counts()["refused"]
    assert got == _klayout(path, "space", whole_edges=True)
    # a pass that cuts refuses such a check rather than answer it wrong
    view = _cpphier.hier_view(_cpphier.CppLayer.adopt(davinci.Layout(path).read_layer(*VIA)))
    hier, rows = view._hier_subject_rows(SPACE + 1)
    empty = {k: v[:0] for k, v in rows.items()}
    hp = _kernel.HierTwoLayer(hier, rows, empty, SPACE + 1, partners=True)
    with pytest.raises(ValueError):
        hp.space(float(SPACE), whole_edges=True)


def test_a_square_metric_keeps_the_flat_route(tmp_path):
    path = str(tmp_path / "vias.gds")
    _planted(path)
    layout = davinci.Layout(path)
    via = layout.read_layer(*VIA) - layout.read_layer(39, 0)
    before = _cpphier.route_counts()["refused"].get("space: options", 0)
    via.space(SPACE / 1000, metric=davinci.square)
    assert _cpphier.route_counts()["refused"].get("space: options", 0) == before + 1


def _sloped_metal(path, kind):
    """Write via arrays inside metal whose SLOPED edges lie within 200 nm of them.

    ``holes``: one metal polygon of 16 x 16 um with 36 holes, a third of
    them quadrilaterals with odd slopes, a 100 nm via in every hole and one
    beside every hole (both arrays of the same cells), so the metal is one
    row of 192 vertices -- the run-tree path -- whose sloped hole edges come
    within reach of the vias beside them, at heights where a split of the
    polygon would cut them. ``bars``: long 1.2 um thin parallelograms at
    slopes 3:7, 5:11 and 1:13 (four vertices -- the small-row path), vias
    170 to 290 nm inside them along both sloped edges, which every via's
    clip box cuts off the dbu grid.
    """
    import klayout.db as kdb

    t = kdb.Trans
    layout = kdb.Layout()
    layout.dbu = 0.001
    via = layout.create_cell("V")
    _boxes(layout, via, VIA, [(0, 0, 100, 100)])
    top = layout.create_cell("TOP")
    metal = layout.layer(*METAL)

    def poly(pts):
        return kdb.Polygon([kdb.Point(x, y) for x, y in pts])  # loop-ok: fixture

    if kind == "holes":
        holes = kdb.Region()
        for i in range(6):  # loop-ok: fixture
            for j in range(6):  # loop-ok: fixture
                x, y = i * 2000, j * 2000
                if (i + j) % 3 == 0:
                    holes.insert(poly([(x - 150, y - 150), (x + 250, y - 170), (x + 260, y + 250), (x - 180, y + 230)]))
                else:
                    holes.insert(kdb.Box(x - 150, y - 150, x + 250 + i, y + 250 + j))
        for p in (kdb.Region(kdb.Box(-2000, -2000, 14000, 14000)) - holes).each():  # loop-ok: one polygon
            top.shapes(metal).insert(p)
        _place(top, via, t(0, 0), (2000, 2000, 6, 6))
        beside = layout.create_cell("U")
        _boxes(layout, beside, VIA, [(0, 0, 100, 100)])
        _place(top, beside, t(400, 0), (2000, 2000, 6, 6))
    else:
        y0 = 0
        for dx, dy in ((7, 3), (11, 5), (13, 1)):  # loop-ok: fixture
            run = 30000
            rise = run * dy // dx
            top.shapes(metal).insert(poly([(0, y0), (run, y0 + rise), (run, y0 + rise + 1200), (0, y0 + 1200)]))
            for k in range(20):  # loop-ok: fixture
                x = 400 + k * 1317
                _place(top, via, t(x, int(y0 + x * dy / dx + 170 + (k % 4) * 20)))
                x += 600
                _place(top, via, t(x, int(y0 + 1200 + x * dy / dx - 290 - (k % 3) * 15)))
            y0 += rise + 5000
    layout.write(path)


def _klayout_enclosed(path, distance, shielded):
    """KLayout 0.30.9's merged ``enclosed_check`` (euclidean) as a sorted pair list."""
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.read(path)
    top = layout.top_cell()
    via = kdb.Region(top.begin_shapes_rec(layout.layer(*VIA)))
    metal = kdb.Region(top.begin_shapes_rec(layout.layer(*METAL)))
    via.merge()
    metal.merge()
    got = via.enclosed_check(metal, distance, False, kdb.Metrics.Euclidian, None, None, None, shielded)
    return _normal([(_edge(p.first), _edge(p.second)) for p in got.each()], False)  # loop-ok: fixture


@pytest.mark.parametrize("shielded", [True, False])
@pytest.mark.parametrize("kind", ["holes", "bars"])
def test_a_sloped_partner_edge_enters_whole(tmp_path, kind, shielded):
    """The pass never cuts a sloped metal edge inside the reach: each pair is the flat route's.

    A cut at an off-grid point, rounded, puts a vertex up to half a dbu off
    the edge's line: the pair across it came back as two pairs, each with
    one piece of the edge (53 pairs where KLayout and the flat route have
    48, on ``holes``).
    """
    path = str(tmp_path / f"{kind}.gds")
    _sloped_metal(path, kind)

    def ours():
        layout = davinci.Layout(path)
        got = layout.read_layer(*VIA).enclosed(layout.read_layer(*METAL), 0.2, metric=davinci.euclidean,
                                               shielded=shielded)
        return _ours(got, False)

    before = _cpphier.route_counts()["hier"].get("enclosed", 0)
    got = ours()
    assert _cpphier.route_counts()["hier"].get("enclosed", 0) == before + 1, \
        _cpphier.route_counts()["refused"]
    want = _klayout_enclosed(path, 200, shielded)
    assert any(p[1][0] != p[1][2] and p[1][1] != p[1][3] for p in want), "sloped partners pair"
    assert got == want
    _cpphier.set_distance_enabled(False)
    assert ours() == want


def _parents(path):
    """Write small via arrays inside a parent cell placed many ways.

    P holds a 3 x 2 array of V (members 210 nm apart: every member pairs
    with its neighbours) inside its own metal, 9 nm short on the outer
    edges. TOP places P three times in each of the eight orientations, far
    apart (nothing outside reaches them: their arrays share one keying per
    orientation), and as a 2 x 2 array; and places it where something
    outside does reach: a foreign square 219 nm from a member, a tie (P
    twice on one spot), a twin (TOP's own square on a member) and a TOP
    metal box over one corner member, 3 nm short.
    """
    import klayout.db as kdb

    t = kdb.Trans
    layout = kdb.Layout()
    layout.dbu = 0.001
    via = layout.create_cell("V")
    _boxes(layout, via, VIA, [(0, 0, 190, 190)])
    parent = layout.create_cell("P")
    _place(parent, via, t(0, 0), (400, 400, 3, 2))
    _boxes(layout, parent, METAL, [(-9, -9, 999, 599)])
    top = layout.create_cell("TOP")
    for k in range(8):  # loop-ok: fixture
        for j in range(3):  # loop-ok: fixture
            _place(top, parent, t(k % 4, k >= 4, 5000 * k, 5000 * j))
    _place(top, parent, t(0, 30000), (5000, 5000, 2, 2))
    _place(top, parent, t(50000, 0))                       # a foreign square beside
    _boxes(layout, top, VIA, [(50000 + 990 + 219, 0, 50000 + 1180 + 219, 190)])
    _place(top, parent, t(t.R90, 55000, 0))                # a tie
    _place(top, parent, t(t.R90, 55000, 0))
    _place(top, parent, t(60000, 0))                       # a twin of member (1, 0)
    _boxes(layout, top, VIA, [(60400, 0, 60590, 190)])
    _place(top, parent, t(t.M0, 65000, 5000))              # TOP metal over a corner
    _boxes(layout, top, METAL, [(64997, 4403, 65300, 5100)])
    layout.write(path)


@pytest.mark.parametrize("check", ["space", "enclosed"])
def test_arrays_in_untouched_parents_share_one_keying(tmp_path, monkeypatch, check):
    """The instance pass: an array keyed once per placement and parent orientation.

    Its answer is KLayout's and the one every occurrence keyed on its own
    gives; the arrays something outside reaches are keyed one by one.
    """
    from davinci import _kernel

    path = str(tmp_path / "parents.gds")
    _parents(path)
    want = _klayout(path, check)
    assert want, "the fixture plants violations"
    answers = []
    for share in (True, False):  # loop-ok: two
        monkeypatch.setattr(_cpphier, "_SHARE_LATTICES", [share])
        before = _cpphier.route_counts()["hier"].get(check, 0)
        answers.append(_ours(_run(path, check), check == "space"))
        assert _cpphier.route_counts()["hier"].get(check, 0) == before + 1, \
            _cpphier.route_counts()["refused"]
    assert answers[0] == want
    assert answers[1] == want
    layout = davinci.Layout(path)
    view = _cpphier.hier_view(_cpphier.CppLayer.adopt(layout.read_layer(*VIA)))
    hier, rows = view._hier_subject_rows(SPACE + 1)
    empty = {k: v[:0] for k, v in rows.items()}
    stats = [_kernel.HierTwoLayer(hier, rows, empty, SPACE + 1, partners=True,
                                  share_lattices=share).stats() for share in (True, False)]  # loop-ok: two
    # the space form reads no metal, and the tie's repeated placement record
    # is dropped before the pass (one occurrence): 24 + 4 + 1 + 1 untouched
    # parents in 8 orientations, so 8 keyings serve 30 arrays; the two
    # reached ones (the foreign square, the twin) keep their own
    assert stats[1]["lattice_shared"] == 0 and stats[1]["lattices"] == stats[0]["lattices"] == 32
    assert stats[0]["lattice_shared"] == 22, stats[0]
    assert stats[0]["lattice_keyed"] < stats[1]["lattice_keyed"]
    assert stats[0]["contexts"] == stats[1]["contexts"]


@pytest.fixture(scope="session", autouse=True)
def no_rejected_device_answers():
    """A real fixture disagreement must remain visible even after CPU recovery."""
    yield
    from davinci import _kernel
    assert _kernel.lane_counters()["rejected_answers"] == 0
