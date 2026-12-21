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
"""The core's placement tree and native flatten equal release 1.2.0's flatten.

``davinci.placement`` moved the cell-graph half of a flatten and the ring
expansion into the core (``src/core/hierarchy/placement_tree.cpp``). Release
1.2.0's Python path -- its ``layer.flatten_plan_reference``,
``flatplan._flatten_carries_reference``, ``Layer._flatten_compose`` followed
by ``orient_negative`` -- is the oracle here: every plan entry, every count
and every flattened vertex must be IDENTICAL, in the same order. Its
answers were computed once, on that path itself, and are frozen in
``data/frozen/test_placement_tree.json`` (see ``_frozen``).

THE FIXTURE IS BUILT TO MAKE A WRONG WALK VISIBLE. Every orientation (the
four quarter turns, mirrored and not), a magnification of 2 and of 0.5,
rotations of 30 and 45 degrees (the float path and its single rounding),
lattices at the top and inside a rotated cell (site order), a cell reached
at two different depths (longest-path levels decide the output order), a
cell placed 20 times at one level (the tie order the 1.2.0 path kept
stable), rings drawn both clockwise and counter-clockwise (the winding
settled in the pass), and a two-top file opened at one top so a dead
parent's placements must be pruned.
"""

import gc
import math
import struct
import threading

import numpy as np
import pytest

import _gdsgen as G
import _oasisgen as oas
import davinci
from davinci._core import linear_entries
from davinci.placement import host_plan, layout_tree, native_flatten
from davinci.settings import settings
from _frozen import Frozen

# THE TREE IS THE SUBJECT, and it is host memory: these tests read its
# answers as numpy and hold them against the 1.2.0 oracle's frozen answers,
# so a device trace judges them by design rather than as a dropped device.
pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def _a_cpu_run():
    """Every test on a CPU run, the session's device afterwards.

    Yields
    ------
    None
        Nothing.

    Notes
    -----
    PINNED, NOT SKIPPED: the tree's own answers (levels, carries, the
    expand buffers, the deep boxes) are host arrays, and on a GPU session
    the oracle's plan would sit on the card beside them -- the comparison
    would be of devices, not of answers.
    """
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


CCW_RECT = [(0, 0), (2000, 0), (2000, 1000), (0, 1000)]
CW_TRI = [(0, 0), (0, 4000), (3000, 0)]
ODD = [(10, 10), (1710, 30), (1690, 1250), (330, 1990), (-70, 870)]


def _leaf():
    """The leaf: rings on 1/0 in both windings, one on 2/0."""
    return G.structure("LEAF", G.boundary(1, 0, CCW_RECT)
                       + G.boundary(1, 0, CW_TRI)
                       + G.boundary(2, 0, ODD))


def _tree_gds():
    """The main fixture: every transform kind, lattices, ties, two depths."""
    mid = G.structure("MID", (
        G.sref("LEAF", 0, 0)
        + G.sref("LEAF", 5000, 0, angle=90.0)
        + G.sref("LEAF", 0, 7000, reflect=True)
        + G.sref("LEAF", 9000, 9000, reflect=True, angle=180.0)
        + G.sref("LEAF", -4000, 2000, reflect=True, angle=270.0)
        + G.aref("LEAF", 20000, 0, 3, 2, 3000, 4000, angle=270.0)
        + G.boundary(1, 0, [(0, 0), (100, 0), (100, 100), (0, 100)])))
    odd = G.structure("ODD", (
        G.sref("LEAF", 0, 0, mag=2.0)
        + G.sref("LEAF", 100, 0, angle=30.0)
        + G.sref("LEAF", 333, 777, reflect=True, mag=0.5, angle=45.0)
        + G.sref("MID", 50000, 0, angle=30.0)))
    ties = b"".join(G.sref("LEAF", 1000 * k, -9000) for k in range(20))
    top = G.structure("TOP", (
        G.sref("MID", 0, 0)
        + G.sref("MID", 100000, 0, reflect=True)
        + G.sref("MID", 0, 100000, angle=90.0)
        + G.aref("MID", 200000, 0, 2, 2, 60000, 60000, reflect=True)
        + G.sref("LEAF", -50000, -50000, angle=180.0)
        + G.sref("ODD", 400000, 0, angle=45.0)
        + ties
        + G.boundary(1, 0, [(0, 0), (0, 500), (500, 500), (500, 0)])))
    return G.library(_leaf() + mid + odd + top)


def _two_top_gds():
    """Two tops sharing MID; the run is opened at ALPHA, BETA is dead."""
    mid = G.structure("MID", G.sref("LEAF", 0, 0)
                      + G.sref("LEAF", 3000, 0, angle=90.0))
    alpha = G.structure("ALPHA", G.sref("MID", 0, 0)
                        + G.sref("LEAF", -9000, 0, reflect=True))
    beta = G.structure("BETA", G.sref("ALPHA", 0, 0)
                       + G.sref("MID", 7, 7, angle=180.0))
    return G.library(_leaf() + mid + alpha + beta)


def _big_gds():
    """A cell of 6,000 rings -- more than one slice of a unit of parallel
    work (4,096 rings), and with three occurrences more than one unit's
    65,536 vertices -- so the expansion splits it: the windowed walk must keep
    the occurrences' order across the slices."""
    rings = b"".join(G.boundary(1, 0, [(300 * i, 300 * j), (300 * i + 100, 300 * j),
                                       (300 * i + 100, 300 * j + 100),
                                       (300 * i, 300 * j + 100)])
                     for i in range(100) for j in range(60))
    # Through HOLD, placed three times, so the one placement HOLD > BIG
    # stands for three occurrences; and a 3 x 1 lattice of BIG beside it.
    hold = G.structure("HOLD", G.sref("BIG", 0, 0))
    top = G.structure("BIGTOP", G.sref("HOLD", 0, 0)
                      + G.sref("HOLD", 40000, 0, reflect=True)
                      + G.sref("HOLD", 0, 40000, angle=90.0)
                      + G.aref("BIG", 100000, 0, 3, 1, 40000, 40000))
    return G.library(G.structure("BIG", rings) + hold + top)


@pytest.fixture(name="opened")
def fixture_opened(tmp_path):
    """Open one of the fixtures, written to the test's directory."""
    def opened(name, **kw):
        path = tmp_path / f"{name}.gds"
        path.write_bytes({"tree": _tree_gds, "two_top": _two_top_gds,
                          "big": _big_gds}[name]())
        return davinci.Layout(str(path), **kw)
    return opened


CASES = [("tree", {}, (1, 0)), ("tree", {}, (2, 0)),
         ("two_top", {"top_cell": "ALPHA"}, (1, 0)),
         ("two_top", {"top_cell": "ALPHA"}, (2, 0)),
         ("big", {}, (1, 0))]


FROZEN = Frozen(__file__)


def _form(value, arrays_as_tensors=False):
    """A plan value, column or box as data: kind, dtype and values (dicts by key).

    The frozen answers were recorded from the 1.2.0 path, whose columns
    were tensors. With ``arrays_as_tensors`` a numpy array takes the form
    the same column had as a tensor (see :func:`_tensor_form`): the host
    plan's columns are the old plan's.
    """
    if isinstance(value, dict):
        return {str(k): _form(v, arrays_as_tensors)
                for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, np.ndarray):
        if arrays_as_tensors:
            return _tensor_form(value)
        return {"array": str(value.dtype), "values": value.tolist()}
    if type(value).__name__ == "PlacementTree":
        # an object, not data: the test holds it to the layout's own tree
        return {"object": "PlacementTree"}
    return value


def _tensor_form(column):
    """A host column in the form :func:`_form` gave the same column as a tensor.

    The frozen answers were recorded from release 1.2.0's tensor columns,
    stored as ``{"tensor": dtype, "values": [...]}``. The walk's host answer
    (``host=True``) is that answer column for column, dtype for dtype (the
    numpy and 1.2.0 tensor spellings of an integer or bool dtype print
    alike), so the frozen form of a flatten or a carries pass is matched by
    the host column itself.
    """
    column = np.asarray(column)
    return {"tensor": str(column.dtype), "values": column.tolist()}


@pytest.mark.parametrize("name,kw,layer", CASES)
def test_plan_equals_the_1_2_0_plan(request, opened, name, kw, layer):
    """Every key of the plan, value for value, with the counts.

    Release 1.2.0's plan (its ``flatten_plan_reference``) and multiplicity
    are frozen in ``data/frozen/test_placement_tree.json``: its keys whole,
    each value in :func:`_form`, every column of it a tensor. The plan held to
    them is the host plan (``host_plan``), its columns in the tensor form.
    """
    lay = opened(name, **kw).read_layer(*layer)
    got = host_plan(lay._layout)
    keys = FROZEN.stored(request, suffix="keys")
    assert set(keys) <= set(got)
    for key in keys:  # loop-ok: fixed
        mine, theirs = FROZEN.expect(request, _form(got[key], True), f"plan.{key}")
        assert mine == theirs, key
        if theirs == {"object": "PlacementTree"}:
            # both plans held the layout's one tree (no __eq__: the same object)
            assert got[key] is layout_tree(lay._layout), key
    mine, theirs = FROZEN.expect(request, _form(got["_flat_multiplicity"], True), "_flat_multiplicity")
    assert mine == theirs, "_flat_multiplicity"


@pytest.mark.parametrize("name,kw,layer", CASES)
def test_carries_equal_the_fixpoint(request, opened, name, kw, layer):
    """The bottom-up pass and release 1.2.0's fixpoint (frozen) agree on every cell."""
    lay = opened(name, **kw).read_layer(*layer)
    plan = host_plan(lay._layout)
    own = plan["cell_of"][lay._polygon_array.cell_trans_id.astype("int64")]
    content = np.bincount(own, minlength=plan["n_cells"]) > 0
    mine, theirs = FROZEN.expect(request, _tensor_form(plan["_tree"].carries(content)))
    assert mine == theirs


@pytest.mark.parametrize("name,kw,layer", CASES)
def test_flatten_equals_the_1_2_0_flatten(request, opened, name, kw, layer):
    """Same rings, same order, same vertices, same winding, same sources (release 1.2.0's, frozen)."""
    lay = opened(name, **kw).read_layer(*layer)
    got = native_flatten(lay, with_source=True, host=True)
    assert int(got[0].size) > 0
    for at, (g, what) in enumerate(zip(got, ("sizes", "x", "y", "source"))):
        mine, theirs = FROZEN.expect(request, _tensor_form(g), what)
        assert mine == theirs, what
    assert layout_tree(lay._layout).closure_misses == 0


@pytest.mark.parametrize("name,kw,layer", CASES)
@pytest.mark.parametrize("window", [None, (-20000, 0, 125000, 50000)])
def test_the_host_flatten_is_the_tensor_flatten(opened, name, kw, layer, window):
    """``host=True``: numpy arrays -- every column numpy, and the plain form the first three."""
    lay = opened(name, **kw).read_layer(*layer)
    got = native_flatten(lay, with_source=True, window=window, host=True)
    assert len(got) == 4
    for g, what in zip(got, ("sizes", "x", "y", "source")):
        assert isinstance(g, np.ndarray), what
    plain = native_flatten(lay, window=window, host=True)
    assert len(plain) == 3
    for g, w in zip(plain, got[:3]):
        assert g.dtype == w.dtype
        assert np.array_equal(g, w)


def test_a_cpu_runs_flatten_answers_host_columns(request, opened):
    """``flatten_rows`` on a CPU run: numpy rows and sources, release 1.2.0's values (frozen)."""
    from davinci import flatness
    from davinci.settings import settings

    lay = opened("tree").read_layer(1, 0)
    before = settings.device
    settings.device = "cpu"
    try:
        flat, src = flatness.flatten_rows(lay, with_source=True)
    finally:
        settings.device = before
    assert isinstance(flat._x, np.ndarray) and isinstance(src, np.ndarray)
    for column, what in ((flat._x, "x"), (flat._y, "y"), (src, "source")):  # loop-ok: three
        mine, theirs = FROZEN.expect(request, np.asarray(column).tolist(), what)
        assert mine == theirs, what


@pytest.mark.parametrize("name,kw,layer", CASES)
def test_variant_boxes_equal_the_1_2_0_sweep(request, opened, name, kw, layer):
    """Deep boxes per variant: float64 work on ``tree``, int64 on ``two_top`` (release 1.2.0's sweep, frozen)."""
    lay = opened(name, **kw).read_layer(*layer)
    local = lay.local_bbox_array
    got = lay._deep_bboxes(local, host_plan(lay._layout))
    for k in ("x_ll", "y_ll", "x_ur", "y_ur", "has"):  # loop-ok: fixed
        mine, theirs = FROZEN.expect(request, _form(getattr(got, k)), k)
        assert mine == theirs, k


def test_flatten_is_the_same_on_any_thread_count(opened):
    """Every write position is planned, so the schedule cannot matter."""
    lay = opened("tree").read_layer(1, 0)
    tree = layout_tree(lay._layout)
    args = (lay._x, lay._y, np.asarray(lay._offsets)[:-1],
            np.asarray(lay._sizes).astype(np.int64),
            lay._polygon_array.cell_trans_id)
    one = tree.expand(*args, with_source=True, threads=1, host=True)
    many = tree.expand(*args, with_source=True, threads=7, host=True)
    for a, b in zip(one, many):
        assert np.array_equal(np.asarray(a), np.asarray(b))


WINDOWS = [(0, 0, 0, 0),                          # a point on the TOP's own ring
           (-60000, -60000, 30000, 30000),        # the rotated LEAF, part of MID; part of BIG
           (390000, -50000, 520000, 90000),       # the 45-degree ODD: the float path
           (-20000, 0, 125000, 50000),            # BIG: parts of several occurrences
           (-10 ** 9, -10 ** 9, 10 ** 9, 10 ** 9),  # everything
           (10 ** 8, 10 ** 8, 10 ** 8 + 1, 10 ** 8 + 1)]  # nothing


@pytest.mark.parametrize("name,kw,layer", CASES[:1] + CASES[2:3] + CASES[4:])
@pytest.mark.parametrize("window", WINDOWS)
def test_window_keeps_exactly_the_rings_that_touch_it(opened, name, kw,
                                                      layer, window):
    """The windowed walk = the full answer filtered by ring box, in order."""
    lay = opened(name, **kw).read_layer(*layer)
    full = native_flatten(lay, with_source=True, host=True)
    got = native_flatten(lay, with_source=True, window=window, host=True)
    _assert_full_answer_filtered(got, full, window)


def _same_column(got, want):
    """Whether two host columns are equal, dtype for dtype."""
    return got.dtype == want.dtype and np.array_equal(got, want)


def _assert_full_answer_filtered(got, full, window):
    """Assert a windowed flatten is the full one cut to the rings whose box
    touches the window, in the full one's order, dtype for dtype."""
    sizes = np.asarray(full[0])
    owner = np.repeat(np.arange(sizes.size), sizes)
    lo_x = np.full(sizes.size, 2 ** 62, dtype=np.int64)
    hi_x = np.full(sizes.size, -2 ** 62, dtype=np.int64)
    lo_y = np.full(sizes.size, 2 ** 62, dtype=np.int64)
    hi_y = np.full(sizes.size, -2 ** 62, dtype=np.int64)
    np.minimum.at(lo_x, owner, np.asarray(full[1]).astype(np.int64))
    np.maximum.at(hi_x, owner, np.asarray(full[1]).astype(np.int64))
    np.minimum.at(lo_y, owner, np.asarray(full[2]).astype(np.int64))
    np.maximum.at(hi_y, owner, np.asarray(full[2]).astype(np.int64))
    keep = ((lo_x <= window[2]) & (window[0] <= hi_x)
            & (lo_y <= window[3]) & (window[1] <= hi_y) & (sizes > 0))
    vkeep = keep[owner]
    assert _same_column(np.asarray(got[0]), sizes[keep])
    assert _same_column(np.asarray(got[1]), np.asarray(full[1])[vkeep])
    assert _same_column(np.asarray(got[2]), np.asarray(full[2])[vkeep])
    assert _same_column(np.asarray(got[3]), np.asarray(full[3])[keep])


def test_layer_flatten_takes_the_native_walk(opened, monkeypatch, tmp_path):
    """``Layer.flatten`` takes the native walk, never ``_flatten_compose``; its rows are klayout.db's flat shapes.

    Release 1.2.0's composition rounded at every placement level; the native walk
    rounds each point once through the chain's whole transformation, as
    klayout.db's recursive shape iterator places a shape, so the oracle is
    that iterator, polygon for polygon.
    """
    import klayout.db as kdb

    lay = opened("tree").read_layer(1, 0)

    def refuse(*_a, **_k):
        raise AssertionError("the composition ran")

    monkeypatch.setattr(type(lay), "_flatten_compose", refuse)
    flat = lay.flatten()
    x, y = np.asarray(flat.x).tolist(), np.asarray(flat.y).tolist()
    mine, at = [], 0
    for n in np.asarray(flat.sizes).tolist():  # loop-ok: test oracle
        mine.append(kdb.Polygon([kdb.Point(a, b) for a, b in zip(x[at:at + n], y[at:at + n])]).to_s())
        at += n
    layout = kdb.Layout()
    layout.read(str(tmp_path / "tree.gds"))
    theirs = []
    it = layout.top_cell().begin_shapes_rec(layout.layer(1, 0))
    while not it.at_end():  # loop-ok: test oracle
        theirs.append(it.shape().polygon.transformed(it.trans()).to_s())
        it.next()
    assert sorted(mine) == sorted(theirs)


def test_tree_answers_the_graph(opened):
    """Levels, top and counts of the fixture, stated by hand."""
    lay = opened("tree").read_layer(1, 0)
    core = lay._layout
    tree = layout_tree(core)
    names = [c for c in core.cells.names] if hasattr(core.cells, "names") \
        else None
    level = tree.levels()
    mult = tree.multiplicity()
    if names is not None:
        at = {n: i for i, n in enumerate(names)}
        assert tree.top == at["TOP"]
        # LEAF is placed by TOP directly AND through MID and ODD: its
        # longest path (TOP > ODD > MID > LEAF) puts it at level 3.
        assert level[at["LEAF"]] == 3
        # MID: 3 singles + a 2x2 lattice at TOP, once in ODD: 8.
        assert mult[at["MID"]] == 8
        # LEAF: 8 MIDs x (5 singles + a 3x2 lattice) + 20 ties + 1 at
        # TOP + 3 in ODD.
        assert mult[at["LEAF"]] == 8 * 11 + 20 + 1 + 3
    assert tree.all_reached


def _ring_args(lay):
    """A layer's columns as expand() takes them."""
    return (np.asarray(lay._x), np.asarray(lay._y),
            np.asarray(lay._offsets)[:-1],
            np.asarray(lay._sizes).astype(np.int64),
            lay._polygon_array.cell_trans_id)


class TestTheBindingRefusesWhatItCannotRead:
    """The binding checks every value the core indexes by before the core reads it."""

    def test_a_ring_window_past_the_columns_is_refused(self, opened):
        # A ring window: start + size near 2^62 wrapped in int64 numpy, passed the
        # check, and the core read 2^62 elements past x (a SEGV).
        lay = opened("tree").read_layer(1, 0)
        tree = layout_tree(lay._layout)
        x, y, start, size, owner = _ring_args(lay)
        for bad_start, bad_size in ((2 ** 62, 2 ** 62), (0, x.shape[0] + 1),
                                    (x.shape[0], 1), (-1, 4), (0, -4)):
            s, n = start.copy(), size.copy()
            s[0], n[0] = bad_start, bad_size
            with pytest.raises(ValueError, match="outside x / y"):
                tree.expand(x, y, s, n, owner)

    def test_variant_boxes_refuses_an_index_outside_its_columns(self, opened):
        # A cell id: the sweep indexed boxes by identity_of_cell and m_level by
        # cell_of without looking at the values.
        lay = opened("tree").read_layer(1, 0)
        plan = host_plan(lay._layout)
        n = int(plan["cell_of"].size)
        box = [np.zeros(n, dtype=np.int64) for _ in range(4)]  # loop-ok: four
        matrix = [np.full(n, v, dtype=np.int64) for v in (1, 0, 0, 1)]  # loop-ok: four
        ident = np.asarray(plan["ident"])
        cell_of = np.asarray(plan["cell_of"])
        has = np.zeros(n, dtype=np.uint8)
        tree = plan["_tree"]
        with pytest.raises(ValueError, match="identity variant"):
            tree.variant_boxes(box, has, matrix, np.full_like(ident, 10 ** 7), cell_of)
        with pytest.raises(ValueError, match="names cell"):
            tree.variant_boxes(box, has, matrix, ident, np.full_like(cell_of, 10 ** 7))
        with pytest.raises(ValueError, match="names cell"):
            tree.variant_boxes(box, has, matrix, ident, np.full_like(cell_of, -1))


def _chain_gds(levels, step):
    """A chain of `levels` cells, each placing the next `step` dbu along x."""
    cells = G.structure("C0", G.boundary(1, 0, CCW_RECT))
    for k in range(1, levels + 1):
        cells += G.structure(f"C{k}", G.sref(f"C{k - 1}", step, 0))
    return G.library(cells)


class TestAFlattenPastTheRunWidthIsRefused:
    """Flat coordinates past the run width are refused (they were undefined behaviour)."""

    def _open(self, tmp_path, data):
        path = tmp_path / "w.gds"
        path.write_bytes(data)
        return davinci.Layout(str(path))

    def test_past_int32_through_the_hierarchy(self, tmp_path):
        # Nine levels of 2.6e8 dbu: every stored value fits the int32 run,
        # the flat x reaches 2.34e9. Release 1.2.0's path wrapped; this refuses.
        lay = self._open(tmp_path, _chain_gds(9, 260_000_000)).read_layer(1, 0)
        assert lay._layout.coord_width == "int32"
        with pytest.raises(OverflowError, match="run width"):
            native_flatten(lay, host=True)
        with pytest.raises(OverflowError, match="run width"):
            native_flatten(lay, window=(0, 0, 10, 10), host=True)

    def test_eight_levels_still_fit(self, tmp_path):
        lay = self._open(tmp_path, _chain_gds(8, 260_000_000)).read_layer(1, 0)
        got = native_flatten(lay, host=True)
        assert int(got[1].max()) == 8 * 260_000_000 + 2000

    @pytest.mark.parametrize("mag", [5000.0, 1e15, 1e70])
    def test_a_huge_magnification(self, tmp_path, mag):
        # The rotated, magnified coordinate was cast from float out of range.
        box = [(0, 0), (2_000_000, 0), (2_000_000, 2_000_000), (0, 2_000_000)]
        data = G.library(G.structure("LEAF", G.boundary(1, 0, box))
                         + G.structure("TOP", G.sref("LEAF", 0, 0, mag=mag, angle=30.0)))
        lay = self._open(tmp_path, data).read_layer(1, 0)
        with pytest.raises(OverflowError, match="run width"):
            native_flatten(lay, host=True)
        with pytest.raises(OverflowError, match="run width"):
            native_flatten(lay, window=(0, 0, 10, 10), host=True)


def _is_old_flatten(request, got):
    """Assert a flatten (sizes, x, y, source) is release 1.2.0's on the same layer, frozen, dtype too."""
    for g, what in zip(got, ("sizes", "x", "y", "source")):  # loop-ok: fixed
        mine, theirs = FROZEN.expect(request, _tensor_form(g), f"old-flatten.{what}")
        assert mine == theirs, what


def _square(side):
    """A side x side box at the origin on 1/0."""
    return G.boundary(1, 0, [(0, 0), (side, 0), (side, side), (0, side)])


def _open_gds(tmp_path, data, name="t.gds"):
    """Write `data` and open it, read layer 1/0."""
    path = tmp_path / name
    path.write_bytes(data)
    return davinci.Layout(str(path)).read_layer(1, 0)


class TestTheWindowedWalkCarriesBoxesUpSafely:
    """The windowed walk carries the content box UP the
    tree, through partial transforms the top-down extent bound never sees.

    TOP places MID at mag 1e-11, MID places LEAF at mag 1e11: the flat
    answer is the leaf's own box (the bound passes), but the box carried up
    to MID is 1e8 x 1e11 = 1e19 dbu, past int64. Cast from float, it became
    INT64_MIN, the target came out empty, and the window (0, 0, 10, 10)
    dropped a ring the full answer keeps.
    """

    @pytest.mark.parametrize("side", [10 ** 6, 10 ** 7, 10 ** 8])
    @pytest.mark.parametrize("window", [(0, 0, 10, 10),
                                        (-10, -10, -1, -1),
                                        (2 * 10 ** 8, 2 * 10 ** 8, 3 * 10 ** 8, 3 * 10 ** 8)])
    def test_a_magnification_undone_above_it(self, request, tmp_path, side, window):
        data = G.library(G.structure("LEAF", _square(side))
                         + G.structure("MID", G.sref("LEAF", 0, 0, mag=1e11))
                         + G.structure("TOP", G.sref("MID", 0, 0, mag=1e-11)))
        lay = _open_gds(tmp_path, data)
        full = native_flatten(lay, with_source=True, host=True)
        _is_old_flatten(request, full)
        _assert_full_answer_filtered(native_flatten(lay, with_source=True, window=window, host=True),
                                     full, window)

    def test_rotated_both_ways(self, tmp_path):
        # The same through the float path at both levels.
        data = G.library(G.structure("LEAF", _square(10 ** 6))
                         + G.structure("MID", G.sref("LEAF", 0, 0, mag=1e13, angle=30.0))
                         + G.structure("TOP", G.sref("MID", 0, 0, mag=1e-13, angle=-30.0)))
        lay = _open_gds(tmp_path, data)
        full = native_flatten(lay, with_source=True, host=True)
        for window in [(0, 0, 10, 10), (5 * 10 ** 5, 5 * 10 ** 5, 6 * 10 ** 5, 6 * 10 ** 5)]:  # loop-ok: fixed
            _assert_full_answer_filtered(native_flatten(lay, with_source=True, window=window, host=True),
                                         full, window)


def _cancelling_oas(length, angle, levels, side):
    """The cancelling case: one 4096-dbu leaf square at distance `length`
    from the origin, placed so the rotation by `angle` (degrees) brings its
    `side` coordinate (x or y) back near 0 -- a*x + b*y cancels while each
    term is about `length`. `levels` 1: TOP turns LEAF by `angle`; 2: MID
    turns it by 0.37 of the angle and TOP turns MID by the rest. Returns
    the OASIS bytes (GDS cannot hold a 1e17 coordinate)."""
    rad = math.radians(angle)
    if side == "x":
        vx, vy = length * math.sin(rad), length * math.cos(rad)
    else:
        vx, vy = length * math.cos(rad), -length * math.sin(rad)
    # On a 1024 grid, as the reviewer's gdstk file was.
    vx, vy = round(vx / 1024) * 1024, round(vy / 1024) * 1024
    leaf = (oas.cellname("LEAF") + oas.cell(ref=0) + oas.record(oas.XYABSOLUTE)
            + oas.rectangle(1, 0, vx, vy, 4096, 4096))
    if levels == 1:
        top = (oas.cellname("TOP") + oas.cell(ref=1) + oas.record(oas.XYABSOLUTE)
               + oas.placement(ref=0, transformed=True, angle=angle, angle_kind=7))
        return oas.assemble(leaf + top)
    inner = angle * 0.37
    mid = (oas.cellname("MID") + oas.cell(ref=1) + oas.record(oas.XYABSOLUTE)
           + oas.placement(ref=0, transformed=True, angle=inner, angle_kind=7))
    top = (oas.cellname("TOP") + oas.cell(ref=2) + oas.record(oas.XYABSOLUTE)
           + oas.placement(ref=1, transformed=True, angle=angle - inner, angle_kind=7))
    return oas.assemble(leaf + mid + top)


class TestTheWindowedWalkStepCoversCancellingTerms:
    """The windowed walk grew a non-orthogonal box side
    by 1 dbu plus 2^-50 of the side ITSELF. The frame's box is carried up
    with the C library's matrix and the vertex placed with the 1.2.0 tensor library's; at
    17 degrees the two sines differ in the last bit, which at 1e17 moves
    the vertex by about 4 dbu while the cancelled side stayed near 0 and
    its step 1 dbu -- so a window on the ring's own edge lost the ring.
    The step is now sized by the TERMS (outward_step)."""

    @pytest.mark.parametrize("angle", [17.0, 17.000000000000007])
    @pytest.mark.parametrize("length", [10 ** 17, 6 * 10 ** 17])
    @pytest.mark.parametrize("levels", [1, 2])
    @pytest.mark.parametrize("side", ["x", "y"])
    def test_every_window_on_the_ring_keeps_it(self, request, tmp_path, angle, length, levels, side):
        lay = _open_gds(tmp_path, _cancelling_oas(length, angle, levels, side), name="t.oas")
        assert lay._layout.coord_width == "int64"
        full = native_flatten(lay, with_source=True, host=True)
        _is_old_flatten(request, full)
        assert full[0].size == 1
        x0, x1 = int(full[1].min()), int(full[1].max())
        y0, y1 = int(full[2].min()), int(full[2].max())
        # The four sides of the ring's own box, each a degenerate window.
        for window in [(x0, y0, x0, y1), (x1, y0, x1, y1),  # loop-ok: fixed
                       (x0, y0, x1, y0), (x0, y1, x1, y1)]:
            got = native_flatten(lay, with_source=True, window=window, host=True)
            assert got[0].size == 1, window
            _assert_full_answer_filtered(got, full, window)


def _rotated_chain_gds(depth, angle, mag, reflect_every):
    """The deep 64-bit case: a chain of `depth` cells, each placing the one
    below at (7k, -5k) with the same rotation and magnification (mirrored
    every `reflect_every` levels) beside a box of its own, under a top that
    places the chain twice (once turned 90 degrees)."""
    cells = G.structure("LEAF", _square(5))
    cells += G.structure("C0", G.sref("LEAF", 3, 1, angle=angle, mag=mag)
                         + G.boundary(1, 0, [(0, 0), (2, 0), (2, 9), (0, 9)]))
    for k in range(1, depth):  # loop-ok: level
        mirror = k % reflect_every == 0
        cells += G.structure(f"C{k}", G.sref(f"C{k - 1}", 7 * k, -5 * k, reflect=mirror,
                                             angle=angle, mag=mag)
                             + G.boundary(1, 0, [(0, 0), (3 + k, 0), (3 + k, 4), (0, 4)]))
    cells += G.structure("TOP", G.sref(f"C{depth - 1}", 0, 0)
                         + G.sref(f"C{depth - 1}", 100, 100, angle=90.0))
    return G.library(cells)


class TestTheExtentBoundIsTight:
    """The bound grew by sqrt(2) per rotated LEVEL, so 64
    levels at 7 degrees and mag 1.01 (a true growth of 1.01^64 = 1.9) were
    bounded at 2^32 times too much and refused; d70e8681 and release 1.2.0 answer."""

    def test_sixty_four_rotated_levels_answer(self, request, tmp_path):
        lay = _open_gds(tmp_path, _rotated_chain_gds(64, 7.0, 1.01, 5))
        assert lay._layout.coord_width == "int32"
        full = native_flatten(lay, with_source=True, host=True)
        _is_old_flatten(request, full)
        window = (-50, -50, 400, 400)
        _assert_full_answer_filtered(native_flatten(lay, with_source=True, window=window, host=True),
                                     full, window)

    def test_a_rotated_chain_past_int32_is_still_refused(self, tmp_path):
        # Nine levels of 2.6e8 dbu, each turned half a degree, so the chain
        # stays nearly straight: the flat x reaches about 2.33e9, past the
        # int32 width. Release 1.2.0's path wrapped; the tighter bound still refuses.
        cells = G.structure("C0", G.boundary(1, 0, CCW_RECT))
        for k in range(1, 10):
            cells += G.structure(f"C{k}", G.sref(f"C{k - 1}", 260_000_000, 0, angle=0.5))
        lay = _open_gds(tmp_path, G.library(cells))
        with pytest.raises(OverflowError, match="run width"):
            native_flatten(lay, host=True)

    def test_the_entries_are_the_c_librarys_cos_and_sin(self, request, opened):
        # One definition of the matrix entries: the core's, from the C
        # library -- the same numbers Python's math module gives -- and the
        # tree's flatten lands every vertex where release 1.2.0's flatten,
        # built from the same entries, did (frozen).
        lay = opened("tree").read_layer(1, 0)
        parts = layout_tree(lay._layout).nonorthogonal_parts()
        assert parts["angle"].shape[0] > 0
        got = linear_entries(parts["angle"], parts["mag"], parts["mirror"])
        for i, (angle, mag, mirror) in enumerate(zip(parts["angle"], parts["mag"],
                                                     parts["mirror"])):
            radians = float(angle) * (math.pi / 180)
            sign = -1.0 if mirror else 1.0
            cos, sin = math.cos(radians) * float(mag), math.sin(radians) * float(mag)
            assert [col[i] for col in got] == [cos, -sin * sign, sin, cos * sign]
        _is_old_flatten(request, native_flatten(lay, with_source=True, host=True))

    def test_every_builder_carries_the_same_entries_at_every_angle(self):
        # 360,000 angles a thousandth of a degree apart, both mirrors, two
        # magnifications: a vectorised cos differed from the C library's
        # in the last bit on about 0.4 % of them (1,306 of the 360,000 at
        # mag 1, measured), so this fails if a builder computes its own
        # entries again instead of taking the core's.
        from davinci._port_p8_cmds import variant_matrix

        angle = np.tile(np.arange(360_000, dtype=np.float64) / 1000.0, 2)
        cols = {"angle": angle,
                "mag": np.repeat([1.0, 0.75], 360_000),
                "mirror": np.arange(angle.size) % 2 == 1,
                # the cell column only keys the identity table, unused here
                "cell": np.zeros(angle.size, dtype=np.int64)}
        host = variant_matrix(cols)
        nvid = host["nvid"]
        want = linear_entries(angle[nvid], cols["mag"][nvid], cols["mirror"][nvid])
        for key, col in zip("abcd", want):
            assert host[key].tobytes() == col.tobytes()
        radians = angle[nvid] * (math.pi / 180)
        assert want[0].tolist() == [math.cos(r) * m for r, m in
                                    zip(radians.tolist(), cols["mag"][nvid].tolist())]

    def test_entries_refuse_columns_of_unequal_length(self):
        with pytest.raises(ValueError, match="length"):
            linear_entries(np.zeros(2), np.ones(3), np.zeros(2, dtype=bool))
        assert all(col.shape == (0,) for col in
                   linear_entries(np.zeros(0), np.zeros(0), np.zeros(0, dtype=bool)))


def test_an_answer_past_the_memory_box_is_refused_before_allocating(tmp_path, monkeypatch):
    # Minor m6: 65,535 x 65,535 boxes (68.7 GB) were refused only because the
    # allocation failed; 10-60 GB would have been allocated and killed.
    # The box is the least of the machine's memory, the cgroup's limit and
    # settings.max_memory_gb: pinned here, or a machine with more memory than
    # the answer needs builds it (minutes, tens of GB) instead of refusing it.
    monkeypatch.setattr(settings, "max_memory_gb", 8)
    pts = [(0, 0), (65535 * 2, 0), (0, 65535 * 2)]
    aref = (G.rec(G.AREF) + G.rec(G.SNAME, b"BOX")
            + G.rec(G.COLROW, struct.pack(">HH", 65535, 65535))
            + G.rec(G.XY, G.i4(*[c for p in pts for c in p])) + G.rec(G.ENDEL))
    data = G.library(G.structure("BOX", G.boundary(1, 0, [(0, 0), (1, 0), (1, 1), (0, 1)]))
                     + G.structure("TOP", aref))
    path = tmp_path / "huge.gds"
    path.write_bytes(data)
    lay = davinci.Layout(str(path)).read_layer(1, 0)
    with pytest.raises(MemoryError, match="budget"):
        native_flatten(lay, host=True)


def test_the_tree_does_not_hold_its_layout(opened):
    # Minor m4: layout -> _tree_cache -> tree -> layout was a cycle only the
    # cyclic collector could free; the tree now refers back weakly.
    lay = opened("tree").read_layer(1, 0)
    core = lay._layout
    tree = layout_tree(core)
    assert not any(r is core for r in gc.get_referents(tree))
    assert tree.matches_store


def _many_layers_gds(layers):
    """One cell per layer (a box on it and on 100/0), placed 30 x 30 times."""
    cells = b""
    top = b""
    for k in range(1, layers + 1):
        cells += G.structure(f"C{k}", G.boundary(k, 0, CCW_RECT)
                             + G.boundary(100, 0, [(0, 0), (50, 0), (50, 50), (0, 50)]))
        top += G.aref(f"C{k}", 0, 100_000 * k, 30, 30, 3000, 3000)
    return G.library(cells + G.structure("TOP", top))


def test_a_layer_read_on_another_thread_cannot_move_a_running_fill(tmp_path):
    # B3: the fill released the GIL and read the variant registry, which a
    # read on another thread grows (reallocating its columns): a heap
    # use-after-free READ under ASan. The fill now keeps the GIL; the answer
    # must also stay the same on every round.
    path = tmp_path / "many.gds"
    path.write_bytes(_many_layers_gds(60))
    lay = davinci.Layout(str(path)).read_layer(100, 0)
    first = native_flatten(lay, host=True)
    failures = []

    def reader():
        """Read every other layer of the same layout, growing the registry."""
        try:
            for k in range(1, 61):
                lay._layout.read_layer(k, 0)
        except Exception as exc:  # noqa: BLE001 -- reported below
            failures.append(exc)

    thread = threading.Thread(target=reader)
    thread.start()
    rounds = 0
    while thread.is_alive() or rounds < 3:
        got = native_flatten(lay, host=True)
        assert all(np.array_equal(a, b) for a, b in zip(got, first))
        rounds += 1
    thread.join()
    assert not failures


def test_a_dead_parent_is_pruned(opened):
    """Opened at ALPHA, BETA's placements are not live and not counted."""
    lay = opened("two_top", top_cell="ALPHA").read_layer(1, 0)
    tree = layout_tree(lay._layout)
    assert not tree.all_reached
    singles, lattices = tree.live_rows()
    assert lattices.size == 0
    # MID's two, ALPHA's two; BETA's two are dead.
    assert singles.size == 4
