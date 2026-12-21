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
"""The C++ route's ``polygons`` on edge pairs: KLayout's rings, the frozen integers.

``_kernel.pair_polygons`` is held to the 1,034 hand-built pairs KLayout
0.30.9's own scripting API answered (``data/polygons/klayout_0_30_9_pairs.json``,
every enlargement, exact ring sequences), and to the frozen integers of the
1.2.0 pair kernel bit for bit on random pairs -- small grids that make
coincident, collinear, point and crossing pairs, wide sloped ones,
enlargements of both signs. The routed command answers the frozen answers
on a layout's own check pairs, and refuses what it cannot take.
"""

import numpy as np
import pytest

import _cmdbuilders as cb
import _cmdpairconv as pc
import _gdsgen as g
import _layoutgen

import davinci
from davinci import _kernel, cpproute
from davinci.settings import settings
from _frozen import Frozen

pytestmark = pytest.mark.host

TABLE = pc.load_pair_table()

# The 1.2.0 answers, frozen
# (data/frozen/test_cpproute_pair_polygons.json, see _frozen).
FROZEN = Frozen(__file__)


def _matches(request, got, route=None):
    """Whether an answer equals the frozen one (one per test)."""
    got, want = FROZEN.expect(request, got, route=route)
    return got == want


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


def _columns(records):
    """The table's pairs as two four-column tuples of int64 arrays."""
    first = tuple(np.array([r["first"][k] for r in records], dtype=np.int64)
                  for k in range(4))
    second = tuple(np.array([r["second"][k] for r in records], dtype=np.int64)
                   for k in range(4))
    return first, second


def _per_pair(x, y, sizes, keep):
    """One ring (or None) per pair, exact sequences, in pair order."""
    x, y, sizes = list(x), list(y), list(sizes)
    out, k, off = [], 0, 0
    for kept in keep:                                   # loop-ok: rows
        if not kept:
            out.append(None)
            continue
        n = sizes[k]
        out.append([[int(x[i]), int(y[i])] for i in range(off, off + n)])
        off += n
        k += 1
    return out


@pytest.mark.parametrize("e", TABLE["e_values"])
def test_every_hand_built_pair_is_klayouts(e):
    records = TABLE["pairs"]
    got = _kernel.pair_polygons(*_columns(records), e)
    assert got is not None
    rings = _per_pair(*got)
    bad = [r["name"] for r, ring in zip(records, rings)        # loop-ok: rows
           if ([ring] if ring is not None else []) != r["polygons"][str(e)]]
    assert not bad, f"e={e}: {len(bad)} of {len(records)} differ, first {bad[:5]}"


def _random_pairs(seed, n, span, axis_only=False):
    """``n`` random pairs with coordinates in ``[-span, span]``.

    Returns
    -------
    tuple
        Two four-column tuples of int64 arrays.
    """
    rng = np.random.default_rng(seed)
    cols = rng.integers(-span, span + 1, size=(8, n)).astype(np.int64)
    if axis_only:
        # every edge horizontal or vertical
        flat = rng.random(n) < 0.5
        cols[3] = np.where(flat, cols[1], cols[3])
        cols[2] = np.where(flat, cols[2], cols[0])
        flat = rng.random(n) < 0.5
        cols[7] = np.where(flat, cols[5], cols[7])
        cols[6] = np.where(flat, cols[6], cols[4])
    return tuple(cols[:4]), tuple(cols[4:])


@pytest.mark.parametrize("seed,span,axis_only", [
    (1, 3, False), (2, 6, False), (3, 6, True), (4, 1000, False),
    (5, 1 << 29, False), (6, 50, True)])
@pytest.mark.parametrize("e", [0, 1, 2, 7, -1, -3, 1000])
def test_the_1_2_0_kernels_integers(request, seed, span, axis_only, e):
    first, second = _random_pairs(seed, 3000, span, axis_only)
    got = _kernel.pair_polygons(first, second, e)
    assert got is not None
    assert _matches(request, [np.asarray(mine).tolist() for mine in got])


def test_the_kernels_refusals_are_none():
    first, second = _random_pairs(7, 10, 100)
    assert _kernel.pair_polygons(first, second, (1 << 30) + 1) is None
    wide = (first[0] + (1 << 29) + 101,) + first[1:]
    assert _kernel.pair_polygons(wide, second, 1) is None
    empty = tuple(np.zeros(0, dtype=np.int64) for _ in range(4))
    x, y, sizes, keep = _kernel.pair_polygons(empty, empty, 1)
    assert x.size == y.size == sizes.size == keep.size == 0


# ------------------------------------------------------------ the command

def _write(path):
    """Boxes and a sloped triangle on 1/0 and 2/0, placed plain and rotated.

    Returns
    -------
    str
        ``path``.
    """
    def box(layer, x0, y0, x1, y1):
        return g.boundary(layer, 0, [(x0, y0), (x0, y1), (x1, y1), (x1, y0)])

    cell = b"".join((
        box(1, 0, 0, 1000, 1000), box(1, 1300, 0, 2300, 400),
        box(1, 0, 1200, 300, 2000), box(1, 500, 1200, 520, 2000),
        g.boundary(1, 0, [(3000, 0), (3600, 900), (4100, 0)]),
        box(2, 3700, 0, 4600, 300), box(2, 200, 200, 800, 800),
        box(2, 2400, 0, 2600, 1100),
    ))
    top = g.sref("A", 0, 0) + g.sref("A", 20000, 0, angle=90.0)
    return _layoutgen.write(path, g.library(
        g.structure("A", cell) + g.structure("TOP", top)))


def _rings(layer):
    """A merged layer's polygon count, area (dbu^2) and box.

    Not the rings themselves: the two routes' merges write a hole into its
    polygon with different cut lines, so the same polygon is two different
    vertex sequences (measured on this case's space pairs at e = 0).
    """
    return cb.answer(layer)


@pytest.mark.parametrize("check,e", [
    ("space", 0), ("space", 0.001), ("width", 0.001), ("width", 0.05),
    ("separation", 0.001), ("enclosing", 0.001), ("separation", -0.002)])
@pytest.mark.parametrize("route", ["cpp"])
def test_the_route_answers_the_frozen_answer(request, tmp_path, route, check, e):
    path = _write(str(tmp_path / "pairs.gds"))
    before = settings.mode
    try:
        settings.mode = "deep"
        layout = davinci.Layout(path)
        a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
        if check in ("space", "width"):
            pairs = getattr(a, check)(0.35)
        else:
            pairs = getattr(a, check)(b, 0.35)
        counted = cpproute.route_counts()["cpp"].get("polygons", 0)
        answer = _rings(pairs.polygons(e))
        counted = cpproute.route_counts()["cpp"].get("polygons", 0) - counted
        assert counted == 1
    finally:
        settings.mode = before
    assert answer["count"], "the case must make polygons"
    assert _matches(request, answer, route)


def _edge_rows(layer):
    """An edge layer's rows as sorted ``(x1, y1, x2, y2)`` tuples.

    The route and the frozen answer may list the pairs in different orders, so the provenance
    (``poly_id``, the pair's row) is compared as a count per value only.
    """
    arr = layer.edge_array
    cols = [np.asarray(c).tolist() for c in (                # loop-ok: four
        arr.x1, arr.y1, arr.x2, arr.y2)]
    ids = sorted(np.unique(np.asarray(arr.poly_id), return_counts=True)[1].tolist())
    return sorted(zip(*cols)), ids


@pytest.mark.parametrize("check", ["space", "width", "separation"])
@pytest.mark.parametrize("accessor", ["first_edges", "second_edges", "to_edges"])
@pytest.mark.parametrize("route", ["cpp"])
def test_the_pair_edges_on_a_cpu_run_are_the_frozen_answer(request, tmp_path, route, check, accessor):
    # A CPU RUN'S PAIRS ARE NUMPY on the C++ route, and their edges are split
    # in numpy (`conversions._host_split`): the same rows, in the same order
    # of the two edges, as the frozen answer.
    path = _write(str(tmp_path / "pairs.gds"))
    before = settings.mode
    try:
        settings.mode = "deep"
        layout = davinci.Layout(path)
        a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
        pairs = getattr(a, check)(0.35) if check != "separation" \
            else a.separation(b, 0.35)
        answer = _edge_rows(getattr(pairs, accessor)())
    finally:
        settings.mode = before
    assert answer[0], "the case must make pairs"
    if check != "separation" and accessor != "to_edges":
        # A ONE-LAYER PAIR'S SPLIT IS THE PAIR'S OWN ORDER since decision 349 (the reference's box scanner's
        # order, test_first_edges_pick), no longer 1.2.0's lesser edge first: the side the pair holds, and with
        # the other side every edge of the pairs (the frozen to_edges answer pins those).
        arr = pairs.edge_pair_array
        side = "a" if accessor == "first_edges" else "b"
        held = sorted(zip(*[np.asarray(getattr(arr, f"{side}_{c}")).tolist()   # loop-ok: four
                            for c in ("x1", "y1", "x2", "y2")]))
        assert answer[0] == held
        other = _edge_rows(pairs.second_edges() if side == "a" else pairs.first_edges())
        assert sorted(answer[0] + other[0]) == _edge_rows(pairs.to_edges())[0]
        return
    assert _matches(request, answer, route)


def test_the_host_split_is_the_pairs_own_order():
    # the reference's first_edges / second_edges of a hand-built pair are the pair as it was built, symmetric or
    # not (the table's own lists), and so is the host split since decision 349
    records = TABLE["pairs"]
    first, second = _columns(records)
    sym = np.array([r["symmetric"] for r in records], dtype=bool)
    lo, hi = _host_split(first, second, sym)
    lo, hi = np.stack(lo, 1).tolist(), np.stack(hi, 1).tolist()
    assert lo == [r["first_edges"][0] for r in records]
    assert hi == [r["second_edges"][0] for r in records]


def test_a_layer_without_pairs_is_refused_by_its_interface(tmp_path):
    before = settings.mode
    try:
        settings.mode = "deep"
        layout = davinci.Layout(_write(str(tmp_path / "pairs.gds")))
        fallen = cpproute.route_counts()["fallback"].get("polygons", 0)
        with pytest.raises(TypeError, match="edge-pair layer"):
            layout.read_layer(1, 0).polygons(0.001)
        assert cpproute.route_counts()["fallback"].get("polygons", 0) == fallen + 1
    finally:
        settings.mode = before


def _host_split(first, second, symmetric):
    """The kernel's split of a pair table: each pair in its own order (decision 349).

    Returns
    -------
    tuple
        ``(lo, hi)``, four int64 columns each (``_kernel.facade_split_pairs``,
        what ``first_edges`` / ``second_edges`` read).
    """
    from davinci import _kernel

    rows = _kernel.facade_sequence(len(first[0]), increment=True)
    lo = _kernel.facade_split_pairs((*first, *second), symmetric, rows, 0)
    hi = _kernel.facade_split_pairs((*first, *second), symmetric, rows, 1)
    return lo[1:], hi[1:]
