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
"""The C++ halo map (``_cppresolve.halo_pairs``) is the FLAT CONTRACT; its resolve is the 1.2.0 resolve where the maps agree.

THE MAP is held to a brute force over the flat images (``_flatmap.flat_map``):
its distinct stored-row pairs and its lattice ``(p, q, cell)`` rows, as sets.
Release 1.2.0's Python walk (``Layer.find_polygon_interactions(halo=d)`` then)
was NOT the oracle: it missed real pairs and lattice rows (a 1x1 array meeting
a sibling, members meeting through a deeper cell). Layouts: nested single placements turned and
mirrored, arrays whose members abut and overlap, two arrays on one lattice, a
cell under two parents with rows in an unplaced cell, two IDENTICAL arrays (a
tie), a mirrored 1x1 array beside a turned sibling (one member), an array whose
members meet through a deeper cell; halos from 0 past the cell pitch.

THE RESOLVE is held row for row to release 1.2.0's Python body (``resolved_operand``),
its answers frozen (``_frozen``), on the layouts where the two maps agree -- the
resolve's own steps are compared there, its inputs being the same.
"""

import numpy as np
import pytest

import _flatmap as fm
import _gdsgen as g
import _layoutgen

import davinci
from davinci import _cppresolve
from davinci.settings import settings

pytestmark = pytest.mark.host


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


def _box(x0, y0, x1, y1, layer=1):
    return g.boundary(layer, 0, [(x0, y0), (x0, y1), (x1, y1), (x1, y0)])


def _layouts():
    """name -> structures (the last one is the top)."""
    leaf = _box(0, 0, 100, 40) + _box(120, 0, 160, 300) + g.boundary(
        1, 0, [(0, 100), (90, 190), (0, 190)])
    mid = (g.sref("LEAF", 0, 0) + g.sref("LEAF", 400, 0, angle=90.0)
           + g.sref("LEAF", 0, 500, reflect=True) + _box(170, 0, 300, 20))
    return {
        "nested": [("LEAF", leaf), ("MID", mid),
                   ("TOP", g.sref("MID", 0, 0) + g.sref("MID", 650, 30, angle=180.0)
                    + g.sref("LEAF", 2000, 2000, reflect=True, angle=270.0) + _box(-50, -50, 2000, -10))],
        "arrays": [("LEAF", leaf), ("UNIT", _box(0, 0, 50, 50) + _box(60, 0, 100, 10)),
                   ("TOP", g.aref("UNIT", 0, 0, 6, 4, 100, 60) + g.aref("LEAF", 2000, 0, 3, 3, 165, 310)
                    + g.aref("UNIT", 0, 1000, 5, 1, 100, 0, angle=90.0) + _box(-20, -20, 650, -2))],
        "one_lattice": [("A", _box(0, 0, 50, 50)), ("B", _box(55, 0, 95, 50)),
                        ("TOP", g.aref("A", 0, 0, 5, 2, 100, 70) + g.aref("B", 0, 0, 5, 2, 100, 70))],
        "two_parents": [("LEAF", leaf), ("P1", g.sref("LEAF", 0, 0) + _box(-30, 0, -5, 40)),
                        ("P2", g.sref("LEAF", 0, 0, angle=90.0) + _box(0, -30, 40, -2)),
                        ("UNPLACED", _box(0, 0, 10, 10) + _box(5, 5, 20, 20)),
                        ("TOP", g.sref("P1", 0, 0) + g.sref("P2", 500, 0) + g.sref("P1", 168, 0))],
    }


def _write(path, structures):
    body = b"".join(g.structure(name, cell) for name, cell in structures)
    return _layoutgen.write(path, g.library(body))


def _flat_layouts():
    """name -> described cells (``_flatmap``), the top last; every box of a cell distinct."""
    P = fm.place
    leaf = [(0, 0, 100, 40), (120, 0, 160, 300), (0, 100, 90, 190)]
    return {
        "nested": [("LEAF", leaf, []),
                   ("MID", [(170, 0, 300, 20)],
                    [P("LEAF", 0, 0), P("LEAF", 400, 0, angle=90), P("LEAF", 0, 500, reflect=True)]),
                   ("TOP", [(-50, -50, 2000, -10)],
                    [P("MID", 0, 0), P("MID", 650, 30, angle=180), P("LEAF", 2000, 2000, angle=270, reflect=True)])],
        "arrays": [("LEAF", leaf, []), ("UNIT", [(0, 0, 50, 50), (60, 0, 100, 10)], []),
                   ("TOP", [(-20, -20, 650, -2)],
                    [P("UNIT", 0, 0, cols=6, rows=4, col_step=100, row_step=60),
                     P("LEAF", 2000, 0, cols=3, rows=3, col_step=165, row_step=310),
                     P("UNIT", 0, 1000, angle=90, cols=5, rows=1, col_step=100)])],
        "one_lattice": [("A", [(0, 0, 50, 50)], []), ("B", [(55, 0, 95, 50)], []),
                        ("TOP", [], [P("A", 0, 0, cols=5, rows=2, col_step=100, row_step=70),
                                     P("B", 0, 0, cols=5, rows=2, col_step=100, row_step=70)])],
        "two_parents": [("LEAF", leaf, []), ("P1", [(-30, 0, -5, 40)], [P("LEAF", 0, 0)]),
                        ("P2", [(0, -30, 40, -2)], [P("LEAF", 0, 0, angle=90)]),
                        ("UNPLACED", [(0, 0, 10, 10), (5, 5, 20, 20)], []),
                        ("TOP", [], [P("P1", 0, 0), P("P2", 500, 0), P("P1", 168, 0)])],
        # TWO IDENTICAL ARRAYS: every row meets its twin (the caravel_core 33/0 cell 527 pattern)
        "tie": [("CELL", [(0, 0, 40, 40), (50, 0, 60, 30)], []),
                ("M", [], [P("CELL", 0, 0, cols=1, rows=4, row_step=90),
                           P("CELL", 0, 0, cols=1, rows=4, row_step=90)]),
                ("TOP", [(-100, -10, -90, 500)], [P("M", 0, 0)])],
        # A MIRRORED 1x1 ARRAY two dbu from a turned single placement of the same cell
        "one_member": [("C", [(0, 0, 30, 20)], []),
                       ("TOP", [], [P("C", 0, 0, reflect=True, array=True), P("C", 32, -30, angle=270)])],
        # ARRAY MEMBERS MEETING THROUGH A DEEPER CELL (the OpenTestChip 8/0 pattern)
        "deep_array": [("LEAF", [(0, 0, 20, 20)], []),
                       ("MID", [(0, 30, 10, 40)], [P("LEAF", 75, 0), P("LEAF", -5, 50, angle=90)]),
                       ("TOP", [(-100, -100, -90, -90)], [P("MID", 0, 0, cols=4, rows=3, col_step=100, row_step=80)])],
    }


def _write_flat(path, cells):
    with open(path, "wb") as fh:
        fh.write(fm.library(cells))
    return path


@pytest.mark.parametrize("name", sorted(_flat_layouts()))
@pytest.mark.parametrize("halo", [0, 1, 2, 10, 25, 70, 400])
def test_the_cpp_map_is_the_flat_contract(tmp_path, name, halo):
    cells = _flat_layouts()[name]
    path = _write_flat(str(tmp_path / f"{name}.gds"), cells)
    lay = davinci.Layout(path, top_cell="TOP").read_layer(1, 0)
    got = _cppresolve.halo_pairs(lay, halo, exact=halo == 0)
    assert got is not None
    first, second, lattice = got
    assert np.all(first < second)
    cpp_pairs = set(zip(first.tolist(), second.tolist()))
    cpp_lattice = {tuple(r) for r in lattice.tolist()}
    want_pairs, want_lattice = fm.flat_map(cells, lay, halo)
    assert want_pairs or want_lattice or halo < 70, "the case must make pairs"
    assert cpp_pairs == want_pairs, (sorted(cpp_pairs - want_pairs)[:5], sorted(want_pairs - cpp_pairs)[:5])
    assert cpp_lattice == want_lattice, (sorted(cpp_lattice - want_lattice)[:5],
                                         sorted(want_lattice - cpp_lattice)[:5])


def _matches(request, got):
    """Whether an answer equals release 1.2.0's, frozen (see ``_frozen``)."""
    from _frozen import Frozen

    got, want = Frozen(__file__).expect(request, got)
    return got == want


def test_a_tie_raises_its_rows_to_the_parent(request, tmp_path):
    """Two identical arrays: each row of the tied cell meets its twin, so its group's frame is the
    tie's parent ``M`` -- every row resolved there (release 1.2.0's body raised them alike; its
    ``resolved_operand`` columns are frozen)."""
    cells = _flat_layouts()["tie"]
    lay = davinci.Layout(_write_flat(str(tmp_path / "tie.gds"), cells), top_cell="TOP").read_layer(1, 0)
    _rows, cell_id = fm.stored_rows(lay)
    got = _cppresolve.resolved(lay, 5)
    assert sorted(set(got[3].tolist())) == sorted({cell_id["M"], cell_id["TOP"]})
    assert _matches(request, [mine.tolist() for mine in got])


@pytest.mark.parametrize("name", sorted(_layouts()))
@pytest.mark.parametrize("halo", [0, 1, 25, 70, 400])
def test_the_cpp_resolve_is_the_1_2_0_resolve(request, tmp_path, name, halo):
    # ROW FOR ROW AND IN ORDER: x, y, sizes, frame and pid of release 1.2.0's body
    # (``resolved_operand``, frozen with the coordinates' dtype), on layouts
    # where the two maps agree (the map itself is held to the flat contract).
    path = _write(str(tmp_path / f"{name}.gds"), _layouts()[name])
    lay = davinci.Layout(path, top_cell="TOP").read_layer(1, 0)
    got = _cppresolve.resolved(lay, halo)
    assert got is not None
    assert _matches(request, {"columns": [mine.tolist() for mine in got],
                              "coordinate_dtypes": [str(got[0].dtype), str(got[1].dtype)]})


def _random_rings(seed, n=400, dtype=np.int32):
    """Rings with straight runs, repeated vertices (keyhole feet), both windings, a few tiny ones."""
    rng = np.random.default_rng(seed)
    xs, ys, sizes = [], [], []
    for _ in range(n):                                  # loop-ok: fixture
        k = int(rng.integers(1, 9))
        pts = rng.integers(-5, 6, size=(k, 2)) * int(rng.integers(1, 4))
        if k > 3 and rng.random() < 0.5:
            # a straight run: a midpoint between two neighbours
            i = int(rng.integers(0, k - 1))
            mid = (pts[i] + pts[i + 1]) // 2 if not ((pts[i] + pts[i + 1]) % 2).any() else pts[i]
            pts = np.insert(pts, i + 1, mid, axis=0)
        if rng.random() < 0.3:
            pts = np.concatenate([pts, pts[:1]])        # a repeated vertex
        if rng.random() < 0.5:
            pts = pts[::-1]
        xs.extend(pts[:, 0].tolist())
        ys.extend(pts[:, 1].tolist())
        sizes.append(len(pts))
    return (np.asarray(xs, dtype=dtype), np.asarray(ys, dtype=dtype),
            np.asarray(sizes, dtype=np.int64))


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("compress,orient", [(True, True), (True, False), (False, True)])
def test_the_tidy_is_the_1_2_0_carrier(request, seed, dtype, compress, orient):
    # release 1.2.0's Python carrier (compress_collinear then orient_negative),
    # frozen
    from davinci import _kernel

    x, y, sizes = _random_rings(seed, dtype=dtype)
    got = _kernel.tidy_rings(x, y, sizes, compress=compress, orient=orient)
    assert got[0].dtype == np.dtype(dtype)
    assert _matches(request, [got[0].tolist(), got[1].tolist(), got[2].tolist()])


def test_a_magnified_placement_is_refused(tmp_path):
    path = _write(str(tmp_path / "mag.gds"),
                  [("A", _box(0, 0, 10, 10)), ("TOP", g.sref("A", 0, 0, mag=2.0) + g.sref("A", 5, 0))])
    lay = davinci.Layout(path, top_cell="TOP").read_layer(1, 0)
    assert _cppresolve.halo_pairs(lay, 5) is None
