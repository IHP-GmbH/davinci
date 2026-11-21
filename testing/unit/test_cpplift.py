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
"""The C++ lift (``_cppresolve.lifted``) answers what release 1.2.0's Python lift (``hier.clip.lifted_clip``) answered.

The 1.2.0 lift's answers are frozen (``Frozen.stored``), recorded when the module still computed it beside the
C++ lift. Held as GEOMETRY: the two answers' flat projections cover exactly the same area (their XOR is empty), for
``and`` and ``not``, on layouts whose intruders reach a subject from inside its own subtree, from a sibling
placement, from the parent's own rows and through an array's neighbouring members, under turned and mirrored
placements. The rings themselves were cut differently (the geometry core's exact boolean against the 1.2.0 tiers),
which every reader of a deep answer merges away. Both answers are deep, written in their cells and raw.
"""

import numpy as np
import pytest

import _gdsgen as g
import _layoutgen

import davinci
from davinci import _cppresolve, _kernel, flatness
from davinci.settings import settings

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def _a_small_lift(monkeypatch):
    """Every pair lifts (the copy floor off), on a CPU run.

    Yields
    ------
    None
        Nothing.
    """
    monkeypatch.setattr(_cppresolve, "LIFT_MIN_COPIES", 0)
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


def _box(layer, x0, y0, x1, y1):
    return g.boundary(layer, 0, [(x0, y0), (x0, y1), (x1, y1), (x1, y0)])


def _layouts():
    """name -> structures, the last one the top."""
    leaf = (_box(1, 0, 0, 100, 40) + _box(1, 120, 0, 160, 300) + _box(2, 30, 10, 60, 30)
            + g.boundary(1, 0, [(0, 100), (90, 190), (0, 190)]) + _box(2, 140, 250, 200, 270))
    mid = (g.sref("LEAF", 0, 0) + g.sref("LEAF", 400, 0, angle=90.0)
           + g.sref("LEAF", 0, 500, reflect=True) + _box(2, 50, -20, 450, 5) + _box(1, 170, 0, 300, 20))
    return {
        "nested": [("LEAF", leaf), ("MID", mid),
                   ("TOP", g.sref("MID", 0, 0) + g.sref("MID", 650, 30, angle=180.0)
                    + g.sref("LEAF", 2000, 2000, reflect=True, angle=270.0)
                    + _box(2, -50, 150, 2000, 170) + _box(1, -50, -50, 2000, -10))],
        "arrays": [("UNIT", _box(1, 0, 0, 50, 50) + _box(2, 40, 10, 70, 20)),
                   ("TOP", g.aref("UNIT", 0, 0, 6, 4, 60, 60) + _box(2, -10, 100, 400, 115)
                    + g.aref("UNIT", 1000, 0, 3, 3, 45, 45, angle=90.0))],
    }


def _layers(tmp_path, name):
    body = b"".join(g.structure(n, c) for n, c in _layouts()[name])
    path = _layoutgen.write(str(tmp_path / f"{name}.gds"), g.library(body))
    lay = davinci.Layout(path, top_cell="TOP")
    return lay.read_layer(1, 0), lay.read_layer(2, 0)


def _flat_rings(layer):
    """A layer's flat projection as ring columns ``(x, y, sizes)``."""
    flat, _ = flatness.flatten_rows(layer)
    x, y, sizes, _off = flat._host_row_vertices()
    return (np.asarray(x, dtype=np.int64), np.asarray(y, dtype=np.int64),
            np.asarray(sizes, dtype=np.int64))


def _region(layer):
    return _kernel.Region.from_rings(1, *_flat_rings(layer))


def _frozen_lift(request, layer, suffix="1-2-0-lift"):
    """Release 1.2.0's lift (``hier.clip.lifted_clip``) answer as a region: its
    geometry, frozen as ring columns (``Frozen.stored``).

    Recorded from ``layer`` -- the native answer of the same pair, which
    covered exactly the 1.2.0 lift's area (empty XOR, equal area) when the
    module still computed the 1.2.0 lift beside it.
    """
    from _frozen import Frozen

    rings = Frozen(__file__).stored(
        request, lambda: [column.tolist() for column in _flat_rings(layer)], suffix)
    return _kernel.Region.from_rings(1, *(np.asarray(c, dtype=np.int64) for c in rings))


@pytest.mark.parametrize("name", sorted(_layouts()))
@pytest.mark.parametrize("op", ["and", "not"])
@pytest.mark.parametrize("swap", [False, True])
def test_the_cpp_lift_covers_what_the_1_2_0_lift_covers(request, tmp_path, name, op, swap):
    a, b = _layers(tmp_path, name)
    if swap:
        a, b = b, a
    got = _cppresolve.lifted(op, a, b)
    assert got is not None
    assert got._deep_rows and got._in_cells and not got._clean
    w, c = _frozen_lift(request, got), _region(got)
    assert w.area() > 0
    assert c.area() == w.area()
    assert c.boolean(w, "xor").area() == 0


def _rectilinear_layout():
    """Rectilinear subjects (1/0) the slab sweep answers, against rectangle and L intruders (2/0).

    An L-shaped plate holding a grid of contacts (its NOT a plate with holes), a comb, a rectangle cut through by
    fingers (its NOT rectangles apart), a finger taller than the plate (edges above and below its box), and the
    cell placed plain, mirrored over its own copy (intruders overlapping in both windings), turned and arrayed,
    under a top-level bar crossing them all. One sloped subject keeps the exact boolean in the same lift (45-degree
    edges, crossing the intruders on the grid). Beside it a pair of one intruder placed plain and mirrored over
    itself under a subject (two windings in one answer), and a plate under 50 strips and 50 fingers, past the
    sweep's budget, turned and not.
    """
    plate = g.boundary(1, 0, [(0, 0), (0, 200), (300, 200), (300, 120), (150, 120), (150, 0)])
    comb = g.boundary(1, 0, [(400, 0), (400, 100), (520, 100), (520, 60), (500, 60), (500, 80), (480, 80),
                             (480, 60), (460, 60), (460, 80), (440, 80), (440, 0)])
    strip = _box(1, 0, 300, 300, 340)
    contacts = b"".join(_box(2, 20 + 40 * i, 20 + 40 * j, 30 + 40 * i, 30 + 40 * j)
                        for i in range(6) for j in range(4))
    fingers = b"".join(_box(2, 25 + 50 * i, 290, 35 + 50 * i, 350) for i in range(5))
    reach = _box(2, 200, -50, 210, 260) + g.boundary(
        2, 0, [(450, 50), (450, 120), (470, 120), (470, 70), (510, 70), (510, 50)])
    # 45-degree edges: every crossing with the intruder is on the grid, where the exact boolean and the 1.2.0
    # lift agree to the dbu
    sloped = g.boundary(1, 0, [(600, 0), (700, 0), (650, 50)]) + _box(2, 640, 20, 700, 40)
    unit = plate + comb + strip + contacts + fingers + reach + sloped
    # one intruder placed plain and mirrored over itself under a subject of the parent: both copies, wound
    # opposite ways, meet the subject in ONE answer
    bar = _box(2, 0, 10, 100, 30)
    pair = g.sref("BAR", 0, 0) + g.sref("BAR", 50, 50, reflect=True) + _box(1, -10, 0, 200, 50)
    # 50 strips across a plate and 50 short fingers: the sweep's work passes its budget, the exact boolean answers
    grid = (_box(1, 0, 0, 1000, 1000) + b"".join(_box(2, 0, 10 + 20 * i, 1000, 15 + 20 * i) for i in range(50))
            + b"".join(_box(2, 10 + 20 * j, 990, 15 + 20 * j, 995) for j in range(50)))
    top = (g.sref("UNIT", 0, 0) + g.sref("UNIT", 0, 330, reflect=True) + g.sref("UNIT", 2000, 0, angle=90.0)
           + g.aref("UNIT", 0, 1000, 2, 2, 800, 500) + _box(2, -100, 100, 3000, 115)
           + _box(1, -100, -200, 3000, -150) + g.aref("PAIR", 4000, 0, 2, 1, 300, 0) + g.sref("GRID", 5000, 0)
           + g.sref("GRID", 6000, 0, angle=90.0))
    return [("UNIT", unit), ("BAR", bar), ("PAIR", pair), ("GRID", grid), ("TOP", top)]


def _rectilinear_layers(tmp_path):
    body = b"".join(g.structure(n, c) for n, c in _rectilinear_layout())
    path = _layoutgen.write(str(tmp_path / "rectilinear.gds"), g.library(body))
    lay = davinci.Layout(path, top_cell="TOP")
    return lay.read_layer(1, 0), lay.read_layer(2, 0)


@pytest.mark.parametrize("op", ["and", "not"])
@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("tiles", [False, True])
def test_the_slab_sweep_covers_what_the_exact_boolean_covers(request, tmp_path, monkeypatch, op, swap, tiles):
    """The lift's rectilinear path against its exact-boolean path (DAVINCI_LIFT_EXACT) and the 1.2.0 lift (frozen).

    With ``tiles`` every piece over 8 intruder vertices is answered in tiles of about 8 (DAVINCI_LIFT_BIG /
    DAVINCI_LIFT_TILE), so the tiled pass runs too.
    """
    a, b = _rectilinear_layers(tmp_path)
    if swap:
        a, b = b, a
    if tiles:
        monkeypatch.setenv("DAVINCI_LIFT_BIG", "8")
        monkeypatch.setenv("DAVINCI_LIFT_TILE", "8")
    lifted = _cppresolve.lifted(op, a, b)
    swept = _region(lifted)
    monkeypatch.setenv("DAVINCI_LIFT_EXACT", "1")
    exact = _region(_cppresolve.lifted(op, a, b))
    want = _frozen_lift(request, lifted)
    assert want.area() > 0
    assert swept.area() == exact.area() == want.area()
    assert swept.boolean(want, "xor").area() == 0
    assert exact.boolean(want, "xor").area() == 0


def _exact_booleans(capfd, monkeypatch, op, a, b):
    """The lift's answer and how many of its pieces the exact boolean answered (its profile line)."""
    monkeypatch.setenv("DAVINCI_LIFT_PROFILE", "1")
    capfd.readouterr()
    got = _cppresolve.lifted(op, a, b)
    err = capfd.readouterr().err
    monkeypatch.delenv("DAVINCI_LIFT_PROFILE")
    counts = [int(line.rsplit("exact booleans ", 1)[1]) for line in err.splitlines() if "exact booleans " in line]
    assert len(counts) == 1, err
    return got, counts[0]


@pytest.mark.parametrize("op", ["and", "not"])
def test_the_slab_sweep_answers_the_rectilinear_pieces(tmp_path, capfd, monkeypatch, op):
    """The sweep is what answers: far fewer exact booleans than with it off, yet some (the sloped subject, the
    grid past the sweep's budget) -- the same area either way."""
    a, b = _rectilinear_layers(tmp_path)
    swept, n_swept = _exact_booleans(capfd, monkeypatch, op, a, b)
    monkeypatch.setenv("DAVINCI_LIFT_EXACT", "1")
    exact, n_exact = _exact_booleans(capfd, monkeypatch, op, a, b)
    assert 0 < n_swept and 4 * n_swept < n_exact
    assert _region(swept).boolean(_region(exact), "xor").area() == 0


def _rings(layer):
    """The layer's rings, each from its smallest vertex, sorted: the rings up to their start and order."""
    x, y, sizes, offsets = layer._host_row_vertices()
    out = []
    for r in range(sizes.shape[0]):
        rx = np.asarray(x[offsets[r]:offsets[r + 1]], dtype=np.int64)
        ry = np.asarray(y[offsets[r]:offsets[r + 1]], dtype=np.int64)
        k = int(np.lexsort((ry, rx))[0])
        out.append((tuple(np.roll(rx, -k)), tuple(np.roll(ry, -k))))
    return sorted(out)


def test_rectangles_apart_are_the_exact_booleans_rings(tmp_path, monkeypatch):
    """Rectangles cut through by fingers: the sweep's rectangles are the exact boolean's polygons, ring for ring."""
    unit = _box(1, 0, 0, 300, 40) + b"".join(_box(2, 25 + 50 * i, -10, 35 + 50 * i, 50) for i in range(5))
    body = (g.structure("UNIT", unit)
            + g.structure("TOP", g.aref("UNIT", 0, 0, 3, 3, 400, 100) + _box(2, 150, -20, 160, 400)))
    path = _layoutgen.write(str(tmp_path / "fingers.gds"), g.library(body))
    lay = davinci.Layout(path, top_cell="TOP")
    a, b = lay.read_layer(1, 0), lay.read_layer(2, 0)
    for op in ("and", "not"):
        swept = _rings(_cppresolve.lifted(op, a, b))
        monkeypatch.setenv("DAVINCI_LIFT_EXACT", "1")
        exact = _rings(_cppresolve.lifted(op, a, b))
        monkeypatch.delenv("DAVINCI_LIFT_EXACT")
        assert swept == exact and len(swept) > 0


def test_a_magnified_layout_is_not_taken(tmp_path):
    body = (g.structure("A", _box(1, 0, 0, 10, 10) + _box(2, 5, 5, 20, 20))
            + g.structure("TOP", g.sref("A", 0, 0, mag=2.0) + g.sref("A", 30, 0)))
    path = _layoutgen.write(str(tmp_path / "mag.gds"), g.library(body))
    lay = davinci.Layout(path, top_cell="TOP")
    assert _cppresolve.lifted("not", lay.read_layer(1, 0), lay.read_layer(2, 0)) is _cppresolve.REFUSED


def test_too_few_copies_are_refused_as_the_1_2_0_lift_refused(tmp_path, monkeypatch):
    # release 1.2.0's lift (hier.clip.lifted_clip) refused the same pair: it answered None
    monkeypatch.setattr(_cppresolve, "LIFT_MIN_COPIES", 10 ** 9)
    a, b = _layers(tmp_path, "nested")
    assert _cppresolve.lifted("and", a, b) is _cppresolve.REFUSED
