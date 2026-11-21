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
"""The deep booleans' lifting path on random hierarchies, against KLayout.

Each seed draws a three-level layout -- leaves, mids, a top -- with rows on
both layers in every cell, placements in all eight quarter-turn classes
that overlap one another, a lattice in every mid, and every leaf placed
at two depths. An intruder can reach a subject from every place a
context region must account for: its own cell, its subtree, a sibling
placement, a parent, an array neighbour. The oracle is KLayout's flat booleans over the
same file, compared as coverage (merged, XORed, empty).
"""

import random

import klayout.db as kdb
import numpy as np
import pytest


def _region(layer):
    """A davinci layer's rows as a KLayout region, in the top frame.

    Parameters
    ----------
    layer : davinci.layer.Layer
        Any polygon layer.

    Returns
    -------
    klayout.db.Region
        Its flat projection.
    """
    fl = layer.flatten()
    x = np.asarray(fl.x).tolist()
    y = np.asarray(fl.y).tolist()
    sizes = np.asarray(fl.sizes).tolist()
    out, k = kdb.Region(), 0
    for n in sizes:                                  # loop-ok: fixtures
        out.insert(kdb.Polygon([kdb.Point(x[k + i], y[k + i])
                                for i in range(n)], True))
        k += n
    return out


def _klayout(path, layer):
    """One layer of a file, flat, as KLayout reads it.

    Parameters
    ----------
    path : str
        The layout.
    layer : int
        The layer number (datatype 0).

    Returns
    -------
    klayout.db.Region
        Inserted, not a view: the layout is gone when this returns.
    """
    ly = kdb.Layout()
    ly.read(path)
    out = kdb.Region()
    out.insert(ly.top_cell().begin_shapes_rec(ly.layer(layer, 0)))
    return out


def _same_coverage(got, want, what):
    """Assert two regions cover the same ground.

    Parameters
    ----------
    got, want : klayout.db.Region
        The two answers.
    what : str
        Which boolean, for the message.
    """
    diff = got.merged() ^ want.merged()
    assert diff.is_empty(), (f"{what}: coverage differs by {diff.area()} "
                             f"dbu^2 in {diff.count()} polygons")


def _box(rng, span):
    """A random box inside a square, at least 20 dbu on a side.

    Parameters
    ----------
    rng : random.Random
        The seeded source.
    span : int
        The square's side.

    Returns
    -------
    klayout.db.Box
        The box.
    """
    x0, y0 = rng.randrange(0, span), rng.randrange(0, span)
    return kdb.Box(x0, y0, x0 + rng.randrange(20, span // 2),
                   y0 + rng.randrange(20, span // 2))


def _ell(rng, span):
    """A random L-shaped ring inside a square.

    Parameters
    ----------
    rng : random.Random
        The seeded source.
    span : int
        The square's side.

    Returns
    -------
    klayout.db.Polygon
        Six vertices, Manhattan, not a rectangle.
    """
    x, y = rng.randrange(0, span), rng.randrange(0, span)
    w, t = rng.randrange(60, 160), rng.randrange(20, 50)
    return kdb.Polygon([kdb.Point(x, y), kdb.Point(x, y + w),
                        kdb.Point(x + t, y + w), kdb.Point(x + t, y + t),
                        kdb.Point(x + w, y + t), kdb.Point(x + w, y)])


def _shapes(rng, cell, layers, span):
    """Random boxes, and sometimes an L-shape, on each layer of a cell.

    Parameters
    ----------
    rng : random.Random
        The seeded source.
    cell : klayout.db.Cell
        Where they go.
    layers : tuple of int
        Layer indices.
    span : int
        The square they are drawn in.
    """
    for li in layers:                                # loop-ok: fixtures
        for _ in range(rng.randrange(1, 4)):         # loop-ok: fixtures
            cell.shapes(li).insert(_box(rng, span))
        if rng.random() < 0.5:
            cell.shapes(li).insert(_ell(rng, span))


def _trans(rng, span):
    """A random placement in one of the eight quarter-turn classes.

    Parameters
    ----------
    rng : random.Random
        The seeded source.
    span : int
        The displacement's range.

    Returns
    -------
    klayout.db.Trans
        Rotation, mirror and displacement.
    """
    return kdb.Trans(rng.randrange(4), rng.random() < 0.5,
                     rng.randrange(-span, 2 * span),
                     rng.randrange(-span, 2 * span))


def _mid(rng, ly, name, leaves, layers):
    """A mid cell: its own rows, overlapping leaves, one lattice.

    Parameters
    ----------
    rng : random.Random
        The seeded source.
    ly : klayout.db.Layout
        The layout.
    name : str
        The cell's name.
    leaves : list of klayout.db.Cell
        What it places.
    layers : tuple of int
        Layer indices.

    Returns
    -------
    klayout.db.Cell
        The cell.
    """
    m = ly.create_cell(name)
    _shapes(rng, m, layers, 600)
    for _ in range(rng.randrange(2, 5)):             # loop-ok: fixtures
        m.insert(kdb.CellInstArray(rng.choice(leaves).cell_index(),
                                   _trans(rng, 300)))
    m.insert(kdb.CellInstArray(rng.choice(leaves).cell_index(),
                               _trans(rng, 300), kdb.Vector(260, 0),
                               kdb.Vector(0, 280), 3, 2))
    return m


def _random_layout(path, seed):
    """Write one random three-level hierarchy.

    Parameters
    ----------
    path : str
        Where the GDS goes.
    seed : int
        The draw.
    """
    rng = random.Random(seed)
    ly = kdb.Layout()
    ly.dbu = 0.001
    layers = (ly.layer(1, 0), ly.layer(2, 0))
    leaves = [ly.create_cell(f"LEAF{k}") for k in range(3)]
    for c in leaves:                                 # loop-ok: fixtures
        _shapes(rng, c, layers, 300)
    mids = [_mid(rng, ly, f"MID{k}", leaves, layers) for k in range(2)]
    top = ly.create_cell("TOP")
    _shapes(rng, top, layers, 1500)
    for _ in range(rng.randrange(3, 6)):             # loop-ok: fixtures
        top.insert(kdb.CellInstArray(rng.choice(mids).cell_index(),
                                     _trans(rng, 900)))
    for c in leaves:                                 # loop-ok: fixtures
        # Every leaf at a second depth, and none left as a second top.
        top.insert(kdb.CellInstArray(c.cell_index(), _trans(rng, 900)))
    ly.write(path)


@pytest.fixture(params=["lift", "sides", "copies"])
def route(request, monkeypatch):
    """Which deep path answers: the lifting one or the per-copy one.

    ``"sides"`` (once release 1.2.0's Python lift's sorting of every box
    into in and apart of its ring subject) now takes the lifting path as
    ``"lift"`` does; it is kept so the case ids stay.

    Parameters
    ----------
    request : pytest.FixtureRequest
        The parameter.
    monkeypatch : pytest.MonkeyPatch
        Sets the lifting path's copy threshold for the test.

    Returns
    -------
    str
        ``"lift"``, ``"sides"`` or ``"copies"``.
    """
    from davinci import _cppresolve

    monkeypatch.setattr(_cppresolve, "LIFT_MIN_COPIES",
                        1 << 62 if request.param == "copies" else 0)
    return request.param


# FOUR DRAWS ON EACH OF THE THREE PATHS: every boolean of a random
# hierarchy against KLayout. A draw is reads, seven booleans and their
# KLayout twins; later draws ask the same question of other random data and
# run in the performance tree (testing/performance/breadth/).
@pytest.mark.parametrize("seed", range(4))
def test_random_hierarchies_answer_the_flat_booleans(tmp_path, seed, route):
    """Every boolean of one random hierarchy is the reference coverage.

    Parameters
    ----------
    tmp_path : pathlib.Path
        pytest's scratch directory.
    seed : int
        The draw.
    route : str
        Which deep path answers.
    """
    from davinci.layout import Layout

    path = str(tmp_path / f"lift_{seed}.gds")
    _random_layout(path, seed)
    layout = Layout(path)
    a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
    assert a.flatness_ratio <= 0.9 and b.flatness_ratio <= 0.9
    ra, rb = _klayout(path, 1), _klayout(path, 2)
    got_and, got_not = a.andnot(b)
    checks = (("and", a.and_(b), ra & rb), ("not", a.not_(b), ra - rb),
              ("not_rev", b.not_(a), rb - ra), ("or", a.or_(b), ra | rb),
              ("xor", a.xor(b), ra ^ rb), ("andnot.and", got_and, ra & rb),
              ("andnot.not", got_not, ra - rb))
    for what, got, want in checks:                   # loop-ok: fixtures
        _same_coverage(_region(got), want, what)


@pytest.mark.parametrize("seed", range(4))
def test_random_answers_stay_in_their_cells(tmp_path, seed, monkeypatch):
    """The lifting path's answer is hierarchical: every row in its own
    cell's identity frame, and some of them below the top.

    Parameters
    ----------
    tmp_path : pathlib.Path
        pytest's scratch directory.
    seed : int
        The draw.
    monkeypatch : pytest.MonkeyPatch
        Lowers the lifting path's copy threshold for the small layout.
    """
    from davinci import _cppresolve, flatness
    from davinci.layout import Layout

    monkeypatch.setattr(_cppresolve, "LIFT_MIN_COPIES", 0)
    path = str(tmp_path / f"cells_{seed}.gds")
    _random_layout(path, seed)
    layout = Layout(path)
    got = layout.read_layer(1, 0).not_(layout.read_layer(2, 0))
    column = flatness._variant_per_row(got)          # noqa: SLF001
    plan = got._flatten_plan()                       # noqa: SLF001
    ident, cell_of = np.asarray(plan["ident"]), np.asarray(plan["cell_of"])
    column = np.asarray(column)
    assert bool((ident[cell_of[column]] == column).all())
    assert bool((cell_of[column] != int(plan["top"])).any())


def test_cells_without_either_operand_are_left_out(tmp_path, monkeypatch):
    """A cell holding neither operand -- a fill lattice, and one copy
    turned by 45 degrees -- does not stop the lifting path; every boolean
    is still the reference.

    Parameters
    ----------
    tmp_path : pathlib.Path
        pytest's scratch directory.
    monkeypatch : pytest.MonkeyPatch
        Lowers the lifting path's copy threshold for the small layout.
    """
    from davinci import _cppresolve
    from davinci.layout import Layout

    monkeypatch.setattr(_cppresolve, "LIFT_MIN_COPIES", 0)
    path = str(tmp_path / "fill.gds")
    _random_layout(path, 5)
    ly = kdb.Layout()
    ly.read(path)
    top = ly.top_cell()
    fill = ly.create_cell("FILL")
    fill.shapes(ly.layer(3, 0)).insert(kdb.Box(0, 0, 10, 10))
    top.insert(kdb.CellInstArray(fill.cell_index(), kdb.Trans(0, 0),
                                 kdb.Vector(20, 0), kdb.Vector(0, 20),
                                 40, 30))
    top.insert(kdb.CellInstArray(fill.cell_index(),
                                 kdb.ICplxTrans(1.0, 45.0, False, 100, 100)))
    ly.write(path)
    layout = Layout(path)
    a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
    ra, rb = _klayout(path, 1), _klayout(path, 2)
    checks = (("and", a.and_(b), ra & rb), ("not", a.not_(b), ra - rb),
              ("or", a.or_(b), ra | rb), ("xor", a.xor(b), ra ^ rb))
    for what, got, want in checks:                   # loop-ok: fixtures
        _same_coverage(_region(got), want, what)
