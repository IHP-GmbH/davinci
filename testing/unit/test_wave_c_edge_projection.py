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
"""Deep edge rows placed through every image of their cells by the whole-layer expansion.

``port_p2_project_edges`` feeds every deep edge operand (``to_edges`` and the
edge commands after it). It is one call of the placement tree's expansion with
each edge a two-vertex ring -- each cell's images composed once and written
for all of its rows, a mirrored image reversing the edge -- for unit
quarter-turn plans as for bent ones. Checked against KLayout 0.30.9 deep
(directed edges, flattened), at int32 and int64.
"""

import time

import klayout.db as db
import numpy as np
import pytest

import davinci
import _gdsgen as g
from davinci import _kernel
from davinci.settings import settings

EDGES = [(0, 0, 0, 800), (0, 800, 1000, 800), (1000, 800, 700, 0)]


@pytest.fixture(autouse=True)
def native_route(monkeypatch):
    """The C++ route, one thread; every setting restored afterwards."""
    monkeypatch.setattr(settings, "threads", 1)


def _layout(tmp_path, kind, wide=False, columns=2):
    """A hierarchy whose LEAF holds a box; the edge rows are placed in LEAF's frame."""
    leaf = g.structure("LEAF", g.boundary(1, 0, [(0, 0), (0, 800), (1000, 800), (1000, 0)]))
    if kind == "quarter":
        mid = g.structure("MID", g.aref("LEAF", 0, 0, columns, 3, 3001, 2003)
                          + g.sref("LEAF", 103, -207, angle=90, reflect=True))
        top = g.sref("MID", -2003, 7001, angle=270) + g.sref("MID", 50011, -3007, reflect=True)
    elif kind == "bent":
        mid = g.structure("MID", g.aref("LEAF", 0, 0, columns, 3, 3001, 2003)
                          + g.sref("LEAF", 103, -207, angle=37, mag=1.5))
        top = g.sref("MID", -2003, 7001, angle=21, reflect=True) + g.sref("MID", 50011, -3007, angle=90)
    else:
        raise ValueError(kind)
    spare = g.path(99, 0, [(2000000000, 0), (2000000000, 10)], 2000000000) if wide else b""
    path = tmp_path / f"{kind}_{columns}.gds"
    path.write_bytes(g.library(leaf + mid + g.structure("TOP", top + spare)))
    layout = davinci.Layout(str(path), top_cell="TOP")
    if wide:
        layout.read_layer(99, 0)
    return path, layout


def _leaf_variant(layout):
    """LEAF's identity variant: the frame the edge rows are written in."""
    source = layout.read_layer(1, 0)
    return int(np.asarray(source.polygon_array.cell_trans_id)[0])


_VARIANT = {}


def _native(layout):
    rows = np.array(EDGES, dtype=np.int64)
    if id(layout) not in _VARIANT:
        _VARIANT[id(layout)] = _leaf_variant(layout)
    variants = np.full(len(rows), _VARIANT[id(layout)], dtype=np.int64)
    placed, source = _kernel.port_p2_project_edges(layout.core, rows, variants)
    return sorted(map(tuple, np.asarray(placed).tolist())), np.asarray(source)


def _deep_reference(path):
    layout = db.Layout()
    layout.read(str(path))
    layer = layout.layer(2, 0)
    for edge in EDGES:
        layout.cell("LEAF").shapes(layer).insert(db.Edge(*edge))
    store = db.DeepShapeStore()
    want = sorted((e.p1.x, e.p1.y, e.p2.x, e.p2.y)
                  for e in db.Edges(layout.top_cell().begin_shapes_rec(layer), store).each())
    del store
    return want


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("kind", ["quarter", "bent"])
def test_projected_edges_are_the_deep_reference(tmp_path, kind, wide):
    """Lattices, mirrors, quarter and bent turns, a magnification, two levels: exact, directed."""
    path, layout = _layout(tmp_path, kind, wide)
    got, source = _native(layout)
    assert got == _deep_reference(path)
    assert sorted(set(source.tolist())) == list(range(len(EDGES)))


@pytest.mark.parametrize("kind", ["quarter", "bent"])
def test_projection_is_one_expansion_call(tmp_path, monkeypatch, kind):
    """Every plan goes through the placement tree's whole-layer expansion, once."""
    import davinci.placement as placement

    _, layout = _layout(tmp_path, kind)
    _VARIANT[id(layout)] = _leaf_variant(layout)
    calls = []
    real = placement.layout_tree

    class Counted:
        """The real tree, with its expansion calls counted."""

        def __init__(self, tree):
            self._tree = tree

        def __getattr__(self, name):
            return getattr(self._tree, name)

        def expand(self, *args, **kwargs):
            calls.append(len(args[0]))
            return self._tree.expand(*args, **kwargs)

    monkeypatch.setattr(placement, "layout_tree", lambda core: Counted(real(core)))
    _native(layout)
    assert calls == [2 * len(EDGES)]


def test_projection_scales_with_the_placed_edges(tmp_path):
    """N vs 10N lattice columns: the cost follows the placed edges, not a walk per image (generous factor)."""
    _, small = _layout(tmp_path, "quarter", columns=200)
    _, large = _layout(tmp_path, "quarter", columns=2000)
    _native(small)
    start = time.perf_counter()
    got_small, _ = _native(small)
    t_small = time.perf_counter() - start
    start = time.perf_counter()
    got_large, _ = _native(large)
    t_large = time.perf_counter() - start
    assert len(got_large) > 9 * len(got_small)
    assert t_large < 30 * t_small + 0.5, (t_small, t_large)


def test_an_owner_outside_the_registry_is_refused(tmp_path):
    """A variant that names no cell is an error before anything is placed."""
    _, layout = _layout(tmp_path, "quarter")
    with pytest.raises(ValueError, match="invalid variant|outside its registry"):
        _kernel.port_p2_project_edges(layout.core, np.array(EDGES[:1], dtype=np.int64),
                                      np.array([10 ** 6], dtype=np.int64))
