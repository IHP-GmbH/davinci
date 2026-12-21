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
"""Raw row identities, the grid check and the layer-level winding check against 67173255 (PY115).

``davinci._strange.check`` / ``_deep`` cast the winding markers' int64 coordinates to the
layer's width in NumPy; they now go natively (``frame_run_width``: the column itself at
its width, a wider one narrowed and checked). ``is_deep``, ``Mixin._p3_relation_ids``,
``_p3_placed_ids`` and ``ongrid`` are interface: the grid arguments refused in the base's
words and order, converted once (``window``), and routing on the receivers' state (raw,
one owner, a reference, flat already, a hierarchical view) around one compiled call per
step (``port_p3_occurrence_ids``, ``port_p3_grid``). Since 67173255 the Mixin bodies differ
only in keeping the kernels' rows native and reading the reference index natively.

The winding check runs on a bow-tie (flat, placed, magnified; merged, raw; a layer with no
layout) with ``_strange``'s three 67173255 functions in place of the current ones, column
by column; the raw relations of one owner (the identities' path) and ``ongrid`` (one and
two grids, refused forms, through the hierarchical view too) run on every
``_selection_scenes`` scene with the three Mixin bodies of 67173255 patched in.
"""
import functools
import inspect
from fractions import Fraction

import numpy as np
import pytest

import davinci
from davinci import _kernel, _port_p3_cmds as p3, _strange
from davinci._port_p3_cmds import window
from davinci.cpproute import CppLayer

import _selection_scenes as scenes
from test_py2cpp_full_py110 import marker_columns, strange_scene

pytestmark = pytest.mark.host


# ----------------------------------------------------- davinci._strange at 67173255, verbatim

def is_deep(layer):
    """Whether the source rows have cell context to preserve.

    Returns
    -------
    bool
        True for hierarchical stored or generated rows, regardless of reuse.
    """
    from davinci import flatness

    return layer._layout is not None and not flatness._is_flat_already(layer)


def check(layer):
    """Run the native kernel over source rows, without any merge or placement.

    Returns
    -------
    Layer
        Polygon markers retaining their source cells on a deep receiver.
    """
    from davinci import _kernel
    from davinci.cpproute import _polygon_layer, count_route

    layer._require_kind("polygon")
    count_route("strange_polygon_check")
    if is_deep(layer):
        return _deep(layer)
    x, y, sizes, _offsets = layer._host_row_vertices()
    ox, oy, os, _variants = _kernel.strange_polygon_check(x, y, sizes)
    if layer._layout is None:
        from davinci.layer import Layer

        return Layer.from_vertices(layer.layer, layer.datatype,
                                   ox.astype(layer.coord_dtype, copy=False),
                                   oy.astype(layer.coord_dtype, copy=False), os)
    return _polygon_layer(layer, ox, oy, os, clean=False)


def _deep(layer):
    """Check each stored polygon once and attribute its markers in its cell.

    Returns
    -------
    Layer
        Deep-generated markers; reports retain cell context.

    Raises
    ------
    NotImplementedError
        When the rows carry no per-row cell attribution while the layout
        carries hierarchy.
    """
    from davinci import _kernel
    from davinci._native_builders import attributed_columns, deep_owner
    from davinci.placement import host_plan

    rows = attributed_columns(layer, host_plan(layer._layout))
    if rows is None:
        raise NotImplementedError(
            f"strange_polygon_check: layer {layer.layer}/{layer.datatype} "
            f"carries no per-row cell attribution while its layout carries "
            f"hierarchy; rows that cannot be placed have no answer in this "
            f"engine -- flatten the design")
    ox, oy, os, variants = _kernel.strange_polygon_check(*rows)
    stream = (ox.astype(layer.coord_dtype, copy=False),
              oy.astype(layer.coord_dtype, copy=False), os)
    return deep_owner(layer, variants, stream, compress=False,
                      orient=False, in_cells=True)


# ----------------------------------------------------- the Mixin bodies at 67173255, verbatim

def ref_p3_relation_ids(self, other, region, theirs):
    """Pass row identities only where both native columns retain their numbering.

    Returns
    -------
    tuple
        Native identity parameters or two None values for unrelated owners.
    """
    from davinci.cpproute import CppLayer, _set_slot
    if not self._raw or not other._raw:
        return None, None
    if self._layout is not other._layout:
        return None, None
    if self is other or self._source is other:
        return range(region.count()), range(theirs.count())
    a = _set_slot(self, "_ref_base_id") if self.is_ref else _set_slot(self, "_lay_id")
    b = _set_slot(other, "_ref_base_id") if other.is_ref else _set_slot(other, "_lay_id")
    if a is None or a != b:
        return None, None
    base = self._refbase() if self.is_ref else self
    return self._p3_placed_ids(base.size), CppLayer.adopt(other)._p3_placed_ids(base.size)


def ref_p3_placed_ids(self, stride):
    """Identify each raw row image by its stored row and placement ordinal.

    Returns
    -------
    ndarray or range
        Stable identities shared by stored subsets of the same owner.
    """
    from davinci import flatness
    if self._cpp_hollow() or flatness._is_flat_already(self):
        return self.index_ref if self.is_ref else range(self.size)
    from davinci.placement import layout_tree, _stored_rings
    source = layout_tree(self._layout).expand(*_stored_rings(self), with_source=True, host=True, threads=1)[3]
    if self.is_ref:
        source = _kernel.port_p3_gather(self.index_ref, source)
    return _kernel.port_p3_occurrence_ids(source, stride)


def ref_ongrid(self, *grid):
    """Test polygon vertices against scalar grids in the native kernel.

    Parameters
    ----------
    grid : tuple
        One grid or independent x and y grids in microns.

    Returns
    -------
    Layer
        Point edge-pair markers at off-grid vertices.
    """
    from davinci.cpproute import count_route, pair_layer
    from davinci._cppfilters import hier_filter
    answer = hier_filter(self, "ongrid", grid)
    if answer is not None:
        return answer
    if len(grid) not in (1, 2):
        raise TypeError("ongrid takes one grid or (gx, gy)")
    self._require_kind("polygon")
    grid = tuple(Fraction(str(v)) for v in grid)  # loop-ok: scalar grid parameters
    gx = int(window((grid[0],), self._dbu(), 1)[0])
    gy = gx if len(grid) == 1 else int(window((grid[1],), self._dbu(), 1)[0])
    if gx < 0 or gy < 0:
        raise ValueError("ongrid requires a positive grid value")
    points = _kernel.port_p3_grid(self._p3_region(), gx, gy, self._raw)
    count_route("ongrid")
    return pair_layer(self, points, points)


STRANGE = {"is_deep": is_deep, "check": check, "_deep": _deep}
PRIVATE = {"_p3_relation_ids": ref_p3_relation_ids, "_p3_placed_ids": ref_p3_placed_ids}
CURRENT_ONGRID = inspect.unwrap(vars(p3.Mixin)["ongrid"])


# ----------------------------------------------------- the winding check

def _layoutless(width):
    """A bow-tie and a box on a layer with no layout, at the given coordinate width."""
    from davinci.layer import Layer

    dtype = np.int32 if width == 32 else np.int64
    x = np.array([0, 1000, 0, 1000, 2000, 2000, 3000, 3000], dtype=dtype)
    y = np.array([0, 1000, 1000, 0, 0, 1000, 1000, 0], dtype=dtype)
    return Layer.from_vertices(1, 0, x, y, np.array([4, 4], dtype=np.int64))


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("plan", ["flat", "regular", "magnified", "no layout"])
def test_the_layer_winding_check_answers_as_the_reference(tmp_path, monkeypatch, plan, width, raw):
    def markers():
        if plan == "no layout":
            layer = _layoutless(width)
        else:
            path = strange_scene(tmp_path, plan, width)
            layer = scenes.dressed(davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0), raw)
        answer = _strange.check(layer)
        return scenes.outcome(lambda: answer) if plan != "no layout" else None, marker_columns(answer)
    mine = markers()
    with monkeypatch.context() as patch:
        for name, body in STRANGE.items():  # loop-ok: three functions
            patch.setattr(_strange, name, body)
        theirs = markers()
    assert mine == theirs
    assert mine[1][0][1], "no marker came back"
    if plan in ("regular", "magnified", "no layout"):  # the paths whose casts went native
        run_width = np.dtype(np.int32 if width == 32 else np.int64).str
        assert mine[1][0][0] == mine[1][1][0] == run_width


# ----------------------------------------------------- raw identities and the grid check

def _calls(raw, ongrid, layout):
    """This package's commands on one opened scene; ``ongrid`` bare from the given body."""
    layer = scenes.dressed(layout.read_layer(1, 0), raw)
    drawn = layer.raw()
    adopted = CppLayer.adopt(layer)
    return {
        "raw interacting itself": lambda: drawn.interacting(drawn),
        "raw covering itself 1": lambda: drawn.covering(drawn, 1),
        # a selection is merged again; raw() makes it a raw view of the same owner's rows
        "raw rows interacting the raw read": lambda: drawn.select([0, 2, 4]).raw().interacting(drawn),
        "raw rows covering raw rows": lambda: drawn.select([1, 2]).raw().covering(drawn.select([2, 3]).raw()),
        "raw interacting another read": lambda: drawn.interacting(layout.read_layer(1, 0).raw()),
        "ongrid 0.003": functools.partial(ongrid, adopted, 0.003),
        "ongrid 0.003 0.005": functools.partial(ongrid, adopted, 0.003, 0.005),
        "ongrid 0.1": functools.partial(ongrid, adopted, 0.1),
        "ongrid ()": functools.partial(ongrid, adopted),
        "ongrid three": functools.partial(ongrid, adopted, 1, 2, 3),
        "ongrid -1": functools.partial(ongrid, adopted, -1),
        "ongrid of edges": lambda: ongrid(CppLayer.adopt(layer.to_edges()), 0.003),
    }


@pytest.fixture
def views(monkeypatch):
    """The hierarchical view for small reads too, as test_port_p3_stored forces it."""
    from davinci import _cpphier

    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1.0)
    enabled, partial = _cpphier.set_enabled(True), _cpphier.set_partial_enabled(True)
    yield
    _cpphier.set_enabled(enabled)
    _cpphier.set_partial_enabled(partial)


def compared(monkeypatch, path, raw):
    """The outcomes with the current bodies (spied), then with the 67173255 bodies.

    Returns
    -------
    tuple
        ``(mine, theirs, counts)``.
    """
    with monkeypatch.context() as patch:
        counts = scenes.spy(patch, p3.Mixin, tuple(PRIVATE))
        mine = scenes.calls_outcomes(path, functools.partial(_calls, raw, CURRENT_ONGRID))
    with monkeypatch.context() as patch:
        for name, body in PRIVATE.items():  # loop-ok: two bodies
            patch.setattr(p3.Mixin, name, body)
        theirs = scenes.calls_outcomes(path, functools.partial(_calls, raw, ref_ongrid))
    return mine, theirs, counts


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("plan", ["flat", "regular", "oblique", "magnified"])
def test_the_identities_and_grid_answer_as_the_reference(tmp_path, monkeypatch, plan, width, raw):
    path = scenes.write_scene(tmp_path, plan, width)
    mine, theirs, counts = compared(monkeypatch, path, raw)
    assert mine == theirs
    assert mine["ongrid ()"] == ("raised", "TypeError", "ongrid takes one grid or (gx, gy)")
    assert mine["ongrid -1"] == ("raised", "ValueError", "ongrid requires a positive grid value")
    assert mine["ongrid 0.003"][0] != "raised", mine
    if plan != "oblique":  # a raw read off the quarter turn refuses its relations
        assert mine["raw interacting itself"][0] != "raised", mine
        assert counts["_p3_relation_ids answered"] >= 1, counts
        assert counts["_p3_placed_ids answered"] >= 2, counts  # the images of one owner's rows, both sides


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("plan", ["regular", "rectilinear"])
def test_the_view_grid_answers_as_the_reference(tmp_path, monkeypatch, views, plan, width):
    """Through the hierarchical view: the view answers ongrid in the cells."""
    path = scenes.write_scene(tmp_path, plan, width)
    mine, theirs, _counts = compared(monkeypatch, path, False)
    assert mine == theirs
    assert mine["ongrid 0.003"][0] != "raised", mine
