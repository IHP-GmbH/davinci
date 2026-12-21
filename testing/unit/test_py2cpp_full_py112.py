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
"""Label boxes, length and internal-angle windows, implicit edges against their 67173255 bodies (PY112).

``Mixin._p3_label_boxes``, ``_p3_length``, ``_p3_internal_angle``, ``select_edges`` and
``with_holes`` are interface: the arguments are refused in the base's words and order
(the bound count and types, negative lengths, ``both`` on an edge layer, the receiver's
kind), the scalar bounds converted once (``window``, ``direction``), and the rest routes
on the receiver's state (a deferred hierarchical edge set, cell-frame edges, a reference)
around one compiled call per step (``port_p3_points`` / ``_p3_project_labels`` /
``port_p3_boxes``, ``length_rows``, ``port_p3_pair_length``, ``port_p3_pair_angle``,
``port_p3_implicit``). Since 67173255 they differ only in reading their columns natively
(``_stored_column``, ``_reference_index``) and in projecting labels with one core call.

The commands run on every ``_selection_scenes`` scene at int32 and int64, merged and raw,
on polygons, their edges, width and space pairs, and the 5/0 labels -- and through the
hierarchical view on the quarter-turn scenes -- then with the four private bodies of
67173255 patched in (the public ``select_edges`` / ``with_holes`` compared bare): equal
answers or errors, and spies show each body ran.
"""
import functools
import inspect

import pytest

import davinci
from davinci import _kernel, _port_p3_cmds as p3
from davinci._port_p3_cmds import _cell_frame_edge_rows, direction, kind, window
from davinci.cpproute import CppLayer

import _selection_scenes as scenes

pytestmark = pytest.mark.host


# ----------------------------------------------------- the 67173255 bodies, verbatim

def ref_p3_label_boxes(self, rows, grow):
    """Place label points natively, then build fixed-size top-frame boxes.

    Parameters
    ----------
    rows, grow : object
        Matching label positions and enlargement in dbu.

    Returns
    -------
    Layer
        Native boxed label geometry.
    """
    from davinci.cpproute import _key, count_route, CppLayer
    from davinci.placement import layout_tree
    from davinci.layout import design_is_flat
    base = self._refbase()
    arr = self._text_array if base is None else base.text_array
    if base is not None:
        rows = _kernel.port_p3_gather(self.index_ref, rows)
    points = _kernel.port_p3_points(arr.x, arr.y, arr.cell_trans_id, rows)
    x, y = points[:2]
    if self._layout is not None and not design_is_flat(self._layout):
        _sizes, x, y = layout_tree(self._layout).expand(*points, host=True, threads=1)
    stream = _kernel.port_p3_boxes(x, y, grow)
    handle = _kernel.Region.from_rings(_key(self), *stream, merge=False)
    count_route("texts_boxes")
    return CppLayer.born("polygon", self, handle, merged=False)


def ref_p3_length(self, bounds, both, negate):
    """Translate length options once and filter native edges or pairs.

    Parameters
    ----------
    bounds, both, negate : object
        Scalar window, pair conjunction and exclusion flag.

    Returns
    -------
    Layer
        The passing edge or pair references.
    """
    from davinci._cpphier import HierCppEdges
    if not both and isinstance(self, HierCppEdges) and self._esrc is not None:
        return self._cpp_length("without_length" if negate else "with_length", bounds, negate)
    if bounds and bounds[-1] == "both":
        bounds, both = bounds[:-1], True
    pairs = kind(self) == "edge_pair"
    if not pairs:
        self._require_kind("edge")
    if both and not pairs:
        name = "without_length" if negate else "with_length"
        raise TypeError(f"{name}(both=True) is an edge PAIR option; an edge layer has one edge per row and nothing to require of the other")
    lo, hi, exact = window(bounds, self._dbu(), 1)
    for value in (lo, hi):  # loop-ok: rule parameters
        if value is not None and int(value) < 0:
            raise ValueError(f"with_length takes lengths in microns, not {value}")
    name = "without_length" if negate else "with_length"
    if pairs:
        rows = _kernel.port_p3_pair_length(self.edge_pair_array, lo, hi, exact, negate, both)
        return self.select(rows)
    stored = _cell_frame_edge_rows(self)
    if stored is not None:
        # Lengths taken in the cells' frames, as the deep reference takes
        # them: an unmagnified placement does not change an edge's length,
        # while rounding its placed endpoints does. The answer names the
        # stored rows, so it keeps their variants.
        rows = stored.length_rows(None if lo is None else int(lo), None if hi is None else int(hi),
                                  exact, negate, points_live=True)
        if rows is None:
            raise OverflowError("length: coordinate leaves the +-2**29 window")
        from davinci.cpproute import count_route

        answer = self.select(rows)
        count_route(name)
        return answer
    receiver, edges = self._p3_edges_read()
    rows = edges.length_rows(None if lo is None else int(lo), None if hi is None else int(hi),
                             exact, negate, points_live=not self._raw)
    if rows is None:
        raise OverflowError("length: coordinate leaves the +-2**29 window")
    return receiver._cpp_reference(name, edges, rows, edges.select(rows))


def ref_p3_internal_angle(self, bounds, negate):
    """Apply integer dot/cross predicates to complete pair columns.

    Parameters
    ----------
    bounds, negate : object
        Exact angular value or half-open window and exclusion flag.

    Returns
    -------
    Layer
        Passing whole edge pairs.
    """
    self._require_kind("edge_pair")
    if len(bounds) not in (1, 2):
        name = "without_internal_angle" if negate else "with_internal_angle"
        raise TypeError(f"{name} takes one exact angle or a (min, max) window -- got {len(bounds)} arguments")
    for value in bounds:  # loop-ok: rule parameters
        if not isinstance(value, (int, float)):
            name = "without_internal_angle" if negate else "with_internal_angle"
            raise TypeError(f"{name} takes numbers in degrees; the reference's two-bound form has no open end, so None is refused too -- got {value!r}")
    array = _kernel.PairRows.from_array(self.edge_pair_array)
    limit = _kernel.port_p3_pair_angle_limit(array)
    lo, hi = bounds[0], bounds[-1]
    exact = len(bounds) == 1
    lower_none, upper_none = (lo < -90 or lo > 90) if exact else lo > 90, hi <= 0
    lower_all, upper_all = not exact and lo <= 0, not exact and hi > 90
    name = "without_internal_angle" if negate else "with_internal_angle"
    lower = (1, 0) if lower_all or lower_none else direction(lo, limit, exact, name)
    upper = (1, 0) if exact or upper_all or upper_none else direction(hi, limit, where=name)
    rows = _kernel.port_p3_pair_angle(array, lower, upper, exact, negate,
                                      lower_all, upper_all, lower_none, upper_none)
    return self.select(rows)


def ref_select_edges(self, rows):
    """Map implicit edge positions to the ultimate polygon owner in C++.

    Parameters
    ----------
    rows : array-like
        Ascending implicit-edge positions.

    Returns
    -------
    Layer
        An edge reference retaining polygon attribution.
    """
    from davinci.layer import Layer
    from davinci.cpproute import count_route
    if kind(self) != "polygon":
        self._require_kind("polygon")
    if self._cpp_hollow():
        self._cpp_materialise()
    base = self._refbase()
    if base is None:
        first, sizes = self._offsets, self._sizes
        base_id = self._require_registered()
    else:
        first = _kernel.port_p3_gather(base.offsets, self._index_ref)
        sizes = _kernel.port_p3_gather(base.sizes, self._index_ref)
        base_id = self._ref_base_id
    index = _kernel.port_p3_implicit(first, sizes, rows)
    out = Layer("edge_ref", self._layer, self._datatype, layout=self._layout)
    out._ref_base_id, out._index_ref = base_id, index
    out._edge_owner_id = self._edge_owner_id
    count_route("select_edges")
    return out


def ref_with_holes(self, *bounds):
    """Filter native polygons by their hole count.

    Returns
    -------
    Layer
        Selected polygons.
    """
    return self._p3_filter("with_holes", "holes", bounds or (1, None))


PRIVATE = {"_p3_label_boxes": ref_p3_label_boxes, "_p3_length": ref_p3_length,
           "_p3_internal_angle": ref_p3_internal_angle}
PUBLIC = {"select_edges": ref_select_edges, "with_holes": ref_with_holes}
CURRENT = {name: inspect.unwrap(vars(p3.Mixin)[name]) for name in PUBLIC}  # loop-ok: two bodies


# ----------------------------------------------------- the commands and the comparison

def _calls(raw, public, layout):
    """This package's commands on one opened scene; the public bodies bare from ``public``."""
    layer = scenes.dressed(layout.read_layer(1, 0), raw)
    labels = layout.read_labels(5, 0)
    # made once, when first asked (a refusal is raised again by every command that asks)
    edges = functools.cache(layer.to_edges)
    widths = functools.cache(functools.partial(layer.width, 1.5))
    spaces = functools.cache(functools.partial(layer.space, 2.5))
    adopted = CppLayer.adopt(layer)
    bare = {name: functools.partial(body, adopted) for name, body in public.items()}  # loop-ok: two
    return {
        "boxes A": lambda: labels.texts("A", davinci.as_boxes),
        "boxes *": lambda: labels.texts("*", davinci.as_boxes),
        "boxes of a selection": lambda: labels.select([1]).texts("*", davinci.as_boxes),
        "edges with 0.25-0.45": lambda: edges().with_length(0.25, 0.45),
        "edges without 0.25-0.45": lambda: edges().without_length(0.25, 0.45),
        "edges with 0.4": lambda: edges().with_length(0.4),
        "edges with 0.1-": lambda: edges().with_length(0.1, None),
        "edges with -1": lambda: edges().with_length(-1),
        "edges both": lambda: edges().with_length(0.1, both=True),
        "edges both word": lambda: edges().with_length(0.1, 0.5, "both"),
        "polygon lengths": lambda: layer.with_length(0.1, 0.5),
        "widths with 0.5-2": lambda: widths().with_length(0.5, 2.0),
        "widths both": lambda: widths().with_length(0.5, 2.0, both=True),
        "spaces without 1-": lambda: spaces().without_length(1.0, None),
        "widths angle 0": lambda: widths().with_internal_angle(0),
        "spaces angle 0-90": lambda: spaces().with_internal_angle(0, 90),
        "spaces angle 30-80": lambda: spaces().with_internal_angle(30, 80),
        "spaces without angle 45": lambda: spaces().without_internal_angle(45),
        "widths angle 90-180": lambda: widths().with_internal_angle(90, 180),
        "angle no bound": lambda: spaces().with_internal_angle(),
        "angle None": lambda: spaces().with_internal_angle(None, 90),
        "angle of edges": lambda: edges().with_internal_angle(10),
        "select_edges": functools.partial(bare["select_edges"], [0, 1, 5]),
        "select_edges none": functools.partial(bare["select_edges"], []),
        "select_edges of a selection": lambda: public["select_edges"](CppLayer.adopt(layer.select([1, 2])), [0, 3]),
        "select_edges past the end": functools.partial(bare["select_edges"], [10 ** 6]),
        "select_edges of edges": lambda: public["select_edges"](CppLayer.adopt(edges()), [0]),
        "with_holes": bare["with_holes"],
        "with_holes 0-1": functools.partial(bare["with_holes"], 0, 1),
    }


@pytest.fixture
def views(monkeypatch):
    """The hierarchical view (deferred edge sets) for small reads too, as test_port_p3_stored forces it."""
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
        mine = scenes.calls_outcomes(path, functools.partial(_calls, raw, CURRENT))
    with monkeypatch.context() as patch:
        for name, body in PRIVATE.items():  # loop-ok: three bodies
            patch.setattr(p3.Mixin, name, body)
        theirs = scenes.calls_outcomes(path, functools.partial(_calls, raw, PUBLIC))
    return mine, theirs, counts


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("plan", ["flat", "regular", "oblique", "magnified", "rectilinear"])
def test_the_windows_and_implicit_edges_answer_as_the_reference(tmp_path, monkeypatch, plan, width, raw):
    path = scenes.write_scene(tmp_path, plan, width)
    mine, theirs, counts = compared(monkeypatch, path, raw)
    assert mine == theirs
    assert mine["boxes A"][0] != "raised", mine
    assert counts["_p3_label_boxes answered"] >= 3, counts
    if not (raw and plan == "oblique"):  # a raw read off the quarter turn refuses most commands
        assert mine["edges with 0.25-0.45"][0] != "raised", mine
        assert mine["edges with -1"][:2] == ("raised", "ValueError")
        assert counts["_p3_length answered"] >= 4, counts
    if not raw:  # the width and space pairs of a raw read are refused (NotImplementedError) before any window
        assert mine["angle no bound"][:2] == ("raised", "TypeError")
        assert counts["_p3_internal_angle answered"] >= 3, counts


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("plan", ["regular", "rectilinear"])
def test_the_view_windows_answer_as_the_reference(tmp_path, monkeypatch, views, plan, width):
    """Through the hierarchical view: a deferred edge set's length window."""
    path = scenes.write_scene(tmp_path, plan, width)
    mine, theirs, counts = compared(monkeypatch, path, False)
    assert mine == theirs
    assert counts["_p3_length answered"] >= 4, counts
