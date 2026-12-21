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
"""Edge reads, edge relations, attribution by contact and the angle filters against their 67173255 bodies (PY113).

``Mixin.without_holes``, ``_p3_edges_read``, ``_p3_edge_relation``, ``_p3_attributed`` and
``_p3_angle`` are interface: the argument kinds refused in the base's words and order, the
count window converted once (``count_bounds``), and the rest routes on the receiver's and
the argument's state (raw, merged, a settled copy, a hierarchical view, deferred edges)
around one compiled call per step (the merged edge read, ``port_p3_region_edge_relation``,
``port_p3_edge_relation``, ``port_p3_pair_edges``, the angle kernels). Since 67173255 they
differ only in keeping the kernels' rows native (``_owned=True``).

Edge relations both ways (polygons against edges, edges against polygons and edges, counts,
the refused modes and kinds), conditions attributed by contact (edge pairs by both sides),
angle filters on edges and polygons (degrees, windows, families, ``absolute``, refused forms)
and ``without_holes`` run on every ``_selection_scenes`` scene at int32 and int64, merged
and raw, and through the hierarchical view, then with the four private 67173255 bodies
patched in (``without_holes`` compared bare): equal answers or errors; spies show each ran.
"""
import functools
import inspect

import pytest

from davinci import _kernel, _port_p3_cmds as p3
from davinci._port_p3_cmds import _edges_meeting, count_bounds, kind
from davinci.cpproute import CppLayer

import _selection_scenes as scenes

pytestmark = pytest.mark.host


# ----------------------------------------------------- the 67173255 bodies, verbatim

def ref_without_holes(self, *bounds):
    """Select native polygons outside a hole-count window.

    Returns
    -------
    Layer
        Selected polygons.
    """
    return self._p3_filter("without_holes", "holes", bounds or (1, None), True)


def ref_p3_edges_read(self, merge=True):
    """Read edge semantics and register a separate owner when a merge changes rows.

    Parameters
    ----------
    merge : bool
        Whether this command consumes merged edges.

    Returns
    -------
    tuple
        Reference receiver and native edge handle.
    """
    from davinci.cpproute import CppLayer
    if merge and not self._raw:
        receiver = self._cpp_read_merged()
        return receiver, receiver._cpp_edges()
    edges = self._cpp_edges()
    if merge and not self._raw:
        merged = edges.merged()
        if merged is not None:
            return CppLayer.born("edge", self, merged), merged
    return self, edges


def ref_p3_edge_relation(self, name, other, mode, counts, negate):
    """Use shared native counted and mixed edge/polygon relation kernels.

    Parameters
    ----------
    name, other, mode, counts, negate : object
        Command configuration and geometry handles.

    Returns
    -------
    Layer
        Whole selected receiver rows.
    """
    from davinci.cpproute import CppLayer
    from davinci._cppmeets import settled_copy, owned_edges
    copy = settled_copy(self) if kind(self) == "edge" else None
    if copy is not None:
        picked = copy._p3_edge_relation(name, other, mode, counts, negate)
        return owned_edges(self, picked._cpp_edges())
    if mode not in ("interacting", "inside", "outside"):
        self._require_kind("polygon")
        other._require_kind("polygon")
    lo, hi = count_bounds(counts, name)
    argument = CppLayer.adopt(other)
    if kind(self) == "polygon":
        if mode != "interacting":
            other._require_kind("polygon")
        theirs = argument._p3_edges_read(merge=bool(counts))[1]
        region = self._p3_region()
        rows = _kernel.port_p3_region_edge_relation(region, theirs, lo, hi, negate)
        return self._p3_pick(name, region, rows)
    receiver, mine = self._p3_edges_read()
    if mode == "interacting" and not counts and not self._raw and not argument._raw:
        # (1.2.0 took this kernel for neither side raw only)
        picked = _edges_meeting(mine, argument, negate)
        if picked is not None:
            return receiver._cpp_selection(name, mine, picked)
    if kind(other) == "edge":
        theirs = argument._p3_edges_read(merge=mode != "interacting" or bool(counts))[1]
    elif kind(other) == "polygon":
        theirs = argument._p3_region(lend=True)
    else:
        raise TypeError("edge relation requires edges or polygons")
    picked = _kernel.port_p3_edge_relation(mine, theirs, mode, lo, hi, negate)
    return receiver._cpp_selection(name, mine, picked)


def ref_p3_attributed(self, condition):
    """Attribute native edge-pair results by both sides, including point edges.

    Returns
    -------
    Layer
        Receiver rows touched by a result.
    """
    from davinci.cpproute import CppLayer, _key
    if kind(condition) == "edge_pair":
        edges = _kernel.port_p3_pair_edges(condition.edge_pair_array, _key(condition))
        condition = CppLayer.born("edge", condition, edges)
        condition._raw = True
    return self.interacting(condition)


def ref_p3_angle(self, args, negate):
    """Translate scalar angle syntax and select native directions or corners.

    Parameters
    ----------
    args, negate : object
        Angle values/options and exclusion flag.

    Returns
    -------
    Layer
        Edge references or corner edge pairs.
    """
    from davinci._cppfilters import hier_filter
    from davinci._cpphier import HierCppEdges, HierCppLayer
    name = "without_angle" if negate else "with_angle"
    if isinstance(self, HierCppLayer):
        return self._cpp_angle(name, args, negate)
    if isinstance(self, HierCppEdges) and self._esrc is not None:
        return self._cpp_angle(name, args, negate)
    answer = hier_filter(self, "_cpp_angle", (name, args, negate))
    if answer is not None:
        return answer
    if kind(self) == "polygon":
        return self._p3_corners(args, negate)
    if kind(self) != "edge":
        raise TypeError("angle filters require polygons or edges")
    try:
        edges = self._cpp_edges()
    except NotImplementedError as exc:
        if isinstance(exc.__cause__, OverflowError):
            raise OverflowError(str(exc)) from exc
        raise
    name = "without_angle" if negate else "with_angle"
    rows = self._p3_angle_rows(edges, args, negate)
    return self._cpp_reference(name, edges, rows, edges.select(rows))


PRIVATE = {"_p3_edges_read": ref_p3_edges_read, "_p3_edge_relation": ref_p3_edge_relation,
           "_p3_attributed": ref_p3_attributed, "_p3_angle": ref_p3_angle}
CURRENT_WITHOUT_HOLES = inspect.unwrap(vars(p3.Mixin)["without_holes"])


# ----------------------------------------------------- the commands and the comparison

def _calls(raw, without_holes, layout):
    """This package's commands on one opened scene."""
    layer = scenes.dressed(layout.read_layer(1, 0), raw)
    other = scenes.dressed(layout.read_layer(2, 0), raw)
    labels = layout.read_labels(5, 0)
    edges = functools.cache(layer.to_edges)
    their_edges = functools.cache(other.to_edges)
    spaces = functools.cache(functools.partial(layer.space, 2.5))
    return {
        "polygons interacting edges": lambda: layer.interacting(their_edges()),
        "polygons not_interacting edges": lambda: layer.not_interacting(their_edges()),
        "polygons interacting edges 1-2": lambda: layer.interacting(their_edges(), 1, 2),
        "polygons inside edges": lambda: layer.inside(their_edges()),
        "edges interacting polygons": lambda: edges().interacting(other),
        "edges not_interacting polygons": lambda: edges().not_interacting(other),
        "edges interacting polygons 2": lambda: edges().interacting(other, 2),
        "edges inside polygons": lambda: edges().inside(other),
        "edges outside polygons": lambda: edges().outside(other),
        "edges interacting edges": lambda: edges().interacting(their_edges()),
        "edges inside edges": lambda: edges().inside(their_edges()),
        "edges interacting edges 1": lambda: edges().interacting(their_edges(), 1),
        "edges overlapping polygons": lambda: edges().overlapping(other),
        "edges interacting labels": lambda: edges().interacting(labels),
        "if_any(space pairs)": lambda: layer.if_any(spaces()),
        "if_none(argument)": lambda: layer.if_none(other),
        "edges if_any(argument)": lambda: edges().if_any(other),
        "edges with_angle 0": lambda: edges().with_angle(0),
        "edges with_angle 0-45": lambda: edges().with_angle(0, 45),
        "edges with_angle -90-": lambda: edges().with_angle(None, 0),
        "edges without_angle 90": lambda: edges().without_angle(90),
        "edges with_angle 45 absolute": lambda: edges().with_angle(45, "absolute"),
        "edges with_angle 0 60 True": lambda: edges().with_angle(0, 60, True),
        "edges with_angle ortho": lambda: edges().with_angle("ortho"),
        "edges with_angle diagonal": lambda: edges().with_angle("diagonal"),
        "edges with_angle diagonal_only": lambda: edges().with_angle("diagonal_only"),
        "edges with_angle bogus": lambda: edges().with_angle("bogus"),
        "edges with_angle 100": lambda: edges().with_angle(100),
        "edges with_angle ()": lambda: edges().with_angle(),
        "edges with_angle 1 2 3": lambda: edges().with_angle(1, 2, 3),
        "polygons with_angle 90": lambda: layer.with_angle(90),
        "polygons without_angle 45 135": lambda: layer.without_angle(45, 135),
        "labels with_angle": lambda: labels.with_angle(0),
        "without_holes": functools.partial(without_holes, CppLayer.adopt(layer)),
        "without_holes 1-": functools.partial(without_holes, CppLayer.adopt(layer), 1, None),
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
        mine = scenes.calls_outcomes(path, functools.partial(_calls, raw, CURRENT_WITHOUT_HOLES))
    with monkeypatch.context() as patch:
        for name, body in PRIVATE.items():  # loop-ok: four bodies
            patch.setattr(p3.Mixin, name, body)
        theirs = scenes.calls_outcomes(path, functools.partial(_calls, raw, ref_without_holes))
    return mine, theirs, counts


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("plan", ["flat", "regular", "oblique", "magnified", "rectilinear"])
def test_the_edge_relations_and_angles_answer_as_the_reference(tmp_path, monkeypatch, plan, width, raw):
    path = scenes.write_scene(tmp_path, plan, width)
    mine, theirs, counts = compared(monkeypatch, path, raw)
    assert mine == theirs
    assert mine["without_holes"][0] != "raised", mine
    if not (raw and plan == "oblique"):  # a raw read off the quarter turn refuses most commands
        assert mine["polygons interacting edges"][0] != "raised", mine
        assert mine["edges with_angle ortho"][0] != "raised", mine
        assert mine["edges with_angle bogus"][:2] == ("raised", "ValueError")
        assert counts["_p3_edge_relation answered"] >= 4, counts
        assert counts["_p3_edges_read answered"] >= 2, counts
        assert counts["_p3_angle answered"] >= 4, counts
    if not raw:  # a raw receiver's conditions are not attributed here (run 1201_114107: none reach the body)
        assert counts["_p3_attributed answered"] >= 1, counts


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("plan", ["regular", "rectilinear"])
def test_the_view_edge_relations_and_angles_answer_as_the_reference(tmp_path, monkeypatch, views, plan, width):
    """Through the hierarchical view: deferred edge sets and the view's own angle filter."""
    path = scenes.write_scene(tmp_path, plan, width)
    mine, theirs, counts = compared(monkeypatch, path, False)
    assert mine == theirs
    assert counts["_p3_angle answered"] >= 4, counts
