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
"""The distance comparisons' two-bound forms and local net readers against the reference bodies (67173255).

Every body of this package binds Python layer state to compiled calls and stays interface:
``_unshared_deep_nets`` and ``_shared_local_scope`` decide whether two carriers read their local
labels alike (one native proof); ``_local_net_record`` projects and merges a carrier's labelled
rows (two native calls); ``_two_bound_expression`` and ``_edge_bound_expression`` validate a
two-bound comparison and run its native interval evaluator; ``_comparison_edges`` hands the
evaluator's rows to a new flat edge owner, attributed to the top cell (one native export, where the
base built the five columns one by one; the base's owner updated with it on 15 Dec 2026); ``distance_edges`` binds an edge layer's flat handle or projects a deep edge
owner's rows natively. Each body is compared with its 67173255 body, copied verbatim (the other
packages' bodies called as they are): compared polygon checks (== / !=, props_eq / props_ne)
on extracted, merged, local and ancestor-labelled carriers and without nets, and the edge
comparisons on flat and nested edge layers, answers, route counts and refusals.
"""
import numpy as np
import pytest

import davinci
from davinci import _kernel, _port_p4_cmds as p4, cpproute
from davinci.settings import settings
import _distance_net_scenes as scenes
import _gdsgen as g
import _layoutgen
from test_cpproute_distance import _reads, _rows, write_scene

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu():
    """The CPU run the distance tests use."""
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


def base_unshared_deep_nets(layer, other):
    """``_unshared_deep_nets`` at 67173255, verbatim."""
    from davinci import flatness
    from davinci.cppnets import net_region

    if other is None or other._net_frame is layer._net_frame:
        return False
    if net_region(layer) is not None or net_region(other) is not None:
        return False
    return any(not (flatness._is_flat_already(operand) or flatness._all_in_top(operand))
               for operand in (layer, other))  # loop-ok: two operands


def base_shared_local_scope(layer, other):
    """``_shared_local_scope`` at 67173255, verbatim."""
    from davinci.placement import can_flatten_natively, host_plan

    if layer._net is None or not can_flatten_natively(layer._layout):
        return None
    columns = _kernel.port_p4_net_columns(layer)
    partner = None if other is None else _kernel.port_p4_net_columns(other)
    if columns is None or (other is not None and (partner is None or other._net is None)):
        return None
    return _kernel.port_p4_local_scope(
        host_plan(layer._layout), columns, layer._net, partner, None if other is None else other._net)


def base_local_net_record(layer, scope=None, frames=None):
    """``_local_net_record`` at 67173255, verbatim."""
    from davinci.cpproute import _key, _width
    from davinci.cppnets import NetRegion
    from davinci.placement import _memory_box_bytes, can_flatten_natively, host_plan

    if layer._net is None or not can_flatten_natively(layer._layout):
        return None
    plan = host_plan(layer._layout)
    columns = _kernel.port_p4_net_columns(layer)
    if columns is None:
        return None

    # The shared reader's cache holds our already-scoped native merge.
    record = NetRegion(None, None)
    try:
        projected = _kernel.port_p4_local_net_rings(
            plan, columns, layer._net,
            (layer._net_frame if frames is None else frames) if scope is None else None, _memory_box_bytes(),
            narrow=_width(layer._layout) == np.int32,
            scope_cell=-1 if scope is None else scope[0], label_stride=0 if scope is None else scope[1])
        record._merged = _kernel.port_p4_merge_net_rings(_key(layer), *projected)
    except (ValueError, ArithmeticError, OverflowError, RuntimeError, MemoryError):
        record._merged = False
    return record


def base_two_bound_expression(layer, expression, below, start):
    """``_two_bound_expression`` at 67173255, verbatim (this package's bodies by their references)."""
    from fractions import Fraction

    from davinci._cppchecks import plan_distance_check
    from davinci.checks import _parse_options
    from davinci.cpproute import count_route

    name = expression.check
    args = (Fraction(below, layer._dbu()),) + expression.args
    _value, opts = _parse_options(name, args, expression.kwargs)
    p4._validate_check(layer, name, expression.other, args, expression.kwargs)
    if expression.bounds.mode_or and opts.props is not None:
        raise ValueError(f"{name}: a negative answer names no pair to constrain")
    plan = plan_distance_check(layer, name, args, expression.kwargs, nets=opts.props is not None)
    if layer.lay_type.removesuffix("_ref") == "edge" and plan is not None:
        return base_edge_bound_expression(layer, expression, plan, below, start)
    operands = None if plan is None else p4._expression_operands(layer, expression, plan)
    if operands is None:
        return layer._cpp_fallback("drc", expression)
    mine, theirs, mine_nets, their_nets = operands
    both = name in ("width", "notch", "space", "isolated")
    rows = _kernel.port_p4_expression(
        mine, theirs, plan, below, start,
        expression.bounds.mode_or, both, mine_nets, their_nets)
    count_route(name)
    return base_comparison_edges(layer, rows)


def base_comparison_edges(layer, rows):
    """``_comparison_edges`` at 67173255, verbatim but for the owner.

    Since 15 Dec 2026 the generated edges are their own flat owner, one row
    each, so a report puts them in the top cell, their frame: 67173255 gave
    them the receiver's row-zero owner, which put a hierarchical receiver's
    edges in that row's cell (GF180 EF.02 against KLayout 0.30.9).
    """
    from davinci.arrays import EdgeArray
    from davinci.layer import Layer

    ids = _kernel.facade_sequence(rows.shape[0], "int64", 0, True)
    columns = (_kernel.facade_column(rows[:, col], layer.coord_dtype)
               for col in range(4))  # loop-ok: endpoint columns
    out = Layer.from_edge_array(layer, EdgeArray(ids, *columns))
    out._edge_owner_id = out.lay_id
    return out


def base_edge_bound_expression(layer, expression, plan, below, start):
    """``_edge_bound_expression`` at 67173255, verbatim (its edges by the reference body)."""
    from davinci.cpproute import _edge_layer, count_route

    mine = base_distance_edges(layer)
    theirs = None if expression.other is None else base_distance_edges(expression.other)
    rows = _kernel.port_p4_edge_expression(
        mine, theirs, plan, below, start,
        expression.bounds.mode_or, expression.check in ("width", "notch", "space", "isolated"))
    count_route(expression.check)
    return _edge_layer(layer, rows)


def base_distance_edges(layer):
    """``distance_edges`` at 67173255, verbatim."""
    from davinci import flatness
    from davinci.cpproute import _key, edges_of
    from davinci.placement import _memory_box_bytes, can_flatten_natively, host_plan

    if not flatness._deep_edge_owner(layer):
        return edges_of(layer)
    if not can_flatten_natively(layer._layout):
        raise NotImplementedError("edge distance needs a native placement tree")
    base = layer._refbase()
    variants = layer._edge_variants if base is None else base.edge_variants
    try:
        rows = _kernel.port_p4_project_edges(
            host_plan(layer._layout), layer.edge_array, variants,
            layer._index_ref, _memory_box_bytes())
    except (ValueError, RuntimeError, OverflowError) as exc:
        raise NotImplementedError(str(exc)) from exc
    return _kernel.Edges.from_rows(_key(layer), rows)


REFERENCE = (("_unshared_deep_nets", base_unshared_deep_nets), ("_shared_local_scope", base_shared_local_scope),
             ("_local_net_record", base_local_net_record), ("_two_bound_expression", base_two_bound_expression),
             ("_comparison_edges", base_comparison_edges), ("_edge_bound_expression", base_edge_bound_expression),
             ("distance_edges", base_distance_edges))


def outcome(run):
    """An answer as its rows (and its edges' owner rows) and route counts' moves, or its error's class and text."""
    before = cpproute.route_counts()
    try:
        got = run()
        rows = _rows(got)
        owners = np.asarray(got.edge_array.poly_id).tolist() if got.lay_type.startswith("edge") \
            and not got.lay_type.startswith("edge_pair") else None
    except Exception as failure:  # the refusals compared, class and text
        return "raised", type(failure).__name__, str(failure)
    after = cpproute.route_counts()
    moved = {kind: sorted(k for k in after[kind] if after[kind][k] != before[kind].get(k, 0))  # loop-ok
             for kind in ("cpp", "fallback")}  # loop-ok: two
    return rows, owners, moved


def compare(monkeypatch, run):
    with monkeypatch.context() as patch:
        for attr, body in REFERENCE:  # loop-ok: the reference bodies
            patch.setattr(p4, attr, body)
        want = run("reference")
    assert run("ours") == want


@pytest.mark.parametrize("kind", scenes.KINDS)
@pytest.mark.parametrize("name", ["separation", "space", "enclosed"])
@pytest.mark.parametrize("mode", ["eq", "ne", None])
@pytest.mark.parametrize("comparison", ["eq", "ne", None])
def test_constrained_comparisons_answer_as_with_the_reference_bodies(tmp_path, monkeypatch, kind, name, mode,
                                                                     comparison):
    def run(folder):
        a, b = scenes.receivers(kind, tmp_path / folder)
        if mode is None:  # no net constraint: the merged regions alone
            other = b if name != "space" else None
            node = davinci.drcexpr.CheckExpr(name, other)
            return outcome(lambda: a.drc(node == 0.4 if comparison != "ne" else node != 0.4))
        return outcome(lambda: scenes.call(a, b, name, getattr(davinci, "props_" + mode), comparison))

    compare(monkeypatch, run)


def nested(path):
    """test_port_p4_distance's nested edge scene: arrays, rotations and mirrors three levels deep."""
    a = [(0, 0), (0, 400), (2000, 400), (2000, 0)]
    b = [(x, y + 900) for x, y in a]
    leaf = g.structure("LEAF", g.boundary(1, 0, a) + g.boundary(2, 0, b))
    mid = g.structure("MID", g.aref("LEAF", 0, 0, 2, 2, 2400, 1800))
    nest = g.structure("NEST", g.sref("MID", 0, 0))
    placements = b"".join(g.sref("NEST", i * 12000, 0, reflect=mirror, angle=angle)
                          for i, (angle, mirror) in enumerate((q, m) for q in (0, 90, 180, 270)
                                                              for m in (False, True)))  # loop-ok: fixture
    return _layoutgen.write(path, g.library(leaf + mid + nest + g.structure("TOP", placements)))


@pytest.mark.parametrize("form", ["flat", "nested"])
@pytest.mark.parametrize("name", ["width", "space", "separation", "enclosed"])
@pytest.mark.parametrize("comparison", ["==", "!="])
@pytest.mark.parametrize("metric", ["euclidian", "projection"])
def test_edge_comparisons_answer_as_with_the_reference_bodies(tmp_path, monkeypatch, form, name, comparison, metric):
    from fractions import Fraction

    def run(folder):
        (tmp_path / folder).mkdir(exist_ok=True)
        path = str(tmp_path / folder / "scene.gds")
        write_scene(path) if form == "flat" else nested(path)
        a, b, _ring = _reads(path)
        mine, other = a.to_edges(), b.to_edges()
        value = Fraction(2, 5) if name == "width" else Fraction(1, 2)
        args = (value,) if name in ("width", "space") else (other, value)
        return outcome(lambda: getattr(mine, name)(*args, metric=metric, filtering_option=comparison))

    compare(monkeypatch, run)


@pytest.mark.parametrize("form", ["flat", "nested"])
def test_distance_edges_match_the_reference(tmp_path, form):
    path = str(tmp_path / "scene.gds")
    write_scene(path) if form == "flat" else nested(path)
    a, b, _ring = _reads(path)
    for layer in (a.to_edges(), b.to_edges(), a.to_edges().select([0, 1])):  # loop-ok: edge layers
        got, want = p4.distance_edges(layer), base_distance_edges(layer)
        assert np.asarray(got.rows()).tolist() == np.asarray(want.rows()).tolist()
        assert got.count() == want.count()
