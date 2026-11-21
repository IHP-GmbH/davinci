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
"""Native-only gate shared with the scratch coverage report.

Every public callable on Layer, its seven supported operators, Connectivity,
layout IO and representative option forms run eagerly on both fixtures.
Setup is outside the measurement; layout/read/report are measured separately.
Unexpected implementation errors remain failures. Known missing deep routes
have explicit, narrowly typed entries alongside the Python-call failures.
Remove entries from PYTHON_LEFT as commands become native: strict xfails
become XPASS failures automatically. The current list is a measured baseline,
never generated during collection and never inferred from the route registry.
"""

from __future__ import annotations

import inspect
import copy
import io
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

import _gdsgen as g
import davinci
from davinci import _native_guard as guard
from davinci.report import report as declare_report
from davinci.settings import settings

# BEGIN measured migration backlog. Each reason names an observed function.
PYTHON_LEFT = {
    'flat': {},
    'hier': {
        'as_flat': 'deep route unavailable: native flatness admission refuses this deep receiver',
    },
}
# END measured migration backlog.

# Static call-site counts across the three deck trees; most-used first.
DECK_PRIORITY = (
    'output', 'without_angle', 'forget', 'to_edges', 'separation',
    'interacting', 'join', 'polygons', 'width', 'enclosed',
    'space', 'not_interacting', 'ongrid', 'sized', 'inside',
    'not_outside', 'area', 'with_length', 'outside', 'first_edges',
    'second_edges', 'enclosing', 'inside_part', 'holes', 'overlapping',
    'with_angle', 'not_inside', 'with_bbox_max', 'covering', 'without_length',
    'is_empty', 'extended_in', 'nets', 'not_covering', 'without_bbox_max',
    'not_overlapping', 'with_area', 'without_bbox_min', 'merged', 'with_bbox_min',
    'centers', 'extents', 'overlap', 'extended', 'non_rectangles',
    'raw', 'corners', 'select', 'selected_if', 'with_bbox_width',
    'evaluate', 'extended_out', 'isolated', 'non_squares', 'outside_part',
    'squares', 'texts', 'with_bbox_height', 'with_density', 'hier_count',
    'in_', 'merged_props', 'middle', 'not_in', 'rectangles',
    'with_holes', 'without_bbox_width', 'xor', 'and_', 'andnot',
    'area_ratio', 'as_flat', 'bbox_aspect_ratio', 'count', 'drc',
    'edges', 'end_segments', 'extent_refs', 'fill', 'fill_with_left',
    'find_interaction_groups', 'find_polygon_interactions', 'flatten', 'from_edge_array', 'from_edge_pairs',
    'from_rings', 'from_vertices', 'hulls', 'if_all', 'if_any',
    'if_none', 'in_and_out', 'inside_outside_part', 'intersections', 'is_edge_pairs',
    'is_raw', 'map_props', 'merge_interaction_groups', 'merge_props', 'move',
    'moved', 'multiplicity_totals', 'non_rectilinear', 'not_', 'notch',
    'or_', 'perimeter', 'pull_inside', 'pull_interacting', 'pull_overlapping',
    'rectilinear', 'remove_props', 'rotate', 'rotated', 'rounded_corners',
    'row_vertices', 'scaled', 'select_covering', 'select_edges', 'select_if',
    'select_inside', 'select_interacting', 'select_not_covering', 'select_not_inside', 'select_not_interacting',
    'select_not_outside', 'select_not_overlapping', 'select_outside', 'select_overlapping', 'select_props',
    'sep', 'smoothed', 'snap', 'snapped', 'split_covering',
    'split_if', 'split_inside', 'split_interacting', 'split_outside', 'split_overlapping',
    'start_segments', 'strange_polygon_check', 'texts_not', 'transformed', 'vertices_of',
    'with_area_ratio', 'with_bbox_aspect_ratio', 'with_distance', 'with_internal_angle', 'with_perimeter',
    'with_relative_height', 'without_area', 'without_area_ratio', 'without_bbox_aspect_ratio', 'without_bbox_height',
    'without_density', 'without_distance', 'without_holes', 'without_internal_angle', 'without_perimeter',
    'without_relative_height',
)

pytestmark = pytest.mark.host


class PythonExecutionReached(AssertionError):
    """The command ran successfully but reached guarded Python functions."""


# Receivers are fresh for each case: mutating commands cannot contaminate
# their neighbours. Edge/pair/text operands are built before counting.
CASES = {
    "output": lambda c: c.a.output("NATIVE", "native coverage"),
    "without_angle": lambda c: c.e.without_angle(0, 90),
    "forget": lambda c: c.a.forget(),
    "to_edges": lambda c: c.a.to_edges(),
    "separation": lambda c: c.a.separation(c.b, 0.2),
    "interacting": lambda c: c.a.interacting(c.b),
    "join": lambda c: c.a.join(c.b),
    "width": lambda c: c.a.width(0.2),
    "enclosed": lambda c: c.a.enclosed(c.b, 0.2),
    "space": lambda c: c.a.space(0.2),
    "not_interacting": lambda c: c.a.not_interacting(c.b),
    "ongrid": lambda c: c.a.ongrid(0.01),
    "sized": lambda c: c.a.sized(0.1),
    "inside": lambda c: c.a.inside(c.b),
    "not_outside": lambda c: c.a.not_outside(c.b),
    "area": lambda c: c.a.area(),
    "with_length": lambda c: c.e.with_length(0.1, 5.0),
    "outside": lambda c: c.a.outside(c.b),
    "and_": lambda c: c.a.and_(c.b),
    "andnot": lambda c: c.a.andnot(c.b),
    "area_ratio": lambda c: c.a.area_ratio(0, 2),
    "as_flat": lambda c: c.a.as_flat(),
    "bbox_aspect_ratio": lambda c: c.a.bbox_aspect_ratio(0, 2),
    "centers": lambda c: c.e.centers(0.2),
    "corners": lambda c: c.a.corners(45, 135),
    "count": lambda c: c.a.count(),
    "covering": lambda c: c.a.covering(c.b),
    "drc": lambda c: c.a.drc(c.expr),
    "edges": lambda c: c.a.edges(),
    "enclosing": lambda c: c.a.enclosing(c.b, 0.2),
    "end_segments": lambda c: c.e.end_segments(0.2),
    "evaluate": lambda c: c.a.evaluate("put('area', shape.area)"),
    "extended": lambda c: c.e.extended(0.1, 0.1, 0.1, 0.1),
    "extended_in": lambda c: c.e.extended_in(0.1),
    "extended_out": lambda c: c.e.extended_out(0.1),
    "extent_refs": lambda c: c.a.extent_refs(),
    "extents": lambda c: c.a.extents(),
    "fill": lambda c: c.a.fill((0, 0, 0.2, 0.2), 0.5, 0.5),
    "fill_with_left": lambda c: c.a.fill_with_left((0, 0, 0.2, 0.2), 0.5, 0.5),
    "find_interaction_groups": lambda c: c.a.find_interaction_groups(),
    "find_polygon_interactions": lambda c: c.a.find_polygon_interactions(),
    "first_edges": lambda c: c.p.first_edges(),
    "flatten": lambda c: c.a.flatten(),
    "from_edge_array": lambda c: davinci.Layer.from_edge_array(c.a, c.edge_array),
    "from_edge_pairs": lambda c: davinci.Layer.from_edge_pairs(c.a, c.pair_array),
    "from_rings": lambda c: davinci.Layer.from_rings(c.a, c.x, c.y, c.sizes),
    "from_vertices": lambda c: davinci.Layer.from_vertices(
        7, 0, c.x, c.y, c.sizes, layout=c.layout),
    "hier_count": lambda c: c.a.hier_count(),
    "holes": lambda c: c.a.holes(),
    "hulls": lambda c: c.a.hulls(),
    "if_all": lambda c: c.a.if_all(c.p),
    "if_any": lambda c: c.a.if_any(c.p),
    "if_none": lambda c: c.a.if_none(c.p),
    "in_": lambda c: c.a.in_(c.b),
    "in_and_out": lambda c: c.a.in_and_out(c.b),
    "inside_outside_part": lambda c: c.e.inside_outside_part(c.b),
    "inside_part": lambda c: c.e.inside_part(c.b),
    "intersections": lambda c: c.e.intersections(c.eb),
    "is_edge_pairs": lambda c: c.p.is_edge_pairs(),
    "is_empty": lambda c: c.a.is_empty(),
    "is_raw": lambda c: c.a.is_raw(),
    "isolated": lambda c: c.a.isolated(0.2),
    "map_props": lambda c: c.props.map_props({"area": "A"}),
    "merge_interaction_groups": lambda c: c.a.merge_interaction_groups(),
    "merge_props": lambda c: c.props.merge_props(),
    "merged": lambda c: c.a.merged(),
    "merged_props": lambda c: c.props.merged_props(),
    "middle": lambda c: c.a.middle(),
    "move": lambda c: c.a.move(0.1, 0.2),
    "moved": lambda c: c.a.moved(0.1, 0.2),
    "multiplicity_totals": lambda c: c.a.multiplicity_totals(),
    "nets": lambda c: c.a.nets(c.net),
    "non_rectangles": lambda c: c.a.non_rectangles(),
    "non_rectilinear": lambda c: c.a.non_rectilinear(),
    "non_squares": lambda c: c.a.non_squares(),
    "not_": lambda c: c.a.not_(c.b),
    "not_covering": lambda c: c.a.not_covering(c.b),
    "not_in": lambda c: c.a.not_in(c.b),
    "not_inside": lambda c: c.a.not_inside(c.b),
    "not_overlapping": lambda c: c.a.not_overlapping(c.b),
    "notch": lambda c: c.a.notch(0.2),
    "or_": lambda c: c.a.or_(c.b),
    "outside_part": lambda c: c.e.outside_part(c.b),
    "overlap": lambda c: c.a.overlap(c.b, 0.2),
    "overlapping": lambda c: c.a.overlapping(c.b),
    "perimeter": lambda c: c.a.perimeter(),
    "polygons": lambda c: c.p.polygons(0.001),
    "pull_inside": lambda c: c.a.pull_inside(c.b),
    "pull_interacting": lambda c: c.a.pull_interacting(c.b),
    "pull_overlapping": lambda c: c.a.pull_overlapping(c.b),
    "raw": lambda c: c.a.raw(),
    "rectangles": lambda c: c.a.rectangles(),
    "rectilinear": lambda c: c.a.rectilinear(),
    "remove_props": lambda c: c.props.remove_props(),
    "rotate": lambda c: c.a.rotate(90),
    "rotated": lambda c: c.a.rotated(90),
    "rounded_corners": lambda c: c.a.rounded_corners(0.1, 0.1, 16),
    "row_vertices": lambda c: c.a.row_vertices(),
    "scaled": lambda c: c.a.scaled(2),
    "second_edges": lambda c: c.p.second_edges(),
    "select": lambda c: c.a.select([0]),
    "select_covering": lambda c: c.a.select_covering(c.b),
    "select_edges": lambda c: c.a.select_edges([0]),
    "select_if": lambda c: c.a.select_if("shape.area > 0"),
    "select_inside": lambda c: c.a.select_inside(c.b),
    "select_interacting": lambda c: c.a.select_interacting(c.b),
    "select_not_covering": lambda c: c.a.select_not_covering(c.b),
    "select_not_inside": lambda c: c.a.select_not_inside(c.b),
    "select_not_interacting": lambda c: c.a.select_not_interacting(c.b),
    "select_not_outside": lambda c: c.a.select_not_outside(c.b),
    "select_not_overlapping": lambda c: c.a.select_not_overlapping(c.b),
    "select_outside": lambda c: c.a.select_outside(c.b),
    "select_overlapping": lambda c: c.a.select_overlapping(c.b),
    "select_props": lambda c: c.props.select_props("area"),
    "selected_if": lambda c: c.a.selected_if("shape.area > 0"),
    "sep": lambda c: c.a.sep(c.b, 0.2),
    "smoothed": lambda c: c.a.smoothed(0.01),
    "snap": lambda c: c.a.snap(0.01),
    "snapped": lambda c: c.a.snapped(0.01),
    "split_covering": lambda c: c.a.split_covering(c.b),
    "split_if": lambda c: c.a.split_if("shape.area > 0"),
    "split_inside": lambda c: c.a.split_inside(c.b),
    "split_interacting": lambda c: c.a.split_interacting(c.b),
    "split_outside": lambda c: c.a.split_outside(c.b),
    "split_overlapping": lambda c: c.a.split_overlapping(c.b),
    "squares": lambda c: c.a.squares(),
    "start_segments": lambda c: c.e.start_segments(0.2),
    "strange_polygon_check": lambda c: c.a.strange_polygon_check(),
    "texts": lambda c: c.t.texts("SIG*"),
    "texts_not": lambda c: c.t.texts_not("SIG*"),
    "transformed": lambda c: c.a.transformed(rotation=90, mirror=True, dx=0.1),
    "vertices_of": lambda c: c.a.vertices_of(0),
    "rows_with_vertices": lambda c: c.a.rows_with_vertices(at_least=4),
    "with_angle": lambda c: c.e.with_angle(0, 90),
    "with_area": lambda c: c.a.with_area(0, 20),
    "with_area_ratio": lambda c: c.a.with_area_ratio(0, 2),
    "with_bbox_aspect_ratio": lambda c: c.a.with_bbox_aspect_ratio(0, 2),
    "with_bbox_height": lambda c: c.a.with_bbox_height(0, 5),
    "with_bbox_max": lambda c: c.a.with_bbox_max(0, 5),
    "with_bbox_min": lambda c: c.a.with_bbox_min(0, 5),
    "with_bbox_width": lambda c: c.a.with_bbox_width(0, 5),
    "with_density": lambda c: c.a.with_density(0, 1, tile_size=4),
    "with_distance": lambda c: c.p.with_distance(0, 4),
    "with_holes": lambda c: c.a.with_holes(0, 2),
    "with_internal_angle": lambda c: c.p.with_internal_angle(0, 180),
    "with_perimeter": lambda c: c.a.with_perimeter(0, 30),
    "with_relative_height": lambda c: c.a.with_relative_height(0, 2),
    "without_area": lambda c: c.a.without_area(0, 20),
    "without_area_ratio": lambda c: c.a.without_area_ratio(1.5),
    "without_bbox_aspect_ratio": lambda c: c.a.without_bbox_aspect_ratio(0, 2),
    "without_bbox_height": lambda c: c.a.without_bbox_height(0, 5),
    "without_bbox_max": lambda c: c.a.without_bbox_max(0, 5),
    "without_bbox_min": lambda c: c.a.without_bbox_min(0, 5),
    "without_bbox_width": lambda c: c.a.without_bbox_width(0, 5),
    "without_density": lambda c: c.a.without_density(0, 1, tile_size=4),
    "without_distance": lambda c: c.p.without_distance(0, 4),
    "without_holes": lambda c: c.a.without_holes(0, 2),
    "without_internal_angle": lambda c: c.p.without_internal_angle(0, 180),
    "without_length": lambda c: c.e.without_length(0.1, 5),
    "without_perimeter": lambda c: c.a.without_perimeter(0, 30),
    "without_relative_height": lambda c: c.a.without_relative_height(0, 2),
    "xor": lambda c: c.a.xor(c.b),
    "__and__": lambda c: c.a & c.b,
    "__or__": lambda c: c.a | c.b,
    "__sub__": lambda c: c.a - c.b,
    "__add__": lambda c: c.a + c.b,
    "__eq__": lambda c: c.a == c.b,
    "__ne__": lambda c: c.a != c.b,
    "__len__": lambda c: len(c.a),
    "Connectivity.__init__": lambda c: davinci.Connectivity(c.layout),
    "Connectivity.connect": lambda c: c.net.connect(c.a, c.b),
    "Connectivity.connect_global": lambda c: c.net.connect_global(c.a, "VSS"),
    "Connectivity.soft_connect": lambda c: c.net.soft_connect(c.a, c.b),
    "Connectivity.soft_connect_global": lambda c: c.net.soft_connect_global(c.a, "VSS"),
    "Connectivity.connect_implicit": lambda c: c.net.connect_implicit("SIG*"),
    "Connectivity.connect_explicit": lambda c: c.net.connect_explicit(["SIG", "VSS"]),
    "Connectivity.top_level": lambda c: c.net.top_level(True),
    "Connectivity.name_prefix": lambda c: c.net.name_prefix("n"),
    "Connectivity.clear_connections": lambda c: c.net.clear_connections(),
    "Connectivity.cache_rule_pairs": lambda c: c.net.cache_rule_pairs(True),
    "Connectivity.extract": lambda c: c.net.extract(),
    "Connectivity.nets": lambda c: c.net.nets(c.a),
    "Connectivity.antenna_check": lambda c: c.net.antenna_check(c.a, c.b, 2),
    "Connectivity.evaluate_nets": lambda c: c.net.evaluate_nets(c.a, {"m": c.b}, "1"),
    "Layout.__init__": lambda c: davinci.Layout(str(c.path)),
    "Layout.read_layer": lambda c: c.layout.read_layer(4, 0),
    "Layout.read_labels": lambda c: c.layout.read_labels(3, 0),
    "Layout.extent": lambda c: c.layout.extent,
    "Layout.connectivity": lambda c: c.layout.connectivity(),
    "report": lambda c: declare_report(str(c.directory / "other.lyrdb"), c.layout),
    "report.save": lambda c: c.report.save(),
    "width.projection": lambda c: c.a.width(0.2, davinci.projection),
    "width.negative": lambda c: c.a.width(0.2, davinci.negative),
    "width.projection_limits": lambda c: c.a.width(0.2, davinci.projection_limits(0, 2)),
    "width.edge": lambda c: c.e.width(0.2),
    "space.square": lambda c: c.a.space(0.2, davinci.square),
    "space.transparent": lambda c: c.a.space(0.2, davinci.transparent),
    "separation.edge": lambda c: c.e.separation(c.eb, 0.2),
    "separation.props_ne": lambda c: c.net_a.separation(c.net_b, 0.2, davinci.props_ne),
    "sized.anisotropic": lambda c: c.a.sized(0.1, 0.2),
    "sized.square_limit": lambda c: c.a.sized(0.1, davinci.square_limit),
    "merged.overlap": lambda c: c.a.merged(2),
    "interacting.counts": lambda c: c.a.interacting(c.b, 1, 3),
    "with_area.exact": lambda c: c.a.with_area(3),
    "with_length.pairs": lambda c: c.p.with_length(0, 4, both=True),
    "with_angle.ortho": lambda c: c.e.with_angle(davinci.ortho),
    "texts.boxes": lambda c: c.t.texts("SIG*", davinci.as_boxes),
    "fill.exclude": lambda c: c.a.fill((0, 0, 0.2, 0.2), 0.5, 0.5, exclude=c.b),
    "output.notes": lambda c: c.props.output("NOTES", notes="note"),
    "with_density.options": lambda c: c.a.with_density(
        0, 1, davinci.tile_size(4), davinci.tile_step(4)),
    "to_edges.pairs": lambda c: c.p.to_edges(),
    "width.empty": lambda c: c.empty.width(0.2),
}


def case_names():
    """Order the full matrix by measured deck usage, then name."""
    priority = {name: i for i, name in enumerate(DECK_PRIORITY)}
    return sorted(CASES, key=lambda n: (priority.get(n, len(priority)), n))


def build_layout(directory, kind):
    """Write tiny GDS fixtures using the engine test builder, with no oracle run."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    body = (g.boundary(1, 0, [(0, 0), (3000, 0), (3000, 1000), (0, 1000)])
            + g.boundary(1, 0, [(3300, 0), (4500, 0), (4100, 1300)])
            + g.boundary(2, 0, [(500, -100), (2000, -100), (2000, 1500), (500, 1500)])
            + g.text(3, 0, 1000, 500, "SIG")
            + g.boundary(4, 0, [(0, 0), (1000, 0), (1000, 1000), (0, 1000)]))
    if kind == "flat":
        cells = g.structure("TOP", body)
    else:
        # Four levels, all eight quarter-turn/mirror orientations, repeated
        # references and an array. Several placements overlap or abut.
        leaf = g.structure("LEAF", body)
        mid = g.structure("MID", b"".join(
            g.sref("LEAF", i * 4000, mirror * 5000,
                   angle=angle, reflect=bool(mirror))
            for mirror in range(2) for i, angle in enumerate((0, 90, 180, 270))))
        nest = g.structure("NEST", g.sref("MID", 0, 0))
        top = g.structure("TOP", g.sref("NEST", 0, 0)
                          + g.aref("NEST", 3000, 0, 2, 1, 20000, 20000))
        cells = leaf + mid + nest + top
    path = directory / f"{kind}.gds"
    path.write_bytes(g.library(cells))
    return path


def operands(directory, kind):
    """Prepare fresh operands outside counting; every measured case is eager."""
    import numpy as np
    from davinci.props import Props

    path = build_layout(directory, kind)
    layout = davinci.Layout(str(path))
    a, b = layout.read_layer(1), layout.read_layer(2)
    e, eb = a.to_edges(), b.to_edges()
    p = a.width(4)
    net = layout.connectivity()
    net.connect(a, b)
    net.connect(a, layout.read_labels(3))
    report = declare_report(str(Path(directory) / "coverage.lyrdb"), layout)
    props = copy.copy(a)
    props._props = Props(a.size)
    props._props.put("area", 1)
    props._props.put("note", "marker")
    return SimpleNamespace(
        a=a, b=b, e=e, eb=eb, p=p, t=layout.read_labels(3), net=net,
        layout=layout, path=path, directory=Path(directory), report=report,
        props=props,
        net_a=net.nets(a), net_b=net.nets(b),
        empty=layout.read_layer(99), edge_array=e.edge_array,
        pair_array=p.edge_pair_array, expr=davinci.width < 0.2,
        x=np.array([0, 1000, 1000, 0], dtype=np.int32),
        y=np.array([0, 0, 1000, 1000], dtype=np.int32),
        sizes=np.array([4], dtype=np.int64))


def run_case(name, directory, kind):
    """Execute one complete command and return only its guard measurements."""
    previous = guard.set_mode("off")
    try:
        context = operands(directory, kind)
        guard.reset()
        guard.set_mode("count")
        with guard.command(name):
            result = CASES[name](context)
        snapshot = guard.records()
        guard.set_mode("off")
        del result, context
        return snapshot
    finally:
        guard.set_mode(previous)


def _parameters():
    """Create strict, narrowly typed xfails from the checked-in backlog."""
    for name in case_names():
        for kind in ("flat", "hier"):
            reason = PYTHON_LEFT[kind].get(name)
            marks = (() if reason is None else pytest.mark.xfail(
                strict=True, raises=PythonExecutionReached, reason=reason))
            yield pytest.param(name, kind, id=f"{name}-{kind}", marks=marks)


@pytest.fixture
def native_settings():
    """One host thread on the CPU, restored after every test."""
    before = (settings.device, settings.threads)
    previous = guard.set_mode("off")
    settings.device = "cpu"
    settings.threads = 1
    yield
    guard.set_mode("off")
    settings.device, settings.threads = before
    guard.reset()
    guard.set_mode(previous)


@pytest.mark.parametrize("name,kind", list(_parameters()))
def test_commands_execute_only_native(name, kind, tmp_path, native_settings):
    """Python calls and listed missing deep routes are measured migration gaps."""
    try:
        reached = run_case(name, tmp_path, kind)
    except NotImplementedError as exc:
        reason = PYTHON_LEFT[kind].get(name, "")
        reached = guard.records()
        if (not reason.startswith("deep route unavailable:")
                or "has no deep variant yet" not in str(exc)):
            raise
        raise PythonExecutionReached({"unsupported": str(exc),
                                      "functions": reached}) from exc
    if reached:
        raise PythonExecutionReached(reached)


def test_matrix_covers_the_entire_public_surface():
    """New commands cannot silently fall outside the gate."""
    public = {name for name in dir(davinci.Layer) if not name.startswith("_")
              and (inspect.isfunction(getattr(davinci.Layer, name))
                   or inspect.ismethod(getattr(davinci.Layer, name)))}
    assert len(public) >= 161
    assert public <= CASES.keys()
    connectivity = {f"Connectivity.{name}" for name in dir(davinci.Connectivity)
                    if not name.startswith("_")
                    and inspect.isfunction(getattr(davinci.Connectivity, name))}
    assert connectivity <= CASES.keys()
    assert {"__and__", "__or__", "__sub__", "__add__", "__eq__", "__ne__", "__len__"} <= CASES.keys()
    assert all(set(left) <= CASES.keys() for left in PYTHON_LEFT.values())


def _planted(module="davinci._command_bodies.planted"):
    """Construct a small Python function with a guarded module namespace."""
    namespace = {"__name__": module}
    exec(compile("def work():\n    return 7\n", "<native-guard-test>", "exec"), namespace)
    return namespace["work"]


@pytest.mark.parametrize("module", [
    "davinci._command_bodies.planted", "davinci.unknown"])
def test_strict_stops_the_body_and_names_the_command(module, native_settings):
    """Mandatory families and future modules fail closed before executing."""
    function = _planted(module)
    guard.set_mode(1)
    with guard.command("width"):
        with pytest.raises(guard.NativeStrictError, match=module + r".work.*width"):
            function()


def test_count_keeps_results_counts_and_first_command(native_settings):
    """Count mode observes both calls and remembers only the first command."""
    function = _planted()
    guard.set_mode("count")
    for name in ("width", "space"):
        with guard.command(name):
            assert function() == 7
    snapshot = guard.records()
    assert snapshot == {"davinci._command_bodies.planted.work": {"calls": 2, "command": "width"}}
    snapshot.clear()
    assert guard.records()


def test_caught_strict_failure_keeps_monitoring_armed(native_settings):
    """A caller catching the first failure must not bypass subsequent calls."""
    function = _planted()
    guard.set_mode(1)
    for _ in range(2):
        if not hasattr(sys, "monitoring"):
            guard.set_mode(1)
        with pytest.raises(guard.NativeStrictError):
            function()
    assert guard.records()["davinci._command_bodies.planted.work"]["calls"] == 2


def test_allowed_modules_are_exact_and_mandatory_families_win(native_settings, monkeypatch):
    """Exempting a facade never exempts its descendants or implementation."""
    monkeypatch.setattr(guard, "ALLOWLIST", guard.ALLOWLIST | {"davinci._command_bodies.planted"})
    assert not guard.guarded("davinci.settings")
    assert guard.guarded("davinci.settings.future")
    assert guard.guarded("davinci._command_bodies.planted")
    assert not guard.guarded("other_package")
    guard.set_mode("count")
    assert _planted("davinci.settings")() == 7
    assert guard.records() == {}


def test_source_allowlist_matches_installation_snapshot():
    """Installed diagnostics cannot drift from the reviewable source policy."""
    path = Path(__file__).resolve().parents[1] / "native_allowlist.txt"
    modules = {line.split("#", 1)[0].strip() for line in path.read_text().splitlines()
               if line.split("#", 1)[0].strip()}
    assert modules == guard.ALLOWLIST == guard._SHIPPED_ALLOWLIST


def test_environment_is_not_read_again(native_settings, monkeypatch):
    """Tests switch the module explicitly; environment changes have no effect."""
    monkeypatch.setenv("DAVINCI_NATIVE_STRICT", "1")
    assert _planted()() == 7
    assert guard.MODE == "off"


def test_reset_and_reports(native_settings, caplog):
    """Text and logger reports expose the same function, count and command."""
    guard.set_mode("count")
    with guard.command("width"):
        _planted()()
    output = io.StringIO()
    text = guard.report(output)
    assert output.getvalue() == text
    assert "[NATIVE] davinci._command_bodies.planted.work calls=1 command='width'" in text
    with caplog.at_level(logging.WARNING, logger="davinci.native"):
        guard.log_report()
    assert text.strip() in caplog.text
    guard.reset()
    assert guard.report(io.StringIO()) == "[NATIVE] clean\n"


def test_threads_are_observed(native_settings):
    """A worker cannot hide guarded work from the process-wide counter."""
    guard.set_mode("count")
    thread = threading.Thread(target=_planted())
    thread.start()
    thread.join()
    assert guard.records()["davinci._command_bodies.planted.work"]["calls"] == 1


def test_nested_command_scopes_restore_after_errors(native_settings):
    """Scopes survive nested failures without leaking attribution."""
    guard.set_mode("count")
    with guard.command("outer"):
        with pytest.raises(ValueError):
            with guard.command("inner"):
                raise ValueError("test")
        _planted()()
    assert guard.records()["davinci._command_bodies.planted.work"]["command"] == "outer"


def test_function_identity_cannot_hide_behind_an_interface_export(native_settings):
    """Attribution follows executable globals, including inherited bodies."""
    function = _planted("davinci._command_bodies.planted")
    function.__module__ = "davinci.builders"
    guard.set_mode(1)
    with pytest.raises(guard.NativeStrictError, match="_command_bodies.planted.work"):
        function()


@pytest.mark.parametrize("name,call", [
    ("width", lambda a, b: a.width(0.2)),
    ("__and__", lambda a, b: a & b)])
def test_real_command_is_attributed_without_an_explicit_scope(
        name, call, tmp_path, native_settings, monkeypatch):
    """A deck need not add diagnostic contexts to get its command name."""
    from davinci import cpproute

    context = operands(tmp_path, "flat")
    planted = _planted()
    original = cpproute._on_route_host

    def reach_body(*args, **kwargs):
        planted()
        return original(*args, **kwargs)

    monkeypatch.setattr(cpproute, "_on_route_host", reach_body)
    guard.set_mode(1)
    try:
        with pytest.raises(guard.NativeStrictError, match="reached by .*" + name):
            call(context.a, context.b)
    finally:
        guard.set_mode("off")


def test_generator_resumption_is_guarded(native_settings):
    """Starting counting after a generator starts must still see its work."""
    namespace = {"__name__": "davinci._command_bodies.planted"}
    exec(compile("def rows():\n    yield 1\n    yield 2\n",
                 "<native-generator>", "exec"), namespace)
    generator = namespace["rows"]()
    assert next(generator) == 1
    guard.set_mode(1)
    with pytest.raises(guard.NativeStrictError, match="planted.rows"):
        next(generator)


def test_invalid_mode_does_not_detach_the_guard(native_settings):
    """A bad switch is an error and cannot silently turn strict mode off."""
    guard.set_mode(1)
    with pytest.raises(ValueError):
        guard.set_mode("invalid")
    with pytest.raises(guard.NativeStrictError):
        _planted()()


def test_layout_fixtures_keep_their_hierarchy(tmp_path, native_settings):
    """Fixture setup cannot silently flatten the hierarchical measurement."""
    flat = davinci.Layout(str(build_layout(tmp_path / "flat", "flat")))
    hier = davinci.Layout(str(build_layout(tmp_path / "hier", "hier")))
    assert flat.is_flat and flat.cell_count == 1
    assert not hier.is_flat and hier.cell_count == 4
    assert len(hier.instance_columns()["instance_id"]) == 10
    arrays = hier.array_instance_columns()
    assert len(arrays["instance_id"]) == 1
    assert int(arrays["columns"][0]) == 2
    assert int(arrays["rows"][0]) == 1
    assert len(hier.cell_trans_columns()["cell"]) >= 8


@pytest.mark.parametrize("mode", ["1", "count"])
def test_import_reads_environment_before_any_engine_functions(mode, tmp_path):
    """Load the guard alone: strict import tests need no compiled engine."""
    path = Path(guard.__file__).resolve()
    script = f'''import importlib.util
spec = importlib.util.spec_from_file_location('native_probe', {str(path)!r})
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)
ns = {{'__name__': 'davinci._command_bodies.probe'}}
exec('def work(): return 7', ns)
try:
    ns['work']()
except guard.NativeStrictError:
    assert guard.MODE == 'strict'
else:
    assert guard.MODE == 'count'
assert guard.records()['davinci._command_bodies.probe.work']['calls'] == 1
'''
    env = dict(os.environ, DAVINCI_NATIVE_STRICT=mode, OMP_NUM_THREADS="1")
    result = subprocess.run([sys.executable, "-c", script], env=env,
                            capture_output=True, text=True, timeout=30, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "[NATIVE] davinci._command_bodies.probe.work calls=1" in result.stderr
