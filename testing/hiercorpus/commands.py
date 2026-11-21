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
"""Explicit public-command inventory and representative, bounded arguments.

The registry coverage test fails when a public Layer command is added without
a case. Receivers are read afresh: mutating calls cannot contaminate a neighbour.
"""

import operator
from dataclasses import dataclass, field

import davinci


@dataclass(frozen=True)
class Command:
    name: str
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)
    target: str = "polygon"
    other: bool = False
    oracle: str = ""
    klargs: tuple = ()


COMMANDS = []

# These polygon results are consumed as covered area. Keep exact markers for
# selections, raw/representation APIs, edges and edge-pair error markers.
AREA_COMMANDS = frozenset("and_ or_ xor not_ andnot __and__ __or__ __xor__ __sub__ "
                          "__add__ merged sized pull_inside pull_interacting pull_overlapping "
                          "merge_props merged_props extended extended_in extended_out polygons".split())


def _add(names, args=(), *, target="polygon", other=False, oracle=False,
         klargs=None, kwargs=None):
    for name in names.split():
        COMMANDS.append(Command(name, args, kwargs or {}, target, other,
                                name if oracle else "", args if klargs is None else klargs))


_add("and_ or_ xor not_ andnot in_ not_in in_and_out join", other=True, oracle=True)
_add("inside_outside_part inside_part outside_part", other=True, target="edge", oracle=True)
_add("intersections", other=True, target="edge_both", oracle=True)
_add("inside outside interacting not_interacting overlapping not_overlapping "
     "covering not_covering not_inside not_outside pull_inside pull_interacting "
     "pull_overlapping", other=True, oracle=True)
_add("select_inside select_outside select_interacting select_not_interacting "
     "select_overlapping select_not_overlapping select_covering select_not_covering "
     "select_not_inside select_not_outside split_inside split_outside "
     "split_interacting split_overlapping split_covering", other=True, oracle=True)
_add("merged", oracle=True)
_add("raw flatten is_raw is_edge_pairs")
_add("as_flat", target="special")
_add("is_empty count area perimeter", oracle=True)
_add("rectangles non_rectangles rectilinear non_rectilinear squares non_squares "
     "holes hulls extents", oracle=True)
_add("to_edges", oracle=True)
_add("middle")
_add("sized", (0.017,), oracle=True, klargs=(17,))
_add("width space notch isolated", (0.15,), oracle=True, klargs=(150,))
_add("separation sep overlap enclosing enclosed", (0.15,), other=True,
     oracle=True, klargs=(150,))
_add("ongrid", (0.005, 0.007), oracle=True, klargs=(5, 7))
_add("strange_polygon_check", oracle=True)
_add("with_area without_area", (0.02, 0.3), oracle=True, klargs=(20000, 300000))
_add("with_perimeter without_perimeter", (0.5, 3.0), oracle=True, klargs=(500, 3000))
_add("with_bbox_width without_bbox_width with_bbox_height without_bbox_height "
     "with_bbox_min without_bbox_min with_bbox_max without_bbox_max",
     (0.1, 0.8), oracle=True, klargs=(100, 800))
_add("with_bbox_aspect_ratio without_bbox_aspect_ratio bbox_aspect_ratio "
     "with_area_ratio without_area_ratio area_ratio", (1.0, 3.0), oracle=True)
_add("with_holes without_holes", (1, 3), oracle=True)
_add("with_relative_height without_relative_height", (0.1, 0.9), oracle=True)
_add("with_internal_angle without_internal_angle", (80, 100), target="pair", oracle=True)
_add("corners", (-90,), oracle=True)
_add("with_angle without_angle", (0, 46), target="edge", oracle=True)
_add("with_length without_length", (0.1, 0.8), target="edge", oracle=True,
     klargs=(100, 800))
_add("centers start_segments end_segments", (0.05,), target="edge",
     oracle=True, klargs=(50, 0.0))
_add("extended_in extended_out", (0.02,), target="edge", oracle=True, klargs=(20,))
_add("extended", (0.01, 0.02, 0.03, 0.04), target="edge", oracle=True,
     klargs=(10, 20, 30, 40, False))
_add("first_edges second_edges", target="pair", oracle=True)
_add("polygons", (0.001,), target="pair", oracle=True, klargs=(1,))
_add("with_distance without_distance", (0.01, 0.1), target="pair", oracle=True, klargs=(10, 100))
_add("extent_refs", (0.25, 0.25, 0.75, 0.75), oracle=True,
     klargs=(0.25, 0.25, 0.75, 0.75, 0, 0))
_add("moved move", (0.017, -0.019), oracle=True, klargs=(17, -19))
_add("rotated rotate", (90,), oracle=True)
_add("scaled", (1.5,), oracle=True)
_add("transformed", kwargs=dict(rotation=90, mirror=True, dx=0.017, dy=-0.019), oracle=True)
_add("snapped snap", (0.005, 0.007), oracle=True, klargs=(5, 7))
_add("rounded_corners", (0.02, 0.03, 16), oracle=True, klargs=(20, 30, 16))
_add("smoothed", (0.005,), oracle=True, klargs=(5, False))
_add("evaluate", ("put('tag', 7)",))
_add("selected_if select_if split_if", ("shape.area > 0.05",))
_add("map_props", ({"tag": "renamed"},), target="annotated")
_add("remove_props merged_props merge_props", target="annotated")
_add("select_props", ("tag",), target="annotated")
_add("if_all if_any if_none", target="condition")
_add("texts texts_not", ("signal*", davinci.as_boxes), target="text")
_add("with_density without_density", (0.1, 0.9),
     kwargs=dict(tile_size=(1.0, 1.0), tile_origin=(0, 0), tile_count=(2, 2)))
_add("fill fill_with_left", ((0, 0, 0.1, 0.1),), target="window",
     kwargs=dict(hstep=(0.2, 0), vstep=(0, 0.2), origin=(0, 0)))
_add("drc", target="expression")
_add("nets", target="connectivity")
_add("edges from_rings from_vertices from_edge_array from_edge_pairs "
     "row_vertices vertices_of rows_with_vertices select select_edges hier_count multiplicity_totals "
     "output forget", target="special")
_add("find_polygon_interactions find_interaction_groups merge_interaction_groups",
     target="special", oracle=True)

OPERATORS = {"__and__": operator.and_, "__or__": operator.or_,
             "__xor__": operator.xor, "__sub__": operator.sub,
             "__add__": operator.add, "__eq__": operator.eq,
             "__ne__": operator.ne}
for _name in OPERATORS:
    COMMANDS.append(Command(_name, target="operator"))


def layers(layout):
    return layout.read_layer(1, 0), layout.read_layer(8, 0)


def connectivity(layout):
    conn = davinci.Connectivity(layout)
    gate = layout.read_layer(5, 0)
    cont, metal = layout.read_layer(6, 0), layout.read_layer(8, 0)
    via, upper = layout.read_layer(19, 0), layout.read_layer(10, 0)
    conn.connect(gate, cont)
    conn.connect(cont, metal)
    conn.connect(metal, via)
    conn.connect(via, upper)
    return conn, gate, metal


def run(command, layout, root):
    """Execute a registry entry on freshly read inputs, preserving hierarchy."""
    if command.target == "connectivity":
        conn, _, metal = connectivity(layout)
        return metal.nets(conn)
    a, b = layers(layout)
    target = command.target
    if target == "operator":
        return OPERATORS[command.name](a, b)
    if target == "special":
        return special(command.name, a, root)
    if target in ("edge", "edge_both"):
        a = a.to_edges()
        if target == "edge_both":
            b = b.to_edges()
    elif target == "pair":
        a = a.width(0.15)
    elif target == "annotated":
        a = a.evaluate("put('tag', 7)")
    elif target == "condition":
        import numpy as np
        a = a.raw()
        return getattr(a, command.name)(a.select(np.arange(a.size, dtype=np.int64)))
    elif target == "text":
        a = layout.read_labels(8, 25)
    elif target == "window":
        # Clip before lattice enumeration, including int32-extreme cases.
        import numpy as np
        a = a & davinci.Layer.from_vertices(201, 0, np.array([0, 2000, 2000, 0], dtype=np.int32),
                                            np.array([0, 0, 2000, 2000], dtype=np.int32),
                                            np.array([4], dtype=np.int64), layout=layout)
    elif target == "expression":
        return a.drc(davinci.drcexpr.width < 0.15)
    args = ((b,) if command.other else ()) + command.args
    result = getattr(a, command.name)(*args, **command.kwargs)
    return a if result is None else result


def as_flat_contract(a):
    """Check ``as_flat``'s routing contract, then return the flat rows it stands for.

    ``as_flat`` is the flat route's own view: above
    ``settings.flat_ratio_force_flattening`` it flattens (once, cached), at or
    below it it refuses by name before touching a vertex -- it never flattens a
    deep layer behind the caller's back. ``flatten()`` is the explicit
    projection at any ratio. So a deep receiver must refuse with the ratio in
    the message, and its ``flatten()`` must equal the flat twin's ``as_flat``;
    every other receiver must answer, with one view however often it is asked.
    """
    import pytest
    from davinci.settings import settings

    ratio = a.flatness_ratio
    if ratio <= settings.flat_ratio_force_flattening:
        with pytest.raises(NotImplementedError, match=r"flatness ratio of .* at or below"):
            a.as_flat()
        return a.flatten()
    flat = a.as_flat()
    assert flat is a.as_flat(), "the flat view is built once per layer"
    return flat


def special(name, a, root):
    """Representation APIs have explicitly different deep and flat contracts."""
    import numpy as np

    if name == "forget":
        a.forget()
        return a.valid
    if name == "as_flat":
        return as_flat_contract(a)
    if name == "output":
        from davinci.report import report
        rep = report(str(root / "output.lyrdb"), a.layout, threads=1)
        a.output("corpus", "corpus")
        rep.save()
        return a
    if name in ("find_polygon_interactions", "find_interaction_groups",
                "merge_interaction_groups"):
        from davinci._native_builders import deep_owner

        if name != "merge_interaction_groups":
            getattr(a, name)()
        # Resolve the returned interaction table, then wrap those actual rings.
        # A separate routed merged() could bypass the table under test.
        data = a.merge_interaction_groups()
        if not len(data["sizes"]):
            assert not len(data["x"]) and not len(data["y"])
            return a.select(np.empty(0, dtype=np.int64))
        return deep_owner(a, data["cell_trans_id"],
                          (data["x"], data["y"], data["sizes"]), compress=False)
    if name == "multiplicity_totals":
        return a.multiplicity_totals()
    if name == "rows_with_vertices":
        assert np.array_equal(a.rows_with_vertices(exactly=4), np.nonzero(np.asarray(a.sizes) == 4)[0])
        flat = a.flatten()
        return flat.select(flat.rows_with_vertices(at_least=4))
    if name == "hier_count":
        assert a.hier_count() == a.size
        return a.count()  # Compare the projection, not the stored-row counts.
    if name == "select":
        return a.select(np.arange(a.size, dtype=np.int64))
    if name == "select_edges":
        return a.select_edges(np.arange(int(a.sizes.sum()), dtype=np.int64))
    if name in ("from_edge_array", "from_edge_pairs"):
        source = a.flatten().to_edges() if name == "from_edge_array" else a.flatten().width(0.15)
        array = source.edge_array if name == "from_edge_array" else source.edge_pair_array
        return getattr(davinci.Layer, name)(source, array)
    flat = a.flatten()
    if name == "edges":
        cols = flat.edges()
        return sorted(tuple(map(int, row)) for row in zip(*cols))
    x, y, sizes, _ = flat.row_vertices()
    if name == "from_rings":
        return davinci.Layer.from_rings(a, x, y, sizes)
    if name == "from_vertices":
        return davinci.Layer.from_vertices(1, 0, x, y, sizes, layout=a.layout)
    if name in ("row_vertices", "vertices_of"):
        # Array/row indices refer to storage. Compare their projected rings.
        if name == "vertices_of":
            for i in range(flat.size):
                flat.vertices_of(i)
        return davinci.Layer.from_rings(a, x, y, sizes)
    raise AssertionError(name)
