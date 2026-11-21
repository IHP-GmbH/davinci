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
"""Integer marker multisets and explicit polygon coverage comparisons."""

import functools
import re
import tempfile
import xml.etree.ElementTree as ET
from decimal import Decimal
from pathlib import Path

import klayout.db as db


def polygon(poly):
    """Normalize contour start, winding and collinear seams, keeping holes.

    A keyhole is normalized one marker at a time, never by unioning different
    markers. Duplicate markers and one-dbu differences therefore survive.
    """
    return tuple(sorted(db.Polygon(p).to_s() for p in db.Region(poly).merged().each()))


def edge(e):
    return (e.x1, e.y1, e.x2, e.y2)


def pair(first, second, symmetric):
    if symmetric:
        first, second = sorted((first, second), key=lambda e: (e[1], e[0], e[3], e[2]))
    return (first, second, bool(symmetric))


def _geometry(value, dbu, transform):
    kind, body = value.split(": ", 1)

    def integer(match):
        number = Decimal(match.group()) * dbu
        assert number == number.to_integral_value(), ("off-dbu report value", value)
        return str(int(number))

    body = re.sub(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", integer, body)
    if kind == "polygon":
        return polygon(db.Polygon.from_s(body).transformed(transform))
    if kind == "edge":
        return edge(db.Edge.from_s(body).transformed(transform))
    if kind == "edge-pair":
        first, second = re.split(r"[|/]", body)
        return pair(edge(db.Edge.from_s(first).transformed(transform)),
                    edge(db.Edge.from_s(second).transformed(transform)), "|" in body)
    raise AssertionError(("unknown report geometry", value))


def marker_rows(layer, properties=True, provenance=False):
    """Use the public export to project rows; do not call guarded as_flat().

    Deep selections intentionally cannot use ``as_flat``. The report projects
    their placements, preserves duplicates and represents each coordinate as
    a decimal. Parsing with Decimal recovers integer dbu without float error.
    """
    with tempfile.TemporaryDirectory(prefix="hier_markers_") as root:
        rows = report_rows(layer, Path(root) / "markers.lyrdb", provenance=provenance)
    if provenance:
        return rows
    marks = []
    for values in rows:
        mark = values[0]
        if properties:
            mark = (mark, tuple(sorted(values[1:])))
        marks.append(mark)
    return marks


def merged_polygons(rows, properties):
    """Union covered area within each property group, retaining holes and dbu.

    Only polygon commands in the area allowlist use this contract. Other
    commands retain their exact fragmentation and duplicates.
    """
    groups = {}
    for row in rows:
        contours, props = row if properties else (row, ())
        region = groups.setdefault(props, db.Region())
        for contour in contours:
            region.insert(db.Polygon.from_s(contour))
    return sorted((polygon(p), props) if properties else polygon(p)
                  for props, region in groups.items() for p in region.merged().each())


def snapshot(answer, properties=True, merged=False):
    """Convert a layer, split answer, or scalar to an exact comparable value."""
    if hasattr(answer, "lay_type"):
        kind = answer.lay_type.removesuffix("_ref")
        rows = marker_rows(answer, properties)
        if merged and kind == "polygon":
            rows = merged_polygons(rows, properties)
        return (kind, sorted(rows))
    if isinstance(answer, (tuple, list)):
        return tuple(snapshot(a, properties, merged) for a in answer)
    if isinstance(answer, dict):
        return tuple((k, snapshot(v, properties, merged)) for k, v in sorted(answer.items()))
    if hasattr(answer, "record"):
        return answer.record()
    if hasattr(answer, "item"):
        return answer.item()
    return answer


def kl_snapshot(answer, merged=False):
    if isinstance(answer, db.Region):
        # Project the deep result first: merging its scaled generated shapes
        # directly can hit an upstream PolygonRef assertion.
        region = db.Region([db.Polygon(p) for p in answer.each()]).merged() if merged else answer
        return ("polygon", sorted(polygon(p) for p in region.each()))
    if isinstance(answer, db.Edges):
        return ("edge", sorted(edge(e) for e in answer.each()))
    if isinstance(answer, db.EdgePairs):
        return ("edge_pair", sorted(pair(edge(p.first), edge(p.second), p.symmetric)
                                    for p in answer.each()))
    if isinstance(answer, (tuple, list)):
        return tuple(kl_snapshot(a, merged) for a in answer)
    return answer


def difference(got, want, prefix="answer"):
    """First differing marker/index, small enough for a strict xfail reason."""
    if type(got) is not type(want):
        return f"{prefix}: {type(got).__name__} != {type(want).__name__}"
    if isinstance(got, str) and isinstance(want, str):
        start = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
        return f"{prefix} at character {start}: {got[max(0, start-30):start+120]!r} != {want[max(0, start-30):start+120]!r}"
    if isinstance(got, (list, tuple)):
        for i, (a, b) in enumerate(zip(got, want)):
            if a != b:
                return difference(a, b, f"{prefix}[{i}]")
        if len(got) != len(want):
            i = min(len(got), len(want))
            return f"{prefix}[{i}]: {repr(got[i:i+1])[:180]} != {repr(want[i:i+1])[:180]} (length {len(got)} != {len(want)})"
    return f"{prefix}: {repr(got)[:180]} != {repr(want)[:180]}"


def assert_equal(got, want):
    if got != want:
        raise AssertionError(difference(got, want))


#: Worker threads of the store that runs every flattened comparison.
COMPARE_THREADS = 4
#: The per-edge tolerance of the polygon NOT step, in dbu: a difference that
#: vanishes when shrunk by this much (a sliver up to twice as wide) is waived,
#: as in the deck-level gate's NOT step. Edges and edge pairs use no tolerance.
POLYGON_TOLERANCE = 1


def _engine_geometry(answer):
    """The engine's flattened markers: its report rows projected to the top.

    Returns
    -------
    tuple
        ``(kind, items)``: ``"polygon"`` with ``db.Polygon`` items, ``"edge"``
        with ``db.Edge`` items or ``"edge_pair"`` with ``db.EdgePair`` items.
    """
    kind = answer.lay_type.removesuffix("_ref")
    rows = marker_rows(answer, properties=False)
    if kind == "polygon":
        return kind, [db.Polygon.from_s(c) for contours in rows for c in contours]
    if kind == "edge":
        return kind, [db.Edge(*r) for r in rows]
    if kind == "edge_pair":
        return kind, [db.EdgePair(db.Edge(*a), db.Edge(*b), sym) for a, b, sym in rows]
    raise AssertionError(("no flattened geometry for", kind))


def _reference_geometry(answer):
    """The reference's flattened markers, same form as ``_engine_geometry``."""
    answer.flatten()
    if isinstance(answer, db.Region):
        return "polygon", [db.Polygon(p) for p in answer.each()]
    if isinstance(answer, db.Edges):
        return "edge", list(answer.each())
    if isinstance(answer, db.EdgePairs):
        return "edge_pair", list(answer.each())
    raise AssertionError(("no flattened geometry for", type(answer).__name__))


class _FlatPair:
    """Both flattened answers as layers of one cell, read through a threaded store.

    The two collections are compared as shapes of a single flat cell, so the
    store's deep operations see exactly the flattened geometry.
    """

    def __init__(self, items_a, items_b):
        self.layout = db.Layout()
        self.layout.dbu = 0.001
        top = self.layout.create_cell("TOP")
        self.layers = []
        for n, items in enumerate((items_a, items_b)):
            index = self.layout.layer(n + 1, 0)
            shapes = top.shapes(index)
            for item in items:
                shapes.insert(item)
            self.layers.append(index)
        self.store = db.DeepShapeStore()
        self.store.threads = COMPARE_THREADS
        self.top = top

    def iterator(self, side):
        return self.top.begin_shapes_rec(self.layers[side])

    def regions(self):
        return [db.Region(self.iterator(s), self.store) for s in (0, 1)]

    def edges(self):
        out = []
        for s in (0, 1):
            e = db.Edges(self.iterator(s), self.store)
            e.merged_semantics = False
            out.append(e)
        return out

    def edge_pairs(self):
        return [db.EdgePairs(self.iterator(s), self.store) for s in (0, 1)]


def _open(region, tolerance):
    """Split a difference into (survivors, waived) by opening it by ``tolerance``."""
    if tolerance <= 0 or region.is_empty():
        return region, db.Region()
    core = region.sized(-tolerance)
    return region.interacting(core), region.not_interacting(core)


def _sample(collection):
    return [str(x) for x in list(collection.each())[:2]]


#: Edge-pair commands that are distance checks: judged by interaction only, as
#: the deck gate judges a distance rule. Every other edge or edge-pair answer is
#: an exact class and also gets the directed edge NOT step.
DISTANCE_CHECKS = frozenset("width space notch isolated separation sep overlap "
                            "enclosing enclosed".split())
#: The directed edge NOT step's tolerance, in dbu: a difference edge lying
#: within this distance of a same-direction reference edge is waived.
EDGE_TOLERANCE = 1


def _forward(e):
    """Whether an edge runs in the canonical half of directions (+x, or +y on a vertical)."""
    return e.x2 > e.x1 or (e.x2 == e.x1 and e.y2 > e.y1)


def _edge_pools(kind, items):
    """Directed edge pools of a flattened answer, keyed (pool, direction).

    Edges form one pool. An asymmetric pair keeps its first and second edges
    apart (the command orders them); a symmetric pair's two edges join one
    unordered pool. Each pool splits by direction, because KLayout's edge
    booleans ignore direction: a reversed edge must land in the other class.
    """
    pools = {}
    for item in items:
        if kind == "edge":
            parts = (("edges", item),)
        elif item.symmetric:
            parts = (("either side", item.first), ("either side", item.second))
        else:
            parts = (("first", item.first), ("second", item.second))
        for pool, e in parts:
            pools.setdefault((pool, _forward(e)), []).append(e)
    return pools


def _directed_difference(kind, items_a, items_b):
    """Step 2: the directed edge NOT both ways per pool; None when equal.

    Within each (pool, direction) both sides are merged edges of one flat cell
    in a threaded store; ``a - b`` and ``b - a`` must be empty except for parts
    displaced by at most ``EDGE_TOLERANCE`` from the other side's edges: inside
    a band around them that reaches the tolerance past each end and one dbu
    more than the tolerance to each side (the band's boundary counts as outside).
    """
    pools_a, pools_b = _edge_pools(kind, items_a), _edge_pools(kind, items_b)
    along, across = EDGE_TOLERANCE, EDGE_TOLERANCE + 1
    for key in sorted(set(pools_a) | set(pools_b), key=str):
        pair = _FlatPair(pools_a.get(key, []), pools_b.get(key, []))
        a, b = (db.Edges(pair.iterator(s), pair.store) for s in (0, 1))
        only_a = (a - b).outside_part(b.extended(along, along, across, across, False))
        only_b = (b - a).outside_part(a.extended(along, along, across, across, False))
        if not (only_a.is_empty() and only_b.is_empty()):
            pool, forward = key
            return (f"flattened directed edge NOT ({pool}, {'forward' if forward else 'reverse'} edges): "
                    f"engine-only length {only_a.length()} {_sample(only_a)}, "
                    f"reference-only length {only_b.length()} {_sample(only_b)}")
    return None


def _interaction_difference(kind, pair):
    """Step 1: NOT INTERACT both ways, marker by marker; None when equal."""
    a, b = pair.edges() if kind == "edge" else pair.edge_pairs()
    if kind == "edge":
        only_a, only_b = a.not_interacting(b), b.not_interacting(a)
    else:
        only_a, only_b = a.not_interacting(b.edges()), b.not_interacting(a.edges())
    if only_a.is_empty() and only_b.is_empty():
        return None
    return (f"flattened NOT INTERACT: {only_a.count()} engine {kind} markers touch no reference "
            f"marker {_sample(only_a)}, {only_b.count()} reference markers touch no engine marker "
            f"{_sample(only_b)}")


def flat_difference(got, want, prefix="answer", exact=True):
    """Compare flattened geometry; return None when equal, else a short reason.

    Polygon answers: NOT both ways (``got - want``, ``want - got``) after the
    1-dbu opening; the reason says whether anything was waived. Edge and
    edge-pair answers: step 1, NOT INTERACT both ways, marker by marker -- an
    engine marker touching no reference marker, or the reverse; step 2, when
    ``exact`` (every command but a distance check), the directed edge NOT both
    ways (``_directed_difference``). Scalars and other values compare exactly.
    ``got`` is an engine answer, ``want`` a reference answer (a deep Region /
    Edges / EdgePairs, a tuple of them, or a value).
    """
    if hasattr(got, "lay_type"):
        if not isinstance(want, (db.Region, db.Edges, db.EdgePairs)):
            return f"{prefix}: engine layer vs reference {type(want).__name__}"
        kind_a, items_a = _engine_geometry(got)
        kind_b, items_b = _reference_geometry(want)
        if kind_a != kind_b:
            return f"{prefix}: engine {kind_a} vs reference {kind_b}"
        pair = _FlatPair(items_a, items_b)
        if kind_a == "polygon":
            a, b = pair.regions()
            only_a, waived_a = _open(a - b, POLYGON_TOLERANCE)
            only_b, waived_b = _open(b - a, POLYGON_TOLERANCE)
            if only_a.is_empty() and only_b.is_empty():
                return None
            return (f"{prefix}: flattened NOT: engine-only area {only_a.area()} dbu^2 {_sample(only_a)}, "
                    f"reference-only area {only_b.area()} dbu^2 {_sample(only_b)} "
                    f"(1-dbu waived {waived_a.area() + waived_b.area()} dbu^2)")
        reason = _interaction_difference(kind_a, pair)
        if reason is None and exact:
            reason = _directed_difference(kind_a, items_a, items_b)
        return None if reason is None else f"{prefix}: {reason}"
    if isinstance(got, (tuple, list)) and isinstance(want, (tuple, list)):
        if len(got) != len(want):
            return f"{prefix}: {len(got)} answers != {len(want)}"
        for i, (a, b) in enumerate(zip(got, want)):
            reason = flat_difference(a, b, f"{prefix}[{i}]", exact)
            if reason:
                return reason
        return None
    a, b = snapshot(got, properties=False), kl_snapshot(want)
    return None if a == b else difference(a, b, prefix)


def assert_flat_equal(got, want, command=None):
    """Raise with the flattened difference; ``command`` names the corpus command.

    A distance check (``DISTANCE_CHECKS``) is judged by interaction only; any
    other command, or none named, also gets the directed edge NOT step.
    """
    reason = flat_difference(got, want, exact=command not in DISTANCE_CHECKS)
    if reason:
        raise AssertionError(reason)


def report_snapshot(layer, path, merged=False):
    """Compare projected report content across layouts, independent of order.

    Writer stability for a fixed layout is tested by test_report.py. Cell
    traversal order changes when that layout is independently flattened.
    """
    rows = report_rows(layer, path)
    if merged and layer.lay_type.removesuffix("_ref") == "polygon":
        rows = merged_polygons([(r[0], tuple(sorted(r[1:]))) for r in rows], True)
    return sorted(rows)


def report_rows(layer, path, provenance=False):
    """Ordered report values, without sorting or discarding duplicate items."""
    from davinci.report import report

    rep = report(str(path), layer.layout, threads=1)
    rep.add_output(layer, category="corpus", description="corpus")
    rep.save()
    tree = ET.parse(path)
    placements = _placements(tree.findtext("original-file"), tree.findtext("top-cell"))
    rows = []
    for row, item in enumerate(tree.findall(".//items/item")):
        values = tuple(v.text for v in item.findall("values/value"))
        for transform, trace in placements[item.findtext("cell")]:
            record = (_geometry(values[0], int(layer.layout.dbu), transform),) + values[1:]
            rows.append((record, row, trace) if provenance else record)
    return tuple(rows)


@functools.lru_cache(maxsize=32)
def _placements(path, top_name):
    """Expand report cells through the INPUT layout, including all AREF images.

    Report references describe a navigation path to a cell. The layout holds
    its complete placement multiplicity. Item order is retained, then each
    item's instances are enumerated in the source layout's instance order.
    """
    layout = db.Layout()
    layout.read(path)
    top = layout.cell(top_name)
    result = {}
    pending = [(top, db.ICplxTrans(), {top.name: db.ICplxTrans()})]
    while pending:
        cell, trans, trace = pending.pop()
        result.setdefault(cell.name, []).append((trans, trace))
        children = []
        for inst in cell.each_inst():
            child = layout.cell(inst.cell_index)
            for placed in inst.cell_inst.each_cplx_trans():
                composed = trans * placed
                children.append((child, composed, dict(trace, **{child.name: composed})))
        pending.extend(reversed(children))
    return result


# Per-polygon measures a placement off the quarter turn does not preserve: a
# rotated box is not a box, and its bounding box is not the placed shape's. The
# deep reference takes them on the shape as its cell holds it and places the
# answer, so on the oblique family the hierarchical file and its flattened copy
# have different answers (KLayout deep gives different answers on the two files
# too). For these pairs the hierarchical answer is held to the deep reference
# instead of to the flat copy. (A magnification preserves all of them up to the
# rounding of a reference point, so the magnified family keeps the flat copy.)
# Corner markers, rounded corners, and area and perimeter are taken the same way
# (a turned box keeps its area in its cell; its rounded image does not).
FRAME_MEASURES = frozenset("extents extent_refs middle rectangles non_rectangles squares "
                           "non_squares rectilinear non_rectilinear corners rounded_corners "
                           "area perimeter".split())
BENT_FAMILIES = frozenset(("oblique",))


# A move of a deep layer goes back through each copy's placement into its cell's
# frame (rounded there) under any bent placement, magnified ones included.
DEEP_MOVES = frozenset(("moved", "move"))
MOVE_FAMILIES = frozenset(("oblique", "magnified"))


def frame_dependent(family, name):
    """Whether this family's flat copy is not an equivalent input for this command."""
    return ((family in BENT_FAMILIES and name in FRAME_MEASURES)
            or (family in MOVE_FAMILIES and name in DEEP_MOVES))


def _flat_region(snap):
    """One flat Region of a polygon snapshot's rows (contours with holes)."""
    kind, rows = snap
    assert kind == "polygon", ("frame-dependent measures answer polygons", kind)
    region = db.Region()
    for row in rows:
        for contour in (row if isinstance(row, tuple) else (row,)):
            region.insert(db.Polygon.from_s(contour))
    return region


def assert_deep_geometry(answer, oracle, command):
    """The flattened answer covers exactly the deep reference's area: NOT both ways empty.

    ``oracle`` is a deep ``Oracle`` over the hierarchical file; ``middle``,
    which has no oracle name, is the box centre reference it is defined as.
    No tolerance: these answers are exact on both sides.
    """
    if command.name == "middle":
        reference = oracle.region(1).extent_refs(0.5, 0.5, 0.5, 0.5, 1, 1)
    else:
        reference = oracle.run(command)
    if command.name in ("area", "perimeter"):
        # A scalar: equal exactly, no geometry to flatten.
        assert_equal(snapshot(answer, properties=False), reference)
        return
    got, want = _flat_region(snapshot(answer, properties=False)), _flat_region(kl_snapshot(reference))
    extra, missing = (got - want).merged(), (want - got).merged()
    if not (extra.is_empty() and missing.is_empty()):
        raise AssertionError(f"{command.name}: engine-only area {extra.area()} "
                             f"{[str(p) for p in extra.each()][:2]}, deep-only area {missing.area()} "
                             f"{[str(p) for p in missing.each()][:2]}")


# Edge generators over the cell-frame edges of an isolated receiver
# (``_port_p1_cmds.cell_frame_edges``). The deep reference measures an edge as
# its cell stores it and places the answer. A command that reads the edge's
# direction along the boundary (an anchored segment, an extrusion with different
# begin and end) therefore answers the other end of a mirrored edge than the
# flattened copy does; off the quarter turn every generated point is also rounded
# once, by the placement, instead of on the rounded placed edge. In these
# families the hierarchical answer is held to the deep reference instead of to
# the flattened copy. (Rows abut in the rows family: not isolated, so it keeps
# the placed edges and the flat copy.)
EDGE_DIRECTION_COMMANDS = frozenset(("start_segments", "end_segments", "extended"))
EDGE_ROUNDING_COMMANDS = EDGE_DIRECTION_COMMANDS | {"centers", "extended_in", "extended_out"}
MIRRORED_ISOLATED_FAMILIES = frozenset(("deep", "orientations", "offgrid", "oblique"))


def edge_frame_dependent(family, name):
    """Whether this family's flattened copy is not an equivalent input for this edge command."""
    if family in BENT_FAMILIES and name in EDGE_ROUNDING_COMMANDS:
        return True
    return family in MIRRORED_ISOLATED_FAMILIES and name in EDGE_DIRECTION_COMMANDS


def assert_deep_reference(answer, path, command):
    """The flattened answer equals the deep reference over the hierarchical ``path``.

    Same two steps as ``test_deep_reference`` (``assert_flat_equal``).
    """
    from hiercorpus.oracle import Oracle

    oracle = Oracle(path)  # The store must outlive the comparison.
    assert_flat_equal(answer, oracle.run(command), command.name)
