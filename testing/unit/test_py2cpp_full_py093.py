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
"""``drc``, the pair distance filters and the edge-pair conversions against the reference bodies (67173255).

Every body of this package is interface: ``drc`` validates its expression and routes it;
``_pair_distance_filter`` parses the window and selects the pairs, their nets and properties in
one native call; ``_host_width`` narrows two native coordinate columns; ``_pair_columns`` binds
the pairs and their owner rows; ``polygons`` builds each pair's polygon and merges it natively;
``_pair_edges`` splits one side of the pairs natively (ported earlier; the base split eight
columns one by one); ``_length_expression`` turns a length comparison into the edge filters.
Each body is compared with its 67173255 body, copied verbatim: comparisons and length forms
(every operator, and the refusals), the distance windows (exact, half-open, open, refused),
``polygons`` at zero and positive enlargement, the first, second and both edges, on owning and
selected (reference) pair layers of a flat scene and a nested one.
"""
import numpy as np
import pytest

import davinci
from davinci import _kernel, _port_p4_cmds as p4, conversions, cpproute, drcexpr
from davinci.settings import settings
from test_cpproute_distance import _reads, _rows, write_scene
from test_py2cpp_full_py092 import nested

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu():
    """The CPU run the distance tests use."""
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


def base_drc(self, expression):
    """``Mixin.drc`` at 67173255, verbatim."""
    from davinci.drcexpr import CheckExpr, LengthExpr
    from davinci.cpproute import count_route

    self._require_kind("polygon")
    if not isinstance(expression, (CheckExpr, LengthExpr)):
        raise TypeError(
            f"drc takes a davinci check expression -- "
            f"`davinci.width < 0.5`, "
            f"`davinci.enclosing(b, davinci.projection) == 0.2`, "
            f"`davinci.length > 50` -- not "
            f"{type(expression).__name__}")
    if expression.bounds is None:
        check = "length" if isinstance(expression, LengthExpr) else expression.check
        if isinstance(expression, LengthExpr):
            raise TypeError("drc: `length` needs a comparison, as in "
                            "`drc(davinci.length > 50)`")
        raise TypeError(f"drc: {check} needs a comparison, "
                        f"as in `drc(davinci.{check} < 0.5)`")
    if isinstance(expression, LengthExpr):
        result = self._length_expression(expression.bounds)
    else:
        result = p4._check_expression(self, expression)
    count_route("drc")
    return result


def base_pair_distance_filter(self, bounds, negate):
    """``Mixin._pair_distance_filter`` at 67173255, verbatim."""
    from davinci.arrays import EdgePairArray
    from davinci.cpproute import count_route
    from davinci.layer import Layer
    from davinci.props import Props

    self._require_kind("edge_pair")
    lo, hi = p4._window(bounds, self._dbu())
    props = self._props
    cols, sym, nets, selected = _kernel.port_p4_distance_filter(
        self.edge_pair_array, lo, hi, negate, self._net,
        None if props is None else props._cols)
    array = EdgePairArray(*(cols[c] for c in range(8)), symmetric=sym)  # loop-ok: eight columns
    result = Layer.from_edge_pairs(self, array)
    result._net, result._net_frame = nets, self._net_frame
    if props is not None:
        result._props = Props(result.size)
        for name, column in selected.items():  # loop-ok: property columns
            result._props.put(name, column)
    count_route("without_distance" if negate else "with_distance")
    return result


def base_host_width(cols, like, where):
    """``_host_width`` at 67173255, verbatim."""
    from davinci._kernel import facade_column

    return tuple(facade_column(c, like.dtype) for c in cols)  # loop-ok: coordinates


def base_pair_columns(self, where):
    """``EdgePairConversionMixin._pair_columns`` at 67173255, verbatim."""
    from davinci._kernel import facade_column, facade_sequence

    base = self.lay_type.removesuffix("_ref")
    if base != "edge_pair":
        raise TypeError(f"{where} takes an edge-pair layer, got {self.lay_type!r}")
    array = self.edge_pair_array
    rows = (facade_column(self.index_ref, "int64") if self.is_ref else
            facade_sequence(array.size, increment=True))
    return array, rows


def base_polygons(self, e=0):
    """``EdgePairConversionMixin.polygons`` at 67173255, verbatim (its columns by the reference bodies)."""
    from davinci._port_p8_cmds import flat_owner, signed_distance
    from davinci.cpproute import generated_layer

    array, _ = base_pair_columns(self, "polygons")
    dist = signed_distance(e, self._dbu())
    stream = _kernel.pair_polygons(
        (array.a_x1, array.a_y1, array.a_x2, array.a_y2),
        (array.b_x1, array.b_y1, array.b_x2, array.b_y2), dist)
    if stream is None:
        raise OverflowError("polygons: pair coordinates or enlargement outside the supported range")
    x, y = base_host_width(stream[:2], array.a_x1, "polygons")
    sizes = _kernel.facade_column(stream[2], "int64")
    answer = generated_layer(self, (x, y, sizes))
    if answer is not None:
        return answer
    region = _kernel.Region.from_rings(0, x, y, sizes, merge=True)
    merged = flat_owner(self, *region.rings())
    merged._raw_rows = (x, y, sizes)
    merged._clean = True
    return merged


def base_pair_edges(self, where, which):
    """``EdgePairConversionMixin._pair_edges`` at 67173255, verbatim (its columns by the reference body)."""
    from davinci.arrays import EdgeArray
    from davinci._kernel import facade_split_pairs
    from davinci.layer import Layer

    array, rows = base_pair_columns(self, where)
    columns = (array.a_x1, array.a_y1, array.a_x2, array.a_y2,
               array.b_x1, array.b_y1, array.b_x2, array.b_y2)
    cols = facade_split_pairs(columns, array.symmetric, rows, which)
    return Layer.from_edge_array(self, EdgeArray(*cols))


def base_length_expression(self, bounds):
    """``DrcExprMixin._length_expression`` at 67173255, verbatim."""
    from fractions import Fraction

    dbu = self._dbu()
    below, start = bounds.limits_dbu(dbu)
    lo = None if start is None else Fraction(start, dbu)
    hi = None if below is None else Fraction(below, dbu)
    edges = self.to_edges()
    if not bounds.mode_or:
        return edges.with_length(lo, hi)
    # `!=` IS A UNION, not a window: the edges shorter than the
    # value joined with the ones longer than it. `without_length`
    # would answer the same set only because the window is
    # degenerate, so it is written as the union it is.
    return edges.with_length(None, hi).join(edges.with_length(lo, None))


METHODS = ((p4.Mixin, "drc", base_drc), (p4.Mixin, "_pair_distance_filter", base_pair_distance_filter),
           (conversions.EdgePairConversionMixin, "_pair_columns", base_pair_columns),
           (conversions.EdgePairConversionMixin, "_pair_edges", base_pair_edges),
           (drcexpr.DrcExprMixin, "_length_expression", base_length_expression))
PAIRS = ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2", "symmetric")


def reference_bodies(patch):
    """Put the 67173255 bodies in place; ``polygons`` keeps its route dispatcher (a routed command)."""
    for owner, name, body in METHODS:  # loop-ok: the reference bodies
        patch.setattr(owner, name, body)
    if "polygons" in cpproute._ORIGINAL:
        # a product receiver is still routed, and a declined route falls back to the reference body
        patch.setattr(conversions.EdgePairConversionMixin, "polygons", cpproute._dispatcher("polygons", base_polygons))
        patch.setitem(cpproute._ORIGINAL, "polygons", base_polygons)
    else:
        patch.setattr(conversions.EdgePairConversionMixin, "polygons", base_polygons)
    patch.setattr(conversions, "_host_width", base_host_width)


def summary(layer):
    """A layer's kind, rows (merged rings for polygons) and owner rows."""
    kind = layer.lay_type.removesuffix("_ref")
    if kind == "polygon":
        rings = cpproute.CppLayer.adopt(layer)._cpp_region().rings()
        return layer.lay_type, layer.size, [np.asarray(c).tolist() for c in rings]  # loop-ok: three columns
    owners = np.asarray(layer.edge_array.poly_id).tolist() if kind == "edge" else None
    return layer.lay_type, _rows(layer), owners


def outcome(run):
    try:
        return summary(run())
    except Exception as failure:  # the refusals compared, class and text
        return "raised", type(failure).__name__, str(failure)


def scene(folder, form):
    folder.mkdir(parents=True, exist_ok=True)
    path = str(folder / "scene.gds")
    write_scene(path) if form == "flat" else nested(path)
    a, b, _ring = _reads(path)
    pairs = a.separation(b, 0.6)
    return a, b, {"pairs": pairs, "space": a.space(0.6), "selected": pairs.select([0, 1]) if pairs.size > 1 else pairs}


CALLS = {
    "drc <": lambda a, b, p: a.drc(davinci.width < 0.5),
    "drc ==": lambda a, b, p: a.drc(davinci.drcexpr.CheckExpr("separation", b) == 0.5),
    "drc length >": lambda a, b, p: a.drc(davinci.length > 0.4),
    "drc length !=": lambda a, b, p: a.drc(davinci.length != 0.4),
    "drc length ==": lambda a, b, p: a.drc(davinci.length == 0.4),
    "drc no bound": lambda a, b, p: a.drc(davinci.width),
    "drc length no bound": lambda a, b, p: a.drc(davinci.length),
    "drc not an expression": lambda a, b, p: a.drc(0.5),
    "drc of edges": lambda a, b, p: a.to_edges().drc(davinci.width < 0.5),
    "with exact": lambda a, b, p: p["pairs"].with_distance(0.3),
    "with window": lambda a, b, p: p["pairs"].with_distance(0.1, 0.4),
    "with open": lambda a, b, p: p["space"].with_distance(None, 0.4),
    "without window": lambda a, b, p: p["selected"].without_distance(0.1, 0.4),
    "with refused": lambda a, b, p: p["pairs"].with_distance(-0.1, 0.4),
    "with three": lambda a, b, p: p["pairs"].with_distance(0.1, 0.2, 0.3),
    "polygons 0": lambda a, b, p: p["pairs"].polygons(),
    "polygons e": lambda a, b, p: p["selected"].polygons(0.01),
    "first edges": lambda a, b, p: p["pairs"].first_edges(),
    "second edges": lambda a, b, p: p["selected"].second_edges(),
    "both edges": lambda a, b, p: p["space"]._both_edges(),
    "edges of polygons": lambda a, b, p: a.first_edges(),
}


@pytest.mark.parametrize("form", ["flat", "nested"])
@pytest.mark.parametrize("call", sorted(CALLS))
def test_the_commands_answer_as_with_the_reference_bodies(tmp_path, monkeypatch, form, call):
    def run(folder):
        a, b, pairs = scene(tmp_path / folder, form)
        before = cpproute.route_counts()
        got = outcome(lambda: CALLS[call](a, b, pairs))
        after = cpproute.route_counts()
        moved = sorted(k for k in after["cpp"] if after["cpp"][k] != before["cpp"].get(k, 0))  # loop-ok
        return got, moved

    with monkeypatch.context() as patch:
        reference_bodies(patch)
        want = run("reference")
    assert run("ours") == want


@pytest.mark.parametrize("form", ["flat", "nested"])
def test_the_pair_columns_match_the_reference(tmp_path, form):
    _a, _b, pairs = scene(tmp_path, form)
    for name, layer in pairs.items():  # loop-ok: the pair layers
        got, want = layer._pair_columns(name), base_pair_columns(layer, name)
        assert [np.asarray(getattr(got[0], c)).tolist() for c in PAIRS] == \
            [np.asarray(getattr(want[0], c)).tolist() for c in PAIRS], name  # loop-ok: nine columns
        assert np.asarray(got[1]).tolist() == np.asarray(want[1]).tolist(), name
        assert layer.is_ref == (name == "selected")
        stream = _kernel.pair_polygons((got[0].a_x1, got[0].a_y1, got[0].a_x2, got[0].a_y2),
                                       (got[0].b_x1, got[0].b_y1, got[0].b_x2, got[0].b_y2), 10)
        if stream is not None:
            for g, w in zip(conversions._host_width(stream[:2], got[0].a_x1, name),
                            base_host_width(stream[:2], got[0].a_x1, name)):  # loop-ok: two columns
                assert g.dtype == w.dtype and np.asarray(g).tolist() == np.asarray(w).tolist()
