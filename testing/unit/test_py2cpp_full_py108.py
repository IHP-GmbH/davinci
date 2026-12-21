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
"""The raw / stored filters and the polygon relations against their 67173255 bodies (PY108).

``Mixin._p3_raw_filter`` cast the generated rows' owner and count columns to uint32 in
NumPy; it now casts them natively (``generate_owner_columns``: no copy when already
uint32; a value outside uint32 is refused by name where NumPy wrapped). Otherwise it,
``_p3_stored_filter`` and ``_p3_relation`` are interface: refusals of the arguments in
the base's words and order, routing on the receiver's and the argument's state, one
compiled call per step (``frame_filter``, ``port_p3_audited_filter``, the relation
kernels); since 67173255 they differ only in keeping the kernels' columns native.

Every filter and relation that reaches them runs on every ``_selection_scenes`` scene
(flat, regular, oblique, magnified), merged and raw, with and without a payload, at
int32 and int64, then again with the three 67173255 bodies patched in: equal answers
(report markers in order, properties, nets) or errors (class and text). The generated
rows of a magnified raw read are compared column by column, and spies show the bodies ran.
"""
from fractions import Fraction

import numpy as np
import pytest

from davinci import _kernel, _port_p3_cmds as p3
from davinci._port_p3_cmds import _whole_layer_interacting, count_bounds, kind, window

import _selection_scenes as scenes
from _selection_scenes import OTHER, OTHER_EDGES

pytestmark = pytest.mark.host

BODIES = ("_p3_raw_filter", "_p3_stored_filter", "_p3_relation")

FILTERS = (
    ("with_area", (1.5, 5.0)), ("without_area", (1.5, 5.0)), ("with_perimeter", (5.0, 10.0)),
    ("with_bbox_width", (0.9, 1.2)), ("with_bbox_height", (0.9, 1.2)), ("with_bbox_min", (1.0, 2.0)),
    ("with_bbox_max", (1.5, 3.0)), ("squares", ()), ("with_holes", ()),
)
RELATIONS = (
    ("interacting", (OTHER,)), ("not_interacting", (OTHER,)), ("interacting", (OTHER, 1, 1)),
    ("interacting", (OTHER, 2)), ("select_interacting", (OTHER,)), ("covering", (OTHER,)),
    ("not_covering", (OTHER,)), ("covering", (OTHER, 1)), ("inside", (OTHER,)), ("not_inside", (OTHER,)),
    ("select_inside", (OTHER,)), ("outside", (OTHER,)), ("not_outside", (OTHER,)),
    ("overlapping", (OTHER,)), ("not_overlapping", (OTHER,)), ("interacting", (OTHER_EDGES,)),
    ("interacting", (42,)),
)


# ----------------------------------------------------- the 67173255 bodies, verbatim

def ref_p3_raw_filter(self, name, measure, lo, hi, inclusive, negate):
    """Keep stored raw row identity while native occurrence classes decide.

    Returns
    -------
    Layer
        Stored references or attributed generated rows.
    """
    import numpy as np
    from davinci.cpproute import count_route
    from davinci._native_builders import top_variant
    from davinci._port_p7_cmds import frame_columns as frame_row_columns
    from davinci.placement import layout_tree, host_plan
    from davinci.layer import Layer
    from davinci.arrays.polygon import PolygonArray
    count_route(name)
    if measure in ("box", "square", "rectilinear"):
        raise NotImplementedError(f"layer {self.layer}/{self.datatype} is deep and a placement in its layout changes what 'shape' measures per image (a rotation off the invariance class, or a magnification) -- this predicate or row attribution is unsupported, so flatten the design for this filter")
    if measure not in ("box", "square", "rectilinear", "zero"):
        got = layout_tree(self._layout).frame_filter(
            *frame_row_columns(self), measure,
            (None if lo is None else Fraction(lo), None if hi is None else Fraction(hi), inclusive, negate),
            top_variant(host_plan(self._layout)))
        if got is None:
            word = {"min": "bbox_min", "max": "bbox_max", "width": "bbox_width", "height": "bbox_height"}.get(measure, measure)
            raise NotImplementedError(f"layer {self.layer}/{self.datatype} is deep and a placement in its layout changes what {word!r} measures per image (a rotation off the invariance class, or a magnification) -- this predicate or row attribution is unsupported, so flatten the design for this filter")
        if not got["generated"]:
            return self.select(got["positions"])
        columns = PolygonArray(np.asarray(got["owners"]).astype(np.uint32, copy=False),
                               np.asarray(got["sizes"]).astype(np.uint32, copy=False))
        out = Layer.from_vertices(self.layer, self.datatype, got["x"], got["y"], got["sizes"],
                                  polygon_array=columns, layout=self._layout)
        out._deep_rows, out._in_cells = True, True
        out._register(self._layout.store, is_original=False)
        return out
    region = self._p3_stored_region()
    return self.select(_kernel.port_p3_filter(region, measure, lo, hi, inclusive, negate))


def ref_p3_stored_filter(self, name, measure, bounds, negate=False, power=0):
    """Filter audited stored columns without exporting measures to Python.

    Returns
    -------
    Layer
        A stored subset, or native placed rows when image verdicts disagree.
    """
    import numpy as np
    from davinci import _cpphier
    lo, hi, exact = window(bounds, self._hbase._dbu() if power else 1, power)
    selected = np.asarray(_kernel.port_p3_audited_filter(
        self._haudit.impl, self._haudit.cells, self._hier_rows(), measure, lo, hi, exact, negate))
    if len(selected) and selected[0] == -1:
        _cpphier._refuse(self, "a row measures two ways")
        return self._p3_filter(name, measure, bounds, negate, power, hier=False)
    _cpphier._ANSWERED[name] += 1
    arguments = () if measure == "square" else bounds
    return self._hier_subset(selected, self._hier_part(name, *arguments))


def ref_p3_relation(self, name, other, mode, counts=(), negate=False):
    """Relate complete polygon columns in C++ with raw row identity.

    Parameters
    ----------
    name, other, mode, counts, negate : object
        Command, argument, relation and optional count window.

    Returns
    -------
    Layer
        Whole selected receiver polygons.
    """
    from davinci.cpproute import CppLayer
    from davinci.layer import Layer
    if not isinstance(other, Layer):
        self._require_kind("edge" if kind(self) == "edge" and mode in ("interacting", "inside", "outside") else "polygon")
        word = "layer" if kind(self) == "edge" and mode in ("interacting", "inside", "outside") else "polygon layer"
        raise TypeError(f"{name} takes a {word}, got {type(other).__name__}")
    if counts and mode not in ("interacting", "covering"):
        raise TypeError(f"{name} takes no count")
    if kind(self) == "edge" or kind(other) == "edge":
        return self._p3_edge_relation(name, other, mode, counts, negate)
    if kind(other) != "polygon":
        raise TypeError(f"{name}: polygon argument required")
    lo, hi = count_bounds(counts, name)
    if mode == "inside" and not self._raw and not other._raw:
        from davinci._cppfilters import deep_clean_owner
        source = deep_clean_owner(self)
        if source is not None and source._props is None and source._net is None:
            return self._p3_deep_inside(name, source, other, negate)
    if not self._raw and not other._raw and not counts and mode in ("interacting", "outside", "overlapping"):
        from davinci._cppmeets import hier_meet
        inverse = negate if mode in ("interacting", "overlapping") else not negate
        answer = hier_meet(self, name, other, inverse, mode == "interacting")
        if answer is not None:
            return answer
    whole_layer = mode == "interacting" and not self._raw and not other._raw
    region = self._p3_region()
    theirs = CppLayer.adopt(other)._p3_region(lend=True)
    if mode == "inside":
        theirs = theirs.merged()
    if mode in ("outside", "overlapping") and not self._raw and not other._raw:
        rows = region.rows_sharing_area(theirs, (not negate) if mode == "outside" else negate)
        if rows is not None:
            return self._p3_pick(name, region, rows)
    if whole_layer:
        rows = _whole_layer_interacting(region, theirs, lo, hi, negate)
        if rows is not None:
            return self._p3_pick(name, region, rows)
    ids_a, ids_b = self._p3_relation_ids(other, region, theirs) if mode in ("covering", "interacting") else (None, None)
    rows = _kernel.port_p3_relation(region, theirs, mode, lo, hi, negate, ids_a, ids_b, other._raw)
    return self._p3_pick(name, region, rows)


REFERENCES = {"_p3_raw_filter": ref_p3_raw_filter, "_p3_stored_filter": ref_p3_stored_filter,
              "_p3_relation": ref_p3_relation}


# ----------------------------------------------------- the comparisons

def compared(monkeypatch, run, names=BODIES):
    """``run()`` with the current bodies (spied), then with the reference bodies patched in.

    Returns
    -------
    tuple
        ``(mine, theirs, counts)``.
    """
    with monkeypatch.context() as patch:
        counts = scenes.spy(patch, p3.Mixin, names)
        mine = run()
    with monkeypatch.context() as patch:
        for name in names:  # loop-ok: the bodies
            patch.setattr(p3.Mixin, name, REFERENCES[name])
        theirs = run()
    return mine, theirs, counts


@pytest.mark.parametrize("payload", [False, True])
@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("plan", ["flat", "regular", "oblique", "magnified"])
def test_the_filters_and_relations_answer_as_with_the_reference_bodies(tmp_path, monkeypatch, plan, width, raw,
                                                                       payload):
    path = scenes.write_scene(tmp_path, plan, width)
    mine, theirs, counts = compared(monkeypatch, lambda: scenes.outcomes(path, FILTERS + RELATIONS, raw, payload))
    assert mine == theirs
    assert any(got[0] != "raised" for got in mine.values()), mine  # loop-ok: not a comparison of refusals only
    assert mine[f"interacting {(42,)}"] == ("raised", "TypeError", "interacting takes a polygon layer, got int")
    if not (raw and plan == "oblique"):
        assert counts["_p3_relation"] >= len(RELATIONS) - 1, counts  # the edge argument is another body's
    if raw and plan == "magnified":
        assert counts["_p3_raw_filter answered"] >= 1, counts  # occurrence classes decide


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


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("plan", ["regular", "oblique", "magnified"])
def test_the_view_filters_answer_as_with_the_reference_bodies(tmp_path, monkeypatch, views, plan, width):
    """Merged deep reads through the hierarchical view: the audited stored filter decides per stored row."""
    path = scenes.write_scene(tmp_path, plan, width)
    mine, theirs, counts = compared(monkeypatch, lambda: scenes.outcomes(path, FILTERS + RELATIONS))
    assert mine == theirs
    assert any(got[0] != "raised" for got in mine.values()), mine  # loop-ok: not a comparison of refusals only
    if plan == "regular":
        assert counts["_p3_stored_filter answered"] >= 1, counts  # the view's audited filter


@pytest.mark.parametrize("width", [32, 64])
def test_the_generated_rows_carry_the_reference_columns(tmp_path, monkeypatch, width):
    """A magnified raw read whose images disagree on the area window: generated rows, owner and count columns."""
    path = scenes.write_scene(tmp_path, "magnified", width)

    def generated():
        answer = scenes.receiver(path, raw=True).with_area(1.5, 5.0)
        columns = answer.polygon_array
        return answer._deep_rows, [(np.asarray(c).dtype.str, np.asarray(c).tolist())
                                   for c in (columns.cell_trans_id, columns.vertex_count)]  # loop-ok: two
    mine, theirs, counts = compared(monkeypatch, generated, ("_p3_raw_filter",))
    assert counts["_p3_raw_filter answered"] == 1
    assert mine == theirs
    assert mine[0] and mine[1][0][0] == mine[1][1][0] == np.dtype(np.uint32).str
    assert len(mine[1][0][1]) > 0  # rows were generated


@pytest.mark.parametrize("case", ["float argument", "count on inside", "edges and None", "edges covering"])
def test_a_relation_argument_is_refused_in_the_base_words(tmp_path, case):
    """``_p3_relation``'s own refusals, called directly, the reference body beside it."""
    from davinci.cpproute import CppLayer

    receiver = CppLayer.adopt(scenes.receiver(scenes.write_scene(tmp_path, "flat", 32)))
    layer, other, mode, counts = {
        "float argument": (receiver, 3.5, "interacting", ()),
        "count on inside": (receiver, receiver, "inside", (1,)),
        "edges and None": (CppLayer.adopt(receiver.to_edges()), None, "interacting", ()),
        "edges covering": (CppLayer.adopt(receiver.to_edges()), None, "covering", ()),
    }[case]
    mine = scenes.outcome(lambda: p3.Mixin._p3_relation(layer, mode, other, mode, counts))
    theirs = scenes.outcome(lambda: ref_p3_relation(layer, mode, other, mode, counts))
    assert mine == theirs and mine[0] == "raised", mine
