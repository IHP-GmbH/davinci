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
"""Condition algebra, label matching and the predicate operands against their 67173255 bodies (PY111).

``Mixin._p3_if``, ``_p3_nonpolygon_if``, ``_p3_texts``, ``_p3_predicate_operand``,
``_p3_image_operand`` and ``_p3_stored_region`` are interface: the condition arguments
are refused in the base's words and order (a non-layer, rows of another owner, rows as
drawn against merged polygons), the text arguments parsed (``text_args``), and the rest
routes on the receiver's state around one compiled call per step (``port_p3_combine``,
``_p3_matching_array``, ``_p2_predicate_images``, ``Region.from_rings``). Since 67173255
they differ only in reading the reference index and the matching natively.

``if_all`` / ``if_any`` / ``if_none`` (selections of the receiver, results attributed by
contact, foreign and drawn rows, a non-layer), ``texts`` / ``texts_not`` (globs, exact
text, boxes, refused forms) and ``selected_if`` (shape and property predicates; images
on the bent scenes) run on every ``_selection_scenes`` scene at int32 and int64, merged
and raw, with and without a payload, then with the six 67173255 bodies patched in: equal
answers or errors, and spies show each body ran.
"""
import functools

import pytest

import davinci
from davinci import _kernel, _port_p3_cmds as p3
from davinci._port_p3_cmds import kind, text_args

import _selection_scenes as scenes

pytestmark = pytest.mark.host


# ----------------------------------------------------- the 67173255 bodies, verbatim

def ref_p3_if(self, conditions, mode):
    """Combine condition identities in C++, attributing other results by contact.

    Parameters
    ----------
    conditions, mode : object
        Result layers and all/any/none configuration.

    Returns
    -------
    Layer
        Whole matching receiver rows.
    """
    from davinci.cpproute import reserve_owner
    from davinci import flatness
    from davinci.layer import Layer
    if kind(self) != "polygon":
        return self._p3_nonpolygon_if(conditions, mode)
    region = self._p3_region()
    stored, source = None, None
    raw_owner = self._raw and not self._cpp_hollow()
    if raw_owner and not flatness._is_flat_already(self):
        from davinci.placement import layout_tree, _stored_rings
        source = layout_tree(self._layout).expand(*_stored_rings(self), with_source=True, host=True, threads=1)[3]
        stored = self._ref_base_id if self.is_ref else reserve_owner(self)
        if self.is_ref:
            source = _kernel.port_p3_gather(self.index_ref, source)
        raw_owner = False
    owner = self if raw_owner else self._cpp_view_owner(region)
    base = owner._ref_base_id if owner.is_ref else reserve_owner(owner)
    mine = owner.index_ref if owner.is_ref else range(region.count())
    sets = []
    for cond in conditions:  # loop-ok: condition arguments
        if not isinstance(cond, Layer):
            raise TypeError(f"{('if_all', 'if_any', 'if_none')[mode]} takes selections from this layer or result layers to attribute by contact, got {type(cond).__name__}")
        if cond.is_ref:
            if source is not None and cond._ref_base_id == stored:
                sets.append(_kernel.port_p3_combine(source, [cond.index_ref], 1))
                continue
            if cond._ref_base_id != base:
                own = self._ref_base_id if self.is_ref else self._require_registered()
                if owner is not self and cond._ref_base_id == own:
                    raise TypeError("a selection of this layer's rows as drawn is not a condition on its merged polygons")
                raise TypeError("condition rows are receiver-relative and name a different owner")
            sets.append(cond.index_ref)
        else:
            selected = self._p3_attributed(cond)
            sets.append(selected.index_ref)
    rows = _kernel.port_p3_combine(mine, sets, mode)
    return self._p3_pick(("if_all", "if_any", "if_none")[mode], region, rows)


def ref_p3_nonpolygon_if(self, conditions, mode):
    """Apply native row identity algebra to edge, pair and text receivers.

    Returns
    -------
    Layer
        Selected rows sharing their original owner and placement metadata.
    """
    from davinci.cpproute import count_route, reserve_owner
    from davinci.layer import Layer
    base = self._ref_base_id if self.is_ref else reserve_owner(self)
    mine = self.index_ref if self.is_ref else range(self.size)
    sets = []
    for cond in conditions:  # loop-ok: condition arguments
        if not isinstance(cond, Layer):
            raise TypeError(f"{('if_all', 'if_any', 'if_none')[mode]} takes selections from this layer or result layers to attribute by contact, got {type(cond).__name__}")
        if cond.is_ref:
            if cond._ref_base_id != base:
                raise TypeError("condition rows are receiver-relative and name a different owner")
            sets.append(cond.index_ref)
        else:
            sets.append(self._p3_attributed(cond).index_ref)
    rows = _kernel.port_p3_combine(mine, sets, mode)
    out = self.select(rows)
    count_route(("if_all", "if_any", "if_none")[mode])
    return out


def ref_p3_texts(self, args, negate):
    """Parse text parameters and hand matching and boxing to native code.

    Parameters
    ----------
    args, negate : object
        Text pattern/output parameters and complement flag.

    Returns
    -------
    Layer
        A text reference or placed polygon boxes.
    """
    from davinci.selects import TEXT_BOX_DBU
    from davinci.cpproute import count_route
    self._require_kind("text")
    want, glob, mode = text_args(args, "texts_not" if negate else "texts")
    count_route("texts_not" if negate else "texts")
    base = self._refbase()
    arr = self._text_array if base is None else base.text_array
    rows = _kernel.port_p3_matching(arr.text, want, glob, negate)
    if base is not None:
        rows = _kernel.port_p3_combine(self.index_ref, [rows], 1)
    if mode is None:
        return self.select(rows)
    return self._p3_label_boxes(rows, TEXT_BOX_DBU)


def ref_p3_predicate_operand(self):
    """Keep regular stored predicates and measure bent images natively.

    Returns
    -------
    tuple
        Predicate geometry, aligned properties and optional image identities.
    """
    from davinci import flatness
    from davinci.placement import host_plan

    if self._cpp_hollow() or flatness._is_flat_already(self):
        return self._p3_stored_region(), self._props, None
    plan = host_plan(self._layout)
    if _kernel.port_p1_regular(plan["ct_angle"], plan["ct_mag"]):
        return self._p3_stored_region(), self._props, None
    return self._p3_image_operand()


def ref_p3_image_operand(self):
    """Project attributed rows natively before an image-dependent reduction.

    Returns
    -------
    tuple
        Unmerged image geometry, aligned properties and source identities.
    """
    from davinci import flatness
    from davinci.cpproute import _key
    from davinci.placement import _stored_rings, layout_tree, _memory_box_bytes

    if self._cpp_hollow() or flatness._is_flat_already(self):
        return self._p3_stored_region(), self._props, None
    sizes, x, y, original = layout_tree(self._layout).expand(
        *_stored_rings(self), with_source=True, host=True, threads=1,
        budget=_memory_box_bytes())
    source = _kernel.Region.from_rings(_key(self), x, y, sizes, merge=False)
    props = self._props
    if props is not None:
        props = _kernel.NumericProps.from_props(props, self.size, numeric_only=False).select(original)
    return source, props, original


def ref_p3_stored_region(self):
    """View stored polygons without expanding placements or merging rows.

    Returns
    -------
    Region
        One native polygon per stored row.
    """
    from davinci.cpproute import _key
    if self._cpp_hollow():
        return self._cpp_rows_handle()
    return _kernel.Region.from_rings(_key(self), *self._host_row_vertices()[:3], merge=False)


REFERENCES = {"_p3_if": ref_p3_if, "_p3_nonpolygon_if": ref_p3_nonpolygon_if, "_p3_texts": ref_p3_texts,
              "_p3_predicate_operand": ref_p3_predicate_operand, "_p3_image_operand": ref_p3_image_operand,
              "_p3_stored_region": ref_p3_stored_region}


# ----------------------------------------------------- the commands and the comparison

def _calls(layer, other, labels, payload):
    """The commands of this package on one receiver, its argument 2/0 and the 5/0 labels."""
    edges = layer.to_edges()
    calls = {
        "if_any(own rows)": lambda: layer.if_any(layer.select([0]), layer.select([2])),
        "if_all(results)": lambda: layer.if_all(layer.interacting(other), layer.rectangles()),
        "if_none(argument)": lambda: layer.if_none(other),
        "if_any(argument, own rows)": lambda: layer.if_any(other, layer.select([1])),
        "if_all()": lambda: layer.if_all(),
        "if_any(42)": lambda: layer.if_any(42),
        "if_any(foreign rows)": lambda: layer.if_any(other.select([0])),
        "if_any(drawn rows)": lambda: layer.if_any(layer.raw().select([0])),
        "edges if_any": lambda: edges.if_any(edges.select([0]), edges.select([3])),
        "edges if_none(argument)": lambda: edges.if_none(other),
        "labels if_any": lambda: labels.if_any(labels.select([0])),
        "labels if_all(argument)": lambda: labels.if_all(other),
        "labels if_any(foreign rows)": lambda: labels.if_any(edges.select([0])),
        "texts A": lambda: labels.texts("A"),
        "texts *": lambda: labels.texts("*"),
        "texts_not A": lambda: labels.texts_not("A"),
        "texts text(B)": lambda: labels.texts(davinci.text("B")),
        "texts pattern(?)": lambda: labels.texts(davinci.pattern("?")),
        "texts A as boxes": lambda: labels.texts("A", davinci.as_boxes),
        "texts selection": lambda: labels.select([1]).texts("*"),
        "texts A as dots": lambda: labels.texts("A", davinci.as_dots),
        "texts A, B": lambda: labels.texts("A", "B"),
        "texts 42": lambda: labels.texts(42),
        "texts of polygons": lambda: layer.texts("A"),
        "selected_if area": lambda: layer.selected_if("shape.area > 1.5"),
        "selected_if bbox": lambda: layer.selected_if("shape.bbox.width >= 2 && shape.perimeter > 4"),
    }
    if payload:
        calls["selected_if value"] = lambda: layer.selected_if("value('A') >= 2")
    return calls


def outcomes_of(path, raw, payload):
    """Every command's outcome on one opened scene, in order."""
    layout = davinci.Layout(str(path), top_cell="TOP")
    layer = scenes.dressed(layout.read_layer(1, 0), raw, payload)
    calls = _calls(layer, layout.read_layer(2, 0), layout.read_labels(5, 0), payload)
    return {name: scenes.outcome(call) for name, call in calls.items()}  # loop-ok: the commands


@pytest.mark.parametrize("payload", [False, True])
@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("plan", ["flat", "regular", "oblique", "magnified"])
def test_the_conditions_and_labels_answer_as_the_reference(tmp_path, monkeypatch, plan, width, raw, payload):
    path = scenes.write_scene(tmp_path, plan, width)
    run = functools.partial(outcomes_of, path, raw, payload)
    with monkeypatch.context() as patch:
        counts = scenes.spy(patch, p3.Mixin, tuple(REFERENCES))
        mine = run()
    with monkeypatch.context() as patch:
        for name, body in REFERENCES.items():  # loop-ok: six bodies
            patch.setattr(p3.Mixin, name, body)
        theirs = run()
    assert mine == theirs
    assert mine["texts A"][:2] == ("text_ref", ["A"]), mine["texts A"]
    assert sorted(mine["texts *"][1]) == ["A", "B"] and mine["texts_not A"][1] == ["B"]
    # a merged receiver refuses its own rows as drawn (the base's words); a raw one takes them
    own = mine["if_any(own rows)"]
    assert (own[0] != "raised") if raw else own == (
        "raised", "TypeError", "a selection of this layer's rows as drawn is not a condition on its merged polygons")
    assert mine["if_any(42)"][:2] == ("raised", "TypeError")
    assert counts["_p3_if"] >= 1, counts
    assert counts["_p3_texts answered"] >= 4, counts
    assert counts["_p3_nonpolygon_if answered"] >= 2, counts  # edges and labels
    assert counts["_p3_predicate_operand answered"] >= 2, counts  # selected_if
    if plan in ("oblique", "magnified") and not raw:
        assert counts["_p3_image_operand answered"] >= 1, counts  # the bent scenes' images
