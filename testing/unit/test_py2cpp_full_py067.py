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
"""A row predicate's kept and rejected rows from one evaluation, against the reference body (67173255).

The reference evaluated the whole program twice -- once for the kept rows, once for the
rejected -- and the second answer is every row the first does not keep. ``_expression_partition``
now asks once (``port_p2_expression_partition``). Compared with the 67173255 body, copied
verbatim, on flat and deep layers, property and variable programs, skips, empty layers and the
refusals; ``split_if`` end to end with each body in place.
"""
import numpy as np
import pytest

import davinci
from davinci import _kernel, _port_p2_cmds as p2
from davinci.expressions import compile_expression
from davinci.props import Props
from davinci.settings import settings

import _gdsgen as g

pytestmark = pytest.mark.host
INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def base_expression_partition(layer, tree, variables):
    """``_expression_partition`` at 67173255, verbatim."""
    from davinci._cppcmds import projected_deep
    from davinci.cpproute import _key
    from davinci.placement import _stored_rings, layout_tree, _memory_box_bytes

    props = layer._props
    if not layer._cpp_hollow() and projected_deep(layer._source):
        local, image_props, images = layer._p3_predicate_operand()
        if images is None:
            keep = _kernel.port_p2_expression_rows(local, tree, props, variables, layer._dbu())
            sizes, x, y, original = layout_tree(layer._layout).expand(
                *_stored_rings(layer._source), with_source=True, host=True, threads=1, budget=_memory_box_bytes())
            source = _kernel.Region.from_rings(_key(layer), x, y, sizes, merge=False)
            selected = _kernel.port_p2_membership_positions(original, keep)
            rejected = _kernel.port_p2_membership_positions(original, keep, True)
            props = props.select(original) if props is not None else None
        else:
            source, props, original = local, image_props, images
            selected = _kernel.port_p2_expression_rows(source, tree, props, variables, layer._dbu(),
                                                       original=original, stored_rows=layer.size)
            rejected = _kernel.port_p2_expression_rows(source, tree, props, variables, layer._dbu(), True,
                                                       original=original, stored_rows=layer.size)
    else:
        source = layer._p2_operand(False)
        selected = _kernel.port_p2_expression_rows(source, tree, props, variables, layer._dbu())
        rejected = _kernel.port_p2_expression_rows(source, tree, props, variables, layer._dbu(), True)
    return source, selected, rejected, props


def _rect(x0, y0, x1, y1):
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


def _write(tmp_path, deep, big=False):
    body = (g.boundary(1, 0, _rect(0, 0, 1000, 800)) + g.boundary(1, 0, _rect(700, 0, 1700, 800))
            + g.boundary(1, 0, _rect(2500, 0, 3000, 500)) + g.boundary(1, 0, [(7000, 0), (7600, 0), (7000, 600)])
            + g.boundary(1, 0, [(4000, 0), (4000, 900), (4900, 900), (4900, 0), (4300, 0), (4300, 300),
                                (4600, 300), (4600, 600), (4300, 600), (4300, 0)]))
    if big:
        body += g.boundary(1, 0, _rect(INT32_MIN + 1, INT32_MIN + 1, INT32_MIN + 5000, INT32_MIN + 7000))
        body += g.boundary(1, 0, _rect(INT32_MAX - 9000, INT32_MAX - 3000, INT32_MAX - 1, INT32_MAX - 1))
    if deep:
        leaf = g.structure("LEAF", body)
        placed = b"".join(g.sref("LEAF", i * 10000, 0, reflect=i >= 2, angle=(i % 4) * 90) for i in range(4))
        blob = g.library(leaf + g.structure("TOP", placed + g.sref("LEAF", 100, 0)))
    else:
        blob = g.library(g.structure("TOP", body))
    path = tmp_path / ("deep.gds" if deep else "flat.gds")
    path.write_bytes(blob)
    return str(path)


def layer_of(tmp_path, deep, props=False, big=False, number=1):
    layer = davinci.Layout(_write(tmp_path, deep, big)).read_layer(number, 0)
    if props:
        layer._props = Props(layer.size)
        layer._props.put("A", (np.arange(layer.size, dtype=np.float64) * 7) % 5)
        layer._props.put("S", np.array([("hello", "world", None)[i % 3] for i in range(layer.size)], dtype=object))
    return layer


EXPRESSIONS = [
    ("shape.bbox.width >= threshold", {"threshold": 0.9}),
    ("skip(shape.bbox.width < 0.9); shape.area > 0.1", None),
    ("var t=shape.perimeter/2; t>1 && shape.holes==0", None),
    ("shape.holes > 0", None),
    ("shape.area > 0.5 ? 1 : 0", None),
    ("shape.bbox.height % 0.3 < 0.11", None),
    ("1 > 2", None),
    ("1 < 2", None),
]
PROPERTY_EXPRESSIONS = [
    ("value('S') == 'world' || value('A') >= 3", None),
    ("value('A') + limit > 4", {"limit": 1.5}),
    ("skip(value('S') == 'hello'); value('A') < 2", None),
]


def columns(value):
    """A column's values as a list: a numpy array, or a native-owned column through its export."""
    if value is None:
        return None
    return np.asarray(value.export() if hasattr(value, "export") else value).tolist()


def prop_view(props):
    """Property columns by name, each value by its repr (a missing number may be NaN)."""
    return None if props is None else {k: [repr(x) for x in v] for k, v in sorted(props.as_dict().items())}


def partition_of(body, layer, expression, variables):
    try:
        source, selected, rejected, props = body(layer, compile_expression(expression).tree, variables)
    except Exception as error:  # noqa: BLE001 -- the error itself is the observation
        return type(error), str(error)
    rings = tuple(columns(c) for c in source.rings())
    return columns(selected), columns(rejected), rings, prop_view(props)


@pytest.mark.parametrize("deep,big", [(False, False), (False, True), (True, False)])
@pytest.mark.parametrize("expression,variables", EXPRESSIONS)
def test_the_partition_matches_the_reference(tmp_path, deep, big, expression, variables):
    layer = layer_of(tmp_path, deep, big=big)
    want = partition_of(base_expression_partition, layer, expression, variables)
    assert partition_of(p2._expression_partition, layer, expression, variables) == want
    assert not isinstance(want[0], type)


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("expression,variables", PROPERTY_EXPRESSIONS)
def test_property_programs_match_the_reference(tmp_path, deep, expression, variables):
    layer = layer_of(tmp_path, deep, props=True)
    want = partition_of(base_expression_partition, layer, expression, variables)
    assert partition_of(p2._expression_partition, layer, expression, variables) == want
    assert not isinstance(want[0], type)


@pytest.mark.parametrize("expression,variables", [
    ("value('A') + 1 > 0", None),                 # no such property here: the base's refusal
    ("value('S') + 1 > 0", None),                 # text arithmetic: the language's own error
    ("shape.bbox.width > limit", None),           # an unbound variable
    ("shape.bbox.width > limit", {"limit": "a"}),
])
@pytest.mark.parametrize("props", [False, True])
def test_refusals_match_the_reference(tmp_path, expression, variables, props):
    layer = layer_of(tmp_path, False, props=props)
    want = partition_of(base_expression_partition, layer, expression, variables)
    assert partition_of(p2._expression_partition, layer, expression, variables) == want


def test_an_empty_layer(tmp_path):
    layer = layer_of(tmp_path, False, number=3)
    assert layer.size == 0
    for expression, variables in EXPRESSIONS:  # loop-ok: programs
        want = partition_of(base_expression_partition, layer, expression, variables)
        assert partition_of(p2._expression_partition, layer, expression, variables) == want


def split_observation(layer, expression, variables):
    try:
        halves = layer.split_if(expression, variables)
    except Exception as error:  # noqa: BLE001 -- the error itself is the observation
        return type(error), str(error)
    from davinci._cppcmds import _flat_rows

    out = []
    for half in halves:  # loop-ok: two halves
        refs = columns(half.index_ref) if half.is_ref else None
        out.append((half.lay_type, half.size, tuple(columns(c) for c in _flat_rows(half)[:3]), refs,
                    prop_view(half._props)))
    return tuple(out)


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("expression,variables", EXPRESSIONS[:3] + PROPERTY_EXPRESSIONS[:2])
def test_split_if_answers_as_with_the_reference_partition(tmp_path, monkeypatch, deep, expression, variables):
    layer = layer_of(tmp_path, deep, props=True)
    live = p2._expression_partition
    monkeypatch.setattr(p2, "_expression_partition", base_expression_partition)
    want = split_observation(layer, expression, variables)
    monkeypatch.setattr(p2, "_expression_partition", live)
    assert split_observation(layer, expression, variables) == want
    assert not isinstance(want[0], type)


def test_one_evaluation_per_split(tmp_path):
    layer = layer_of(tmp_path, False)
    tree = compile_expression("shape.perimeter > 2 && shape.area > 0.1").tree
    before = _kernel.port_p2_expression_work()
    base_expression_partition(layer, tree, None)
    middle = _kernel.port_p2_expression_work()
    p2._expression_partition(layer, tree, None)
    after = _kernel.port_p2_expression_work()
    base = (middle[0] - before[0], middle[1] - before[1])
    fused = (after[0] - middle[0], after[1] - middle[1])
    assert base[0] > 0 and base == (2 * fused[0], 2 * fused[1])


def test_the_two_lists_cover_every_row_once():
    rng = np.random.default_rng(67)
    x0, y0 = rng.integers(-5000, 5000, 300), rng.integers(-5000, 5000, 300)
    w, h = rng.integers(1, 900, 300), rng.integers(1, 900, 300)
    x = np.stack([x0, x0, x0 + w, x0 + w], axis=1).ravel().astype(np.int32)
    y = np.stack([y0, y0 + h, y0 + h, y0], axis=1).ravel().astype(np.int32)
    region = _kernel.Region.from_rings(1 << 16, x, y, np.full(300, 4, dtype=np.int64), merge=False)
    tree = compile_expression("shape.area > 0.2 && shape.bbox.width < 0.6").tree
    kept, rejected = _kernel.port_p2_expression_partition(region, tree, None, None, 1000)
    assert np.asarray(kept).tolist() == np.asarray(_kernel.port_p2_expression_rows(region, tree, None, None, 1000)).tolist()
    assert np.asarray(rejected).tolist() == np.asarray(
        _kernel.port_p2_expression_rows(region, tree, None, None, 1000, True)).tolist()
    assert sorted(np.concatenate([kept, rejected]).tolist()) == list(range(300))
    with pytest.raises(ValueError, match="dbu must be positive"):
        _kernel.port_p2_expression_partition(region, tree, None, None, 0)
