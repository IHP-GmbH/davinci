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
"""Expression binding over the context's admitted values: answers against the reference evaluator.

A program binds only engine data: every value it may name is admitted once as a native column before
binding starts; the properties and measures must be the engine's own stores; a computation (a
``Deferred``) or a foreign context, property store or mapping is refused before anything runs.
"""

import types

import numpy as np
import pytest

import davinci
from davinci import _kernel, expressions
from davinci.evaluate import _Shape
from davinci.expressions import Context, Deferred, ExpressionError, compile_expression
from davinci.props import Props

from _numpy_expressions_oracle import _eval as reference_eval
from test_cpproute_distance import write_scene
from test_port_p4_evaluate import _same

MEASURES = ("area", "bbox.height", "bbox.width", "holes", "perimeter")


def store(size):
    """Numeric and text properties with missing rows."""
    props = Props(size)
    props.put("A", np.array([1.0, -2.0, np.nan, 4.0, 0.0])[:size])
    props.put("S", np.array(["x", "", None, "z", "x"], dtype=object)[:size])
    return props


def context(size=5, shape=None, **extra):
    """Every table a program may name, with columns, scalars and missing values."""
    rng = np.random.default_rng(size)
    tables = dict(
        variables={"t": 1.5, "v": rng.integers(-3, 4, size).astype(np.int32), "w": np.resize(
            np.array(["a", None, "b"], object), size), "none": None, "skip": 0.0},
        scalars={"area": rng.random(size) * 4, "perimeter": 3.0},
        keyed={"area": {"m": rng.integers(0, 5, size).astype(np.float64), "n": 2.0}, "perimeter": {None: 7.0}},
    )
    tables.update(extra)
    return Context(size, props=store(size), shape={"area": rng.random(size), "bbox.width": np.arange(size) + 1.0}
                   if shape is None else shape, **tables)


SOURCES = [
    "t + v", "v > 0 ? w : 'none'", "area + area(m) / perimeter", "area(n) + area('m')", "perimeter(1) + area",
    "A + t", "value('A') * 2", "value('S') == 'x'", "S ? S : 'missing'", "value('absent')", "!none",
    "shape.area + shape.bbox.width", "var v = t * 2; put('B', v); v", "var x = A; put('A', x + 1); value('A')",
    "skip(v < 0); put('k', v)", "skip", "skip; 1", "put('s', w); put('n', none)", "t; v; w",
]


@pytest.mark.parametrize("size", [1, 5])
@pytest.mark.parametrize("source", SOURCES)
def test_answers_and_effects_match_the_reference_evaluator(size, source):
    program = compile_expression(source)
    reference, actual = context(size), context(size)
    expected = reference_eval(program.tree, reference)
    result = program.run(actual)
    _same(result, expected)
    assert actual.written.keys() == reference.written.keys()
    for name in actual.written:
        _same(actual.written[name], reference.written[name])
    np.testing.assert_array_equal(actual.skipped, reference.skipped)
    for name in reference.locals:
        _same(actual.locals[name], reference.locals[name])


ERRORS = [
    "value('A', 'S')", "value(1 + 2)", "put('x')", "put(1 + 1, 2)", "skip(1, 2)", "area(m, n)", "area(q)",
    "perimeter(1 + 1) + area(q)", "nope(1)", "shape.volume", "shape.bbox", "other.area", "shape.area.x", "zz + 1",
    "perimeter(m)", "area(1)",
]


@pytest.mark.parametrize("source", ERRORS)
def test_refusals_keep_their_text_and_order(source):
    program = compile_expression(source)
    with pytest.raises(ValueError) as want:
        reference_eval(program.tree, context())
    ctx = context()
    with pytest.raises(ExpressionError) as got:
        program.run(ctx)
    assert str(got.value) == str(want.value)
    assert not ctx.written


def test_a_wrong_row_count_is_refused_where_the_column_binds():
    ctx = context(3, variables={"v": np.arange(2.0)})
    for source, message in [("v + zz", "expression column has the wrong row count"),
                            ("zz", "'zz' is not a variable, a property or anything this expression language provides")]:
        with pytest.raises(ExpressionError) as got:
            compile_expression(source).run(ctx)
        assert str(got.value) == message


def test_binding_never_reaches_the_python_helpers(monkeypatch):
    def refused(*args, **kwargs):
        raise AssertionError("a Python context helper ran during binding")

    for name in ("_attr", "_keyed", "_column", "_eval"):
        monkeypatch.setattr(expressions, name, refused)
    ctx = context()
    result = compile_expression("put('r', area(m) + area + shape.area + v + A); 1").run(ctx)
    assert result == 1.0 and set(ctx.written) == {"r"}


class Counted:
    """A value whose conversion is counted (and may change the context it sits in)."""

    def __init__(self, log, change=None):
        self.log, self.change = log, change

    def __float__(self):
        self.log.append(1)
        if self.change:
            self.change()
        return 1.0


def test_every_value_is_admitted_once_before_binding():
    log = []
    column = np.array([Counted(log), Counted(log)], object)
    ctx = Context(2, variables={"v": column}, keyed={"area": {"m": column}})
    result = compile_expression("put('a', v); put('b', area(m)); put('c', v); v").run(ctx)
    assert result.tolist() == [1.0, 1.0] and len(log) == 4
    assert [np.asarray(ctx.written[name]).tolist() for name in "abc"] == [[1.0, 1.0]] * 3


def test_an_unnamed_value_is_admitted_too():
    class Broken:
        def __float__(self):
            raise RuntimeError("during conversion")

    ctx = Context(1, variables={"unused": np.array([Broken()], object)})
    with pytest.raises(RuntimeError, match="during conversion"):
        compile_expression("1").run(ctx)
    assert not ctx.written


def test_a_conversion_cannot_change_the_rows_a_program_binds():
    ctx = Context(1)

    def resize():
        ctx.size = 2

    ctx.variables["v"] = np.array([Counted([], resize)], object)
    result = _kernel.facade_expression_program(("name", "v"), ctx)
    assert result.tolist() == [1.0] and ctx.size == 2
    assert np.asarray(ctx.skipped).tolist() == [False]


@pytest.mark.parametrize("table", ["variables", "scalars", "keyed", "locals"])
def test_a_computation_is_refused_before_it_runs(table):
    made = []
    deferred = Deferred(lambda: made.append(1) or np.ones(2))
    ctx = Context(2, **({"keyed": {"area": {"m": deferred}}} if table == "keyed" else
                        {table: {"m": deferred}} if table != "locals" else {}))
    if table == "locals":
        ctx.locals["m"] = deferred
    where = {"keyed": "keyed['area']['m']", "locals": "locals['m']"}.get(table, f"{table}['m']")
    with pytest.raises(TypeError) as got:
        compile_expression("1").run(ctx)
    assert str(got.value) == f"an expression context holds values, not computations: {where}"
    assert not made and not ctx.written and not np.asarray(ctx.skipped).any()


def test_a_foreign_context_store_or_mapping_is_refused():
    class Foreign:
        def column(self, name):
            raise AssertionError("a foreign store was read")

    tree = compile_expression("1").tree
    namespace = types.SimpleNamespace(size=1, locals={}, skipped=np.zeros(1, bool), variables={}, scalars={},
                                      keyed={}, props=None, shape={}, written={})
    with pytest.raises(TypeError) as got:
        _kernel.facade_expression_program(tree, namespace)
    assert str(got.value) == "an expression runs in a davinci.expressions.Context, got SimpleNamespace"
    with pytest.raises(TypeError) as got:
        compile_expression("A").run(Context(1, props=Foreign()))
    assert str(got.value) == "an expression reads a layer's own properties, got Foreign"
    proxy = types.MappingProxyType({"area": np.ones(1)})
    with pytest.raises(TypeError) as got:
        compile_expression("shape.area").run(Context(1, shape=proxy))
    assert str(got.value) == "an expression measures a layer's own shapes, got mappingproxy"


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    """The distance differentials' scene."""
    return write_scene(str(tmp_path_factory.mktemp("cy67") / "scene.gds"))


@pytest.mark.parametrize("number", [1, 3])
def test_a_layer_binds_its_own_measures(scene, number):
    layer = davinci.Layout(scene).read_layer(number, 0).merged()
    measured = {key: np.asarray(_kernel.port_p4_measure(layer, key)) for key in MEASURES}
    ctx = Context(layer.size, props=layer._props, shape=_Shape(layer))
    source = "; ".join(f"put('{key}', shape.{key})" for key in MEASURES)
    compile_expression(source).run(ctx)
    for key in MEASURES:
        assert np.asarray(ctx.written[key]).tolist() == measured[key].tolist()
    have = ["shape." + key for key in sorted(MEASURES)]
    with pytest.raises(ExpressionError) as got:
        compile_expression("shape.volume").run(Context(layer.size, shape=_Shape(layer)))
    assert str(got.value) == f"shape.volume is not a measurement this engine provides -- have {have}"
    stored = layer.evaluate("put('a', shape.area * 2)")
    assert stored.props["a"] == (measured["area"] * 2).tolist()
