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
"""Admission, name resolution and export of the P4 column VM."""

import numpy as np
import pytest

from davinci import _kernel, expressions
from davinci.props import Props
from davinci.settings import settings


@pytest.fixture(autouse=True)
def cpu_route():
    old = settings.device
    settings.device = "cpu"
    try:
        yield
    finally:
        settings.device = old


def vm_value(value):
    """The legacy VM admits numbers, or a column containing only text and missing entries."""
    if value is None or isinstance(value, str):
        return np.array([value], dtype=object)
    if isinstance(value, (int, float, bool, np.number)):
        return np.array([float(value)])
    values = np.asarray(value)
    if values.ndim == 0:
        return vm_value(values.item())
    if values.dtype.kind in "biuf":
        if values.ndim != 1:
            raise ValueError(f"Buffer has wrong number of dimensions (expected 1, got {values.ndim})")
        return np.ascontiguousarray(values, dtype=np.float64)
    out = np.empty(len(values), dtype=object)
    for i, item in enumerate(values):
        if item is None:
            out[i] = None
        elif isinstance(item, str):
            out[i] = item.encode("utf-8").decode("utf-8")
        else:
            raise ValueError("a string property contains an unsupported value")
    return out


def vm_output(values, scalar=True):
    if scalar and len(values) == 1:
        item = values[0]
        return item.item() if isinstance(item, np.generic) else item
    return values.copy()


def run_program(source, context):
    return _kernel.port_p4_program(expressions.compile_expression(source).tree, context)


def assert_result(actual, expected):
    if isinstance(expected, np.ndarray):
        assert type(actual) is np.ndarray
        assert actual.dtype == expected.dtype
    else:
        assert type(actual) is type(expected)
    np.testing.assert_equal(actual, expected)


@pytest.mark.parametrize("values", [
    [], [None], np.array(4, dtype=np.int16), np.array([True]), np.array([], object),
    np.array(["", "μ\0", None, "μ\0"], object)[::-1], np.array(["β", "β"]),
    np.array([-(2**31), 2**31-1], dtype=">i4"), np.arange(12, dtype=np.float32)[1::3],
    np.array([2**63, 2**64-1], dtype=np.uint64),
])
def test_parameter_column_and_output(values):
    ref = vm_value(values)
    actual = run_program("a", expressions.Context(len(ref), variables={"a": values}))
    assert_result(actual, vm_output(ref))


def test_keyed_attribute_property_and_local_precedence():
    props = Props(4)
    values = np.array([2, -1, 0, 2], dtype=np.int32)
    props.put("v", values)
    props.put("skip", 3)
    ctx = expressions.Context(4, {"v": 88}, props, {"v": 99}, {"cap": {"m": values}},
                              shape={"bbox.width": values[::-1]})
    ctx.locals["v"] = 7
    got = run_program("var a = v + cap(m); put('q', a + shape.bbox.width); value('v')", ctx)
    assert_result(got, vm_value(values))
    np.testing.assert_equal(ctx.locals["a"], 7.0 + values)
    np.testing.assert_equal(ctx.written["q"], 7.0 + values + values[::-1])
    np.testing.assert_equal(run_program("skip", ctx), np.full(4, 3.0))
    assert np.isnan(run_program("value('missing')", ctx))


def test_mixed_result_and_singleton_broadcast():
    inputs = np.array([1, 0, -1, 0], np.int32)
    actual = run_program("a ? 'yes' : b", expressions.Context(4, variables={"a": inputs, "b": [3]}))
    expected = np.array(["yes" if num else 3.0 for num in inputs], object)
    assert_result(actual, expected)
    assert_result(run_program("b + 1", expressions.Context(4, variables={"b": [3]})), 4.0)


@pytest.mark.parametrize("value", [np.array(["x", 4, None], object), np.zeros((1, 3)), [b"unknown"]])
def test_first_bad_column_precedes_later_invalid_call(value):
    with pytest.raises(ValueError) as ref:
        vm_value(value)
    with pytest.raises(ValueError) as err:
        run_program("v; absent()", expressions.Context(3, variables={"v": value}))
    assert type(err.value) is type(ref.value)
    assert str(err.value) == str(ref.value)


@pytest.mark.parametrize("source,reason", [
    ("value(); absent()", "value(name) takes exactly one name"),
    ("put(x); skip(1, 2)", "put(name, value) takes a name and a value"),
    ("skip(1, 2); value()", "skip takes one argument at most"),
    ("cap(); skip(1, 2)", "cap(symbol) takes exactly one symbol"),
    ("absent(); value()", "absent() is not part of the expression language this engine implements"),
    ("v; absent()", "expression column has the wrong row count"),
])
def test_bind_errors_in_syntax_order(source, reason):
    with pytest.raises(ValueError) as err:
        run_program(source, expressions.Context(2, {"v": [1, 2, 3]}, keyed={"cap": {}}))
    assert type(err.value) is ValueError and str(err.value) == reason


def test_foreign_encoder_can_replace_the_next_argument():
    def source():
        data = np.array(["", "before", None], dtype=object)

        class Change(str):
            def encode(self, encoding):
                assert encoding == "utf-8"
                data[1] = "after"
                return b"first"

        data[0] = Change("before")
        return data

    expected = vm_output(vm_value(source()))
    assert_result(run_program("v", expressions.Context(3, {"v": source()})), expected)


def test_core_pin_retirement_precedes_later_binding_error(tmp_path):
    from test_py2cpp_full_f0 import STALE, _open

    layout = _open(tmp_path)
    read = layout.read_layer(1)
    token = layout._column_token(1, 0, "x")
    ctx = expressions.Context(len(token), {"v": token})
    assert_result(run_program("v", ctx), vm_value(read.x))
    assert layout._forget(1, 0, "polygon")
    with pytest.raises(RuntimeError) as err:
        run_program("v; absent()", ctx)
    assert type(err.value) is RuntimeError and str(err.value) == STALE


def test_tree_binding_records_inputs_before_running_the_statements():
    def model(tree, ctx):
        inputs, declared, local = {}, set(), {}

        def bind(node):
            tag = node[0]
            if tag == "seq":
                children = [bind(part) for part in node[1]]
                return lambda: [child() for child in children][-1]
            if tag == "var":
                child = bind(node[2])
                declared.add(node[1])

                def assign():
                    local[node[1]] = child()
                    return local[node[1]]

                return assign
            if tag == "name":
                name = node[1]
                if name not in declared:
                    inputs[name] = vm_value(ctx.variables[name])
                return lambda: local[name] if name in local else inputs[name]
            if tag == "bin":
                left, right = bind(node[2]), bind(node[3])
                return lambda: left() + right()
            if tag == "attr":
                key = node[2]
                inputs[key] = vm_value(ctx.shape[key])
                return lambda: inputs[key]
            raise AssertionError(tag)

        return vm_output(bind(tree)())

    class Measures(dict):
        def __getitem__(self, key):
            self.calls += 1
            return np.full(3, self.calls)

    def context():
        shape = Measures(area=None)
        shape.calls = 0
        return expressions.Context(3, {"v": np.arange(3, dtype=np.int32)}, shape=shape)

    tree = expressions.compile_expression("var v = v + shape.area; v + shape.area").tree
    reference, actual = context(), context()
    assert_result(_kernel.port_p4_program(tree, actual), model(tree, reference))
    assert actual.shape.calls == reference.shape.calls == 2
