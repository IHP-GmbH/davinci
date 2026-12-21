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
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <http://www.gnu.org/licenses/>.
"""Compare net expressions, per-ring properties and stream equality to independent column models."""

import numpy as np
import pytest

from davinci import _kernel
from davinci.props import Props
from davinci.settings import settings


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def graph(values):
    if values is None:
        return np.empty(0, np.int64)
    a = np.asarray(values)
    if a.ndim != 1:
        raise ValueError(f"ring stream: graph column must be 1-D, not {a.ndim}-D")
    if a.size and a.dtype.kind not in "biu":
        raise TypeError(f"ring stream: graph column must hold integers, not {a.dtype}")
    return a.astype(np.int64)


def variable(value):
    if isinstance(value, str):
        return np.array([value.encode("utf-8").decode("utf-8")], object)
    a = np.asarray(value)
    if a.ndim > 1:
        raise ValueError("expression variable must be scalar or one-dimensional")
    return np.ascontiguousarray(a, dtype=np.float64).reshape(-1)


def parse(node):
    kind = node[0]
    kind.encode("utf-8")
    if kind in ("str", "name"):
        return kind, node[1].encode("utf-8").decode("utf-8")
    if kind == "num":
        return kind, float(node[1])
    if kind == "seq":
        return kind, tuple(parse(item) for item in node[1])
    if kind in ("var", "bin", "un", "call"):
        name = node[1].encode("utf-8").decode("utf-8")
        return kind, name, tuple(parse(item) for item in (node[2] if kind == "call" else node[2:]))
    if kind == "if":
        return kind, tuple(parse(item) for item in node[1:])
    if kind == "attr":
        name = node[2].encode("utf-8").decode("utf-8")
        return kind, name, parse(node[1])
    raise ValueError("expression: unsupported syntax node")


def _expr(node, env, totals, written, skipped):
    kind = node[0]
    n = len(skipped)

    def evaluate(child):
        return _expr(child, env, totals, written, skipped)

    if kind in ("num", "str"):
        return np.full(n, node[1], object if kind == "str" else np.float64)
    if kind == "seq":
        for child in node[1]:
            evaluate(child)
    elif kind == "name":
        if node[1] not in env:
            raise ValueError(f"'{node[1]}' is not a variable, a property or anything this expression language provides")
        return env[node[1]]
    elif kind == "var":
        env[node[1]] = evaluate(node[2][0])
        return env[node[1]]
    elif kind == "if":
        cond, yes, no = map(evaluate, node[1])
        return np.where(cond, yes, no)
    elif kind == "bin":
        a, b = map(evaluate, node[2])
        return {"+": np.add, ">": np.greater}[node[1]](a, b).astype(np.float64)
    elif kind == "un":
        return -evaluate(node[2][0])
    elif kind == "attr":
        raise ValueError("shape is not a measurement this engine provides per net")
    elif node[1] == "put":
        key, value = node[2]
        written[key[1]] = evaluate(value)
        return written[key[1]]
    elif node[1] == "skip":
        skipped |= evaluate(node[2][0]) != 0
    else:
        key = node[2][0][1]
        if key not in totals:
            raise ValueError(f"{node[1]}({key}): no secondary layer was given that name")
        return totals[key][node[1]]


def model(tree, net, area, boundary, secondary, dbu, variables=None):
    program = parse(tree)
    ids, primary, length = map(graph, (net, area, boundary))
    totals = {str(k): (graph(v[0]), graph(v[1])) for k, v in secondary.items()}
    inputs = {str(k): variable(v) for k, v in (variables or {}).items()}
    if dbu <= 0:
        raise ValueError("evaluate_nets: invalid dbu")
    env = {}
    for k, v in sorted(inputs.items()):
        if len(v) not in (1, len(ids)):
            raise ValueError("evaluate_nets: variable column size differs from primary")
        env[k] = np.broadcast_to(v, ids.shape)

    def measure(a, factor):
        if ((ids < 0) | (ids >= len(a))).any():
            raise ValueError("evaluate_nets: net id out of range")
        return a[ids].astype(np.float64) * factor

    unit = 1. / dbu
    env.setdefault("area", measure(primary, unit * unit))
    env.setdefault("perimeter", measure(length, unit))
    layers = {k: {"area": measure(a, unit * unit), "perimeter": measure(b, unit)}
              for k, (a, b) in totals.items()}
    written, skipped = {}, np.zeros(len(ids), bool)
    _expr(program, env, layers, written, skipped)
    return dict(sorted(written.items())), skipped


def put(name, expr):
    return "call", "put", [("str", name), expr]


def run(*args):
    return _kernel.port_p5_evaluate_nets(*args)


def compare_errors(actual, reference):
    with pytest.raises(Exception) as expected:
        reference()
    with pytest.raises(type(expected.value)) as got:
        actual()
    assert type(got.value) is type(expected.value)
    assert str(got.value) == str(expected.value)


def check_columns(got, expected):
    assert list(got[0]) == list(expected[0])
    for name in expected[0]:
        a, b = got[0][name], expected[0][name]
        assert type(a) is np.ndarray and a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)
        if a.dtype == np.float64:
            np.testing.assert_array_equal(np.signbit(a), np.signbit(b))
    assert got[1].dtype == bool
    np.testing.assert_array_equal(got[1], expected[1])


@pytest.mark.parametrize("net", [[], [1], [1, 0, 1, 0]])
def test_program(net):
    tree = ("seq", [
        ("var", "v", ("bin", "+", ("name", "x"), ("call", "area", [("name", "m")]))),
        put("é", ("name", "text")), put("a", ("name", "v")),
        put("a", ("un", "-", ("name", "v"))),
        put("binary", ("if", ("name", "area"), ("name", "text"), ("name", "x"))),
        ("call", "skip", [("bin", ">", ("name", "perimeter"), ("num", 1))]),
    ])
    variables = {"x": np.arange(len(net), dtype=">i2")[::-1], "text": "楷\x00"}
    args = tree, np.array(net, np.int32), [0, 2**31 - 1], [0, 7], {"m": ([5, 9], [1, 2])}, 2, variables
    check_columns(run(*args), model(*args))


def test_scalar_numeric_signed_zero_text_and_nan():
    tree = ("seq", [put("x", ("name", "x")), put("nan", ("num", float("nan"))), put("s", ("str", ""))])
    args = tree, [1, 1, 0], [1, 1], [4, 4], {}, 1, {"x": -0.0}
    check_columns(run(*args), model(*args))


@pytest.mark.parametrize("args", [
    (("bad",), [[1]], [0.5], [], {}, 0, {"x": [[1]]}),
    (("num", 2), [[1]], [0.5], [], {}, 0, {}),
    (("num", 2), [3], [0], [0], {"s": ([[0]], [0.25])}, -1, {"x": [[1]]}),
    (("num", 2), [3], [0], [0], {}, -1, {"x": [[1]]}),
    (("num", 2), [3], [0], [0], {}, -1, {"x": [1, 2]}),
    (("num", 2), [3], [0], [0], {}, 1, {"x": [1, 2]}),
    (("name", "missing"), [-1], [0], [0], {}, 1, {}),
    (("name", "missing"), [], [], [], {}, 1, {}),
    (("attr", ("name", "shape"), "area"), [0], [0], [0], {}, 1, {}),
    (("call", "area", [("name", "missing")]), [0], [0], [0], {}, 1, {}),
    (("seq", [("str", "\ud800"), ("bad",)]), [0], [], [], {}, 1, {}),
])
def test_program_first_error(args):
    compare_errors(lambda: run(*args), lambda: model(*args))


def rows(column, present, net, keys=None):
    values = np.asarray(column)
    ids, index, mask = (graph(c) for c in (net, keys, present))
    if keys is not None:
        if (index[1:] < index[:-1]).any():
            raise ValueError("properties: keys must be sorted")
        pos = np.searchsorted(index, ids)
        if any(j == len(index) or index[j] != v for j, v in zip(pos, ids)):
            raise ValueError("properties: net key absent")
        ids = pos
    if values.ndim != 1 or len(values) != len(mask):
        raise ValueError("property: value and presence column lengths differ")
    if ((ids < 0) | (ids >= len(values))).any():
        raise ValueError("property: row index outside value column")
    text = values.dtype.kind in "OUS"
    values = np.ascontiguousarray(values, dtype=object if text else np.float64)
    return np.where(mask[ids] != 0, values[ids], None if text else np.nan)


@pytest.mark.parametrize("args", [
    ([], [], [], []), ([3], [True], [0], None),
    (np.array(["a", None, object()], object), [1, 0, 255], [2, 0, 1, 2], None),
    (np.array([b"a", b"c"]), [False, True], [301, -9, 301], [-9, 301]),
    (np.array(["", "雪"]), [True, False], [1, 0], None),
    (np.array([-0., 42., np.inf]), [1, 0, 1], [2**31 - 1, -2**31], [-2**31, -2**31, 2**31 - 1]),
])
def test_property_rows(args):
    actual, expected = _kernel.port_p5_property_rows(*args), rows(*args)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)
    if actual.dtype == object and type(args[0]) is np.ndarray and args[0].dtype == object:
        assert actual[0] is actual[3] is args[0][2]


@pytest.mark.parametrize("args", [
    ([[0]], [0.5], [[0]], [[0]]), ([[0]], [0.5], [0], [[0]]),
    ([[0]], [0.5], [0], [2, 1]), ([[0]], [], [0], [2, 1]),
    ([[0]], [], [3], [2]), ([], [1], [0], None), ([1.], [0], [-1], None),
])
def test_property_first_error(args):
    compare_errors(lambda: _kernel.port_p5_property_rows(*args), lambda: rows(*args))


def same_rings(a, b):
    left = tuple(graph(a[i]) for i in range(3))
    right = tuple(graph(b[i]) for i in range(3))
    return all(np.array_equal(x, y) for x, y in zip(left, right))


@pytest.mark.parametrize("diff", [None, 0, 1, 2])
def test_same_rings(diff):
    # The repeated bridge vertices describe a hole in a single ring.
    x = [0, 0, 30, 30, 0, 10, 20, 20, 10, 10, -2**31, 2**31 - 1, 0]
    y = [0, 30, 30, 0, 0, 10, 10, 20, 20, 10, -1, -9, 3]
    left = np.array(x, np.int32), np.array(y, np.int32), np.array([10, 3], np.uint32)
    right = tuple(np.array(col, np.int64) for col in left)
    if diff is not None:
        right[diff][-1] += 1
    assert _kernel.port_p5_same_rings(left, right) is same_rings(left, right)


@pytest.mark.parametrize("a,b", [(([], [], []), ([], [], [])), (([1], [2], [1]), ([1], [2], [1]))])
def test_short_ring_streams(a, b):
    assert _kernel.port_p5_same_rings(a, b) is same_rings(a, b)


def test_ring_equality_validates_both_streams():
    a, b = ([1], [1], [1]), ([2], [2.5], [[0]])
    compare_errors(lambda: _kernel.port_p5_same_rings(a, b), lambda: same_rings(a, b))


@pytest.mark.parametrize("mask,refuses", [([1, 1], False), ([0, 1], True)])
def test_retained_object_publication(mask, refuses):
    tree = put("kind", ("if", ("name", "flag"), ("str", "wire"), ("num", 1)))
    args = tree, [1, 0], [2, 4], [3, 9], {}, 2, {"flag": mask}
    expected = model(*args)[0]["kind"]
    result = _kernel.port_p5_evaluate_nets(*args, _retain=True)[0]["kind"]
    props = Props(2)

    def publish_model():
        return [item.encode("utf8").decode("utf8") for item in expected]

    if refuses:
        compare_errors(lambda: _kernel._p5_put_written(props, "kind", result), publish_model)
    else:
        _kernel._p5_put_written(props, "kind", result)
        np.testing.assert_array_equal(props.column("kind"), publish_model())


def test_pinned_values_and_command_mask(tmp_path):
    import davinci
    import _gdsgen as gds

    path = tmp_path / "net-columns.gds"
    path.write_bytes(gds.library(gds.structure("TOP", gds.boundary(3, 0, [(0, -7), (19, 5), (0, 12)]))))
    layout = davinci.Layout(str(path))
    layer = layout.read_layer(3)
    token = layout._column_token(3, 0, "x")
    values = layer.x.copy()
    n = len(values)
    net = np.zeros(n, np.int32)
    tree = ("seq", [put("x", ("name", "v")), ("call", "skip", [("bin", ">", ("name", "v"), ("num", 0))])])
    args = tree, net, [17], [31], {}, 1
    expected, skipped = model(*args, {"v": values})
    written, flags = _kernel.port_p5_evaluate_nets(*args, {"v": token}, _retain=True, _retain_skip=True)
    store = Props(n)
    _kernel._p5_put_written(store, "x", written["x"])
    np.testing.assert_array_equal(store.column("x"), expected["x"])
    np.testing.assert_array_equal(flags.export(), skipped)
    np.testing.assert_array_equal(_kernel.port_p5_nonzero(flags), np.nonzero(skipped)[0])
    np.testing.assert_array_equal(_kernel.port_p5_keep_rows(flags), np.nonzero(~skipped)[0])
    query = np.arange(n, dtype=np.int32)[::-1]
    actual = _kernel.port_p5_property_rows(token, flags, query)
    np.testing.assert_array_equal(actual, rows(values, skipped, query))
    assert layout._forget(3, 0, "polygon")
    stale = ("layer 3/0 has been forgotten -- its arrays viewed engine memory that is now released. "
             "Read it again to get a live layer.")
    with pytest.raises(RuntimeError) as err:
        _kernel.port_p5_property_rows(token, [[1]], [1.5])
    assert type(err.value) is RuntimeError and str(err.value) == stale
    with pytest.raises(RuntimeError) as err:
        run(*args, {"v": token})
    assert type(err.value) is RuntimeError and str(err.value) == stale


def test_foreign_text_decoder_error_only_for_selected_values():
    class BytesFromCaller(str):
        def encode(self, encoding):
            assert encoding == "utf-8"
            return b"\xff"

    tree = put("x", ("if", ("name", "flag"), ("name", "v"), ("num", 2)))
    args = tree, [0, 0], [1], [1], {}, 1
    for retain in (False, True):
        with pytest.raises(UnicodeDecodeError) as got:
            _kernel.port_p5_evaluate_nets(*args, {"flag": [0, 1], "v": BytesFromCaller("x")}, _retain=retain)
        with pytest.raises(UnicodeDecodeError) as expected:
            b"\xff".decode("utf-8")
        assert type(got.value) is type(expected.value) and got.value.args == expected.value.args
    got, _ = run(*args, {"flag": [0, 0], "v": BytesFromCaller("x")})
    np.testing.assert_array_equal(got["x"], np.full(2, 2., object))


def test_numeric_variable_strides_endian_and_boolean_bytes():
    values = [np.array([0, 2, 255], np.uint8).view(bool), np.array([0, 2**63, 2**64 - 1], np.uint64),
              np.array([8, 5, 4, 3, 2, 1], dtype=">i2")[::-2]]
    raw = bytearray(3 * 8 + 1)
    unaligned = np.ndarray((3,), dtype=np.float64, buffer=raw, offset=1)
    unaligned[:] = [-0., np.nan, np.inf]
    for v in [*values, unaligned]:
        args = put("v", ("name", "x")), [0, 0, 0], [1], [1], {}, 1, {"x": v}
        check_columns(run(*args), model(*args))


@pytest.mark.parametrize("dtype,strided", [
    (np.float64, False), (np.float64, True), (np.float32, False),
    (np.int32, False), (np.uint64, True), (np.bool_, False),
])
def test_property_values_borrow_or_snapshot_before_output_allocation(monkeypatch, dtype, strided):
    values = np.asarray([0, 1, 0, 1], dtype=dtype)
    if strided:
        values = values[::-1]
    present = np.array([1, 1, 1, 0], np.uint8)
    ids = np.array([2, 1, 0, 3], np.int32)
    # The original conversion kept a contiguous double view and copied the
    # other widths or strides. A public allocator could modify its input.
    admitted = np.ascontiguousarray(values, dtype=np.float64)
    empty = np.empty

    def mutate(*args, **kwargs):
        values[:] = 1
        return empty(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(np, "empty", mutate)
        result = _kernel.port_p5_property_rows(values, present, ids)
    assert all(values == 1)
    np.testing.assert_array_equal(result, np.where(present[ids], admitted[ids], np.nan))


@pytest.mark.parametrize("dtype", [np.uint8, np.int32, np.int64])
def test_checked_property_rows_keep_their_width_across_allocation(monkeypatch, dtype):
    ids = np.array([1, 0, 1], dtype=dtype)
    values = np.array(["near", None], dtype=object)
    mask = np.ones(2, np.uint8)
    expected = rows(values, mask, ids)
    allocate = np.empty

    def change_rows(*args, **kwargs):
        ids[:] = 0
        return allocate(*args, **kwargs)

    _kernel.port_p5_bytes_copied(True)
    with monkeypatch.context() as patch:
        patch.setattr(np, "empty", change_rows)
        actual = _kernel.port_p5_property_rows(values, mask, ids)
    assert ids.tolist() == [0, 0, 0]
    np.testing.assert_array_equal(actual, expected)
    assert _kernel.port_p5_bytes_copied(True) == {"into": 0, "out_of": 0, "widened": 0}
