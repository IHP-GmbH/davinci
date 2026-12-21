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
"""Differential input and syntax tests for the native polygon predicate compiler."""

import numpy as np
import pytest

from davinci import _kernel
from davinci.expressions import ExpressionError
from davinci.settings import settings

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)


def boxes(n, dtype=np.int32):
    x = (np.arange(n, dtype=dtype)[:, None] * 4 + np.array([0, 0, 2, 2], dtype)).ravel()
    y = np.tile(np.array([0, 2, 2, 0], dtype), n)
    return _kernel.Region.from_rings(0, x, y, np.full(n, 4, np.int64), merge=False)


def variable_column(value, size):
    values = np.asarray(value)
    if values.ndim > 1 or (values.ndim == 1 and len(values) != size):
        raise ValueError("an expression variable column has one value per row")
    if values.dtype.kind not in "OU":
        return np.broadcast_to(values.astype(float), (size,))
    out = np.empty(size, object if values.dtype.kind == "O" else values.dtype)
    for i in range(size):
        word = values[i] if values.ndim else values.item()
        if isinstance(word, str):
            word = word.encode("utf8").decode("utf8")
        elif isinstance(word, (bool, int, float, np.number)):
            word = float(word)
        elif word is not None:
            raise TypeError("an expression variable contains unsupported objects")
        out[i] = word
    return out


def truth(values):
    a = np.asarray(values)
    if a.dtype.kind == "O":
        return np.array([bool(x) if isinstance(x, str) else x is not None for x in a], bool)
    a = a.astype(float)
    return ~np.isnan(a) & (a != 0)


def model(tree, variables, n, props=None):
    args = {k: v if isinstance(v, (str, bool, int, float, np.number)) else variable_column(v, n)
            for k, v in variables.items()}
    props, scope, skipped = props or {}, {}, np.zeros(n, bool)

    def literal(node, where):
        if node[0] in ("name", "str"):
            return node[1]
        raise ExpressionError(f"{where} needs a property name written out, not a computed one")

    def call(name, args):
        if name == "put":
            if len(args) != 2:
                raise ExpressionError("put(name, value) takes a name and a value")
            literal(args[0], name)
            return read(args[1])
        if name == "value":
            if len(args) != 1:
                raise ExpressionError("value(name) takes exactly one name")
            return props.get(literal(args[0], name), np.nan)
        if name == "skip":
            if len(args) > 1:
                raise ExpressionError("skip takes one argument at most")
            mask = truth(read(args[0])) if args else True
            skipped[:] |= mask
            return mask
        raise ExpressionError(f"{name}() is not part of the expression language")

    def read(node):
        op = node[0]
        if op in ("num", "str"):
            return node[1]
        if op == "seq":
            return ([read(child) for child in node[1]] or [0])[-1]
        if op == "name":
            key = node[1]
            if key in scope:
                return scope[key]
            if key in args:
                return args[key]
            if key == "skip":
                return call("skip", [])
            if key in props:
                return props[key]
            raise ExpressionError(f"{key!r} is not a variable, a property or anything this expression language provides")
        if op == "var":
            scope[node[1]] = read(node[2])
            return scope[node[1]]
        if op == "call":
            return call(node[1], node[2])
        if op == "bin":
            a, b = read(node[2]), read(node[3])
            return {"==": np.equal, "+": np.add, ">": np.greater}[node[1]](a, b)
        if op == "if":
            return np.where(truth(read(node[1])), read(node[2]), read(node[3]))
        if op == "un":
            return ~truth(read(node[2]))
        if op == "attr":
            if node[1] != ("name", "shape"):
                raise ExpressionError("only shape measurements support dotted access")
            if node[2] == "area":
                return 4
            raise ExpressionError("unknown shape measurement")
        raise ExpressionError("unknown expression syntax")

    keep = truth(read(tree)) & ~skipped
    return np.flatnonzero(keep).astype(np.int64)


def outcome(fn, *args):
    try:
        return fn(*args)
    except Exception as err:
        return type(err), str(err)


def compare(n, tree, arguments, props=None):
    store = _kernel.P2Props(n)
    for key, value in (props or {}).items():
        store.put(key, value)
    expected = outcome(model, tree, arguments, n, props)
    actual = outcome(_kernel.port_p2_expression_rows, boxes(n), tree, store, arguments, 1)
    if isinstance(expected, tuple):
        assert actual == expected
    else:
        assert actual.dtype == np.int64
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("values,n", [
    ([], 0), (np.array([], object), 0), (np.array([1 << 31], np.uint64), 1),
    (np.array([0, 127, 255], np.uint8).view(bool), 3),
    (np.array([np.nan, -0., 1., -2.])[::-1], 4),
    (np.array(1.5), 3), (np.array(None, object), 3), (np.array(0, object), 2),
    (np.array([None, "", "雪", 0., 1, False, np.nan], object)[::-1], 7),
    (np.array(["0", "", "2", "", "0", "", "3"], dtype=">U2")[::2], 4),
])
def test_variable_columns(values, n):
    compare(n, ("name", "v"), {"v": values})


def test_interned_names_shadow_arguments_and_value_reads_property():
    v, zero = ("name", "v"), ("num", 0)
    tree = ("seq", [
        ("var", "v", ("bin", "+", v, ("num", 1))),
        ("call", "skip", [("bin", "==", v, ("num", 2))]),
        ("if", ("un", "!", ("bin", "==", v, zero)),
         ("call", "put", [v, ("bin", ">", v, ("call", "value", [v]))]), zero),
    ])
    compare(5, tree, {"v": [-1, 0, 1, 3, 3]}, {"v": np.array([0, -2, 0, 1, 5.])})


@pytest.mark.parametrize("word", ["a\x00b", "É", "雪", "🚂"])
def test_unicode_and_object_equality(word):
    for dtype in ("<U5", ">U5", object):
        values = np.asarray(["", word, word, "42"], dtype=dtype)[::-1]
        compare(4, ("bin", "==", ("name", "v"), ("str", word)), {"v": values})


@pytest.mark.parametrize("tree,arguments", [
    (("unknown",), {}),
    (("name", "bad"), {"unused": np.array([1, 2])}),
    (("name", "bad"), {"first": np.array([object()], object), "second": [2, 3]}),
    (("name", "bad"), {"first": np.array(["\ud800"], "U1")}),
    (("name", "bad"), {"unused": 10**400}),
    (("bin", "+", ("name", "bad"), ("call", "who", [])), {}),
    (("call", "who", [("name", "bad")]), {}),
    (("call", "put", [("num", 0), ("name", "bad")]), {}),
    (("call", "put", []), {}),
    (("call", "value", []), {}), (("call", "value", [("num", 0)]), {}),
    (("call", "skip", [("name", "bad")] * 2), {}),
    (("attr", ("num", 1), "area"), {}),
    (("attr", ("name", "shape"), "bad"), {}),
])
def test_refusals_and_priority(tree, arguments):
    compare(1, tree, arguments)


def test_foreign_encoder_can_replace_a_later_word():
    def arguments():
        values = np.array([None, "x"], object)

        class Word(str):
            def encode(self, encoding):
                assert encoding == "utf8"
                values[1] = ""
                return super().encode(encoding)

        values[0] = Word("x")
        return {"v": values}

    tree = ("name", "v")
    expected = model(tree, arguments(), 2)
    actual = _kernel.port_p2_expression_rows(boxes(2), tree, None, arguments(), 1)
    np.testing.assert_array_equal(actual, expected)
