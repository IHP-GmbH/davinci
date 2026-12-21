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
"""Compare label, property and stack admissions to the 45cdf705 row models."""

import fnmatch
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _core, _kernel, cppnets, expressions, flatness
from davinci._command_bodies import labels
from davinci._port_p3_cmds import Mixin
from davinci.connectivity import Connectivity
from davinci.selects import Pattern


def outcome(fn, *args):
    try:
        return fn(*args)
    except Exception as exc:
        return type(exc), str(exc)


def same(actual, expected):
    if isinstance(expected, np.ndarray):
        assert type(actual) is type(expected) and actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
        if expected.dtype == np.float64:
            np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))
    elif isinstance(expected, dict):
        assert list(actual) == list(expected)
        for key in expected:
            same(actual[key], expected[key])
    elif isinstance(expected, (tuple, list)):
        assert type(actual) is type(expected) and len(actual) == len(expected)
        for a, b in zip(actual, expected):
            same(a, b)
    else:
        assert actual == expected


BOUND = 1 << 29


def window(**cols):
    for name, col in cols.items():
        if col.shape[0] and (int(col.max()) > BOUND or int(col.min()) < -BOUND):
            raise OverflowError(f"texts(as_boxes): {name} leaves the +-2**29 window this "
                                "relation's integer products are proven inside -- a "
                                "coordinate that far out would wrap int64 without raising")


class BoxLayer:
    def __init__(self, width):
        self.text_array = SimpleNamespace(x=np.empty(0, width))

    def from_rings(self, x, y, sizes):
        return x, y, sizes


def boxes(layer, columns, grow):
    x, y, _ = (np.asarray(c).astype(np.int64) for c in columns)
    window(x=x, y=y)
    left, bottom, right, top = map(np.int64, (-grow, -grow, grow, grow))
    if x.ndim != 1 or y.ndim != 1:
        raise TypeError("expected a one-dimensional numeric column")
    if x.size != y.size:
        raise ValueError("column lengths differ")
    a, b, c, d = x + left, x + right, y + bottom, y + top
    window(x0=a, x1=b, y0=c, y1=d)
    width = np.asarray(layer.text_array.x).dtype
    if width not in (np.int32, np.int64):
        raise TypeError("tidy_rings: x and y must be int32 or int64, one width")
    # Nondegenerate rectangles have positive signed area and are reversed whole.
    return (np.column_stack((a, b, b, a)).astype(width)[:, ::-1].flatten(),
            np.column_stack((c, c, d, d)).astype(width)[:, ::-1].flatten(),
            np.full(x.size, 4, np.int64))


@pytest.mark.parametrize("width", [np.int32, np.int64])
@pytest.mark.parametrize("x,y,source,grow", [
    ([], [], [], 3), ([8, -3], [9, -4], [0, 1], 4), ([3], [4], [1], -2),
    ([BOUND], [-BOUND], [2], 0), ([BOUND + 1], [2**63 - 1], [0], "bad"),
    ([0], [-(2**63)], [0], 2**80), ([0], [0], ["bad"], "bad"),
    ([-BOUND], [BOUND], [0], 1), ([BOUND], [-BOUND], [0], 1),
    ([0], [-BOUND], [0], 1), ([0], [BOUND], [0], 1),
    ([BOUND + 1], [0], [object()], 1), ([[0]], [[2]], [1], 1),
    ([1, 2], [3], [1], 1), ([1], [2], [0], "bad"), ([0], [0], [0], 2**80),
    (np.arange(9, dtype='>i4')[::-3], np.arange(3, dtype=np.uint32), [], 2),
])
def test_placed_boxes(monkeypatch, width, x, y, source, grow):
    layer = BoxLayer(width)
    cols = (x, y, source)
    monkeypatch.setattr(flatness, "flatten_labels", lambda *_: cols)
    same(outcome(labels.label_boxes, layer, [0], grow), outcome(boxes, layer, cols, grow))


def test_point_snapshot_precedes_next_admission(monkeypatch):
    def run(model):
        x = np.array([12], np.int64)
        events = []

        def columns():
            yield x
            x[0] = 2**60
            yield [9]
            events.append("source")
            yield [0]

        class Grow(int):
            def __neg__(self):
                events.append("negate")
                return -1

        if model:
            result = boxes(BoxLayer(np.int32), columns(), Grow(1))
        else:
            monkeypatch.setattr(flatness, "flatten_labels", lambda *_: columns())
            result = labels.label_boxes(BoxLayer(np.int32), [], Grow(1))
        return result, events

    same(run(False), run(True))


@pytest.mark.parametrize("col", [np.array(3), np.empty((1, 0)), np.array([np.nan]),
                                 np.array([0, 2**63], np.uint64), np.array([-(2**63)], '>i8'),
                                 np.array([BOUND, 9, -BOUND], np.int32)[::-2]])
def test_window_foreign_forms(col):
    same(outcome(lambda: labels._require_window(first=col, second=np.array([BOUND + 1]))),
         outcome(lambda: window(first=col, second=np.array([BOUND + 1]))))


def reader(tmp_path, raw):
    import _gdsgen as gds
    elem = gds.text(5, 0, 0, 0, "abcd").replace(b"abcd", raw)
    path = tmp_path / "words.gds"
    path.write_bytes(gds.library(gds.structure("TOP", elem)))
    layout = _core.Layout(path)
    return layout, layout.read_labels(5).text_array


def match(array, want, glob=True, negate=False):
    layer = SimpleNamespace(_require_kind=lambda _: None, _refbase=lambda: None,
                            _text_array=array, select=lambda rows: rows)
    pattern = Pattern("", glob)
    pattern.value = want
    return Mixin._p3_texts(layer, [] if want is None else [pattern], negate)


def match_rows(words, want, glob, negate):
    if glob and want is not None and ("{" in want or "}" in want):
        raise ValueError("texts: brace alternation is unsupported")
    data = [word.encode("utf8") for word in words]
    pattern = None if want is None else want.encode("utf8").decode()
    hits = [pattern is None or (fnmatch.fnmatchcase(w.decode(), pattern) if glob else w.decode() == pattern)
            for w in data]
    return np.asarray([i for i, v in enumerate(hits) if v != negate], dtype=np.int64)


@pytest.mark.parametrize("raw", [b'abcd', b'x\xe2\x82!', b'\xed\xa0\x80!', 'éé'.encode()])
def test_pinned_labels_after_detach_and_live_edits(tmp_path, raw):
    layout, array = reader(tmp_path, raw)
    words = [raw.decode("utf8", "replace")]
    assert layout._forget(5, 0, "text")
    del layout
    for want, glob, negate in [(words[0], False, False), ("?*", True, False), (None, True, True)]:
        same(match(array, want, glob, negate), match_rows(words, want, glob, negate))
    public = array.text
    assert public == words and public is array.text
    public[:] = ["ed", "edited", "ed"]
    same(match(array, "ed*"), match_rows(public, "ed*", True, False))
    public.append(None)
    for want in ["{", "ed*", "\ud800"]:
        same(outcome(match, array, want), outcome(match_rows, public, want, True, False))


def test_pattern_exposes_labels_before_encoding(tmp_path):
    _, array = reader(tmp_path, b"abcd")

    class PatternText(str):
        def __contains__(self, item):
            array.text[:] = ["LIVE", "live"]
            return False

    same(match(array, PatternText("L*")), np.array([0], np.int64))


def graph(values):
    if values is None:
        return np.empty(0, np.int64)
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"ring stream: graph column must be 1-D, not {arr.ndim}-D")
    if arr.size and arr.dtype.kind not in 'biu':
        raise TypeError(f"ring stream: graph column must hold integers, not {arr.dtype}")
    return np.ascontiguousarray(arr, dtype=np.int64)


def take_words(names, source):
    words = [str(v).encode() for v in names or ()]
    rows = graph(source)
    out = []
    for i in rows:
        if not 0 <= i < len(words):
            raise ValueError("texts: source out of range")
        out.append(words[i])
    return [w.decode() for w in out]


@pytest.mark.parametrize("words,source", [([3, "雪", None], [2, 1, 1]), ([], []),
                                          (["ok", "\udc00"], [-1]), (["a"], [-1]),
                                          (["a"], [[0]]), (np.arange(3), ["invalid"])])
def test_text_gather(words, source):
    for own in (True, False):
        same(outcome(lambda: list(_kernel.port_p5_take_texts(words, source, own))),
             outcome(take_words, words, source))


def test_text_gather_snapshot_before_source():
    def run(f):
        names = ["a", "b"]

        class Source:
            def __array__(self, dtype=None, copy=None):
                names[:] = ["z"]
                return np.array([1, 0, 1], np.int64)

        return f(names, Source())

    same(run(_kernel.port_p5_take_texts), run(take_words))
    held = _kernel.port_p5_take_texts(["a", "雪"], [1, 0], True)
    same(_kernel.port_p5_take_texts(held, [1, 0, 0]), take_words(held, [1, 0, 0]))


def property_column(value, size):
    if isinstance(value, np.ndarray) and value.ndim == 1:
        if value.size != size:
            raise ValueError("a property column has one value per row")
        textual = value.dtype == object
        return value.astype(object if textual else np.float64), "string" if textual else "number"
    if isinstance(value, str):
        result = np.empty(size, object)
        for i in range(size):
            result[i] = value
        return result, "string"
    if not isinstance(value, (bool, int, float, np.number)):
        raise TypeError("properties must be numbers or strings")
    number = float(value)
    return np.full(size, number, np.float64), "number"


@pytest.mark.parametrize("value,size", [(-0., 3), ("雪", 4), ("x", -1), (None, 0),
                                        (10**400, -1), (float("inf"), 0), (1, -1),
                                        (np.array([None, "x"], object), 2), (np.array(["x"]), 1),
                                        (np.arange(8)[::-2], 4), (np.arange(3), 2), (np.array(3), 1)])
def test_property_broadcast_and_refusals(value, size):
    same(outcome(_kernel.port_p2_property_column, value, size), outcome(property_column, value, size))


def put_model(state, value, present):
    column, kind = property_column(value, 3)
    mask = np.ones(3, np.uint8) if present is None else np.ascontiguousarray(present, dtype=np.uint8)
    if mask.ndim != 1:
        raise ValueError(f"Buffer has wrong number of dimensions (expected 1, got {mask.ndim})")
    if mask.size != 3:
        raise ValueError("property presence length mismatch")
    if kind == "string":
        prepared = [None] * 3
        for i in range(3):
            if mask[i] and column[i] is not None:
                prepared[i] = column[i].encode("utf8")
    else:
        prepared = [v if m else np.nan for v, m in zip(column, mask)]
    state[:] = [kind, prepared]


def model_column(state):
    if state[0] == "number":
        return np.array(state[1], np.float64)
    return np.array([None if v is None else v.decode("utf8") for v in state[1]], object)


@pytest.mark.parametrize("value,mask", [(np.array([-0., np.inf, np.nan]), [2, 0, 9]),
                                        ("\ud800", [0, 0, 0]), ("ok", [0, 1, 2]),
                                        (np.array(["saved", "\ud800", "last"], object), None),
                                        (np.array(["saved", 2, None], object), [1, 1, 1]),
                                        ("bad mask", [[1]]), ("len", [1]), (object(), [[1]])])
def test_masked_overwrite_state_after_failure(value, mask):
    store = _kernel.NumericProps(3)
    store.put("p", np.array([3., 4., 5.]))
    state = ["number", [3., 4., 5.]]
    same(outcome(store.put, "p", value, mask), outcome(put_model, state, value, mask))
    assert store.kind("p") == state[0]
    same(store.column("p"), model_column(state))


def property_rows(column, present, net, keys=None):
    arr = np.asarray(column)
    ids, kv, mask = graph(net), graph(keys), graph(present)
    if keys is not None:
        if np.any(kv[1:] < kv[:-1]):
            raise ValueError("properties: keys must be sorted")
        pos = np.searchsorted(kv, ids)
        if any(i == len(kv) or kv[i] != k for i, k in zip(pos, ids)):
            raise ValueError("properties: net key absent")
        ids = pos
    if arr.ndim != 1 or len(arr) != len(mask):
        raise ValueError("property: value and presence column lengths differ")
    if any(j < 0 or j >= len(arr) for j in ids):
        raise ValueError("property: row index outside value column")
    text = arr.dtype.kind in "OUS"
    data = np.ascontiguousarray(arr, dtype=object if text else np.float64)
    return np.array([data[j] if mask[j] else None if text else np.nan for j in ids], dtype=data.dtype)


@pytest.mark.parametrize("col,present,net,keys", [
    (np.array([-0., np.inf, 6.])[::-1], [True, False, True], [7, 3, 7], [3, 5, 7]),
    (np.array(["", None, object()], object), [2, 0, 9], [2, 0, 1, 2], None),
    (np.array([b"x", b"y"]), [1, 0], [0, 1], None), ([], [], [], []),
    ([[None]], [], [5], [2, 1]), ([[None]], [], [5], [2]), ([[0]], [1], [-1], None),
    ([1.], [False], [0, 1], None), ([1], [1.1], [[2]], [[0]]), ([1], [1.1], [2], [[0]]),
    ([1], [1.1], [2], [0]), (np.array([b"x"], dtype="V1"), [1], [-1], None),
])
def test_property_row_admission(col, present, net, keys):
    same(outcome(_kernel.port_p5_property_rows, col, present, net, keys),
         outcome(property_rows, col, present, net, keys))


def antenna_model(ratio, gate, metal, diodes, dbu, selected=None):
    def fraction(v):
        v.numerator, v.denominator
        return float(v)

    fraction(ratio)
    operands = [(graph(a), graph(p), fraction(f), fraction(g)) for a, p, f, g in (gate, metal)]
    ds = [(graph(a), fraction(f)) for a, f in diodes]
    ids = graph(selected)
    if dbu <= 0:
        raise ValueError("antenna: invalid dbu")
    n = len(operands[0][0])
    if any(len(a) != n or len(p) != n for a, p, _, _ in operands):
        raise ValueError("antenna: totals column lengths differ")
    if any(len(a) != n for a, _ in ds):
        raise ValueError("antenna: diode column length differs")
    if selected is None:
        ids = np.arange(n)
    if any(i < 0 or i >= n for i in ids):
        raise ValueError("antenna: selected net out of range")
    values, effective = {}, []
    every = np.ones(len(ids), bool)
    unit = 1. / dbu
    for label, (a, p, af, pf) in zip(("gate", "metal"), operands):
        area, perimeter = (a[ids].astype(float) * unit) * unit, p[ids].astype(float) * unit
        eff = area * af if abs(af) > 1.e-6 else np.zeros(len(ids))
        if abs(pf) > 1.e-6:
            eff += perimeter * pf
        effective.append(eff)
        if abs(af - 1.) <= 1.e-10 and abs(pf) <= 1.e-10:
            values["a" + label] = eff, every.copy()
        else:
            for prefix, raw, factor in (("a", area, af), ("p", perimeter, pf)):
                if abs(factor) > 1.e-10:
                    values[prefix + label] = raw, every.copy()
                    values[prefix + label + "_factor"] = np.full(len(ids), factor), every.copy()
            values["a" + label + "_eff"] = eff, every.copy()
    g, m = effective
    ratio_column = np.divide(m, g, out=np.full(len(ids), np.nan), where=g > 0)
    values = {"ratio": (ratio_column, every.copy()), **values}
    limit = np.full(len(ids), float(ratio))
    if ds:
        def spell(parts):
            return "(" + ",".join(format(v, ".12g") for v in parts) + ")"

        values["adiodes"] = np.array([spell((float(a[i]) * unit) * unit for a, _ in ds)
                                      for i in ids], object), every.copy()
        values["diode_factors"] = np.full(len(ids), spell(f for _, f in ds), object), every.copy()
        for a, f in ds:
            if abs(f) >= 1.e-10:
                limit += ((a[ids].astype(float) * unit) * unit) * f
    if ratio > Fraction(1, 10**10):
        values["max_ratio_eff"] = limit, np.abs(limit / float(ratio) - 1) >= 1.e-10
        values["max_ratio"] = np.full(len(ids), float(ratio)), every
    return values


def antenna_args():
    return (Fraction(3, 2), ([0, 16, 32], [0, 20, 40], 1, 0),
            ([4, 9, 5], [8, 10, 30], Fraction(1, 2), Fraction(1, 4)),
            [([0, 2, 8], Fraction(5, 3)), ([0, 0, 4], Fraction(0))], 4)


@pytest.mark.parametrize("selected", [None, [], [2, 0, 2], [-1], [[0]], ["bad"]])
def test_antenna_columns(selected):
    args = antenna_args() + (selected,)
    same(outcome(_kernel.port_p5_antenna_values, *args), outcome(antenna_model, *args))


@pytest.mark.parametrize("which,value", [(0, object()), (2, ([0], [1], 1, 0)), (3, [([], 1)]), (4, 0)])
def test_antenna_admission_order(which, value):
    args = list(antenna_args())
    args[which] = value
    for selected in ([-1], [[-1]]):
        same(outcome(_kernel.port_p5_antenna_values, *args, selected), outcome(antenna_model, *args, selected))


@pytest.mark.parametrize("rows", [[], [2, 0, 2], [3], [[1]]])
def test_held_antenna_table(rows):
    args = antenna_args()
    table = _kernel._p5_antenna_table(*args)
    values = antenna_model(*args)

    def model():
        return {k: property_rows(*values[k], rows) for k in sorted(values)}

    def actual():
        store = table.properties(rows)
        assert type(store) is _kernel.P2Props
        return {k: store.column(k) for k in store.names()}

    same(outcome(actual), outcome(model))
    again = table.properties([1])
    same(again.column("adiodes"), property_rows(*values["adiodes"], [1]))


@pytest.mark.parametrize("mode", ["number", "string", "mixed", "bad size", "bad rank", "bad utf8"])
def test_net_program_publication(mode):
    class Bad(str):
        def encode(self, encoding):
            return b"\xff"

    args = {"number": np.array([-0., np.inf, 4.]), "string": "雪", "mixed": "OK",
            "bad size": [2, 3], "bad rank": [[1]], "bad utf8": Bad("x")}
    v = args[mode]
    source = "put('v', area ? v : 4)" if mode == "mixed" else "put('v', v)"
    program = expressions.compile_expression(source)
    ids, areas = [0, 1, 2], [0, 1, 1]
    conn = SimpleNamespace(_native_primary=lambda *_: (None, ids, areas, areas),
                           _layout=SimpleNamespace(dbu=1))

    def export():
        return _kernel.port_p5_evaluate_nets(program.tree, ids, areas, areas, {}, 1, {"v": v})

    def model():
        if mode == "bad size":
            raise ValueError("evaluate_nets: variable column size differs from primary")
        if mode == "bad rank":
            raise ValueError("expression variable must be scalar or one-dimensional")
        if isinstance(v, str):
            value = v.encode("utf-8").decode("utf-8")
            col = np.full(3, value, object)
            if mode == "mixed":
                col[0] = 4.
        else:
            col = np.array(v, np.float64)
        return {"v": col}, np.zeros(3, bool)

    same(outcome(export), outcome(model))

    def publish():
        _, _, written, skipped = Connectivity._native_program(conn, program, None, {}, {"v": v})
        return Connectivity._native_written(conn, written, 3, None).column("v"), skipped

    def published_model():
        try:
            written, skipped = model()
        except ValueError as exc:
            raise expressions.ExpressionError(str(exc)) from exc
        state = [None, None]
        put_model(state, written["v"], None)
        return model_column(state), skipped

    same(outcome(publish), outcome(published_model))


@pytest.mark.parametrize("error", ["none", "float", "surrogate", "subclass"])
def test_mixed_admission_reads_live_values(error):
    def run(native):
        log = []
        data = np.array(["a\x00é", None, None, "old"], dtype=object)

        class Number:
            def __float__(self):
                log.append("number")
                data[3] = "edited"
                if error == "float":
                    raise RuntimeError("during float")
                return -0.

        class Encoded(str):
            def encode(self, encoding):
                log.append(encoding)
                if error == "subclass":
                    raise LookupError("during encode")
                return b"custom"

        data[1:3] = Number(), "\ud800\ud800" if error == "surrogate" else Encoded("e")
        ctx = expressions.Context(4, variables={"v": data})

        def model():
            return np.asarray([v.encode("utf-8").decode() if isinstance(v, str)
                               else None if v is None else float(v) for v in data], object)

        got = outcome(_kernel.facade_expression_program, ("name", "v"), ctx) if native else outcome(model)
        return got, log

    same(run(True), run(False))


@pytest.mark.parametrize("resized", [0, 2])
def test_context_resize_during_local_admission(resized):
    ctx = expressions.Context(1)

    class Resize:
        def __float__(self):
            ctx.size = resized
            ctx.skipped = np.zeros(resized, bool)
            return 1.

    ctx.locals["a"] = np.array([Resize()], object)
    with pytest.raises(ValueError, match="^expression column has the wrong row count$"):
        _kernel.facade_expression_program(("name", "a"), ctx)
    assert not ctx.written
    assert isinstance(ctx.locals["a"][0], Resize)
    np.testing.assert_array_equal(ctx.skipped, np.zeros(resized, bool))


@pytest.mark.parametrize("fail", ["none", "run", "write", "local", "size", "bind"])
def test_context_mutation_and_error_order(fail):
    def run(native):
        events = []

        class Mapping(dict):
            def __init__(self, name, **items):
                super().__init__(**items)
                self.name = name

            def __setitem__(self, key, value):
                events.append((self.name, key))
                if (self.name, key) == (fail, "b"):
                    raise LookupError("publication refused")
                super().__setitem__(key, value)

        ctx = expressions.Context(3)
        ctx.written = Mapping("write")
        ctx.locals = Mapping("local", b=2.)
        ctx.skipped = np.array([True, False, False, False, True, False])[::2]
        if fail == "size":
            ctx.skipped = [0]
        source = "var a = 3; put('b', 4); put('a', 5); skip(1)"
        if fail in ("run", "write", "local"):
            source += "; unknown"
        if fail == "bind":
            source += "; missing_call()"

        def model():
            previous = np.ascontiguousarray(ctx.skipped, np.uint8)
            if len(previous) != ctx.size:
                raise ValueError("expression column has the wrong row count")
            if fail == "bind":
                raise ValueError("missing_call() is not part of the expression language this engine implements")
            try:
                if fail in ("run", "write", "local"):
                    raise ValueError("'unknown' is not a variable, a property or anything this expression language provides")
            finally:
                for k, v in (("a", 5.), ("b", 4.)):
                    ctx.written[k] = v
                for k, v in (("a", 3.), ("b", 2.)):
                    ctx.locals[k] = v
                ctx.skipped = np.ones(3, bool)
            return np.ones(3, bool)

        result = outcome(_kernel.facade_expression_program, expressions.compile_expression(source).tree, ctx) if native else outcome(model)
        return result, events, dict(ctx.written), dict(ctx.locals), ctx.skipped

    same(run(True), run(False))


def fractional_total(terms):
    # The tests select four-wide lanes. Short columns use a single lane.
    lanes = 4 if len(terms) >= 16 else 1
    block = 4 * lanes
    levels = np.zeros((4, 4, lanes), np.float64)
    end = len(terms) // block * block
    for i in range(0, end, block):
        levels[0] += terms[i:i + block].reshape(4, lanes)
        carry = i // block + 1
        for level in range(3):
            if carry % 16:
                break
            levels[level + 1] += levels[level]
            levels[level].fill(0)
            carry //= 16
    for higher in levels[1:]:
        levels[0] += higher
    while lanes > 1 and len(terms) - end >= lanes:
        levels[0, 0] += terms[end:end + lanes]
        end += lanes
    tail = 0.
    for value in terms[end:]:
        tail += value
    if lanes == 1:
        levels[0, 0, 0] += tail
        tail = 0.
    for lane in range(lanes):
        a, b, c, d = levels[0, :, lane]
        tail += ((a + b) + c) + d
    return tail


def weighted(measures, cells, weights):
    def admit(col, dtype):
        arr = np.ascontiguousarray(col, dtype=dtype)
        if arr.ndim != 1:
            raise ValueError(f"Buffer has wrong number of dimensions (expected 1, got {arr.ndim})")
        return arr

    m, c, w = admit(measures, np.int64), admit(cells, np.uint32), admit(weights, np.float64)
    if len(m) != len(c):
        raise ValueError("weighted rows differ in length")
    if any(i >= len(w) for i in c):
        raise ValueError("weighted cell outside plan")
    factors = [float(w[i]) for i in c]
    if any(not np.isfinite(v) or v < 0 or v >= 2**63 for v in factors):
        raise OverflowError("deep scalar weight exceeds int64")
    if all(v.is_integer() for v in factors):
        total = 0
        for v, n in zip(factors, m):
            total += int(v) * int(n)
            if not -(2**127) <= total < 2**127:
                raise OverflowError("frame measure sum exceeds int128")
        if not 0 <= total < 2**63:
            raise OverflowError("deep scalar exceeds int64")
        return total
    total = fractional_total(np.asarray(factors) * m.astype(np.float64))
    if not np.isfinite(total) or total < 0:
        raise OverflowError("deep weighted scalar is not finite and nonnegative")
    return round(total)


@pytest.mark.parametrize("m,c,w", [
    ([], [], [np.nan]), ([5, 7], [1, 1], [np.inf, 4]), ([5], [0], [.5]),
    ([7], [0], [.5]), ([2**62, 2**62, 1], [0, 0, 1], [2., .5]),
    ([1], [4], [np.nan]), ([1, 3], [0, 2], [np.inf]), ([1], [0, 2], [np.inf]),
    ([1], [0], [2**63]), ([2], [0], [-1.]), ([1], [0], [float("nan")]),
    ([-1], [0], [1]), ([-1], [0], [.5]), ([2**62], [0], [2]),
    ([2**62] * 8, [0] * 8, [2**62]), (["x"], [[1]], ["bad"]),
    ([[0]], [-1], ["bad"]), ([1], [[1]], ["bad"]), ([1], [9], [[0]]),
    (np.arange(9)[::-3], np.array([0, 0, 0], '>u4'), np.array([2.5], '>f8')),
])
def test_weighted_snapshots_and_refusal_priority(monkeypatch, m, c, w):
    monkeypatch.setenv("ATEN_CPU_CAPABILITY", "avx2")
    same(outcome(_core.native_weighted_total, m, c, w), outcome(weighted, m, c, w))


def join_model(old, new, previous, added, threads, components):
    involved = sorted({k for pair in added for k in pair})
    if not involved:
        return np.zeros(0, np.int64), {}
    joined = [old.stream_once(k) if k < previous else new[k - previous] for k in involved]
    local = {k: i for i, k in enumerate(involved)}
    links = [(local[a], local[b]) for a, b in added]
    sub, _ = components(joined, links, threads)
    bounds, at = {}, 0
    for k, stream in zip(involved, joined):
        bounds[k] = at
        at += int(stream[2].shape[0])
    return sub, bounds


@pytest.mark.parametrize("change", ["none", "new key", "existing key", "unpack", "type", "reader", "large"])
def test_join_reads_declarations_twice(monkeypatch, change):
    def run(native):
        k = int("1000") if change != "large" else 2**80
        other = k + 1
        pairs = [(k, other), (other, int(str(k)))]
        events = []
        stream = ([], [], np.array([4, 4]))

        def read(key):
            events.append(("read", key, key is k))
            if change == "reader":
                raise MemoryError("stream refused")
            if change == "existing key":
                pairs.append((other, other))
            if change == "new key":
                pairs.append((k, k + 2))
            if change == "unpack":
                pairs.append((k,))
            if change == "type":
                pairs.append((k, []))
            return stream

        def components(joined, links, threads):
            events.append(("join", links, threads, len(joined)))
            return np.arange(4, dtype=np.int64), {}

        args = SimpleNamespace(stream_once=read), [stream], other, pairs, 1
        monkeypatch.setattr(cppnets, "_net_components", components)
        result = outcome(cppnets._join_new_pairs, *args) if native else outcome(join_model, *args, components)
        return result, events

    same(run(True), run(False))


@pytest.mark.parametrize("late", [False, True])
def test_old_labels_are_gathered_before_next_conversion(late):
    def run(native):
        ids = np.array([1, 0], np.int64)
        remap = np.array([7, 8], np.int64)
        events = []

        class Second:
            def __array__(self, dtype=None, copy=None):
                events.append(ids.tolist())
                ids[:] = [0, 1]
                if late:
                    raise ArithmeticError("second label")
                return ids

        labs = [ids, Second()]
        bounds = np.array([0, 2, 4], np.int64)
        copies = dict(cbounds=bounds, bounds=bounds, torn_sources={})

        def model():
            outputs = [remap[np.asarray(lab)].copy() for lab in labs]
            return outputs, np.zeros(4, bool), {}

        got = (outcome(cppnets._relabelled, labs, copies, remap, np.empty(0, np.int64),
                       bounds.tolist(), (None, [], [])) if native else outcome(model))
        return got, events, ids

    same(run(True), run(False))


@pytest.mark.parametrize("late", [False, True])
def test_stack_extension_failure_state(monkeypatch, late):
    stream = np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.int64)

    def run(native):
        counts = np.array([9], np.int64)
        kept = {0: (counts, None, False), 1: (counts, None, False)}
        earlier = dict(bounds=[0, 1, 2], cbounds=[0, 1, 2], comp=[0, 0], torn_sources={},
                       kept_totals=kept, carried_layers={0, 1}, plan={"ident": [0], "top": 0},
                       streams=SimpleNamespace(extended=lambda *_: ()))
        events = []

        def expand(*args):
            if not late:
                raise ValueError("cannot expand")
            return [stream], [None], [0], [None]

        def carry(*args):
            events.append(tuple(kept))
            raise MemoryError("cannot carry")

        def model():
            try:
                expand()
            except ValueError:
                return None
            for area, _, _ in kept.values():
                carry(area)
            kept.clear()

        monkeypatch.setattr(cppnets, "_expand_layers", expand)
        monkeypatch.setattr(cppnets, "_join_new_pairs", lambda *_: ([], {}))
        monkeypatch.setattr(cppnets, "_merged_nets", lambda *_: ([], np.array([0]), 1))
        monkeypatch.setattr(cppnets, "_relabelled", lambda *_: ([], [], {}))
        monkeypatch.setattr(cppnets, "_covers_of", lambda *_: ())
        monkeypatch.setattr(cppnets, "_copies_record", lambda *_: {})
        monkeypatch.setattr(_kernel, "port_netstack_carry_totals", carry)
        previous = ([None, None], (), [], 1, earlier)
        got = outcome(cppnets.extend_stack_nets, previous, [None] * 3, ()) if native else outcome(model)
        return got, events, list(kept), [v[0] is counts for v in kept.values()]

    same(run(True), run(False))


@pytest.mark.parametrize("start", [0, 2**63 - 1, -(2**90), None])
def test_copy_bounds_publishes_each_prefix(start):
    def run(native):
        result = [start] if start is not None else []
        seen = []

        def streams():
            yield None, None, np.empty(3)
            seen.append(result.copy())
            yield None, None, np.empty(0)
            seen.append(result.copy())
            raise LookupError("next stream")

        def model():
            for _, _, sizes in streams():
                result.append(result[-1] + int(sizes.shape[0]))
            return result

        got = outcome(cppnets._copy_bounds, result, streams()) if native else outcome(model)
        return got, seen, result

    same(run(True), run(False))


@pytest.mark.parametrize("raw", [b"live", b"x\xe2\x82!"])
def test_held_placement_source_exposes_and_edits_names(tmp_path, raw):
    def run(native):
        _, arr = reader(tmp_path, raw)

        class Source:
            def __array__(self, dtype=None, copy=None):
                arr.text[0] = "edit"
                return np.array([0, 0], np.int32)

        before = (list(_kernel._p5_placed_texts(arr, Source())) if native
                  else take_words(arr.text, Source()))
        after = (list(_kernel._p5_placed_texts(arr, [0])) if native
                 else take_words(arr.text, [0]))
        return before, after, arr.text

    same(run(True), run(False))


def test_mask_can_change_during_text_overwrite():
    def run(native):
        store = _kernel.NumericProps(3)
        store.put("p", 4.)
        state = ["number", [4.] * 3]
        seen = []
        mask = np.ones(3, np.uint8)

        class First(str):
            def encode(self, encoding):
                seen.append(store.column("p").tolist() if native else model_column(state).tolist())
                mask[1] = 0
                return b"first"

        class Last(str):
            def encode(self, encoding):
                seen.append(store.column("p").tolist() if native else model_column(state).tolist())
                raise MemoryError("refused last encoder")

        vals = np.array([First(), object(), Last()], object)
        if native:
            error = outcome(store.put, "p", vals, mask)
            return error, seen, store.column("p").tolist()
        error = outcome(put_model, state, vals, mask)
        return error, seen, model_column(state).tolist()

    same(run(True), run(False))


def test_unaligned_and_object_identity():
    data = np.ndarray((4,), np.float64, buffer=bytearray(33), offset=1)
    data[:] = [-0., 2., np.nan, 7.]
    mask = np.array([1, 0, 1, 2], np.uint8)
    ids = [3, 1, 2, 0]
    same(_kernel.port_p5_property_rows(data, mask, ids), property_rows(data, mask, ids))
    store = _kernel.NumericProps(4)
    store.put("n", data, mask)
    same(store.column("n"), np.where(mask, data, np.nan))
    obj = object()
    col = np.array([obj, None], object)
    got = _kernel.port_p5_property_rows(col, [True, False], [0, 1, 0])
    assert got[0] is got[2] is obj and got[1] is None
    got[0] = None
    assert col[0] is obj


@pytest.mark.parametrize("bounds", [[], [0, 3, 3, 5], [-(2**63), 2**63 - 1], [2**100, 1],
                                    np.array([0, 2**63], np.uint64), np.array([1, "bad"], object)])
def test_held_stack_bounds_fallback(bounds):
    values = np.asarray(bounds)
    same(outcome(_kernel._p5_bounds_counts, values),
         outcome(lambda: [int(b) - int(a) for a, b in zip(values[:-1], values[1:])]))


def test_weighted_unaligned_cells_and_fractional_lane_order(monkeypatch):
    monkeypatch.setenv("ATEN_CPU_CAPABILITY", "avx2")
    n = 4135
    cells = np.ndarray(n, np.uint32, buffer=bytearray(4 * n + 1), offset=1)
    cells[:] = np.arange(n) % 2
    terms = np.resize(np.array([2**55 + 1, 1, 3, 9], np.int64), n)
    same(_core.native_weighted_total(terms, cells, [.5, .75]), weighted(terms, cells, [.5, .75]))


def test_strict_property_decode_follows_successful_publication():
    class NonUnicode(str):
        def encode(self, encoding):
            return b"x\xff!"

    store, model = _kernel.NumericProps(3), [None, None]
    values = np.array(["ok", NonUnicode(), None], object)
    same(outcome(store.put, "p", values), outcome(put_model, model, values, None))
    same(outcome(store.column, "p"), outcome(model_column, model))


def test_string_broadcast_preserves_each_object():
    class Word(str):
        def __array__(self, dtype=None, copy=None):
            raise LookupError("unexpected conversion")

    word = Word("label")
    column, kind = _kernel.port_p2_property_column(word, 3)
    expected, expected_kind = property_column(word, 3)
    assert kind == expected_kind and all(a is b is word for a, b in zip(column, expected))


@pytest.mark.parametrize("keys,rows", [([3, 5, 7], [5, 3, 5]), ([7, 3, 5], [5]), ([3, 5, 7], [9])])
def test_held_antenna_keyed_properties(keys, rows):
    from davinci._port_p5_cmds import antenna_props

    args = antenna_args()
    table, values = _kernel._p5_antenna_table(*args), antenna_model(*args)

    def actual():
        store = antenna_props(table, rows, keys)
        return {k: store.column(k) for k in store.names()}

    same(outcome(actual), outcome(lambda: {k: property_rows(*values[k], rows, keys) for k in sorted(values)}))


def test_mask_bytes_and_writeable_expression_exports():
    previous = np.array([255, 0, 2, 1, 0, 0], np.uint8)[::2]
    ctx = expressions.Context(3, variables={"v": np.array([-0., 4., np.nan])})
    ctx.skipped = previous
    result = _kernel.facade_expression_program(expressions.compile_expression("put('x', v)").tree, ctx)
    assert ctx.skipped.dtype == np.bool_ and ctx.skipped.tobytes() == previous.tobytes()
    same(ctx.written["x"], ctx.variables["v"].copy())
    result[0] = 12
    ctx.skipped[0] = False
    assert previous[0] == 255 and np.signbit(ctx.written["x"][0])


def test_foreign_window_truth_runs_once():
    class Empty:
        def __init__(self, events):
            self.events = events

        def __bool__(self):
            self.events.append("empty")
            return False

    def run(f):
        events = []
        got = outcome(lambda: f(first=SimpleNamespace(shape=(Empty(events),))))
        return got, events

    same(run(labels._require_window), run(window))


def test_foreign_written_store_observes_arrays_before_refusal():
    conn = SimpleNamespace(_native_primary=lambda *_: (None, [0, 1], [0, 1], [0, 1]),
                           _layout=SimpleNamespace(dbu=1))
    source = "put('b', '雪'); put('a', area)"
    _, _, written, _ = Connectivity._native_program(conn, expressions.compile_expression(source), None, {}, {})
    events = []

    class Store:
        def copy(self):
            events.append("copy")
            return self

        def put(self, name, column):
            events.append((name, column.copy()))
            column[:] = 99
            if name == "b":
                raise LookupError("refused second column")

    into = SimpleNamespace(_props=Store())
    same(outcome(Connectivity._native_written, conn, written, 2, into), (LookupError, "refused second column"))
    same(events, ["copy", ("a", np.array([0., 1.])), ("b", np.array(["雪", "雪"], object))])


def test_coordinate_and_owner_width_before_conversion():
    for col in (np.array([1.5]), np.array([2.5], object)):
        with pytest.raises(TypeError):
            _kernel.port_p2_edge_columns(col, [0], [2], [0])
        with pytest.raises(TypeError):
            _kernel._label_i64(col)
    with pytest.raises(OverflowError, match="coordinate exceeds int64"):
        _kernel._label_i64(np.array([2**64 - 1], np.uint64))
    with pytest.raises(ValueError, match="weighted cell outside plan"):
        _core.native_weighted_total([1], np.array([2**32], np.uint64), [1.])


def test_expression_admission_rejects_invalid_count_and_arity():
    ctx = expressions.Context(1)
    ctx.size = -1
    with pytest.raises(ValueError, match="negative expression row count"):
        _kernel.facade_expression_program(("num", 2), ctx)
    ctx.size = 1
    with pytest.raises(ValueError, match="invalid expression operand count"):
        _kernel.facade_expression_program(("bin", "+", ("num", 1)), ctx)
    assert not ctx.written


def test_failed_new_property_can_be_retried():
    store = _kernel.NumericProps(2)
    with pytest.raises(UnicodeEncodeError):
        store.put("s", np.array(["first", "\ud800"], object))
    assert store.names() == []
    store.put("s", np.array(["first", "second"], object))
    assert store.column("s").tolist() == ["first", "second"]


def test_unaligned_measures_and_weights():
    measures = np.ndarray(2, np.int64, buffer=bytearray(17), offset=1)
    weights = np.ndarray(2, np.float64, buffer=bytearray(17), offset=1)
    measures[:] = [3, 5]
    weights[:] = [2., 4.]
    assert _core.native_weighted_total(measures, np.array([1, 0], object), weights) == 22


def test_retry_after_late_cache_carry(monkeypatch):
    counts = np.array([3], np.int64)
    kept = {0: (counts, None, False), 1: (counts, counts, True)}
    old = kept.copy()
    calls = []
    real = _kernel.port_netstack_carry_totals

    def carry(layers, ids, n, carried):
        calls.append(dict(layers))
        if len(calls) == 1:
            raise MemoryError("perimeter conversion failed")
        return real(layers, ids, n, carried)

    monkeypatch.setattr(_kernel, "port_netstack_carry_totals", carry)
    with pytest.raises(MemoryError):
        cppnets._carried_totals(kept, np.array([0]), 1, {0, 1})
    assert list(kept) == [0, 1] and all(kept[k] is old[k] for k in kept)
    result = cppnets._carried_totals(kept, np.array([0]), 1, {0, 1})
    assert not kept
    np.testing.assert_array_equal(np.asarray(result[1][1]), counts)


def test_property_rows_use_the_ids_checked_before_allocation(monkeypatch):
    ids = np.array([0], np.int64)
    alloc = np.empty
    values = np.array([7., 9.])
    present = np.ones(2, np.uint8)

    def change(*args, **kwargs):
        ids[0] = 1
        return alloc(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(np, "empty", change)
        result = _kernel.port_p5_property_rows(values, present, ids)
    assert ids[0] == 1 and result.tolist() == [7.]


def test_resize_during_variable_binding():
    ctx = expressions.Context(1)

    class Resize:
        def __float__(self):
            ctx.size = 2
            return 1.

    ctx.variables["v"] = np.array([Resize()], object)
    # The value is admitted before binding, so the program binds and runs the rows it started with.
    result = _kernel.facade_expression_program(("name", "v"), ctx)
    assert result.tolist() == [1.0] and ctx.size == 2
    assert not ctx.written and np.asarray(ctx.skipped).tolist() == [False]
