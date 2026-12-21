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
"""Compare property columns, label refusals and report bytes with their row-wise definitions."""

import fnmatch
from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _kernel, expressions
from davinci._command_bodies import Unanswered, labels, selects
from davinci.props import Props
from davinci.writer import notes


def _packed(actual, items, kind=0):
    lines = [s.encode("utf-8") for row in items for s in row]
    assert actual.count == len(items)
    assert actual.text.dtype == actual.kind.dtype == np.uint8
    assert actual.item_off.dtype == actual.note_off.dtype == np.uint64
    assert actual.text.tobytes() == b"".join(lines)
    np.testing.assert_array_equal(actual.note_off, np.cumsum([0] + list(map(len, lines))))
    np.testing.assert_array_equal(actual.item_off, np.cumsum([0] + list(map(len, items))))
    np.testing.assert_array_equal(actual.kind, [kind] * len(lines))


@pytest.mark.parametrize("values,rows,size,items", [
    ([], None, 0, []), (["", "雪"], None, 1, [["", "雪"]]),
    ([["a"], [], ["é", "\x00"]], [0, 2], 3, [["a"], ["é", "\x00"]]),
    ([["two"]], [2], 3, [["two"]]), (["selected"], [0], 2, [["selected"]]),
])
def test_sequence_snapshot(values, rows, size, items):
    layer = SimpleNamespace(size=size)
    log = []

    def source():
        for value in values:
            log.append(value)
            yield value

    _packed(notes.output_notes(layer, rows, source(), 1000), items)
    assert log == values


def test_eager_notes_and_callback_effects():
    events = []

    def broken():
        events.append("first")
        yield object()
        events.append("last")
        raise TypeError("iteration failed")

    with pytest.raises(TypeError) as caught:
        notes.output_notes(SimpleNamespace(size=1), None, broken(), 1)
    assert str(caught.value) == "notes take None, a property name or a sequence, not generator"
    assert events == ["first", "last"]
    rows = []

    def callback(i):
        rows.append(i)
        return [1] if i == 0 else ["ok"]

    # A callable is refused before it is called (rulings 5 and 21: notes_format= instead).
    with pytest.raises(TypeError, match="^notes take None, a property name or a sequence; a callable is not "
                                        "taken -- write the line with notes_format=$"):
        notes.output_notes(SimpleNamespace(size=3), [0, 2], callback, 1)
    assert rows == []


def test_outer_list_is_a_snapshot():
    outer = []

    def first():
        outer.pop()
        yield "one"

    outer.extend([first(), ["two"]])
    _packed(notes.output_notes(SimpleNamespace(size=2), None, outer, 1), [["one"], ["two"]])
    assert len(outer) == 1


@pytest.mark.parametrize("values,rows,size,message", [
    (["a", "b"], None, 2, "notes give one row's lines, but 2 rows are written -- pass one sequence per row"),
    ([[]], [0, 2], 3, "notes name 1 rows, but the layer has 3 and 2 are written"),
    ([[], [1]], [0], 2, "every note is a str"),
])
def test_sequence_errors(values, rows, size, message):
    with pytest.raises(TypeError if "str" in message else ValueError) as exc:
        notes.output_notes(SimpleNamespace(size=size), rows, values, 1)
    assert str(exc.value) == message


@pytest.mark.parametrize("method", ["texts", "texts_not"])
def test_label_refusal_and_live_list(method):
    seen = []

    class Word(str):
        def __eq__(self, other):
            seen.append(str(self))
            return super().__eq__(other)

    words = [Word("é"), "e", "é", Word("final")]
    layer = SimpleNamespace(text_array=SimpleNamespace(text=words), _require_kind=lambda key: None)
    with pytest.raises(Unanswered) as exc:
        getattr(selects.RowSelectsMixin, method)(layer, selects.text("é"))
    assert str(exc.value) == f"{method}: this form of the call has no answer in this engine"
    assert seen == ["é", "final"]
    words.append("changed")
    for pattern in (None, "[éc]*", "?"):
        expected = [i for i, w in enumerate(words) if pattern is None or fnmatch.fnmatchcase(w, pattern)]
        actual = labels.label_rows(layer, pattern, True)
        assert actual.dtype == np.int64
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError) as exc:
        getattr(selects.RowSelectsMixin, method)(layer, "{x,y}")
    assert str(exc.value) == ("texts: '{x,y}' uses the reference's brace alternation, which davinci "
                              "does not implement -- spell the alternatives as separate calls")


def _props(size, **columns):
    props = Props(size)
    for name, column in columns.items():
        props.put(name, np.array(column, dtype=object if name.startswith("s") else np.float64))
    return props


@pytest.mark.parametrize("rows", [None, [2, 0, 2], []])
def test_native_tagged_and_named_notes(rows):
    props = _props(3, s=["é'\n&<>", "", None], n=[float("inf"), float("nan"), -0.0])
    props.put("dropped", 2)
    props.drop("dropped")
    props.put("a", np.array([0.5, np.nan, -4]))
    order = range(3) if rows is None else rows
    tagged = [["[#a] float: 0.5", "[#n] float: inf", r"[#s] text: '\303\251\'\n&amp;&lt;&gt;'"],
              ["[#s] text: ''"], ["[#a] float: -4", "[#n] float: -0"]]
    idx = None if rows is None else np.array(rows, np.int64)
    got = notes.tagged_values(props, idx)
    if len(order):
        _packed(got, [tagged[i] for i in order], 1)
    else:
        assert got is None
    _packed(notes._from_column(SimpleNamespace(_props=props), "s", idx),
            [[["é'\n&<>"], [""], []][i] for i in order])


def test_strict_text_error_precedes_selection():
    class Encoded(str):
        def encode(self, encoding):
            return b"x\xed\xa0\x80"

    props = _props(2, s=["ok", Encoded("bad")])
    for call in (lambda: notes.tagged_values(props, [0]),
                 lambda: notes.tagged_values(props, np.array([0])),
                 lambda: notes._from_column(SimpleNamespace(_props=props), "s", None)):
        with pytest.raises(UnicodeDecodeError) as exc:
            call()
        with pytest.raises(UnicodeDecodeError) as ref:
            b"x\xed\xa0\x80".decode("utf8")
        assert exc.value.args == ref.value.args
    with pytest.raises(UnicodeEncodeError):
        notes.pack_lists([["\ud800"]])


def test_concat_groups_and_independent_gather():
    left = _props(4, s=["雪", None, "", "a"], n=[-0., 0., -np.inf, 7.])
    right = _props(3, n=[np.inf, np.nan, np.nan], side=["b", None, ""])
    joined = left.concat(right)
    assert joined.names() == ["n", "s", "side"]
    group = [1, 1, 3, 3, 3, 2, 2]
    merged = joined.join_max(group, 5)
    columns = {"s": ["雪", None, "", "a", None, None, None],
               "side": [None] * 4 + ["b", None, ""], "n": [-0., 0., -np.inf, 7., np.inf, np.nan, np.nan]}
    order = [3, 2, 1, 1, 4, 0]
    chosen = merged.select(np.asarray(order, dtype=np.int16))
    for name, column in columns.items():
        expected = []
        for g in range(5):
            live = [v for v, k in zip(column, group) if k == g and v is not None
                    and (name != "n" or not np.isnan(v))]
            best = max(live) if live else None
            expected.append(np.nan if name == "n" and (best is None or np.isinf(best)) else best)
        wanted = [expected[i] for i in order]
        got = chosen.column(name)
        assert got.dtype == (np.float64 if name == "n" else object)
        np.testing.assert_array_equal(got, wanted)
        if name == "n":
            np.testing.assert_array_equal(np.signbit(got), np.signbit(wanted))
        got[:] = 0
        np.testing.assert_array_equal(chosen.column(name), wanted)
    left.put("n", 9.)
    assert np.signbit(joined.column("n")[0])


@pytest.mark.parametrize("constructor", [Props, _kernel.NumericProps])
def test_property_errors(constructor):
    props = constructor(2)
    for groups, n, text in (([0], 0, "invalid property groups"), ([0, 0], -1, "invalid property groups"),
                            ([0, 2], 2, "property group out of range"), ([-1, 0], 2, "property group out of range")):
        with pytest.raises(ValueError) as exc:
            props.join_max(groups, n)
        assert str(exc.value) == text
    with pytest.raises(IndexError, match="^property row out of range$"):
        props.select([-1])
    props.put("q", 0.0)
    partner = constructor(0)
    partner.put("q", "")
    with pytest.raises(TypeError, match="^property 'q' has different kinds on the two sides$"):
        props.concat(partner)


@pytest.mark.parametrize("dtype", [np.uint64, np.int32, np.float64, np.bool_])
@pytest.mark.parametrize("rows", [None, [], [1, 0, 1]])
def test_foreign_property_import(dtype, rows):
    raw = np.array([1, 2, 3, 2**64 - 1 if dtype == np.uint64 else 4], dtype=dtype)[::-2]
    strings = ["α", None]
    foreign = SimpleNamespace(size=2, names=lambda: ["label", "v"],
                              kind=lambda n: "string" if n == "label" else "number",
                              column=lambda n: strings if n == "label" else raw)
    idx = None if rows is None else np.array(rows, dtype=np.int64)
    out = _kernel.facade_props(foreign, idx)
    order = [0, 1] if rows is None else rows
    expected = raw.astype(float)[order]
    raw[:] = 0
    strings[0] = "changed"
    np.testing.assert_array_equal(out.column("v"), expected)
    assert out.column("label").tolist() == [["α", None][i] for i in order]


def test_density_grid_and_report_bytes():
    props = _props(1, density_num2=[1], density_den2=[4], density_lo_ppm=[500000],
                   density_hi_ppm=[1000000], density_mode=[1])
    arrays = (None, np.array([0, 1]), np.array([0, 4]), np.array([-1, -1, 1, 1]), np.array([0, 2, 2, 0]))
    expected = ["Local Density Window Violation", "window_bbox_um    : (-1.000,0.000) - (1.000,2.000)",
                "window_area_um2   : 2.000", "layer_area_um2    : 0.500", "ratio_percent     : 25.000",
                "limit_percent     : 50.000 (min)", "gap_percent       : 25.000 (below limit)",
                "area_gap_um2      : 0.500"]
    layer = SimpleNamespace(size=1, _props=props)
    _packed(notes.output_notes(layer, None, notes.DEFAULT, 1, arrays), [expected])


def _regions():
    x = np.array([0, 0, 4, 4, 2, 2, 6, 6, 10, 10, 12, 12], dtype=np.int64)
    y = np.array([0, 4, 4, 0] * 3, dtype=np.int64)
    sizes = np.full(3, 4, dtype=np.int64)
    return tuple(_kernel.Region.from_rings(1, x, y, sizes, merge=m) for m in (False, True))


def test_first_contributor_nets_and_maxima():
    source, merged = _regions()
    props = _props(3, n=[1., 5., -1.], s=["b", "a", None])
    actual, nets = _kernel.port_p3_payload_map(source, merged, props, np.array([14, 16, 20]))
    xs, _, sizes = merged.rings()
    starts = np.cumsum(sizes) - sizes
    groups = [(0, 1) if min(xs[a:a + n]) < 10 else (2,) for a, n in zip(starts, sizes)]
    assert len(groups) == 2
    assert nets.tolist() == [[14, 16, 20][g[0]] for g in groups]
    assert actual.column("n").tolist() == [max([1., 5., -1.][i] for i in g) for g in groups]
    assert actual.column("s").tolist() == ["b" if 0 in g else None for g in groups]
    assert _kernel.port_p3_payload_map(source, merged) == (None, None)


@pytest.mark.parametrize("variable", [np.array(1.), np.array([0., 7., 1.])[::-1],
                                      np.array([None, "x", 3], dtype=object)])
def test_expression_variable_rows(variable):
    region, _ = _regions()
    tree = ("name", "v")
    actual = _kernel.port_p2_expression_rows(region, tree, None, {"v": variable}, 1)
    values = np.broadcast_to(variable, (3,))
    np.testing.assert_array_equal(actual, np.flatnonzero([bool(v) for v in values]))


@pytest.mark.parametrize("entry", ["port_p4_program", "facade_expression_program"])
def test_expression_numbers_and_mixed_results(entry):
    numbers = np.array([np.nan, 44., -0., 44., -3.])[::2]
    text = np.array(["雪", None, ""], dtype=object)
    ctx = expressions.Context(3, variables={"v": numbers, "s": text})
    program = expressions.compile_expression("put('copy', v); v < 0 ? s : v")
    got = getattr(_kernel, entry)(program.tree, ctx)
    assert got.dtype == object and got[2] == ""
    assert np.isnan(got[0]) and got[1] == 0 and np.signbit(got[1])
    got[2] = "changed"
    np.testing.assert_array_equal(ctx.written["copy"], numbers)
    assert ctx.written["copy"] is not numbers
    ctx.written["copy"][0] = 12.
    assert np.isnan(numbers[0])


@pytest.mark.parametrize("entry", ["port_p4_program", "facade_expression_program"])
@pytest.mark.parametrize("size", [0, 1, 3])
@pytest.mark.parametrize("name,values", [("s", ["", None, "雪"]), ("n", [-0., np.nan, 3.])])
def test_typed_property_expression_inputs(entry, size, name, values):
    store = _props(size, **{name: values[:size]})
    for source in (name, f"value('{name}')"):
        ctx = expressions.Context(size, props=store)
        result = getattr(_kernel, entry)(expressions.compile_expression(source).tree, ctx)
        expected = np.asarray(values[:size], dtype=object if name == "s" else np.float64)
        if size == 1 and entry == "port_p4_program":
            assert type(result) is (str if name == "s" else float)
            np.testing.assert_equal(result, values[0])
        else:
            assert result.dtype == expected.dtype
            np.testing.assert_array_equal(result, expected)
            result[:] = "changed" if name == "s" else 42
        np.testing.assert_array_equal(store.column(name), expected)


def test_foreign_note_access_order_and_snapshot():
    log = []
    store = _props(2, s=["one", "two"], n=[3., 4.])

    class External:
        def names(self):
            return ["s", "n"]

        def kind(self, name):
            log.append(("kind", name))
            return store.kind(name)

        def column(self, name):
            log.append(("column", name))
            return store.column(name)

    class Rows:
        def __array__(self, dtype=None, copy=None):
            log.append(("rows",))
            store.put("s", "changed")
            return np.array([1])

    _packed(notes.tagged_values(External(), Rows()), [["[#s] text: 'two'", "[#n] float: 4"]], 1)
    assert log == [("column", "s"), ("column", "n"), ("kind", "s"), ("kind", "n"), ("rows",)]


def test_label_replacement_then_live_edit(tmp_path):
    import _gdsgen as gds
    from davinci import _core

    raw = b"x\xe2\x82!"
    path = tmp_path / "labels.gds"
    element = gds.text(1, 0, 0, 0, "abcd").replace(b"abcd", raw)
    path.write_bytes(gds.library(gds.structure("TOP", element)))
    layer = _core.Layout(path).read_labels(1)
    words = layer.text_array.text
    assert words == [raw.decode("utf8", "replace")]
    np.testing.assert_array_equal(labels.label_rows(layer, words[0], False), [0])
    words[0] = "edited"
    np.testing.assert_array_equal(labels.label_rows(layer, "ed*", True), [0])
    assert layer.text_array.text is words


@pytest.mark.parametrize("strings", [[], ["a"], ["a", "b", "c"]])
def test_foreign_text_length_checked_before_publication(strings):
    foreign = SimpleNamespace(size=2, names=lambda: ["s"], kind=lambda name: "string",
                              column=lambda name: strings)
    with pytest.raises(ValueError, match="^property column length differs$"):
        _kernel.facade_props(foreign)


def test_foreign_byte_order_and_parallel_gather():
    n = 131075
    values = np.arange(n, dtype=np.int64)
    ids = np.arange(n - 1, -1, -1, dtype=np.int64) // 2
    for col in (values, values.astype(values.dtype.newbyteorder("S"))):
        got = _kernel.facade_column(col, rows=ids)
        np.testing.assert_array_equal(got, values[ids])
    store = _kernel.NumericProps(n)
    store.put("value", values)
    np.testing.assert_array_equal(store.select(ids).column("value"), values[ids])


def test_long_string_selection_keeps_order_and_presence():
    n = 8193
    words = np.resize(np.array(["very long " * 80, None, "雪"], object), n)
    choose = np.arange(n) % 3 != 2
    ctx = expressions.Context(n, variables={"word": words, "choose": choose.astype(np.float64)})
    tree = expressions.compile_expression("choose ? word : 3").tree
    got = _kernel.facade_expression_program(tree, ctx)
    np.testing.assert_array_equal(got, np.where(choose, words, 3.))


@pytest.mark.parametrize("tagged", [False, True])
def test_missing_note_name_uses_public_column_refusal(tagged):
    store = _kernel.NumericProps(1)
    store.put("s", "word")
    foreign = SimpleNamespace(column=store.column, kind=store.kind)

    def missing(props):
        if tagged:
            return _kernel.facade_store_notes(props, ["absent"])
        return _kernel.facade_store_note_column(props, "absent")

    with pytest.raises(TypeError) as old:
        missing(foreign)
    with pytest.raises(type(old.value)) as current:
        missing(store)
    assert str(current.value) == str(old.value)
