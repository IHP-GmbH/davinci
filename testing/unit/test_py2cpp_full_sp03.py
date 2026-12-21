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
"""Live label exports and direct matching against the list-based implementation."""

import fnmatch
from types import SimpleNamespace

import numpy as np
import pytest

import _gdsgen as gds
from davinci import _core
from davinci._command_bodies import labels
from davinci.arrays import TextArray


def ref_column(value):
    if value is None:
        return None
    array = np.asarray(value)
    if array.ndim != 1 or array.dtype.name not in (
            "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "bool", "float64"):
        raise TypeError("expected a one-dimensional numeric column")
    return array.view(array.dtype.newbyteorder("=")).copy()


class ReferenceText:
    def __init__(self, variants, x, y, strings):
        self.cell_trans_id = ref_column(variants)
        self.x, self.y = ref_column(x), ref_column(y)
        self._strings = strings
        self._text_cache = None

    @property
    def text(self):
        if self._text_cache is None:
            self._text_cache = self._strings()
        return self._text_cache


def ref_rows(layer, want, glob):
    strings = layer.text_array.text
    if glob and want is not None and ("{" in want or "}" in want):
        raise ValueError(f"texts: {want!r} uses the reference's brace alternation, which "
                         "davinci does not implement -- spell the alternatives as separate calls")
    if want is None:
        keep = range(len(strings))
    else:
        if glob:
            keep = [i for i, s in enumerate(strings) if fnmatch.fnmatchcase(s, want)]
        else:
            keep = [i for i, s in enumerate(strings) if s == want]
    return np.asarray(keep, dtype=np.int64)


def outcome(f, *args):
    try:
        value = f(*args)
        return value.dtype, value.tolist()
    except Exception as error:
        return type(error), str(error)


def read(tmp_path, body):
    path = tmp_path / f"labels-{len(body)}.gds"
    path.write_bytes(gds.library(gds.structure("TOP", body)))
    return _core.Layout(path).read_labels(5)


@pytest.mark.parametrize("words", [[], [""], ["A", "", "A", "雪", "é", "😀", "\n", "]", "-"]])
def test_native_and_live_globs(tmp_path, words):
    layer = read(tmp_path, b"".join(gds.text(5, 0, i, -i, word) for i, word in enumerate(words)))
    ref = SimpleNamespace(text_array=SimpleNamespace(text=words.copy()))
    array = layer.text_array
    for want in (None, "", "A", "?", "*", "[!雪]", "[a--!]", "[]-]", "[z-a]", "[é-😀]",
                 "*\n", "[", "\ud800", "[\ud800-😀]", "{a,b}"):
        for glob in (False, True):
            assert outcome(labels.label_rows, layer, want, glob) == outcome(ref_rows, ref, want, glob)
    assert array._text_cache is None
    live = array.text
    assert type(live) is list and live is array.text and live == words
    for sequence in (live, ref.text_array.text):
        sequence[:] = [None, "edited", "\ud800", "edited"]
    for want, glob in ((None, True), ("ed*", True), ("\ud800", False), ("edited", False)):
        assert outcome(labels.label_rows, layer, want, glob) == outcome(ref_rows, ref, want, glob)


@pytest.mark.parametrize("width", [np.int32, np.int64])
def test_columns_and_lazy_export(width):
    def run(cls):
        limits = np.iinfo(np.int32)
        x = np.array([limits.min, 0, limits.max], width)[::-1]
        y = x.astype(np.int64)
        variants = np.array([0, 3, 3], np.uint32)
        calls, names = [], ["same", "x", "same"]

        def producer():
            calls.append(1)
            return names

        array = cls(variants, x, y, producer)
        before = calls.copy()
        x[:] = 0
        assert array.text is names and array.text is array.text
        return [(col.dtype, col.tolist()) for col in (array.cell_trans_id, array.x, array.y)], before, calls

    assert run(TextArray) == run(ReferenceText)


@pytest.mark.parametrize("bad_field", ["cell", "x", "y"])
def test_partial_admission_and_first_conversion_error(bad_field):
    def run(cls):
        events = []

        class Bad:
            def __init__(self, name):
                self.name = name

            def __array__(self, dtype=None, copy=None):
                events.append(self.name)
                raise ArithmeticError(self.name)

        table = cls([0], [1], [2], lambda: ["old"])
        fields = {"cell": [8], "x": np.array([9], dtype=">i4"), "y": [10]}
        for field in list(fields)[list(fields).index(bad_field):]:
            fields[field] = Bad(field)
        with pytest.raises(ArithmeticError) as error:
            table.__init__(*fields.values(), lambda: ["new"])
        return str(error.value), events, table.cell_trans_id.tolist(), table.x.tolist(), table.y.tolist(), table.text

    assert run(TextArray) == run(ReferenceText)


def test_missing_record_and_malformed_utf8(tmp_path):
    record = gds.text(5, 0, 3, 4, "abcd")
    layer = read(tmp_path, record.replace(gds.rec(gds.STRING, b"abcd"), b"") +
                 record.replace(b"abcd", b"x\xe2\x82!"))
    ref = SimpleNamespace(text_array=SimpleNamespace(text=["", "x\ufffd!"]))
    for want in ("", "x?!", "\ufffd"):
        assert outcome(labels.label_rows, layer, want, True) == outcome(ref_rows, ref, want, True)
    assert layer.text_array.text == ref.text_array.text


@pytest.mark.parametrize("fail", [False, True])
def test_comparison_mutates_iteration_and_preserves_first_failure(fail):
    def run(cls, select):
        events, live = [], []

        class Answer:
            def __bool__(self):
                events.append("truth")
                if fail:
                    raise LookupError("first truth")
                return True

        class Entry:
            def __eq__(self, other):
                live[1:] = ["new", other]
                events.append("compare")
                return Answer()

        live[:] = [Entry(), "old"]
        layer = SimpleNamespace(text_array=cls([], [], [], lambda: live))
        return outcome(select, layer, "new", False), events

    assert run(TextArray, labels.label_rows) == run(ReferenceText, ref_rows)


def test_replaced_glob_predicate_sees_live_values(tmp_path, monkeypatch):
    layer = read(tmp_path, gds.text(5, 0, 0, 0, "old"))
    events = []

    def predicate(value, pattern):
        events.append(value)
        if len(events) == 1:
            layer.text_array.text.append("new")
        return value == "new"

    monkeypatch.setattr(fnmatch, "fnmatchcase", predicate)
    assert outcome(labels.label_rows, layer, "*", True) == (np.int64, [1])
    assert events == ["old", "new"]


def test_operand_exposes_and_edits_pinned_list(tmp_path):
    layer = read(tmp_path, gds.text(5, 0, 1, 2, "old"))
    ref = SimpleNamespace(text_array=SimpleNamespace(text=["old"]))

    def run(select, source):
        calls = []

        class Pattern(str):
            def __contains__(self, token):
                calls.append(token)
                source.text_array.text[:] = ["live", "old", "live"]
                return False

        return outcome(select, source, Pattern("li*"), True), calls

    assert run(labels.label_rows, layer) == run(ref_rows, ref)
    assert outcome(labels.label_rows, layer, "old", False) == outcome(ref_rows, ref, "old", False)


def test_lazy_error_and_retry_precede_braces():
    def run(cls, select):
        calls = []

        def producer():
            calls.append(1)
            if len(calls) == 1:
                raise KeyError("names unavailable")
            return [None]

        layer = SimpleNamespace(text_array=cls([], [], [], producer))
        return [outcome(select, layer, arg, True) for arg in ("{", "{", "*")], calls

    assert run(TextArray, labels.label_rows) == run(ReferenceText, ref_rows)


def test_foreign_equality_and_discard_refusal_have_the_same_order():
    def run(discard, model):
        events = []

        class Value:
            def __eq__(self, other):
                events.append("equal")
                raise TypeError("cannot compare label")

        array = SimpleNamespace(text=[Value(), Value()])
        receiver = SimpleNamespace(text_array=array)
        with pytest.raises(TypeError) as error:
            if model:
                ref_rows(receiver, Value(), False)
            else:
                labels._label_rows(receiver, Value(), False, discard)
        return str(error.value), events

    for discard in (True, False):
        assert run(discard, False) == run(discard, True)


def test_failed_reference_read_is_retried_before_brace_validation(tmp_path):
    records = gds.text(5, 0, 0, 0, "first") + gds.text(5, 0, 9, 0, "last")
    layer = read(tmp_path, records)
    selected = layer.select(np.array([1], np.int64))
    table = selected.text_array
    receiver = SimpleNamespace(text_array=table)
    index = selected.index_ref
    index[0] = 2
    with pytest.raises(IndexError) as invalid:
        labels.label_rows(receiver, "{", True)
    assert str(invalid.value) == "text row outside bounds"
    index[0] = 0
    assert table.text == ["first"] and table.text is table.text


def test_reference_freezes_positions_at_first_string_read(tmp_path):
    names = ["A", "B", "C"]
    layer = read(tmp_path, b"".join(gds.text(5, 0, i, -i, w) for i, w in enumerate(names)))
    selected = layer.select(np.array([0, 2], np.int64))
    array = selected.text_array
    root = layer.text_array
    receiver = SimpleNamespace(text_array=array)
    assert outcome(labels.label_rows, receiver, "C", False) == (np.int64, [1])
    assert root._text_cache is None and array._text_cache is None
    root.text[2] = "new"
    assert array.text == [names[0], names[2]]
    assert selected.text_array.text == ["A", "new"]
    array.text[0] = "C"
    assert outcome(labels.label_rows, receiver, "C", False) == (np.int64, [0, 1])
