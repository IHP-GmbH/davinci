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
"""The p8 facades of CY65 against their reference bodies (67173255).

Eleven facades are thin bindings: each passes its columns to ONE native kernel and returns its
views, so they stay interface; their only loops marshal foreign inputs (a foreign property
carrier, a foreign string column, a matrix's few entry columns). Three are removed:
``facade_callback_notes`` (rulings 5 and 21: a callable note is refused and ``notes_format=``
fills the line in C++), ``facade_graph_csr`` (no caller at 67173255) and ``facade_stable_order``
(its one caller went native before this run). Each kept facade with a closed-form answer is
compared with a NumPy model of its body: a gather with negative indices and a dtype, point
interleaving, string selection, the note packing of a string column, and the import of a
foreign property carrier, whole and gathered.
"""
import numpy as np
import pytest

from davinci import _kernel

pytestmark = pytest.mark.host


@pytest.mark.parametrize("name", ["facade_callback_notes", "facade_graph_csr", "facade_stable_order"])
def test_the_dead_facades_are_gone(name):
    assert not hasattr(_kernel, name)


@pytest.mark.parametrize("dtype", [None, np.int64])
@pytest.mark.parametrize("rows", [[0, 2, -1], [[1, 0], [-3, 2]], [2]])
def test_a_gather_keeps_numpys_indices_and_shape(rows, dtype):
    value = np.array([5, -7, 11], np.int32)
    expected = value[np.asarray(rows, np.int64)]
    expected = expected if dtype is None else expected.astype(dtype)
    got = _kernel.facade_numpy_take(value, rows, dtype)
    assert got.dtype == expected.dtype and got.shape == expected.shape
    assert np.array_equal(got, expected)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_points_interleave_the_two_columns(dtype):
    x, y = np.array([1, -2, 3, 0], dtype), np.array([4, 5, -6, 0], dtype)
    got = _kernel.facade_points(x, y)
    assert got.shape == (4, 2) and np.array_equal(got, np.stack([x, y], axis=1))


def test_strings_are_selected_in_the_order_asked():
    values = ["a", "héllo", "", "z"]
    got = _kernel.facade_strings(values, np.array([3, 1, 1, 0, 2], np.int64))
    assert got == ["z", "héllo", "héllo", "a", ""]
    with pytest.raises(IndexError):
        _kernel.facade_strings(values, np.array([4], np.int64))


@pytest.mark.parametrize("rows", [None, np.array([2, 0], np.int64), np.array([1], np.int64),
                                  np.array([], np.int64)])
def test_a_string_column_packs_one_note_per_present_value(rows):
    column = ["first", None, "thïrd"]
    text, note_off, item_off, _ = _kernel.facade_note_column(column, rows)
    picked = range(len(column)) if rows is None else rows.tolist()
    items = [[] if column[r] is None else [column[r].encode("utf-8")] for r in picked]
    notes = [note for item in items for note in item]
    assert text.tobytes() == b"".join(notes)
    assert note_off.tolist() == np.cumsum([0] + [len(n) for n in notes]).tolist()
    assert item_off.tolist() == np.cumsum([0] + [len(item) for item in items]).tolist()


class Carrier:
    """A foreign property carrier: the interface facade_props imports by its four calls."""

    size = 3

    def names(self):
        return ["n", "s"]

    def kind(self, name):
        return "string" if name == "s" else "number"

    def column(self, name):
        return np.array([1.5, np.nan, -2.0]) if name == "n" else ["x", None, "ÿ"]


@pytest.mark.parametrize("rows", [None, np.array([2, 0], np.int64), np.array([], np.int64)])
def test_a_foreign_carrier_is_imported_whole_or_gathered(rows):
    got = _kernel.facade_props(Carrier(), rows)
    picked = [0, 1, 2] if rows is None else rows.tolist()
    assert got.names() == ["n", "s"] and got.size == len(picked)
    assert [got.kind("n"), got.kind("s")] == ["number", "string"]
    expected = np.array([1.5, np.nan, -2.0])[picked]
    assert np.array_equal(np.asarray(got.column("n"), dtype=float), expected, equal_nan=True)
    assert list(got.column("s")) == [["x", None, "ÿ"][r] for r in picked]
    assert _kernel.facade_props(None) is None
