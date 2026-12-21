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
"""The note packers and the box union of ``_port_p8.pxi`` (CY64) against the 67173255 rules.

``facade_pack_encoded`` had no caller left (its one, ``writer.notes._pack``, went as dead code
earlier) and cast its kinds in NumPy: it is gone. The others are the binding boundary and stay:
``facade_tagged_notes`` admits Python string columns of foreign property stores (UTF-8 and
validity, one pass) and packs them natively; ``_p8_pack_rows`` / ``facade_pack_lists`` pack
admitted note rows; ``facade_sequence_notes`` resolves one-row versus per-item sequences with
the base's refusals; ``facade_note_buffer`` admits an external numeric column (a native view
kept uncopied); ``facade_union_boxes`` is the native union of optional boxes -- since the
owner's ruling 11 the running extent's (one union per read). Each answer is held to the base's
rule, written here as the oracle: the union's min/max over the boxes given, the packed text and
offsets of the notes, the sequence rule and its error texts.
"""
import itertools

import numpy as np
import pytest

from davinci import _kernel


def union(boxes):
    """The base rule: the box of the boxes given, None when none is given."""
    held = [b for b in boxes if b is not None]  # loop-ok: oracle
    if not held:
        return None
    return (min(b[0] for b in held), min(b[1] for b in held),  # loop-ok: oracle
            max(b[2] for b in held), max(b[3] for b in held))  # loop-ok: oracle


def packed(rows):
    """The base packing of note rows: UTF-8 text, one offset per note, one per item."""
    text, note_off, item_off = b"", [0], [0]
    for row in rows:  # loop-ok: oracle
        for line in row:  # loop-ok: oracle
            text += line.encode("utf-8")
            note_off.append(len(text))
        item_off.append(len(note_off) - 1)
    return text, note_off, item_off


def test_the_unused_encoded_packer_is_gone():
    assert not hasattr(_kernel, "facade_pack_encoded")


def test_the_union_matches_the_rule():
    rng = np.random.default_rng(64)
    lo, hi = -(1 << 62), 1 << 62
    for count in (0, 1, 2, 7, 100):  # loop-ok: cases
        boxes = []
        for _ in range(count):  # loop-ok: fixture
            x0, y0 = (int(v) for v in rng.integers(lo, hi, 2))
            box = (x0, y0, x0 + int(rng.integers(0, 1 << 20)), y0 + int(rng.integers(0, 1 << 20)))
            boxes.append(None if rng.random() < 0.2 else box)
        assert _kernel.facade_union_boxes(boxes) == union(boxes)
        assert _kernel.facade_union_boxes(tuple(boxes)) == union(boxes)
    with pytest.raises(ValueError, match="four coordinates"):
        _kernel.facade_union_boxes([(0, 0, 1)])


@pytest.mark.parametrize("rows", [[], [[]], [["a"]], [["a", "é"], [], ["last"]], [["x"] * 3] * 4])
def test_the_packed_rows_match_the_rule(rows):
    text, note_off, item_off = (np.asarray(c) for c in _kernel.facade_pack_lists(rows)[:3])
    want_text, want_notes, want_items = packed(rows)
    assert text.tobytes() == want_text
    assert note_off.tolist() == want_notes and item_off.tolist() == want_items


def test_a_row_subset_packs_the_rows_named():
    rows = [["a"], ["bb", "c"], ["d"]]
    for keep in ([0, 2], [1], []):  # loop-ok: cases
        text, note_off, item_off = (np.asarray(c) for c in
                                    _kernel.facade_pack_lists(rows, np.asarray(keep, np.int64))[:3])
        want = packed([rows[k] for k in keep])  # loop-ok: oracle
        assert (text.tobytes(), note_off.tolist(), item_off.tolist()) == (want[0], want[1], want[2])


@pytest.mark.parametrize("notes, size, rows, written, want", [
    (["one", "two"], 3, None, 1, [["one", "two"]]),
    ([["a"], [], ["b"]], 3, None, 3, [["a"], [], ["b"]]),
    ([["a"], ["b"]], 4, np.array([1, 3]), 2, [["a"], ["b"]]),
    ((line for line in ["x", "y"]), 1, None, 1, [["x", "y"]]),
])
def test_sequences_resolve_as_the_rule(notes, size, rows, written, want):
    text, note_off, item_off = (np.asarray(c) for c in _kernel.facade_sequence_notes(notes, size, rows, written)[:3])
    want_text, want_notes, want_items = packed(want)
    assert (text.tobytes(), note_off.tolist(), item_off.tolist()) == (want_text, want_notes, want_items)


@pytest.mark.parametrize("notes, size, rows, written, error", [
    (["one"], 3, None, 2, "notes give one row's lines, but 2 rows are written"),
    ([["a"], ["b"]], 3, None, 3, "notes name 2 rows, but the layer has 3 and 3 are written"),
])
def test_sequences_refuse_as_the_rule(notes, size, rows, written, error):
    with pytest.raises(ValueError, match=error):
        _kernel.facade_sequence_notes(notes, size, rows, written)


@pytest.mark.parametrize("bad, error", [([["a", 1]], "every note is a str"),
                                        (["a", ["b"]], "notes take one SEQUENCE of str per item")])
def test_foreign_rows_are_refused_by_type(bad, error):
    with pytest.raises(TypeError, match=error):
        _kernel.facade_pack_lists(bad)


@pytest.mark.parametrize("dtype, target", list(itertools.product(["uint8", "int32", "uint64", "float64"],
                                                                 ["uint8", "uint64"])))
def test_note_buffers_admit_numeric_columns(dtype, target):
    values = np.arange(7, dtype=dtype)
    got = _kernel.facade_note_buffer(values, target)
    assert got.dtype == np.dtype(target) and got.tolist() == values.astype(target).tolist()
    with pytest.raises(TypeError, match="real numeric"):
        _kernel.facade_note_buffer(np.array(["a"], dtype=object), target)
