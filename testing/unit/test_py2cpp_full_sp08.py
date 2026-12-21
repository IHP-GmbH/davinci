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
"""The packed notes of SP08 against their reference bodies (67173255).

Every SP08 body already hands its rows to native code: a string column and the tagged values
are formatted from the property store's own columns (``facade_store_note_column``,
``facade_store_notes``), a density block from the native packer, and ``PackedNotes`` holds the
native buffers. What is left in Python is interface: argument checks, routing on the store's
names, and the object that carries the writer's four columns. The three bodies that changed
since 67173255 -- ``_from_column``, ``tagged_values`` and ``_default`` -- are each compared with
their 67173255 body, copied verbatim, on numbers, strings, absent values and non-ASCII text,
whole layers and subsets, and an empty store.
"""
import numpy as np
import pytest

from davinci.props import Props
from davinci.writer import notes as notes_module
from davinci.writer.notes import DENSITY_NAMES, PackedNotes, pack_grid
from test_py2cpp_full_sp09 import outcome, polygons

pytestmark = pytest.mark.host


def base_from_column(layer, name, sel):
    """``_from_column`` at 67173255, verbatim."""
    from davinci._kernel import facade_note_column

    props = getattr(layer, "_props", None)
    if props is None or name not in props.names():
        raise ValueError(f"notes name the property {name!r}, which the layer does not carry")
    if props.kind(name) != "string":
        raise TypeError(f"notes from a property need a STRING column; {name!r} holds numbers")
    return PackedNotes(*facade_note_column(props.column(name), sel))


def base_tagged_values(props, sel):
    """``tagged_values`` at 67173255, verbatim."""
    from davinci._kernel import facade_tagged_notes

    names = props.names()
    if not names:
        return None
    columns = [props.column(n) for n in names]  # loop-ok: property columns
    kinds = [props.kind(n) for n in names]  # loop-ok: property columns
    arrays = facade_tagged_notes(names, columns, kinds, sel)
    return None if arrays[0].size == 0 else PackedNotes(*arrays)


def base_default(layer, sel, dbu, arrays):
    """``_default`` at 67173255, verbatim (its tagged_values is the base body above)."""
    props = getattr(layer, "_props", None)
    if props is None or not props:
        return None
    if set(DENSITY_NAMES) <= set(props.names()):
        if arrays is None:
            return None
        from davinci.writer.density_notes import (local_density_notes,
                                                  polygon_boxes)
        boxes = polygon_boxes(arrays)
        if boxes[0].size == 0:
            return None
        from davinci._kernel import facade_props

        sub = props if sel is None else facade_props(props, sel)
        return pack_grid(local_density_notes(sub, boxes, int(dbu)))
    return base_tagged_values(props, sel)


ROWS = [None, np.array([0, 2], np.int64), np.array([1], np.int64), np.array([], np.int64)]


@pytest.mark.parametrize("sel", ROWS)
@pytest.mark.parametrize("name", ["why", "ratio", "big", "missing"])
def test_a_string_column_answers_as_the_base(tmp_path, name, sel):
    _, layer = polygons(tmp_path)
    assert outcome(lambda: notes_module._from_column(layer, name, sel)) == outcome(
        lambda: base_from_column(layer, name, sel))


@pytest.mark.parametrize("sel", ROWS)
def test_tagged_values_answer_as_the_base(tmp_path, sel):
    _, layer = polygons(tmp_path)
    got = outcome(lambda: notes_module.tagged_values(layer._props, sel))
    assert got == outcome(lambda: base_tagged_values(layer._props, sel))
    if sel is None:
        assert got[0] == "ok" and set(got[1][0]) == {1}   # every tagged note is verbatim (kind 1)


@pytest.mark.parametrize("sel", ROWS)
@pytest.mark.parametrize("store", ["layer", "empty", "none"])
def test_the_default_block_answers_as_the_base(tmp_path, store, sel):
    core, layer = polygons(tmp_path)
    if store == "empty":
        layer._props = Props(layer.size)
    elif store == "none":
        layer._props = None
    dbu = int(core.dbu)
    assert outcome(lambda: notes_module._default(layer, sel, dbu, None)) == outcome(
        lambda: base_default(layer, sel, dbu, None))


def test_packed_notes_hold_the_writer_columns():
    packed = PackedNotes(np.array(list(b"abc"), np.uint8), np.array([0, 1, 3], np.uint64),
                         np.array([0, 2], np.uint64), np.array([0, 1], np.uint8))
    assert packed.count == 1 and packed.text.tobytes() == b"abc"
    assert packed.note_off.dtype == np.uint64 and packed.note_off.tolist() == [0, 1, 3]
    assert packed.item_off.dtype == np.uint64 and packed.kind.dtype == np.uint8
    assert PackedNotes(np.zeros(0, np.uint8), np.zeros(1, np.uint64), np.zeros(1, np.uint64)).kind is None
