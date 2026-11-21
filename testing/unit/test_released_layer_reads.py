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
"""No read of released memory through anything a layer handed out.

``Layout._forget`` releases one layer's tables. Three things could still
point at them afterwards, and each used to read the released pages:

* a COMMAND'S ANSWER that views the read's tables -- the flatten of a read
  whose rows are already flat. It goes with the read.
* a BARE VIEW -- ``np.asarray(layer.x)`` held by a caller. Nothing can
  invalidate an array, so the release now moves the tables to the owner
  the view holds and frees them with the last view. Measured on the base
  (release 1.2.0's Python routes): 8000 of 8000 held ``x`` values changed
  after the release.
* the layout's list of layers to invalidate with a read, which grew by one
  entry per flatten of the read for the layout's life. It is pruned.

A read's columns are engine buffers on the host in every run, and the
flatten of rows already flat is a view of them, invalidated with the read.
"""

import gc
import weakref

import klayout.db as kdb
import numpy as np
import pytest

from davinci.layout import Layout

FORGOTTEN = "has been forgotten"

#: Every accessor of a polygon layer that hands out engine memory.
ACCESSORS = ("x", "y", "sizes", "offsets", "starts", "polygon_array")


def _rows(layer):
    """Row count from the ``sizes`` column."""
    return int(np.asarray(layer.sizes).size)


def _write(tmp_path, boxes=200):
    """``boxes`` boxes on 1/0 and on 2/0, one label on 1/0, in one cell."""
    ly = kdb.Layout()
    ly.dbu = 0.001
    top = ly.create_cell("TOP")
    for i in range(boxes):
        top.shapes(ly.layer(1, 0)).insert(
            kdb.Box(i * 400, 0, i * 400 + 190, 190))
        top.shapes(ly.layer(2, 0)).insert(
            kdb.Box(i * 400, 500, i * 400 + 190, 690))
    top.shapes(ly.layer(1, 0)).insert(kdb.Text("VDD", kdb.Trans(5, 7)))
    path = str(tmp_path / "released.gds")
    ly.write(path)
    return path


def _owner(view):
    """The LayerMemory a column view of a read holds.

    Followed through an array's ``base``, a memoryview's ``obj`` (the
    exporter) and the exporter's ``owner``.
    """
    at = np.asarray(view)
    for _ in range(16):
        if at is None or hasattr(at, "holds_tables"):
            break
        step = None
        for name in ("base", "obj", "owner"):
            step = getattr(at, name, None)
            if step is not None:
                break
        at = step
    assert at is not None and hasattr(at, "holds_tables"), \
        "the view reaches no layer owner"
    return at


def _churn():
    """Allocations the size of the released columns, so freed pages are reused."""
    return [np.full(n, 777777, dtype=np.int64) for n in range(1, 3000)]


# ------------------------------------------- a handle goes with its answer


class TestAHandleGoesWithItsAnswer:
    """A command's handle is invalid once the answer it copied is."""

    def test_the_flatten_of_a_read_is_invalid(self, tmp_path):
        """The flatten of a read goes with the read."""
        lay = Layout(_write(tmp_path))
        flat = lay.read_layer(1, 0).flatten()
        assert flat.valid is True and _rows(flat) == 200
        assert lay._forget(1, 0, "polygon") is True
        assert flat.valid is False

    @pytest.mark.parametrize("name", ACCESSORS)
    def test_every_accessor_refuses(self, tmp_path, name):
        """The bare column accessors raise as ``vertices_of`` does."""
        lay = Layout(_write(tmp_path))
        flat = lay.read_layer(1, 0).flatten()
        assert getattr(flat, name) is not None
        lay._forget(1, 0, "polygon")
        with pytest.raises(RuntimeError, match=FORGOTTEN):
            getattr(flat, name)
        with pytest.raises(RuntimeError, match=FORGOTTEN):
            flat.vertices_of(0)

    def test_the_handle_lets_go_of_the_tables(self, tmp_path):
        """Its copied views go too, so it does not keep the tables.

        Once the handle is told, nothing holds the read's columns and its
        owner is gone: the release freed the tables rather than keeping
        them for a handle that can no longer read them.
        """
        lay = Layout(_write(tmp_path))
        read = lay.read_layer(1, 0)
        flat = read.flatten()
        owner = weakref.ref(_owner(read.x))
        lay._forget(1, 0, "polygon")
        assert flat.valid is False
        gc.collect()
        assert owner() is None, "a released layer's tables are still held"

    def test_another_layer_leaves_the_handle_alone(self, tmp_path):
        """Only the answer's own release reaches the handle."""
        lay = Layout(_write(tmp_path))
        flat = lay.read_layer(1, 0).flatten()
        lay.read_layer(2, 0)
        lay._forget(2, 0, "polygon")
        assert flat.valid is True
        assert np.asarray(flat.x).size == 800

    def test_a_generated_answer_survives_the_read(self, tmp_path):
        """An answer that owns its rows is not the read's to release."""
        lay = Layout(_write(tmp_path))
        read = lay.read_layer(1, 0)
        owned = read & read
        lay._forget(1, 0, "polygon")
        assert owned.valid is True and _rows(owned) == 200
        assert np.asarray(owned.x).size == 800


# ------------------------------------------- a bare view keeps its values


class TestABareViewKeepsItsTables:
    """A column view held across the release reads what it was taken with."""

    @pytest.mark.parametrize("name", ["x", "y", "sizes"])
    def test_the_values_stay(self, tmp_path, name):
        lay = Layout(_write(tmp_path))
        read = lay.read_layer(1, 0)
        view = np.asarray(getattr(read, name))
        kept = view.copy()
        assert lay._forget(1, 0, "polygon") is True
        later = lay.read_layer(2, 0)
        churn = _churn()
        assert np.array_equal(view, kept), \
            f"{int((view != kept).sum())} of {kept.size} values changed"
        assert _owner(view).holds_tables, \
            "the released tables were freed under a live view"
        del churn, later

    def test_the_tables_go_with_the_last_view(self, tmp_path):
        lay = Layout(_write(tmp_path))
        view = np.asarray(lay.read_layer(1, 0).x)
        owner = weakref.ref(_owner(view))
        lay._forget(1, 0, "polygon")
        assert owner() is not None
        del view
        assert owner() is None, "the tables outlived their last view"

    def test_with_no_view_alive_they_are_freed_at_once(self, tmp_path):
        """No view, nothing to keep: the release frees, as it always did.

        Until the release the layout's own record of the read holds the
        owner; the release drops that record first, so with the layer
        handle gone too nothing is left to keep the tables.
        """
        lay = Layout(_write(tmp_path))
        read = lay.read_layer(1, 0)
        owner = weakref.ref(_owner(read.x))
        del read
        gc.collect()
        assert owner() is not None, "the layout's record holds it"
        assert lay._forget(1, 0, "polygon") is True
        assert owner() is None, "the tables were kept with no view alive"

    def test_a_re_read_builds_new_tables(self, tmp_path):
        """The held tables left the database; the re-read is its own."""
        lay = Layout(_write(tmp_path))
        view = np.asarray(lay.read_layer(1, 0).x)
        kept = view.copy()
        lay._forget(1, 0, "polygon")
        again = lay.read_layer(1, 0)
        assert again.valid is True and again.size == 200
        assert np.array_equal(np.asarray(again.x), kept)
        assert not np.shares_memory(np.asarray(again.x), view)
        lay._forget(1, 0, "polygon")
        churn = _churn()
        assert np.array_equal(view, kept)
        del churn

    def test_a_label_view_keeps_its_values(self, tmp_path):
        """The text tables are held the same way as the polygon ones."""
        lay = Layout(_write(tmp_path))
        labels = lay.read_labels(1, 0)
        x = np.asarray(labels.text_array.x)
        kept = x.copy()
        assert lay._forget(1, 0, "text") is True
        churn = _churn()
        assert np.array_equal(x, kept) and kept.tolist() == [5]
        assert _owner(x).holds_tables
        del churn


# ------------------------------------- the invalidation list stays bounded


def test_flatten_rounds_leave_no_entries_behind(tmp_path):
    """Each flatten of a read registers itself to go with the read.

    The list was appended to and only emptied by the release: 100
    flatten-and-drop rounds left 100 dead entries. It is pruned on every
    append, so it holds the live answers only.
    """
    lay = Layout(_write(tmp_path))
    read = lay.read_layer(1, 0)
    for _ in range(100):
        read.flatten()
    kept = read.flatten()
    assert lay._dependent_count(1, 0, "polygon") <= 2
    lay._forget(1, 0, "polygon")
    assert kept.valid is False
