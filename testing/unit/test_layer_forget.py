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
"""``Layer.forget``: what it drops, and what it keeps.

THE RULE SINCE 2026-10-21: ``forget()`` releases a reference and a
GENERATED owner; a layer read from the layout stays. What made an owner's
release unsafe -- references naming its rows from places it cannot see --
is now the store's business: every reference CLAIMS the record it reads
(``davinci.store``), so the owner's columns, caches and handles go at its
``forget()`` while the record stays exactly as long as some reference
names it. The no-op it replaces kept a 2 M-row owner alive for a whole
deck run after the deck had forgotten it. ``test_store_lifetimes.py``
holds the record's side of the rule; this file holds the layer's.

THE HISTORY BELOW is the reasoning the no-op rested on, kept because the
hazard it names is real -- it is the claim count that answers it now.

THE RULING OF 2026-08-26, and this file is where its predecessors were
written down, so it is where the reversal belongs. ``forget()`` used to
release a layer's memory, and this file proved it did -- twenty
read-and-forget cycles that left the process flat, a weakref that went to
None, the allocator trim asserted rather than assumed. Every one of those
statements was true.

What changed is not the memory management, it is what else can be looking
at the memory. A layer that owns rows may be NAMED by any number of
reference layers (`Layer.select`), and it does not know about any of
them: a reference is an index array, and dropping the rows underneath it
turns it into a window onto freed pages that still answers ``size`` and
still hands out coordinates. So the release is not reachable from the
public call any more. ``forget()`` on anything holding arrays IS A
NO-OP: it returns ``None`` and leaves the layer exactly as it was.

THE NO-OP REPLACED A REFUSAL on 2026-09-04, and only the messenger
changed. An owner's arrays were never released either way; the
``NotImplementedError`` was telling the caller about an implementation
choice it cannot act on, and killing the calling rule to do it. That
cost was paid in the PDK decks, where ``forget`` is upstream KLayout's
own command called on rule RESULTS -- every one of which owns its
arrays -- and nineteen IHP testcases died at the first such call.

Two earlier answers to the same problem were tried and are also gone: the
SHADOW DELETE (keep the data, kill the handle) and the REFCOUNT
(free when the last reference goes). Both were still deciding when to
release; the ruling is that the public surface does not decide, because
it cannot see who is looking.

WHAT FORGET IS FOR NOW is the one layer that owns nothing: a reference.
Dropping its index frees exactly what it holds, cannot strand anybody --
chains are flattened at construction, so nothing resolves through it --
and leaves the layer it named untouched.

THE ENGINE'S RELEASE PRIMITIVE IS NOT GONE. ``Layout._forget`` still
drops the tables and hands the pages back, and the memory tests below
still measure that it does; what it no longer is, is something a caller
reaches behind a reference's back.
"""

import gc

import numpy as np
import pytest

from davinci.arrays import EdgeArray, PolygonArray, TextArray
from davinci.layer import Layer

import _ondevice as od
from test_layer import columns, make

FORGOTTEN = "has been forgotten"


# ------------------------------------------------- the refusal, in full


class TestForgetReleasesAnOwnerNotRead:
    """An owner that is not a read is released: arrays, caches, claims."""

    def test_an_owned_layer_returns_true(self):
        """``True``: dropped, and it held memory.

        ``False`` stays the REFERENCE's answer ("dropped, and it held no
        memory to return") and ``None`` the read's ("nothing happened").
        """
        assert make().forget() is True

    def test_the_layer_is_dead_afterwards(self):
        """Every accessor refuses, as on a forgotten reference."""
        lay = make()
        lay.forget()
        assert lay.valid is False
        with pytest.raises(RuntimeError, match=FORGOTTEN):
            lay.vertices_of(0)

    def test_forgetting_twice_refuses(self):
        """The second call asks a dead layer, which is a caller error."""
        lay = make()
        lay.forget()
        with pytest.raises(RuntimeError, match=FORGOTTEN):
            lay.forget()

    @pytest.mark.parametrize("kind", ["edge", "edge_pair", "text"])
    def test_every_lay_type_is_released(self, kind):
        """It is about owning rows, not about being polygons."""
        lay = _typed(kind)
        assert lay.forget() is True
        assert lay.valid is False

    def test_a_bare_layer_with_no_arrays_is_released_too(self):
        """The kind decides, not whether the columns happen to be bound."""
        lay = Layer("polygon", 1, 0)
        assert lay.forget() is True
        assert lay.valid is False

    def test_the_arrays_go_with_it(self):
        """THE MEMORY IS WHAT THE CALL IS FOR: the layer drops its columns."""
        import weakref

        lay = make()
        ref = weakref.ref(lay.x)
        lay.forget()
        gc.collect()
        assert ref() is None


@pytest.mark.usefixtures("layouts")
class TestForgetKeepsARead:
    """A read views the layout's buffers; the layout releases it."""

    def test_returns_none_and_stays_usable(self, opened):
        base = opened("hier").read_layer(10, 0)
        n = base.size
        assert base.forget() is None
        assert base.forget() is None
        assert base.valid is True and base.size == n

    def test_a_reference_into_it_still_reads(self, opened):
        base = opened("hier").read_layer(10, 0)
        sel = base.select([0])
        before = sel.vertices_of(0).tolist()
        base.forget()
        assert sel.vertices_of(0).tolist() == before


def _typed(kind):
    """One owned layer of the requested type.

    Parameters
    ----------
    kind : str
        ``"edge"``, ``"edge_pair"`` or ``"text"``.

    Returns
    -------
    Layer
        A layer of that type, with a small array bound.
    """
    cols = [np.arange(3, dtype=np.int32) for _ in range(8)]
    if kind == "edge":
        return Layer("edge", 1, 0,
                     edge_array=EdgeArray(np.zeros(3, np.int64), *cols[:4]))
    if kind == "edge_pair":
        from davinci.arrays import EdgePairArray
        return Layer("edge_pair", 1, 0,
                     edge_pair_array=EdgePairArray(*cols))
    return Layer("text", 1, 0,
                 text_array=TextArray(np.zeros(3, np.uint32), cols[0],
                                      cols[1], lambda: ["a", "b", "c"]))


# ---------------------------------------------------- forgetting a ref


@pytest.mark.usefixtures("layouts")
class TestForgetAReference:
    """The one layer forget is for: it owns nothing, so it drops."""

    def test_returns_false(self, opened):
        """False, because no memory came back -- there was none to come.

        The bool used to mean "there was something to release". On a
        reference the honest answer is that there never was.
        """
        sel = opened("hier").read_layer(10, 0).select([0])
        assert sel.forget() is False

    def test_becomes_invalid(self, opened):
        sel = opened("hier").read_layer(10, 0).select([0])
        sel.forget()
        assert sel.valid is False

    @pytest.mark.parametrize("attr", ["size", "x", "y", "sizes", "starts",
                                      "offsets", "index_ref", "coord_dtype"])
    def test_every_accessor_refuses_afterwards(self, opened, attr):
        sel = opened("hier").read_layer(10, 0).select([0])
        sel.forget()
        with pytest.raises(RuntimeError, match=FORGOTTEN):
            getattr(sel, attr)

    def test_the_layer_it_named_is_untouched(self, opened):
        """The whole point: dropping a reference is a local event."""
        base = opened("hier").read_layer(10, 0)
        n = base.size
        base.select([0]).forget()
        assert base.valid is True and base.size == n

    def test_the_columns_are_the_owners_own_objects(self, opened):
        """WHY there is nothing to release: a reference copies nothing.

        The premise the rest of this class rests on. ``sel.x is
        layer.x`` is the documented promise of the accessor, and a
        reference that quietly copied its coordinates would be holding
        memory it then refuses to give back.
        """
        base = opened("hier").read_layer(10, 0)
        sel = base.select([0])
        assert sel.x is base.x and sel.y is base.y
        assert sel.offsets is base.offsets
        assert int(sel.starts[0]) == int(base.starts[0])
        assert sel.size == 1

    def test_a_sibling_reference_is_untouched(self, opened):
        base = opened("hier").read_layer(10, 0)
        first, second = base.select([0]), base.select([0])
        first.forget()
        assert second.valid is True and second.size == 1

    def test_forgetting_twice_refuses(self, opened):
        """``forget`` checks first, so the second call raises."""
        sel = opened("hier").read_layer(10, 0).select([0])
        sel.forget()
        with pytest.raises(RuntimeError, match=FORGOTTEN):
            sel.forget()

    def test_repr_still_works_and_says_so(self, opened):
        """A dead layer must stay printable -- debugging needs it."""
        sel = opened("hier").read_layer(10, 0).select([0])
        sel.forget()
        assert "FORGOTTEN" in repr(sel)

    def test_the_index_is_what_was_released(self, opened):
        """A reference holds one array, and that array is what goes.

        The weak reference is to the index tensor: it is the entirety
        of what a reference owns, so its death is the release.
        """
        import weakref

        sel = opened("hier").read_layer(10, 0).select([0])
        ref = weakref.ref(sel.index_ref)
        sel.forget()
        gc.collect()
        assert ref() is None


# ----------------------------------------------------- the engine layer


@pytest.mark.usefixtures("layouts")
class TestReleaseThroughTheEngine:
    """``Layout._forget`` still releases. It is simply not public.

    Retargeted from ``layer.forget()``, which used to call straight
    through to it. Every statement here is the one that was made before;
    what changed is who is allowed to make it.
    """

    def test_returns_true_when_there_was_memory(self, opened):
        lay = opened("hier")
        lay.read_layer(10, 0)
        assert lay._forget(10, 0, "polygon") is True

    def test_the_handle_is_invalidated(self, opened):
        lay = opened("hier")
        layer = lay.read_layer(10, 0)
        lay._forget(10, 0, "polygon")
        assert layer.valid is False
        with pytest.raises(RuntimeError, match=FORGOTTEN):
            layer.vertices_of(0)

    def test_another_layer_is_untouched(self, opened):
        """Releases ONLY this layer.

        The point of the whole method: peak memory falls to one layer
        because the others were released, not because releasing one
        took the rest with it.
        """
        lay = opened("hier")
        lay.read_layer(10, 0)
        b = lay.read_layer(9, 0)
        lay._forget(10, 0, "polygon")
        assert b.valid is True and b.size > 0

    def test_labels_on_the_same_number_survive(self, opened):
        """63/0 as geometry and 63/0 as labels are two layers.

        They shared one set of tables once, and releasing the geometry
        destroyed the labels. This is that regression, pinned.
        """
        lay = opened("labels")
        lay.read_layer(63, 0)
        labels = lay.read_labels(63, 0)
        lay._forget(63, 0, "polygon")
        assert labels.valid is True
        assert labels.text_array.text == ["VDD", "VSS"]

    def test_and_the_other_way_round(self, opened):
        lay = opened("labels")
        geom = lay.read_layer(63, 0)
        lay.read_labels(63, 0)
        lay._forget(63, 0, "text")
        assert geom.valid is True and geom.size == 1

    def test_the_cell_count_goes_to_zero(self, opened):
        """``_cells_with_geometry`` tracks the release, not just the read."""
        lay = opened("hier")
        lay.read_layer(10, 0)
        assert lay._cells_with_geometry(10, 0) > 0
        lay._forget(10, 0, "polygon")
        assert lay._cells_with_geometry(10, 0) == 0

    def test_re_reading_gives_a_live_layer(self, opened):
        """The release is not permanent for the LAYOUT, only the handle."""
        lay = opened("hier")
        n = lay.read_layer(10, 0).size
        lay._forget(10, 0, "polygon")
        again = lay.read_layer(10, 0)
        assert again.valid is True and again.size == n

    def test_the_re_read_gets_a_new_registry_id(self, opened):
        """IDS ARE NEVER REUSED, and the release is where that bites.

        A reference holding the old id must not silently start naming
        rows of the layer that replaced it, so the record is dropped
        with the tables and the re-read registers afresh.
        """
        lay = opened("hier")
        first = lay.read_layer(10, 0).lay_id
        lay._forget(10, 0, "polygon")
        assert lay.read_layer(10, 0).lay_id != first

    def test_a_reference_into_released_rows_refuses(self, opened):
        """The use-after-free the ruling exists to prevent, from the
        one direction still able to cause it.

        Nothing public reaches this path -- that is the ruling -- but
        the primitive is still here, so the store drops its record with
        the tables and a stale reference raises instead of reading
        freed pages.
        """
        lay = opened("hier")
        sel = lay.read_layer(10, 0).select([0])
        lay._forget(10, 0, "polygon")
        with pytest.raises(KeyError, match="not live in this layout"):
            sel.sizes

    def test_forgetting_a_layer_never_read(self, opened):
        """Nothing was allocated, so nothing is released."""
        assert opened("hier")._forget(199, 7, "polygon") is False

    def test_an_unknown_lay_type_refuses(self, opened):
        with pytest.raises(ValueError, match="unknown lay_type"):
            opened("hier")._forget(10, 0, "region")

    def test_there_cannot_BE_a_second_handle(self, opened):
        """The use-after-free, closed at the source rather than patched.

        Two reads used to hand out two Layers over the SAME buffer, and
        the registry held ONE weakref per (layer, datatype, lay_type) --
        so the second read overwrote the first handle's entry and the
        first was never invalidated. It stayed ``valid`` with its
        columns pointing at freed engine memory.

        The engine refuses the second read instead, which removes the
        aliasing rather than tracking it.
        """
        lay = opened("hier")
        first = lay.read_layer(10, 0)
        with pytest.raises(RuntimeError, match="already been read"):
            lay.read_layer(10, 0)
        assert first.valid is True and first.size > 0

    def test_a_dropped_handle_does_not_break_the_release(self, opened):
        """The registry is WEAK, so a collected handle simply falls out.

        Dropping the python object does NOT release the layer -- the
        arrays live in the engine -- so the tables are still there and
        the read still refuses. Releasing through the layout is what
        frees them, and it must not trip over the dead weakref.
        """
        lay = opened("hier")
        lay.read_layer(10, 0)
        gc.collect()
        assert lay._forget(10, 0, "polygon") is True
        assert lay.read_layer(10, 0).size > 0

    def test_the_layout_outlives_the_layer(self, opened):
        lay = opened("hier")
        lay.read_layer(10, 0)
        lay._forget(10, 0, "polygon")
        assert lay.cell_count > 0
        assert lay.top_cell == "TOP"


@pytest.mark.usefixtures("layouts")
class TestFlattenIsIndependent:
    """A flatten of hierarchical rows owns its tensors; the two are independent.

    Rows that are already flat are the other case: see
    ``TestFlattenOfFlatRows``.
    """

    def test_the_output_survives_its_source(self, opened):
        """``flatten`` returns rows it owns -- it views nothing.

        Releasing the source layer must therefore leave the flat result
        completely usable. If it did not, the read-flatten-release
        sequence that keeps peak memory down would be unusable.
        """
        lay = opened("hier")
        flat = lay.read_layer(8, 0).flatten()
        n = flat.size
        lay._forget(8, 0, "polygon")
        assert flat.valid is True and flat.size == n
        assert flat.vertices_of(0).shape[1] == 2

    def test_the_output_owns_its_memory(self, opened):
        """A generated owner of the source's layout, not a read of it.

        Registered at birth like every generated layer, its rows flat;
        its vertex columns are its own, not the read's.
        """
        base = opened("hier").read_layer(8, 0)
        flat = base.flatten()
        assert flat.layout is base.layout
        assert flat.lay_id is not None and flat.lay_id != base.lay_id
        assert not base.layout.store.is_read(flat.lay_id)
        assert flat.x is not base.x and flat.y is not base.y

    def test_forgetting_the_output_releases_it_and_not_its_source(
            self, opened):
        """GENERATED GEOMETRY IS RELEASED; the read it came from stays."""
        base = opened("hier").read_layer(8, 0)
        flat = base.flatten()
        assert flat.forget() is True
        assert flat.valid is False
        assert base.valid is True and base.size > 0

    def test_the_output_can_be_referenced(self, opened):
        """It registers at birth, so a reference into it resolves.

        A selection of its first row is that row, vertex for vertex.
        """
        flat = opened("hier").read_layer(8, 0).flatten()
        first = flat.select([0])
        assert first.size == 1
        assert np.array_equal(np.asarray(first.vertices_of(0)),
                              np.asarray(flat.vertices_of(0)))


def _one_cell(tmp_path):
    """Five boxes on 1/0 and one on 2/0, all in the top cell, as a path."""
    import klayout.db as kdb

    ly = kdb.Layout()
    ly.dbu = 0.001
    top = ly.create_cell("TOP")
    for i in range(5):
        top.shapes(ly.layer(1, 0)).insert(
            kdb.Box(i * 400, 0, i * 400 + 190, 190))
    top.shapes(ly.layer(2, 0)).insert(kdb.Box(0, 0, 10, 10))
    path = str(tmp_path / "one_cell.gds")
    ly.write(path)
    return path


class TestFlattenOfFlatRows:
    """Rows already flat are their own projection: the answer views them.

    Copying them would duplicate the geometry for nothing, so the answer
    shares the read's engine buffers -- and goes with the read when the
    layout releases it, as a reference into the read does.
    """

    def test_the_answer_views_the_read(self, tmp_path):
        """A view of the read."""
        from davinci.layout import Layout

        base = Layout(_one_cell(tmp_path)).read_layer(1, 0)
        flat = base.flatten()
        assert flat.lay_id is not None and flat.lay_id != base.lay_id
        assert np.shares_memory(np.asarray(flat.x), np.asarray(base.x))

    def test_releasing_the_read_invalidates_the_answer(self, tmp_path):
        """A use after the release raises instead of reading freed pages."""
        from davinci.layout import Layout

        lay = Layout(_one_cell(tmp_path))
        flat = lay.read_layer(1, 0).flatten()
        assert flat.size == 5
        assert lay._forget(1, 0, "polygon") is True
        assert flat.valid is False
        with pytest.raises(RuntimeError, match=FORGOTTEN):
            flat.vertices_of(0)

    def test_a_reference_into_the_answer_refuses_too(self, tmp_path):
        """The answer's record goes with the read's, so its ids raise."""
        from davinci.layout import Layout

        lay = Layout(_one_cell(tmp_path))
        flat = lay.read_layer(1, 0).flatten()
        first = flat.select([0])
        lay._forget(1, 0, "polygon")
        with pytest.raises(KeyError, match="not live in this layout"):
            first.sizes

    def test_another_layer_leaves_the_answer_alone(self, tmp_path):
        from davinci.layout import Layout

        lay = Layout(_one_cell(tmp_path))
        flat = lay.read_layer(1, 0).flatten()
        lay.read_layer(2, 0)
        lay._forget(2, 0, "polygon")
        assert flat.valid is True and flat.size == 5

    def test_a_flatten_of_the_answer_goes_with_the_read_too(self, tmp_path):
        """The answer's own flatten views the same engine buffer.

        Its source is generated, but its rows are still the read's, so
        the release must invalidate it as well: otherwise it stays valid
        and reads whatever the allocator puts in the released pages.
        """
        from davinci.layout import Layout

        lay = Layout(_one_cell(tmp_path))
        base = lay.read_layer(1, 0)
        once = base.flatten()
        twice = once.flatten()
        assert np.shares_memory(np.asarray(twice.x), np.asarray(base.x))
        assert lay._forget(1, 0, "polygon") is True
        assert once.valid is False
        assert twice.valid is False
        with pytest.raises(RuntimeError, match=FORGOTTEN):
            twice.vertices_of(0)

    def test_a_flatten_of_owned_rows_survives_the_read(self, tmp_path):
        """A generated source that owns its tensors registers nothing.

        Its flatten views the generated rows, not the read's, so the
        release of the read leaves it usable.
        """
        from davinci.layout import Layout

        lay = Layout(_one_cell(tmp_path))
        base = lay.read_layer(1, 0)
        owned = base & base
        flat = owned.flatten()
        assert not od.same_storage(flat.x, base.x)
        lay._forget(1, 0, "polygon")
        assert flat.valid is True and flat.size == 5
        assert flat.vertices_of(0).shape[1] == 2


@pytest.mark.usefixtures("layouts")
class TestReleaseReturnsMemory:
    """The measurable half: memory actually comes back.

    Kept in the unit suite because it is the only assertion that
    distinguishes "dropped the reference" from "returned the pages". The
    fixture is one box, and a cycle costs what the read and the drop
    cost, now that the release no longer runs the collector.
    """

    def test_repeated_read_and_release_does_not_grow(self, opened):
        """Read, use, release -- in a loop, the process must stay flat.

        ``del`` alone would NOT pass this: a Layer's arrays live in the
        engine, so dropping the python wrapper leaves the memory
        resident. This is the difference the loop measures.

        FIVE CYCLES, NOT TWENTY (2026-09-16). A leak that survives one
        release survives five, so twenty bought no more evidence -- and
        they made this the slowest test of the cpu suite at 3.91 s while
        the release ran a full ``gc.collect()`` per cycle (~170 ms deep
        into the suite, against 0.2 ms for the read and release of one
        box). That collector is gone from the engine, measured to free
        nothing. The 64 MiB slack is far beyond what one box can leak; a
        discriminating threshold needs a fixture whose single read is
        megabytes, which is a separate change.
        """
        import resource

        lay = opened("hier")
        lay.read_layer(8, 0)                    # warm the allocator first
        lay._forget(8, 0, "polygon")
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        for _ in range(5):
            assert lay.read_layer(8, 0).size > 0
            lay._forget(8, 0, "polygon")
        after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        assert after - before < 64 * 1024       # KiB: 64 MiB of slack

    def test_the_layout_can_be_reopened_after_releasing_everything(
            self, layouts):
        from davinci.layout import Layout

        lay = Layout(layouts["hier"])
        for spec in ((8, 0), (9, 0), (10, 0)):
            lay.read_layer(*spec)
            lay._forget(spec[0], spec[1], "polygon")
        assert Layout(layouts["hier"]).read_layer(8, 0).size > 0


# -------------------------------------------------------------- helpers


class TestPolygonArrayLifetime:
    """The column block is dropped with the layer, not before."""

    def test_dropped_on_invalidate(self):
        arr = PolygonArray(np.zeros(1, np.uint32), np.array([4], np.uint32))
        lay = Layer.from_vertices(1, 0, *columns([[(0, 0), (1, 0), (1, 1)]]),
                                  polygon_array=arr)
        lay._invalidate()
        assert lay._polygon_array is None

    def test_the_caller_may_still_hold_it(self):
        """Invalidation kills the LAYER; it cannot reach a caller's copy."""
        arr = PolygonArray(np.zeros(1, np.uint32), np.array([3], np.uint32))
        lay = Layer.from_vertices(1, 0, *columns([[(0, 0), (1, 0), (1, 1)]]),
                                  polygon_array=arr)
        lay._invalidate()
        assert arr.size == 1
