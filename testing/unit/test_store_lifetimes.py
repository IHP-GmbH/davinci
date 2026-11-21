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
"""How long a store record lives: as long as some layer names it.

A generated layer registers its columns in the layout's store at birth,
and a reference reads its rows through that record. Before the claim
count, nothing ever dropped a generated record: every command answer a
run ever registered stayed until the layout closed (measured on a
2 M-contact design: 3 MB of records at the rules' start, 725 MB at the
end of the deck, 53 of the records named by no live layer). Each test
below names one lifetime -- an object that must go, or one that must
stay because something still names it.

The references here are built by hand (an index over a base id), as
release 1.2.0's Python bodies built them, so the store's rules are tested apart from
any command; what ``forget()`` does to a routed read and a routed answer
is the C++ route's own subject and runs on it.
"""

import copy
import gc
import sys
import threading

import numpy as np
import pytest

from davinci.arrays import EdgeArray
from davinci.layer import Layer
from davinci.settings import settings

NOT_LIVE = "not live in this layout"


def _column(values, dtype=None):
    """``values`` as a column.

    Parameters
    ----------
    values : array_like
        The values.
    dtype : numpy.dtype, optional
        Their type; inferred when omitted.

    Returns
    -------
    numpy.ndarray
        A host column, as every column of the C++ route is.
    """
    return np.array(values, dtype=dtype)


def _owner(source):
    """A generated two-box polygon owner registered beside ``source``.

    Parameters
    ----------
    source : Layer
        Any read layer; supplies the layout and the coordinate width.

    Returns
    -------
    Layer
        A registered generated owner (``Layer.from_rings``).
    """
    width = np.asarray(source.x).dtype
    x = _column([0, 10, 10, 0, 20, 30, 30, 20], width)
    y = _column([0, 0, 10, 10, 0, 0, 10, 10], width)
    return Layer.from_rings(source, x, y, _column([4, 4]))


def _reference(owner, rows):
    """A polygon reference into ``owner``'s rows, as ``select`` builds one.

    Parameters
    ----------
    owner : Layer
        A registered owner.
    rows : list of int
        The rows it names.

    Returns
    -------
    Layer
        A ``polygon_ref``.
    """
    ref = Layer("polygon_ref", owner.layer, owner.datatype,
                layout=owner.layout)
    ref._ref_base_id = owner.lay_id
    ref._index_ref = _column(rows, np.int64)
    return ref


@pytest.fixture()
def read(opened):
    """One read layer of the hierarchical fixture, and its store.

    Returns
    -------
    tuple
        ``(layer, store)``.
    """
    layer = opened("hier").read_layer(10, 0)
    return layer, layer.layout.store


@pytest.mark.usefixtures("layouts")
class TestAGeneratedRecordDiesWithItsOwner:
    """The owner's death takes its record when nothing else names it."""

    def test_the_owner_claims_its_record(self, read):
        source, store = read
        owner = _owner(source)
        assert store.claims(owner.lay_id) == 1
        assert store.base(owner.lay_id).size == 2

    def test_the_record_goes_with_the_owner(self, read):
        """THE LEAK: before the count, this record stayed for the run."""
        source, store = read
        owner = _owner(source)
        lay_id = owner.lay_id
        del owner
        gc.collect()
        with pytest.raises(KeyError, match=NOT_LIVE):
            store.base(lay_id)
        assert store.claims(lay_id) == 0

    def test_a_reference_keeps_the_record(self, read):
        """A REFERENCE PINS what it reads: the owner may go, the rows stay."""
        source, store = read
        owner = _owner(source)
        lay_id = owner.lay_id
        ref = _reference(owner, [1])
        before = ref.vertices_of(0).tolist()
        del owner
        gc.collect()
        assert store.claims(lay_id) == 1
        assert ref.vertices_of(0).tolist() == before
        del ref
        gc.collect()
        with pytest.raises(KeyError, match=NOT_LIVE):
            store.base(lay_id)

    def test_a_generated_edge_layer_keeps_its_polygon_owner(self, read):
        """``poly_id`` counts the owner's rows, so the edges pin it."""
        source, store = read
        owner = _owner(source)
        lay_id = owner.lay_id
        cols = [_column([0, 10], np.asarray(source.x).dtype)
                for _ in range(4)]
        edges = Layer.from_edge_array(
            owner, EdgeArray(_column([0, 1]), *cols))
        assert edges.edge_owner_id == lay_id
        del owner
        gc.collect()
        assert store.base(lay_id).size == 2
        del edges
        gc.collect()
        with pytest.raises(KeyError, match=NOT_LIVE):
            store.base(lay_id)

    def test_rewriting_an_id_moves_the_claim(self, read):
        """A field written over releases what it held, and only that."""
        source, store = read
        first, second = _owner(source), _owner(source)
        ref = _reference(first, [0])
        assert store.claims(first.lay_id) == 2
        ref._ref_base_id = second.lay_id
        assert store.claims(first.lay_id) == 1
        assert store.claims(second.lay_id) == 2
        ref._ref_base_id = second.lay_id
        assert store.claims(second.lay_id) == 2

    def test_a_slot_copy_is_a_second_claim(self, read):
        """THE DOUBLE RELEASE: two layers sharing an id release it twice.

        The C++ route copies a layer's slots onto another when it
        materialises or adopts one; a copy that did not claim would let
        the first of the two deaths drop rows the other still reads.
        """
        from davinci.cpproute import _copy_slots

        source, store = read
        owner = _owner(source)
        lay_id = owner.lay_id
        twin = Layer("polygon", owner.layer, owner.datatype,
                     layout=owner.layout)
        _copy_slots(owner, twin)
        assert store.claims(lay_id) == 2
        del owner
        gc.collect()
        assert store.base(lay_id).size == 2
        del twin
        gc.collect()
        with pytest.raises(KeyError, match=NOT_LIVE):
            store.base(lay_id)

    def test_a_read_record_stays_when_nothing_names_it(self, read):
        """A read's record views the layout's buffers: never dropped here."""
        source, store = read
        lay_id = source.lay_id
        # AS IF EVERY LAYER NAMING IT HAD DIED.
        for _ in range(store.claims(lay_id)):
            store.release(lay_id)
        assert store.claims(lay_id) == 0
        assert store.is_read(lay_id)
        assert store.base(lay_id).size == source.size


@pytest.mark.usefixtures("layouts")
class TestForgetReleasesAGeneratedOwner:
    """``forget()`` on an owner gives back what nobody else reads."""

    def test_an_unreferenced_owner_is_released(self, read):
        source, store = read
        owner = _owner(source)
        lay_id = owner.lay_id
        assert owner.forget() is True
        assert owner.valid is False
        with pytest.raises(KeyError, match=NOT_LIVE):
            store.base(lay_id)

    def test_a_referenced_owner_leaves_its_record_to_the_reference(
            self, read):
        """The owner goes now; its rows go with the last reference."""
        source, store = read
        owner = _owner(source)
        lay_id = owner.lay_id
        ref = _reference(owner, [0, 1])
        before = [ref.vertices_of(i).tolist() for i in range(2)]
        assert owner.forget() is True
        assert owner.valid is False
        assert [ref.vertices_of(i).tolist() for i in range(2)] == before
        assert ref.forget() is False
        with pytest.raises(KeyError, match=NOT_LIVE):
            store.base(lay_id)

    def test_a_read_stays_usable(self, read):
        source, _store = read
        n = source.size
        assert source.forget() is None
        assert source.valid is True and source.size == n

    def test_forgetting_twice_refuses(self, read):
        source, _store = read
        owner = _owner(source)
        owner.forget()
        with pytest.raises(RuntimeError, match="has been forgotten"):
            owner.forget()

    def test_a_forgotten_edge_layer_releases_its_polygon_owner(self, read):
        """The edges' claim on the owner ``poly_id`` counts goes now too."""
        source, store = read
        owner = _owner(source)
        lay_id = owner.lay_id
        cols = [_column([0, 10], np.asarray(source.x).dtype)
                for _ in range(4)]
        edges = Layer.from_edge_array(
            owner, EdgeArray(_column([0, 1]), *cols))
        del owner
        gc.collect()
        assert edges.forget() is True
        assert store.claims(lay_id) == 0
        with pytest.raises(KeyError, match=NOT_LIVE):
            store.base(lay_id)


def _rows_of(layer):
    """A polygon layer's rows as ring tuples, in row order.

    Parameters
    ----------
    layer : Layer
        Any polygon layer or reference.

    Returns
    -------
    list of tuple
        Row ``i``'s vertices as ``((x, y), ...)``.
    """
    return [tuple(map(tuple, layer.vertices_of(i).tolist()))
            for i in range(layer.size)]


#: The relations whose answer between two selections of ONE owner is
#: asked before and after the view is forgotten.
RELATIONS = ("overlapping", "covering", "outside", "inside", "interacting")


def _relation_sizes(first, second):
    """How many rows each relation keeps between two selections.

    Parameters
    ----------
    first, second : Layer
        Two selections.

    Returns
    -------
    dict
        Relation name -> row count.
    """
    return {rel: int(getattr(first, rel)(second).size) for rel in RELATIONS}


@pytest.mark.usefixtures("layouts")
class TestAKeptViewStaysWithItsLayer:
    """``forget()`` on a view a layer keeps leaves it: selections name it.

    A selection of a layer that is not merged names rows of the layer's
    merged view (or of its flat view, for a hierarchical layer read
    flat). Released and rebuilt, the view would be the same polygons
    under another registry id: a selection from before and one from
    after would name different stored rows, and the row identity that
    relations between RAW operands exclude by would no longer hold.
    """

    def test_a_merged_view_stays(self, opened):
        layer = opened("hier").read_layer(9, 0)
        view = layer.merged()
        assert view.forget() is None
        assert view.valid is True
        assert layer.merged() is view


@pytest.mark.usefixtures("layouts")
class TestTheCountUnderThreads:
    """Claims and releases from many threads keep the count exact.

    A tiny switch interval makes the interpreter change threads between
    almost any two bytecodes, so an unlocked read-modify-write of the
    count loses updates within a few thousand iterations.
    """

    THREADS = 8
    ROUNDS = 5000

    def _run(self, work):
        """Run ``work(i)`` on every thread at a tiny switch interval.

        Parameters
        ----------
        work : callable
            One thread's body, given the thread's index.

        Returns
        -------
        list of str
            What the threads raised.
        """
        raised = []

        def body(i):
            try:
                work(i)
            except Exception as exc:  # noqa: BLE001 -- reported below
                raised.append(repr(exc))

        before = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        threads = [threading.Thread(target=body, args=(i,))
                   for i in range(self.THREADS)]
        try:
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        finally:
            sys.setswitchinterval(before)
        return raised

    def test_references_made_and_dropped(self, read):
        """Measured before: the count ended at 4 to 32 where 1 is right.

        Every fourth reference sits in a reference cycle, so the
        collector finalises it on whichever thread it runs, in the middle
        of other threads' updates.
        """
        source, store = read
        owner = _owner(source)
        lay_id = owner.lay_id

        class Cycle:
            """A holder in a reference cycle, freed only by the collector."""

        def work(_i):
            for turn in range(self.ROUNDS):
                ref = _reference(owner, [0])
                if turn % 4 == 0:
                    holder = Cycle()
                    holder.me, holder.ref = holder, ref
                    del holder
                del ref

        assert self._run(work) == []
        gc.collect()
        assert store.claims(lay_id) == 1

    def test_claims_alone_never_drop_a_live_record(self, read):
        """Measured before: lost claims left the count below the live
        layers, and the record went under the one reference left."""
        source, store = read
        # IN A LIST, so the threads' closure does not keep it alive.
        owners = [_owner(source)]
        lay_id = owners[0].lay_id
        want = [_reference(owners[0], [0, 1]).vertices_of(i).tolist()
                for i in range(2)]
        kept = [[] for _ in range(self.THREADS)]

        def work(i):
            for _ in range(self.ROUNDS):
                kept[i].append(_reference(owners[0], [0, 1]))

        assert self._run(work) == []
        assert store.claims(lay_id) == 1 + self.THREADS * self.ROUNDS
        last = kept[0][0]
        owners.clear()
        for bucket in kept:
            bucket.clear()
        gc.collect()
        assert store.claims(lay_id) == 1
        assert [last.vertices_of(i).tolist() for i in range(2)] == want

    def test_a_holder_applies_only_what_waits_for_it(self, read,
                                                     monkeypatch):
        """Measured before: one thread applied every change the others
        queued while it held the lock (177,950 in one hold under 32
        threads), so the backlog grew without bound.

        No reference here sits in a cycle, so no finaliser runs inside an
        apply, and each other thread can have queued only the one change
        it is waiting to apply.
        """
        from davinci.store import LayerStore

        source, store = read
        owners = [_owner(source)]
        backlog = [0]
        apply_count = LayerStore._apply_count

        def apply_and_measure(self, lay_id, step):
            backlog[0] = max(backlog[0], len(self._changes))
            apply_count(self, lay_id, step)

        def work(_i):
            for _ in range(self.ROUNDS):
                ref = _reference(owners[0], [0])
                del ref

        monkeypatch.setattr(LayerStore, "_apply_count", apply_and_measure)
        assert self._run(work) == []
        monkeypatch.undo()
        assert store.claims(owners[0].lay_id) == 1
        assert backlog[0] < self.THREADS


@pytest.mark.usefixtures("layouts")
class TestACopiedLayerClaims:
    """``copy.copy`` of a layer is a second claim, not a second release."""

    def test_a_copy_claims_its_ids(self, read):
        source, store = read
        owner = _owner(source)
        lay_id = owner.lay_id
        twin = copy.copy(owner)
        assert store.claims(lay_id) == 2
        del twin
        gc.collect()
        assert store.claims(lay_id) == 1
        assert store.base(lay_id).size == 2

    def test_the_original_answers_after_its_copy_died(self, opened):
        """Measured before: the original raised ``KeyError`` here.

        On the flat fixture, where a selection of a boolean's answer is a
        reference into the answer's own record.
        """
        layout = opened("flat")
        a, b = layout.read_layer(1, 0), layout.read_layer(2, 5)
        joined = a | b
        want = _rows_of(joined.interacting(b))
        twin = copy.copy(joined)
        assert _rows_of(twin.interacting(b)) == want
        del twin
        gc.collect()
        assert _rows_of(joined.interacting(b)) == want


@pytest.fixture()
def cpp():
    """The C++ route on a CPU run for one test, the session's afterwards.

    Yields
    ------
    None
        Nothing.
    """
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


@pytest.mark.host
@pytest.mark.usefixtures("layouts", "cpp")
class TestForgetOnTheCppRoute:
    """A routed read stays whole; a routed answer nobody names goes."""

    def test_a_read_keeps_its_merged_view_and_its_id(self, layouts, opened):
        """``forget()`` on an adopted read keeps its flat region and its
        merged-view owner, under the same registry id, so a selection
        taken before and one taken after name the same rows and pair as
        two selections taken with no forget (measured when the read gave
        its view back and rebuilt it under a new id: ``overlapping`` and
        ``covering`` kept 1 row and ``outside`` lost 1)."""
        from davinci.cpproute import _set_slot
        from davinci.layout import Layout

        fresh = Layout(layouts["hier"])
        fa, fb = fresh.read_layer(9, 0), fresh.read_layer(10, 0)
        want = _relation_sizes(fa.not_interacting(fb), fa.not_interacting(fb))
        layout = opened("hier")
        a, b = layout.read_layer(9, 0), layout.read_layer(10, 0)
        before = a.not_interacting(b)
        region, view = a._cpp_region(), _set_slot(a, "_mview")
        view_id = _set_slot(view, "_lay_id")
        assert view is not None and view_id is not None
        assert a.forget() is None
        assert a.valid is True and a._cpp_region() is region
        assert _set_slot(a, "_mview") is view
        assert _set_slot(view, "_lay_id") == view_id
        after = a.not_interacting(b)
        assert before._row_identity()[0] == after._row_identity()[0]
        assert _relation_sizes(before, after) == want

    def test_a_hollow_answer_is_released(self, opened):
        """A C++ answer nobody references goes, handle and all."""
        a = opened("hier").read_layer(10, 0)
        b = opened("hier").read_layer(9, 0)
        got = a | b
        assert got._cpp_hollow()
        assert got.forget() is True
        assert got.valid is False and got._handle is None
