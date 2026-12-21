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
"""Differential tests for the lazy polygon facts against a model of the base bodies."""

import copy
import gc
import threading
import weakref
from functools import partial

import numpy as np
import pytest

from davinci import _kernel
from davinci.arrays import PolygonArray
from davinci.layer import Layer, _gather_polygons, _polygon_facts

pytestmark = pytest.mark.host

ONE_D = "expected a one-dimensional numeric column"


def model_column(value):
    """Admit a column as the base native_column did: a private one-dimensional copy."""
    if value is None:
        return None
    array = np.asarray(value)
    if array.ndim != 1 or array.dtype.name not in {
            "bool", "uint8", "int32", "uint32", "int64", "uint64", "float64", "int8", "int16", "uint16"}:
        raise TypeError(ONE_D)
    return array.copy()


class Model:
    """The base PolygonArray bodies: columns, a deferred thunk, settle once."""

    __slots__ = ("cell_trans_id", "vertex_count", "_ortho", "_ring", "_facts")

    def __init__(self, cell_trans_id, vertex_count, ortho=None, ring=None):
        self.cell_trans_id = model_column(cell_trans_id)
        self.vertex_count = model_column(vertex_count)
        self._ortho = model_column(ortho)
        self._ring = model_column(ring)
        self._facts = None

    def defer_facts(self, compute):
        self._facts = compute

    def _settle(self):
        compute = self._facts
        if compute is None:
            return
        self._facts = None
        ortho, ring = compute()
        if self._ortho is None:
            self._ortho = model_column(ortho)
        if self._ring is None:
            self._ring = model_column(ring)

    @property
    def ortho(self):
        self._settle()
        return self._ortho

    @ortho.setter
    def ortho(self, value):
        self._ortho = model_column(value)

    @property
    def ring(self):
        self._settle()
        return self._ring

    @ring.setter
    def ring(self, value):
        self._ring = model_column(value)

    @property
    def size(self):
        return int(self.vertex_count.shape[0])

    def __repr__(self):
        derived = "pending" if self._facts is not None else "yes" if self._ortho is not None else "no"
        rings = "-" if self._ring is None else str(int(self._ring.sum()))
        return f"<PolygonArray polygons={self.size} derived={derived} with_holes={rings}>"


FACTORIES = [pytest.param(Model, id="model"), pytest.param(PolygonArray, id="native")]


def shot(value):
    """A column as a comparable pair: dtype and values."""
    return None if value is None else (value.dtype.str, value.tolist())


def outcome(call):
    """The value of a call, or the class and text of its exception."""
    try:
        value = call()
    except Exception as error:
        return ("raised", type(error).__name__, str(error))
    return ("value", shot(value) if isinstance(value, np.ndarray) else value)


def rings(counts, holes=(), seed=1, dtype=np.int32):
    """Distinct-vertex rings with the given vertex counts; those in `holes` repeat a vertex.

    Returns
    -------
    tuple
        ``(x, y, sizes, ortho, ring)``: the ragged columns and the expected flags.
    """
    rng = np.random.default_rng(seed)
    xs, ys, sizes, ortho, ring = [], [], [], [], []
    for index, count in enumerate(counts):
        grid = rng.choice(400, size=count, replace=False)
        px, py = (grid % 20).tolist(), (grid // 20).tolist()
        if count == 4 and index % 2 == 0:
            px, py = [0, 0, 5, 5], [0, 3, 3, 0]
        if index in holes:
            px.append(px[1])
            py.append(py[1])
        dx = np.roll(px, -1) - np.array(px)
        dy = np.roll(py, -1) - np.array(py)
        ortho.append(bool(np.all((dx == 0) | (dy == 0))))
        ring.append(len(set(zip(px, py))) < len(px))
        xs += px
        ys += py
        sizes.append(len(px))
    return (np.array(xs, dtype=dtype), np.array(ys, dtype=dtype), np.array(sizes, dtype=np.int64),
            np.array(ortho, dtype=bool), np.array(ring, dtype=bool))


class Thunk:
    """A counted facts producer."""

    def __init__(self, result=None, error=None, inside=None):
        self.calls = 0
        self.result = result
        self.error = error
        self.inside = inside

    def __call__(self):
        self.calls += 1
        if self.inside is not None:
            self.inside()
        if self.error is not None:
            raise self.error
        return self.result


def table(factory, count=3, ortho=None, ring=None):
    return factory(np.arange(count, dtype=np.uint32), np.full(count, 4, dtype=np.uint32), ortho, ring)


def state(box, thunk):
    return (thunk.calls, box._facts is None, repr(box), shot(box._ortho), shot(box._ring))


def drive(box, thunk, first):
    """One reading script over a table with a pending producer; returns its trace."""
    box.defer_facts(thunk)
    trace = [repr(box), thunk.calls]
    if first == "ortho":
        trace.append(shot(box.ortho))
    elif first == "ring":
        trace.append(shot(box.ring))
    elif first == "both":
        trace += [shot(box.ortho), shot(box.ring)]
    elif first == "repr":
        trace.append(repr(box))
    trace += [thunk.calls, repr(box)]
    if first in ("ortho", "ring", "both"):
        trace += [shot(box.ortho), shot(box.ring), thunk.calls]
    return trace


@pytest.mark.parametrize("count", [0, 1, 2, 17])
@pytest.mark.parametrize("vertices", [3, 4, 5, 8])
@pytest.mark.parametrize("first", ["ortho", "ring", "both", "repr", "none"])
def test_sweep_read_count_and_values(count, vertices, first):
    x, y, sizes, ortho, ring = rings([vertices] * count, holes={1} if vertices > 3 else (), seed=count)
    facts = _kernel.facade_polygon_facts(x, y, sizes)
    thunk = Thunk(facts)
    box = table(PolygonArray, count)
    trace = drive(box, thunk, first)
    assert trace == drive(table(Model, count), Thunk(facts), first)
    assert thunk.calls == (0 if first in ("none", "repr") else 1)
    if first in ("ortho", "ring", "both"):
        np.testing.assert_array_equal(box.ortho, ortho)
        np.testing.assert_array_equal(box.ring, ring)
        assert box.ortho.dtype == box.ring.dtype == np.dtype(bool)


@pytest.mark.parametrize("factory", FACTORIES)
@pytest.mark.parametrize("read", ["ortho", "ring"])
def test_first_read_error_and_second_read(factory, read):
    thunk = Thunk(error=ValueError("no facts here"))
    box = table(factory)
    box.defer_facts(thunk)
    first = outcome(lambda: getattr(box, read))
    after_first = state(box, thunk)
    second = outcome(lambda: getattr(box, read))
    other = outcome(lambda: getattr(box, "ring" if read == "ortho" else "ortho"))
    result = (first, after_first, second, other, state(box, thunk))
    assert result[0] == ("raised", "ValueError", "no facts here")
    assert result[1] == (1, True, "<PolygonArray polygons=3 derived=no with_holes=->", None, None)
    assert result[2] == ("value", None) and result[3] == ("value", None) and thunk.calls == 1
    model = table(Model)
    model_thunk = Thunk(error=ValueError("no facts here"))
    model.defer_facts(model_thunk)
    assert result == (outcome(lambda: getattr(model, read)), state(model, model_thunk),
                      outcome(lambda: getattr(model, read)),
                      outcome(lambda: getattr(model, "ring" if read == "ortho" else "ortho")),
                      state(model, model_thunk))


BAD_RESULTS = {
    "none": None,
    "int": 7,
    "single": (np.zeros(3, bool),),
    "triple": (np.zeros(3, bool), np.zeros(3, bool), np.zeros(3, bool)),
    "bad_ortho": (np.zeros((3, 1), bool), np.ones(3, bool)),
    "bad_ring": (np.ones(3, bool), np.zeros((3, 2), bool)),
    "text": ("ab", "cd"),
    "good_lists": ([True, False, True], [False, True, False]),
    "ints": (np.array([1, 0, 1], np.int8), np.array([0, 0, 1], np.int32)),
}


@pytest.mark.parametrize("name", sorted(BAD_RESULTS))
@pytest.mark.parametrize("override", [None, "ortho", "ring"])
def test_producer_results_and_refusals_keep_text_and_order(name, override):
    traces = []
    for factory in (Model, PolygonArray):
        box = table(factory, 3, ortho=np.ones(3, bool) if override == "ortho" else None,
                    ring=np.ones(3, bool) if override == "ring" else None)
        thunk = Thunk(BAD_RESULTS[name])
        box.defer_facts(thunk)
        traces.append((outcome(lambda: box.ortho), state(box, thunk), outcome(lambda: box.ring),
                       state(box, thunk)))
    assert traces[0] == traces[1]


@pytest.mark.parametrize("factory", FACTORIES)
def test_independent_overrides_survive_the_pass(factory):
    keep = np.array([True, True, False])
    for slot in ("ortho", "ring"):
        box = table(factory, 3)
        thunk = Thunk((np.zeros(3, bool), np.ones(3, bool)))
        box.defer_facts(thunk)
        setattr(box, slot, keep)
        assert thunk.calls == 0 and repr(box).split()[2] == "derived=pending"
        assert shot(box.ortho) == (("|b1", keep.tolist()) if slot == "ortho" else ("|b1", [False] * 3))
        assert shot(box.ring) == (("|b1", keep.tolist()) if slot == "ring" else ("|b1", [True] * 3))
        assert thunk.calls == 1
    box = table(factory, 3, ring=keep)
    box.defer_facts(Thunk((np.zeros(3, bool), np.zeros(3, bool))))
    box.ring = None
    assert box.ortho.tolist() == [False] * 3 and box.ring.tolist() == [False] * 3


@pytest.mark.parametrize("factory", FACTORIES)
def test_set_none_and_rearm(factory):
    box = table(factory, 2)
    first = Thunk((np.array([True, False]), np.array([False, False])))
    box.defer_facts(first)
    assert box.ortho.tolist() == [True, False]
    again = Thunk((np.array([False, False]), np.array([True, True])))
    box.defer_facts(again)
    assert "pending" in repr(box)
    assert box.ring.tolist() == [False, False] and again.calls == 1 and box.ortho.tolist() == [True, False]
    box.ortho = None
    assert box.ortho is None and repr(box).split()[2] == "derived=no"


@pytest.mark.parametrize("factory", FACTORIES)
def test_thunk_is_consumed_before_it_runs(factory):
    box = table(factory, 2)
    seen = []

    def inside():
        seen.append((box._facts is None, shot(box.ortho), shot(box.ring), repr(box)))

    thunk = Thunk((np.array([True, True]), np.array([False, True])), inside=inside)
    box.defer_facts(thunk)
    assert box.ortho.tolist() == [True, True] and thunk.calls == 1
    assert seen == [(True, None, None, "<PolygonArray polygons=2 derived=no with_holes=->")]
    # A thunk that arms another thunk: the re-entrant read runs the new one.
    box = table(factory, 2)
    inner = Thunk((np.array([False, False]), np.array([True, True])))
    outer = Thunk((np.array([True, True]), np.array([False, True])),
                  inside=lambda: (box.defer_facts(inner), seen.append(shot(box.ring))))
    box.defer_facts(outer)
    assert box.ortho.tolist() == [False, False]
    assert (outer.calls, inner.calls) == (1, 1) and box.ring.tolist() == [True, True]
    assert seen[-1] == ("|b1", [True, True])


def test_the_model_agrees_on_reentrancy():
    results = []
    for factory in (Model, PolygonArray):
        box = table(factory, 2)
        inner = Thunk((np.array([False, False]), np.array([True, True])))
        outer = Thunk((np.array([True, True]), np.array([False, True])),
                      inside=lambda: box.defer_facts(inner) or box.ring)
        box.defer_facts(outer)
        results.append((shot(box.ortho), shot(box.ring), outer.calls, inner.calls, repr(box)))
    assert results[0] == results[1]


class Registry:
    """The registry surface a layer needs, as the layer tests use it."""

    def __init__(self, dbu=1000):
        from davinci.store import LayerStore

        self.store = LayerStore()
        self.dbu = dbu


def layer_over(counts, holes=(), layout=None, seed=3):
    x, y, sizes, ortho, ring = rings(counts, holes, seed)
    cols = PolygonArray(np.zeros(len(counts), dtype=np.uint32), sizes.astype(np.uint32))
    layer = Layer.from_vertices(7, 0, x, y, sizes.astype(np.uint32), polygon_array=cols, layout=layout)
    return layer, ortho, ring


@pytest.mark.parametrize("read", ["ortho", "ring"])
def test_a_collected_or_forgotten_source_refuses_once(read):
    text = "polygon facts asked of a layer that is gone or was forgotten -- read them from a live layer"
    layer, _, _ = layer_over([4, 5], layout=Registry())
    columns = layer.polygon_array
    del layer
    gc.collect()
    with pytest.raises(RuntimeError) as first:
        getattr(columns, read)
    assert str(first.value) == text
    assert getattr(columns, read) is None and columns.ortho is None and columns.ring is None
    assert repr(columns) == "<PolygonArray polygons=2 derived=no with_holes=->"
    layer, _, _ = layer_over([4, 5], layout=Registry())
    columns = layer.polygon_array
    layer._invalidate()
    with pytest.raises(RuntimeError) as second:
        getattr(columns, read)
    assert str(second.value) == text
    # An owning layer hands its own columns over: readable after it is gone.
    layer, ortho, ring = layer_over([4, 5, 6], holes={1})
    columns = layer.polygon_array
    del layer
    gc.collect()
    np.testing.assert_array_equal(columns.ortho, ortho)
    np.testing.assert_array_equal(columns.ring, ring)


def test_a_dead_weakref_producer_matches_the_model():
    class Gone:
        pass

    gone = Gone()
    dead = weakref.ref(gone)
    del gone
    results = []
    for factory in (Model, PolygonArray):
        box = table(factory, 2)
        box.defer_facts(partial(_polygon_facts, dead))
        results.append((outcome(lambda: box.ortho), outcome(lambda: box.ring), repr(box)))
    assert results[0] == results[1] and results[0][0][0] == "raised"


@pytest.mark.parametrize("counts", [[], [4], [3, 4, 5, 8, 6, 4, 5]])
def test_a_reference_of_a_reference(counts):
    x, y, sizes, ortho, ring = rings(counts, holes={1, 4} if len(counts) > 4 else (), seed=len(counts))
    source = PolygonArray(np.arange(len(counts), dtype=np.uint32), sizes.astype(np.uint32))
    thunk = Thunk(partial(_kernel.facade_polygon_facts, x, y, sizes)())
    source.defer_facts(thunk)
    rows = np.array([i for i in range(len(counts) - 1, -1, -2)], dtype=np.int64)
    first = _gather_polygons(source, rows)
    again = np.array([len(rows) - 1 - i for i in range(len(rows))], dtype=np.int64)
    second = _gather_polygons(first, again)
    assert thunk.calls == 0 and repr(second).split()[2] == "derived=pending"
    assert shot(second.cell_trans_id) == shot(source.cell_trans_id[rows][again])
    np.testing.assert_array_equal(second.ring, ring[rows][again])
    np.testing.assert_array_equal(second.ortho, ortho[rows][again])
    assert thunk.calls == 1
    np.testing.assert_array_equal(first.ortho, ortho[rows])
    np.testing.assert_array_equal(source.ring, ring)
    assert thunk.calls == 1
    settled = _gather_polygons(source, rows)
    assert settled._facts is None and shot(settled.ring) == shot(ring[rows])


def test_independent_ring_override_on_a_gathered_reference():
    x, y, sizes, ortho, ring = rings([4, 5, 6], holes={1})
    source = PolygonArray(np.zeros(3, dtype=np.uint32), sizes.astype(np.uint32))
    source.defer_facts(Thunk(_kernel.facade_polygon_facts(x, y, sizes)))
    chosen = _gather_polygons(source, np.array([2, 0], dtype=np.int64))
    chosen.ring = np.array([True, True])
    np.testing.assert_array_equal(chosen.ortho, ortho[[2, 0]])
    assert chosen.ring.tolist() == [True, True]
    assert source._facts is None and shot(source.ring) == shot(ring)


@pytest.mark.parametrize("factory", FACTORIES)
def test_holes_are_counted_and_the_repr_never_settles(factory):
    x, y, sizes, ortho, ring = rings([5, 6, 4, 7], holes={0, 3}, seed=9)
    box = table(factory, 4)
    thunk = Thunk(_kernel.facade_polygon_facts(x, y, sizes))
    box.defer_facts(thunk)
    for _ in range(3):
        assert repr(box) == "<PolygonArray polygons=4 derived=pending with_holes=->"
    assert thunk.calls == 0
    box.ring = np.array([True, False, True, False])
    assert repr(box) == "<PolygonArray polygons=4 derived=pending with_holes=2>"
    assert thunk.calls == 0
    assert box.ring.tolist() == [True, False, True, False] and thunk.calls == 1
    np.testing.assert_array_equal(box.ortho, ortho)
    assert repr(box) == "<PolygonArray polygons=4 derived=yes with_holes=2>"


@pytest.mark.parametrize("bad", [[0], "x", np.zeros((2, 2))])
def test_constructor_refusals_keep_first_error(bad):
    cases = [(bad, bad, bad, bad), (np.zeros(2, np.uint32), bad, None, bad),
             (np.zeros(2, np.uint32), np.zeros(2, np.uint32), bad, bad),
             (np.zeros(2, np.uint32), np.zeros(2, np.uint32), None, bad),
             (None, np.zeros(2, np.uint32), None, None)]
    for args in cases:
        assert outcome(lambda: repr(Model(*args))) == outcome(lambda: repr(PolygonArray(*args)))


@pytest.mark.parametrize("pending", [False, True])
def test_a_copy_has_its_own_deferral(pending):
    results = []
    for factory in (Model, PolygonArray):
        box = table(factory, 2, ring=np.array([True, False]))
        thunk = Thunk((np.array([True, True]), np.array([False, False])))
        if pending:
            box.defer_facts(thunk)
        clone = copy.copy(box)
        results.append((shot(clone.ortho), shot(clone.ring), thunk.calls, shot(box.ortho),
                        repr(box), repr(clone)))
    assert results[0] == results[1]


def test_the_first_reader_wins_and_others_do_not_wait():
    box = table(PolygonArray, 2)
    entered, release = threading.Event(), threading.Event()

    def inside():
        entered.set()
        assert release.wait(30)

    thunk = Thunk((np.array([True, False]), np.array([False, True])), inside=inside)
    box.defer_facts(thunk)
    got = {}
    runner = threading.Thread(target=lambda: got.setdefault("winner", shot(box.ortho)))
    runner.start()
    assert entered.wait(30)
    # While the winner is inside the producer: no second run, no waiting, no error.
    for _ in range(3):
        assert box.ortho is None and box.ring is None
    assert repr(box) == "<PolygonArray polygons=2 derived=no with_holes=->"
    release.set()
    runner.join(30)
    assert got == {"winner": ("|b1", [True, False])} and thunk.calls == 1
    assert box.ring.tolist() == [False, True]


def test_many_readers_run_the_producer_once():
    for _ in range(20):
        box = table(PolygonArray, 4)
        thunk = Thunk((np.ones(4, bool), np.zeros(4, bool)))
        box.defer_facts(thunk)
        start = threading.Barrier(6)
        seen = []

        def read():
            start.wait()
            seen.append(box.ortho)

        threads = [threading.Thread(target=read) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        assert thunk.calls == 1 and box.ortho.tolist() == [True] * 4
        assert all(item is None or item.tolist() == [True] * 4 for item in seen)


def test_a_producer_may_settle_other_tables_on_other_threads():
    done = {}

    def scenario():
        other = table(PolygonArray, 2)
        other_thunk = Thunk((np.array([True, True]), np.array([False, False])))
        other.defer_facts(other_thunk)
        side = []

        def inside():
            # Another table settles, from this thread and from a second one, mid-producer.
            side.append(shot(other.ortho))
            worker = threading.Thread(target=lambda: side.append(shot(table_two.ortho)))
            worker.start()
            worker.join(30)
            side.append(worker.is_alive())

        table_two = table(PolygonArray, 2)
        table_two.defer_facts(Thunk((np.array([False, True]), np.array([True, True]))))
        box = table(PolygonArray, 2)
        box.defer_facts(Thunk((np.array([True, False]), np.array([False, False])), inside=inside))
        done["value"] = shot(box.ortho)
        done["side"] = side

    runner = threading.Thread(target=scenario, daemon=True)
    runner.start()
    runner.join(60)
    assert not runner.is_alive()
    assert done["value"] == ("|b1", [True, False])
    assert done["side"] == [("|b1", [True, True]), ("|b1", [False, True]), False]


@pytest.mark.parametrize("failure", ["raising_producer", "refused_install"])
@pytest.mark.parametrize("factory", FACTORIES)
def test_a_failed_pass_leaves_the_table_ready_for_another_thread(factory, failure):
    box = table(factory, 3)
    if failure == "raising_producer":
        first = Thunk(error=ValueError("no facts here"))
        expected = ("raised", "ValueError", "no facts here")
    else:
        first = Thunk(BAD_RESULTS["bad_ring"])
        expected = ("raised", "TypeError", ONE_D)
    box.defer_facts(first)
    # The failing pass runs on this thread, which stays alive while the other reads.
    assert outcome(lambda: box.ring) == expected and first.calls == 1
    second = Thunk((np.array([True, False, True]), np.array([False, True, False])))
    box.defer_facts(second)
    assert "pending" in repr(box)
    got = {}
    reader = threading.Thread(target=lambda: got.setdefault("ring", outcome(lambda: box.ring)))
    reader.start()
    reader.join(30)
    assert not reader.is_alive()
    assert second.calls == 1 and got["ring"] == ("value", ("|b1", [False, True, False]))
    assert shot(box.ortho) == ("|b1", [True, False, True] if failure == "raising_producer"
                               else [True, True, True])
    assert second.calls == 1 and "pending" not in repr(box)


@pytest.mark.parametrize("factory", FACTORIES)
def test_a_producer_armed_while_another_runs_is_run_by_its_own_reader(factory):
    box = table(factory, 2)
    entered, release = threading.Event(), threading.Event()

    def inside():
        entered.set()
        assert release.wait(30)

    slow = Thunk((np.array([True, True]), np.array([False, False])), inside=inside)
    fast = Thunk((np.array([False, True]), np.array([True, False])))
    box.defer_facts(slow)
    got = {}
    runner = threading.Thread(target=lambda: got.setdefault("a", outcome(lambda: box.ortho)))
    runner.start()
    assert entered.wait(30)
    box.defer_facts(fast)
    got["b"] = outcome(lambda: box.ring)
    release.set()
    runner.join(30)
    assert not runner.is_alive()
    # The second producer ran in its own reader; the first one's result fills nothing.
    assert (slow.calls, fast.calls) == (1, 1)
    assert got["b"] == ("value", ("|b1", [True, False]))
    assert got["a"] == ("value", ("|b1", [False, True]))
    assert shot(box.ortho) == ("|b1", [False, True]) and shot(box.ring) == ("|b1", [True, False])
    assert repr(box) == "<PolygonArray polygons=2 derived=yes with_holes=1>"
