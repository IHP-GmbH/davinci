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
"""The net stack's extension relabelling and join positions against the preserved bodies of 67173255.

The oracles below are the 67173255 bodies of ``_rows_and_forks``, ``_relabelled``,
``_torn_sources``, ``_join_new_pairs`` and ``_carried_totals`` copied as they were
(their ``_kernel`` calls resolve to the kernels the base called).
"""
from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _kernel, cppnets
from davinci._port_p5_cmds import column, host

pytestmark = pytest.mark.host


def base_host(value):
    """67173255 ``cppnets._host``."""
    return host(value)


def base_rows_and_forks(dense, sources, counts, cbounds, per_copy=()):
    """67173255 ``_rows_and_forks``."""
    labels, torn = [], []
    for k, src in enumerate(sources):
        mine = dense[cbounds[k]:cbounds[k + 1]]
        if src is None:
            labels.append(mine)
            torn.append(_kernel.facade_sequence(counts[k], "bool"))
            continue
        row_net, split = _kernel.port_p5_rows_and_forks(
            mine, src, counts[k], k in per_copy)
        torn.append(split)
        labels.append(row_net if _kernel.port_p5_all_equal(split, 0) else mine)
    return labels, _kernel.port_p5_concat(torn, boolean=True)


def base_torn_sources(sources, torn, counts):
    """67173255 ``_torn_sources``."""
    out, at = {}, 0
    for k, (src, n) in enumerate(zip(sources, counts)):
        if src is not None and not _kernel.port_p5_all_equal(torn[at:at + n], 0):
            out[k] = src
        at += n
    return out


def base_relabelled(old_labels, old_copies, net_of_old, dense, cbounds, new, covers=()):
    """67173255 ``_relabelled``."""
    old_cb, old_sources = old_copies["cbounds"], old_copies["torn_sources"]
    old_bounds = base_host(old_copies["bounds"])
    old_counts = [int(b) - int(a) for a, b in zip(old_bounds[:-1], old_bounds[1:])]
    labels, torn, sources = [], [], {}
    for k, lab in enumerate(old_labels):
        if k not in old_sources:
            labels.append(_kernel.port_p5_gather(net_of_old, base_host(lab)))
            torn.append(_kernel.facade_sequence(old_counts[k], "bool"))
            continue
        got, split = base_rows_and_forks(
            dense[old_cb[k]:old_cb[k + 1]], [old_sources[k]],
            [old_counts[k]], [0, old_cb[k + 1] - old_cb[k]],
            (0,) if k in covers else ())
        labels += got
        torn.append(split)
        if not _kernel.port_p5_all_equal(split, 0):
            sources[k] = old_sources[k]
    n_prev = len(old_labels)
    new_labels, new_torn = base_rows_and_forks(
        dense[cbounds[n_prev]:], new[1], new[2],
        [c - cbounds[n_prev] for c in cbounds[n_prev:]],
        {k - n_prev for k in covers if k >= n_prev})
    sources.update({n_prev + j: s for j, s in
                    base_torn_sources(new[1], new_torn, new[2]).items()})
    return labels + new_labels, _kernel.port_p5_concat(torn + [new_torn], boolean=True), sources


def base_join_new_pairs(old_streams, new_streams, n_prev, added, threads):
    """67173255 ``_join_new_pairs`` (its join resolved through ``cppnets._net_components``)."""
    involved = sorted({k for pair in added for k in pair})
    if not involved:
        return np.zeros(0, dtype=np.int64), {}
    joined = [old_streams.stream_once(k) if k < n_prev
              else new_streams[k - n_prev] for k in involved]
    local = {k: i for i, k in enumerate(involved)}
    links = [(local[a], local[b]) for a, b in added]
    sub, _stats = cppnets._net_components(joined, links, threads)
    sub_at, at = {}, 0
    for k, stream in zip(involved, joined):
        sub_at[k] = at
        at += int(stream[2].shape[0])
    return sub, sub_at


def base_carried_totals(kept, net_of_old, n_nets, carry):
    """67173255 ``_carried_totals``."""
    rename = None
    out = {}
    for k in list(kept):
        area, total_perimeter, has_perimeter = kept.pop(k)
        if k not in carry:
            continue
        if rename is None:
            rename = host(net_of_old)
        out[k] = (column(_kernel.port_p5_carry_totals(area, rename, n_nets)),
                  None if total_perimeter is None else
                  column(_kernel.port_p5_carry_totals(total_perimeter, rename, n_nets)),
                  has_perimeter)
    return out


def outcome(call, *args):
    """The answer, or the class and text of the refusal."""
    try:
        return "ok", call(*args)
    except Exception as exc:  # noqa: BLE001
        return type(exc), str(exc)


def ints(value):
    """A column or its answer as a plain list."""
    return np.asarray(value).tolist()


class Spy:
    """Counts the calls of a kernel and the calls that declined (answered None)."""

    def __init__(self, monkeypatch, name):
        self.calls = 0
        self.declined = 0
        self.real = getattr(_kernel, name)
        monkeypatch.setattr(_kernel, name, self)

    def __call__(self, *args, **kwargs):
        self.calls += 1
        got = self.real(*args, **kwargs)
        self.declined += got is None
        return got


# ---------------------------------------------------------------- the stack fixture

class Stack:
    """The arguments of ``_relabelled`` for an extension of ``n_old`` layers by ``n_new``."""

    def __init__(self, rng, n_old, n_new, nets=5, rows=(0, 25), copies=(0, 50)):
        self.old_cb, counts, self.old_sources, self.old_labels = [0], [], {}, []
        self.new_sources, self.new_counts = [], []
        self.net_of_old = rng.integers(0, nets, nets + 2).astype(np.int64)
        layout = []
        for _ in range(n_old + n_new):
            r = int(rng.integers(*rows))
            c = int(rng.integers(*copies))
            source = rng.integers(0, r, c).astype(np.int64) if r and rng.random() < 0.85 else None
            layout.append((r, c, source))
        self.cbounds = [0]
        for _r, c, _source in layout:
            self.cbounds.append(self.cbounds[-1] + c)
        parts = []
        for r, c, source in layout:
            if source is None or rng.random() < 0.5:
                parts.append(rng.integers(0, nets, c).astype(np.int64))
            else:
                parts.append(rng.integers(0, nets, r).astype(np.int64)[source])  # whole: a copy takes its row's net
        self.dense = np.concatenate(parts) if parts else np.empty(0, np.int64)
        for k, (r, c, source) in enumerate(layout):
            if k >= n_old:
                self.new_sources.append(source)
                self.new_counts.append(r)
                continue
            counts.append(r)
            self.old_cb.append(self.cbounds[k + 1])
            if source is not None and rng.random() < 0.6:
                self.old_sources[k] = column(source) if rng.random() < 0.5 else source
                self.old_labels.append(rng.integers(0, nets, c).astype(np.int64))
            else:
                self.old_labels.append(rng.integers(0, nets + 2, r).astype(np.int64))
        self.bounds = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self.covers = {k for k in range(n_old + n_new) if rng.random() < 0.2}

    def args(self):
        copies = dict(cbounds=self.old_cb, bounds=self.bounds, torn_sources=dict(self.old_sources))
        return (list(self.old_labels), copies, self.net_of_old, self.dense, list(self.cbounds),
                ([None] * len(self.new_sources), list(self.new_sources), list(self.new_counts), []),
                set(self.covers))


def same_answer(got, want):
    """Labels, torn flags and torn sources alike (arrays, dtypes and the sources by identity)."""
    labels, torn, sources = got
    base_labels, base_torn, base_sources = want
    assert isinstance(labels, list) and len(labels) == len(base_labels)
    for mine, theirs in zip(labels, base_labels):
        assert isinstance(mine, np.ndarray) and mine.dtype == theirs.dtype
        assert mine.tolist() == theirs.tolist()
    assert isinstance(torn, np.ndarray) and torn.dtype == base_torn.dtype == np.bool_
    assert torn.shape == base_torn.shape and torn.tolist() == base_torn.tolist()
    assert list(sources) == list(base_sources)
    assert all(sources[k] is base_sources[k] for k in sources)


def same_values(got, want):
    """The same answer where the base answered with foreign column types."""
    assert [ints(a) for a in got[0]] == [ints(a) for a in want[0]]
    assert ints(got[1]) == ints(want[1])
    assert list(got[2]) == list(want[2]) and all(got[2][k] is want[2][k] for k in got[2])


# ---------------------------------------------------------------- relabelling

@pytest.mark.parametrize("seed", range(40))
def test_relabelled_matches_the_base(seed, monkeypatch):
    rng = np.random.default_rng(seed)
    stack = Stack(rng, int(rng.integers(0, 5)), int(rng.integers(0, 4)))
    native = Spy(monkeypatch, "port_netstack_relabel")
    gather = Spy(monkeypatch, "port_p5_gather")
    stacked = Spy(monkeypatch, "port_p5_stack_rows")
    got = cppnets._relabelled(*stack.args())
    assert native.calls == 1 and native.declined == 0
    assert gather.calls == 0 and stacked.calls == 0
    same_answer(got, base_relabelled(*stack.args()))


@pytest.mark.parametrize("n_old,n_new", [(0, 0), (0, 1), (1, 0), (3, 0), (0, 3)])
def test_relabelled_edge_stacks(n_old, n_new, monkeypatch):
    rng = np.random.default_rng(n_old * 10 + n_new)
    stack = Stack(rng, n_old, n_new, rows=(0, 4), copies=(0, 6))
    native = Spy(monkeypatch, "port_netstack_relabel")
    same_answer(cppnets._relabelled(*stack.args()), base_relabelled(*stack.args()))
    assert native.calls == 1 and native.declined == 0


def test_relabelled_large_stack_matches_the_base():
    rng = np.random.default_rng(11)
    stack = Stack(rng, 3, 2, nets=500, rows=(60_000, 90_000), copies=(150_000, 200_000))
    same_answer(cppnets._relabelled(*stack.args()), base_relabelled(*stack.args()))


def hand_stack():
    """Layer 0 whole; layer 1 torn before and whole now; layer 2 a new one; layer 3 a new one with no source."""
    dense = np.array([3, 3, 4, 4, 4, 4, 5, 5, 6, 7], dtype=np.int64)
    source = np.array([0, 1, 0, 1], dtype=np.int64)
    copies = dict(cbounds=[0, 2, 6], bounds=np.array([0, 2, 4]), torn_sources={1: source})
    new_source = np.array([0, 0, 1], dtype=np.int64)
    new = ([None, None], [new_source, None], [2, 1], [])
    return ([np.array([0, 1]), np.array([9, 9, 9, 9])], copies, np.array([10, 11], dtype=np.int64),
            dense, [0, 2, 6, 9, 10], new, {2}), new_source


def test_relabelled_hand_stack_answers_as_the_base_does():
    args, new_source = hand_stack()
    got = cppnets._relabelled(*args)
    same_answer(got, base_relabelled(*args))
    labels, torn, sources = got
    assert ints(labels[0]) == [10, 11] and ints(labels[1]) == [4, 4]      # renamed; whole again
    assert ints(labels[2]) == [5, 5, 6] and ints(labels[3]) == [7]        # the cover is per copy
    assert np.shares_memory(labels[2], args[3]) and np.shares_memory(labels[3], args[3])
    assert not np.shares_memory(labels[1], args[3])
    assert ints(torn) == [False, False, False, False, True, True, False]
    assert list(sources) == [2] and sources[2] is new_source
    plain = cppnets._relabelled(*(args[:-1] + (set(),)))
    assert list(plain[2]) == [] and ints(plain[1]) == [False] * 7


def stack_of(old, new, remap=np.array([5, 6], dtype=np.int64)):
    """``_relabelled`` arguments from ``old`` ``(labels, source, rows)`` and ``new`` ``(source, rows)`` layers."""
    cb, counts, torn_sources, labels = [0], [], {}, []
    for k, (label, source, rows) in enumerate(old):
        labels.append(label)
        counts.append(rows)
        cb.append(cb[-1] + 2)
        if source is not None:
            torn_sources[k] = source
    for source, rows in new:
        cb.append(cb[-1] + (len(source) if source is not None else rows))
    dense = (np.arange(cb[-1]) % 3 + 1).astype(np.int64)
    copies = dict(cbounds=cb[:len(old) + 1], torn_sources=torn_sources,
                  bounds=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64))
    return (labels, copies, remap, dense, cb, (None, [s for s, _ in new], [r for _, r in new], []), set())


GOOD, BAD, FLOATS = np.array([0, 1]), np.array([0, 2]), np.array([0.5, 1.5])
OK_SOURCE, SHORT_SOURCE, WILD_SOURCE = np.array([0, 1]), np.array([0, 1, 0]), np.array([0, 7])
COPY_LABELS = np.zeros(2, dtype=np.int64)

REFUSALS = {
    "gather_before_stack_mismatch": lambda: stack_of([(BAD, None, 2), (COPY_LABELS, SHORT_SOURCE, 2)], []),
    "clean_then_gather": lambda: stack_of([(GOOD, None, 2), (BAD, None, 2)], []),
    "gather_before_new_index": lambda: stack_of([(BAD, None, 2)], [(np.array([0, 5, 0]), 3)]),
    "stack_mismatch_before_gather": lambda: stack_of([(GOOD, SHORT_SOURCE, 2), (BAD, None, 2)], []),
    "stack_mismatch_before_new_index": lambda: stack_of([(COPY_LABELS, SHORT_SOURCE, 2)], [(np.array([0, 7]), 2)]),
    "old_index": lambda: stack_of([(COPY_LABELS, WILD_SOURCE, 2)], []),
    "float_labels_after_gather": lambda: stack_of([(BAD, None, 2), (FLOATS, None, 2)], []),
    "float_labels_after_clean": lambda: stack_of([(GOOD, None, 2), (FLOATS, None, 2)], []),
    "float_source_after_gather": lambda: stack_of([(BAD, None, 2)], [(np.array([0.5, 0.5, 0.5]), 3)]),
    "float_source_after_clean": lambda: stack_of([(GOOD, None, 2)], [(np.array([0.5, 0.5, 0.5]), 3)]),
    "remap_2d_at_the_first_renamed_layer": lambda: stack_of(
        [(GOOD, None, 2)], [], remap=np.zeros((2, 2), dtype=np.int64)),
    "remap_2d_after_a_torn_refusal": lambda: stack_of(
        [(GOOD, SHORT_SOURCE, 2), (GOOD, None, 2)], [], remap=np.zeros((2, 2), dtype=np.int64)),
    "empty_remap": lambda: stack_of([(GOOD, None, 2)], [], remap=np.empty(0, dtype=np.int64)),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_relabelled_refuses_in_the_base_order(case, monkeypatch):
    args = REFUSALS[case]()
    native = Spy(monkeypatch, "port_netstack_relabel")
    want = outcome(base_relabelled, *args)
    got = outcome(cppnets._relabelled, *args)
    assert want[0] != "ok", case
    assert got == want
    assert native.calls == 1 and native.declined == 0


def test_relabelled_fallback_keeps_each_layer_finished_before_the_next_is_read(monkeypatch):
    ids = np.array([1, 0], np.int64)

    class Later:
        def __array__(self, dtype=None, copy=None):
            ids[:] = [0, 1]
            return ids

    copies = dict(bounds=[0, 2, 4], cbounds=[0, 2, 4], torn_sources={})
    native = Spy(monkeypatch, "port_netstack_relabel")
    got, flags, sources = cppnets._relabelled(
        [ids, Later()], copies, np.array([4, 5], np.int64), np.empty(0, np.int64), [0, 2, 4], (None, [], []))
    assert native.calls == 1 and native.declined == 1
    assert ints(got[0]) == [5, 4] and ints(got[1]) == [4, 5]
    assert ints(flags) == [False] * 4 and sources == {}


@pytest.mark.parametrize("change", ["deque_labels", "list_dense", "sources_not_a_dict", "decreasing_bounds",
                                    "bound_past_dense", "bool_count", "float_cover", "list_label"])
def test_relabelled_declines_foreign_inputs_and_answers_them_as_the_base(change, monkeypatch):
    from collections import deque

    args, source = hand_stack()
    old_labels, copies, remap, dense, cbounds, new, covers = args
    if change == "deque_labels":
        old_labels = deque(old_labels)
    elif change == "list_dense":
        dense = dense.tolist()
    elif change == "sources_not_a_dict":
        copies = dict(copies, torn_sources=[(1, source)])
    elif change == "decreasing_bounds":
        copies = dict(copies, cbounds=[0, 6, 2])
    elif change == "bound_past_dense":
        cbounds = [0, 2, 6, 9, 99]
    elif change == "bool_count":
        new = (new[0], new[1], [True, 1], new[3])
    elif change == "float_cover":
        covers = {2.0}
    else:
        old_labels = [[0, 1], old_labels[1]]
    args = (old_labels, copies, remap, dense, cbounds, new, covers)
    native = Spy(monkeypatch, "port_netstack_relabel")
    want = outcome(base_relabelled, *args)
    got = outcome(cppnets._relabelled, *args)
    assert native.declined == 1 and got[0] == want[0]
    if want[0] == "ok":
        same_values(got[1], want[1])
    else:
        assert got == want


# ---------------------------------------------------------------- join positions

def streams_of(lengths, wrap=False):
    out = []
    for n in lengths:
        sizes = np.full(n, 4, dtype=np.int64)
        out.append((np.zeros(4 * n, np.int32), np.zeros(4 * n, np.int32), column(sizes) if wrap else sizes))
    return out


@pytest.mark.parametrize("lengths,added,n_prev", [
    ([3, 5, 2], [(0, 1)], 2),
    ([3, 5, 2], [(1, 2), (0, 2)], 2),
    ([0, 5, 0], [(0, 1), (1, 2)], 1),
    ([4, 1], [(1, 1)], 1),
    ([7], [(0, 0)], 0),
    ([2, 2, 2, 2], [(3, 1), (1, 3), (2, 2)], 2),
    ([1, 2], [], 1),
])
@pytest.mark.parametrize("wrap", [False, True])
def test_join_positions_match_the_base(lengths, added, n_prev, wrap, monkeypatch):
    all_streams = streams_of(lengths, wrap)
    old = SimpleNamespace(stream_once=lambda k: all_streams[k])
    new = all_streams[n_prev:]
    joins = []

    def components(joined, links, threads):
        joins.append((len(joined), list(links), threads))
        return np.arange(sum(int(s[2].shape[0]) for s in joined), dtype=np.int64), {}

    monkeypatch.setattr(cppnets, "_net_components", components)
    want = base_join_new_pairs(old, new, n_prev, added, 3)
    ends = Spy(monkeypatch, "port_p5_layer_ends")
    got = cppnets._join_new_pairs(old, new, n_prev, added, 3)
    assert ints(got[0]) == ints(want[0])
    assert list(got[1].items()) == list(want[1].items())
    assert ends.calls == (1 if added else 0) and ends.declined == 0
    if added:
        assert joins[0] == joins[1]


def test_join_positions_with_foreign_sizes_fail_as_the_base_does(monkeypatch):
    bad = [(np.zeros(4, np.int32), np.zeros(4, np.int32), [4]), streams_of([2])[0]]
    old = SimpleNamespace(stream_once=lambda k: bad[k])
    monkeypatch.setattr(cppnets, "_net_components", lambda joined, links, threads: (np.zeros(3, np.int64), {}))
    want = outcome(base_join_new_pairs, old, [], 2, [(0, 1)], 1)
    got = outcome(cppnets._join_new_pairs, old, [], 2, [(0, 1)], 1)
    assert want[0] is AttributeError and got == want


# ---------------------------------------------------------------- the carried-total refusals PY121 left untested

def test_carried_totals_refuse_a_net_column_that_cannot_be_admitted_as_the_base_did():
    for rename in (np.zeros((2, 2), dtype=np.int64), np.array([0.5, 1.5])):
        specs = {0: (np.array([1, 2]), None, False)}
        want = outcome(base_carried_totals, dict(specs), rename, 2, {0})
        got = outcome(cppnets._carried_totals, dict(specs), rename, 2, {0})
        assert want[0] != "ok" and got == want


@pytest.mark.parametrize("remap_size", [0, 2])
def test_carried_totals_with_an_area_of_none_answer_as_the_base_did(remap_size):
    remap = np.zeros(remap_size, dtype=np.int64)
    for specs in ({0: (None, None, False)}, {0: (np.array([1, 2]), None, False), 1: (None, np.array([3, 4]), True)}):
        want = outcome(base_carried_totals, dict(specs), remap, 1, set(specs))
        got = outcome(cppnets._carried_totals, dict(specs), remap, 1, set(specs))
        if want[0] == "ok":
            assert got[0] == "ok"
            assert {k: (ints(a), p if p is None else ints(p), h) for k, (a, p, h) in got[1].items()} == {
                k: (ints(a), p if p is None else ints(p), h) for k, (a, p, h) in want[1].items()}
        else:
            assert got == want
