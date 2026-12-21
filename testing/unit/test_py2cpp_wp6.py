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
"""Exact stack admission, component labels and weighted counts on the CPU route."""

from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _cppgpu, _kernel, cppnets
from davinci.connectivity import Connectivity


LIMIT = 1 << 60
MAX = (1 << 63) - 1


def same_array(actual, expected):
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


def same_call(actual, reference):
    try:
        want = reference()
    except (ValueError, IndexError, OverflowError, TypeError) as error:
        with pytest.raises(type(error)) as got:
            actual()
        assert type(got.value) is type(error)
        assert str(got.value) == str(error)
    else:
        assert actual() == want


def weighted(owners, cells, mult):
    owners, cells, mult = (np.ascontiguousarray(c, dtype=np.int64) for c in (owners, cells, mult))
    total = 0
    for variant in owners:
        if not 0 <= variant < len(cells):
            raise ValueError("count: owner is no variant")
        cell = cells[variant]
        if not 0 <= cell < len(mult):
            raise ValueError("count: variant is no cell")
        m = int(mult[cell])
        if m < 0 or total + m > MAX:
            raise OverflowError("count exceeds int64")
        total += m
    return total


@pytest.mark.parametrize("owners,cells,mult", [
    ([], [-5], [-1]), ([1, 1, 0], [2, 0], [3, -4, 8]),
    ([0, 0], [0], [0]), ([0, 1], [1, 0], [0, MAX]),
    ([0, 0, 2], [0], [MAX]), ([1, 0], [0], [-1]),
    ([0, -1], [-1], []), ([0, 4], [1], [4]),
    ([0, -1], [0], [-1]), (np.arange(8, dtype=">i4")[::-2], [0] * 8, [7]),
])
def test_weighted_count_first_failure(owners, cells, mult):
    same_call(lambda: _kernel.port_p3_weighted_count(owners, cells, mult),
              lambda: weighted(owners, cells, mult))


@pytest.mark.parametrize("n", [100, 1000])
def test_unaligned_weighted_count(n):
    owners = np.ndarray((n,), np.int64, buffer=bytearray(8 * n + 1), offset=1)
    owners[:] = np.arange(n) % 3
    cells, mult = [2, 1, 2], [99, 3, 7]
    assert _kernel.port_p3_weighted_count(owners, cells, mult) == weighted(owners, cells, mult)


@pytest.mark.parametrize("boolean", [True, False])
@pytest.mark.parametrize("empty", [True, False])
def test_concat_columns(boolean, empty):
    words = np.arange(5, dtype=np.int32)
    unaligned = np.ndarray(3, np.int64, buffer=bytearray(25), offset=1)
    unaligned[:] = [0, -256, MAX]
    columns = [None, [], np.array([], dtype=float)]
    if not empty:
        columns += [words, unaligned, np.array([False, True]), np.array([255], np.uint8),
                    np.array([2**64 - 1], np.uint64), words[::-2]]

    def inputs():
        yield from columns
        words[0] = -9  # In-place columns are sampled after the iterator finishes.

    got = _kernel.port_p5_concat(inputs(), boolean)
    values = [np.asarray(c).astype(np.int64) for c in columns if c is not None]
    # The strided final column was admitted before words[0] changed.
    if not empty:
        values[-1][-1] = 0
    want = np.concatenate(values).astype(bool if boolean else np.int64)
    same_array(got, want)
    assert got.flags.writeable and got.flags.owndata == empty
    if not empty:
        got[0] = 0
        assert words[0] == -9


def rectangles(lefts, dtype):
    x = np.asarray([[v, v + 2, v + 2, v] for v in lefts], dtype).ravel()
    y = np.tile(np.array([0, 0, 3, 3], dtype), len(lefts))
    return x, y, np.full(len(lefts), 4, np.int64)


@pytest.mark.parametrize("name", ["component_totals", "component_merged_totals"])
@pytest.mark.parametrize("width", [np.int32, np.int64])
@pytest.mark.parametrize("take", [None, [0, 1, 1], [0, 0, 0]])
def test_totals_of_disjoint_rectangles(name, width, take):
    rings = rectangles([0, 7, 12], width)
    comp = np.array([1, 4, 0, 4, 1], dtype=">i2")[::2]
    got = getattr(_kernel, name)(*rings, comp, 3, True, take=take, threads=1)
    counts = np.bincount(comp if take is None else comp[np.asarray(take, bool)], minlength=3)
    same_array(got[0], (counts * 6).astype(np.int64))
    same_array(got[1], (counts * 10).astype(np.int64))


@pytest.mark.parametrize("name", ["component_totals", "component_merged_totals"])
@pytest.mark.parametrize("comp,n,take", [
    ([], -1, []), ([-1], -1, []), ([1], 1, []), ([-1], 2, []),
    (np.array([2**64 - 1], np.uint64), 3, []), ([0], 0, [1]), ([0], 1, []),
])
def test_component_error_precedence(name, comp, n, take):
    def baseline():
        ids = np.ascontiguousarray(comp, dtype=np.int64)
        if len(ids) != 1:
            raise ValueError(f"{name}: {len(ids)} components for 1 rings")
        if n < 0:
            raise ValueError(f"{name}: a negative component count")
        if ids.size and (int(ids.min()) < 0 or int(ids.max()) >= n):
            raise ValueError(f"{name}: a component out of range")
        raise ValueError(f"{name}: {len(take)} take flags for 1 rings")

    same_call(lambda: getattr(_kernel, name)(*rectangles([0], np.int64), comp, n,
                                             False, take=take, threads=1), baseline)


@pytest.mark.parametrize("name", ["component_totals", "component_merged_totals"])
def test_empty_totals_and_readonly_error_order(name):
    func = getattr(_kernel, name)
    for result in func([], [], [], [], 0, False, threads=1):
        same_array(result, np.empty(0, np.int64))
    ids = np.array([-1], np.int64)
    ids.flags.writeable = False
    with pytest.raises(ValueError) as err:
        func(*rectangles([0], np.int64), ids, 1, False, threads=1)
    assert str(err.value) == f"{name}: a component out of range"


def admit(x, y, sizes):
    x, y = np.asarray(x), np.asarray(y)
    if len(x) != len(y):
        raise ValueError(f"ring stream: x and y have {len(x)} and {len(y)} vertices")
    if x.size and x.dtype != y.dtype:
        raise TypeError(f"ring stream: x and y share one width, not {x.dtype} and {y.dtype}")
    for name, c in (("x", x), ("y", y)):
        if c.size and (int(c.min()) < -LIMIT or int(c.max()) > LIMIT):
            raise OverflowError(f"net_components: a {name} coordinate beyond +-2**60, the geometry core's range")
    s = np.ascontiguousarray(sizes, dtype=np.int64)
    if s.size and int(s.min()) < 0:
        raise ValueError("ring stream: a negative ring size")
    if s.size and int(s.max()) > x.size:
        raise ValueError(f"ring stream: a ring of {s.max()} vertices, the columns hold {x.size}")
    if int(s.sum()) != x.size:
        raise ValueError(f"ring stream: the sizes add up to {s.sum()} vertices, the columns hold {x.size}")


@pytest.mark.parametrize("stream", [
    ([LIMIT + 1], [-LIMIT - 1, 0], [-1]), ([1], np.array([2], np.int32), [9]),
    (np.array([2**64 - 1], np.uint64), np.array([0], np.uint64), [1]),
    ([LIMIT + 1], [-LIMIT - 1], [-1]), ([LIMIT], [-LIMIT - 1], [-1]),
    ([LIMIT], [-LIMIT], [2, -1]), ([0], [0], [3, 4]), ([0, 1], [0, 1], [0, 1]),
])
def test_first_bad_stream_precedes_link_check(stream):
    same_call(lambda: _kernel.net_components([stream], [(1, 1)], 1), lambda: admit(*stream))


@pytest.mark.parametrize("width", [np.int32, np.int64, np.uint64])
def test_labels_and_duplicate_links(width):
    streams = [rectangles([0, 10], width), rectangles([], width), rectangles([1, 40], width)]
    links = [(0, 2), (2, 0), (0, 2)]
    labels, stats = _kernel.net_components(streams, links, 1)
    want = np.array([0, 1, 0, 2], np.int64)
    same_array(labels, want)
    assert stats["nets"] == 3
    parts, nets = cppnets.flat_labels(streams, links, 1)
    assert nets == 3
    for got, ref in zip(parts, np.split(want, [2, 2])):
        same_array(got, ref)


@pytest.mark.parametrize("bad", [None, [-1, MAX], [MAX, 1], [MAX, 0, 2]])
def test_projection_starts_and_net_gather(bad):
    counts = np.array([0, 2, 0, 1] if bad is None else bad, dtype=np.int64)
    x, y, owners = np.arange(3, dtype=np.int32), np.arange(3), np.zeros(len(counts))
    source = np.array([3, 0, 3, 1], np.int64)
    nets = np.array([4, 15, 0, 8], dtype=np.uint32)
    calls = []

    def expand(px, py, starts, sizes, variants, **kwargs):
        calls.append(1)
        assert (px is x and py is y and sizes is counts and variants is owners)
        assert kwargs == dict(with_source=True, threads=1, budget=51, host=True)
        same_array(starts, np.concatenate(([0], np.cumsum(counts)[:-1])).astype(np.int64))
        return sizes, px, py, source

    def run():
        return _kernel.port_p4_project_net_rings(SimpleNamespace(expand=expand), (x, y, counts, owners), nets, 51)

    if bad is not None:
        with pytest.raises(ValueError) as err:
            run()
        assert str(err.value) == "net projection: invalid ring sizes" and not calls
    else:
        rx, ry, rs, got = run()
        assert rx is x and ry is y and rs is counts and calls == [1]
        same_array(got, nets[source])


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("torn", [False, True])
@pytest.mark.parametrize("width", [np.int32, np.int64])
def test_stored_and_copy_labels(torn, force, width):
    dense = np.array([5, 9, 2, 4 if torn else 2, 2], width)
    source = np.array([0, 0, 2], np.int32)
    expected = np.zeros(4, np.int64)
    mine = dense[2:]
    expected[source] = mine
    flags = np.full(4, force)
    flags[source[expected[source] != mine]] = True
    parts, got = cppnets._rows_and_forks(dense, [None, source], [2, 4], [0, 2, 5], {1} if force else ())
    same_array(got, np.r_[False, False, flags])
    same_array(parts[0], dense[:2])
    same_array(parts[1], mine if flags.any() else expected)
    assert np.shares_memory(parts[0], dense)
    assert np.shares_memory(parts[1], dense) == flags.any()


@pytest.mark.parametrize("counts", [[2, 0, 4, 9], [2**70, 1], [-2, 3, 3], []])
def test_torn_sources_and_clipped_segments(counts):
    torn = np.array([1, 0, 1, 1, 1, 0], bool)[::-1]
    sources = [None, object(), object(), object()]
    at, want = 0, {}
    for k, (source, n) in enumerate(zip(sources, counts)):
        if source is not None and torn[at:at + n].any():
            want[k] = source
        at += n
    assert cppnets._torn_sources(sources, torn, counts) == want


def test_torn_source_iterator_observes_each_layer():
    flags = np.array([True, False])
    first, second = object(), object()

    def sources():
        yield first
        flags[:] = [False, True]
        yield second

    assert cppnets._torn_sources(sources(), flags, [1, 1]) == {0: first, 1: second}
    assert cppnets._torn_sources([None], object(), [3]) == {}


@pytest.mark.parametrize("retained", [False, True])
def test_deep_extract_keeps_join_order(retained):
    flags = np.array([False, True, False, True, False])
    bounds = np.array([0, 0, 2, 3, 5], np.int64)
    as_column = _kernel.PortP5Column if retained else np.asarray
    copies = dict(bounds=as_column(bounds), torn=as_column(flags), net_frame=object())
    labels = [np.array([k], np.int64) for k in range(4)]
    events = []

    def deep(pairs):
        assert pairs == {(0, 2)} | {(k, k) for k in range(4)}
        return labels, 4, copies

    conn = SimpleNamespace(_pairs=[(0, 2), (0, 2)], _layers=list(range(4)), _deep_cpp=deep)
    conn._join_globals = lambda: events.append(("globals", set(conn._torn)))
    conn._join_names = lambda: events.append(("names", set(conn._torn)))
    Connectivity._extract_native_deep(conn)
    want = {k for k in range(4) if np.any(flags[bounds[k]:bounds[k + 1]])}
    assert events == [("globals", want), ("names", want)]
    assert conn._copies is copies and conn._flat == conn._layers
    assert conn._net_frame is copies["net_frame"] and conn._n_nets == 4
    for result, ref in zip(conn._labels, labels):
        same_array(result, ref)


@pytest.mark.parametrize("first", [0, 3, MAX - 1, 2**72])
def test_copy_bounds_extends_same_prefix(first):
    start = ["prefix", first]
    streams = [rectangles([0, 1], np.int32), rectangles([], np.int32), rectangles([5], np.int32)]
    want = start.copy()
    for _, _, sizes in streams:
        want.append(want[-1] + len(sizes))
    assert cppnets._copy_bounds(start, streams) is start and start == want


def test_copy_bounds_partial_update_on_bad_stream():
    start = [3]

    def streams():
        yield rectangles([1, 2], np.int32)
        assert start == [3, 5]
        yield 1, 2

    with pytest.raises(ValueError):
        cppnets._copy_bounds(start, streams())
    assert start == [3, 5]


def test_budget_receives_exact_ring_count_before_admission(monkeypatch):
    streams = [([0], [0], np.broadcast_to(np.uint8(0), (1 << 62,)))] * 5
    seen = []

    def budget(rings):
        seen.append(rings)
        raise LookupError("budget")

    monkeypatch.setattr(_cppgpu, "nets_request", budget)
    with pytest.raises(LookupError, match="^budget$"):
        cppnets._net_components(streams, [], 1)
    assert seen == [sum(int(s[2].shape[0]) for s in streams)]


@pytest.mark.parametrize("grow", [False, True])
def test_usable_stack_after_refused_join(monkeypatch, grow):
    old = rectangles([0, 4], np.int32)
    bridge = rectangles([2], np.int32)
    held = SimpleNamespace(stream_once=lambda k: old, extended=lambda *args: held)
    ids = np.array([0, 1], np.int64)
    areas, perimeters = np.array([6, 6], np.int64), np.array([10, 10], np.int64)
    prop = object()
    record = dict(plan={"ident": [0], "top": 0}, bounds=[0, 2], cbounds=[0, 2],
                  comp=ids, torn_sources={}, streams=held,
                  kept_totals={0: (areas, perimeters, True)}, carried_layers={0},
                  primary_rings={0: {"net": ids[::-1], "property": prop}})
    previous = ([object()], {(0, 0)}, [ids], 2, record)
    layers = previous[0] + [object()]
    joined = {(0, 0), (0, 1), (1, 1)}
    bad = (bridge[0], bridge[1], np.array([5]))
    monkeypatch.setattr(cppnets, "_expand_layers", lambda *args: ([bad], [None], [1], [None]))
    assert cppnets.extend_stack_nets(previous, layers, joined) is None
    assert record["kept_totals"][0][0] is areas and record["streams"] is held
    same_array(ids, np.array([0, 1], np.int64))

    new = ([bridge], [None], [1], [None]) if grow else ([], [], [], [])
    monkeypatch.setattr(cppnets, "_expand_layers", lambda *args: new)
    labels, count, copies = cppnets.extend_stack_nets(previous, layers if grow else previous[0],
                                                      joined if grow else previous[1])
    expected = np.array([0, 0, 0] if grow else [0, 1], np.int64)
    assert count == (1 if grow else 2)
    same_array(np.asarray(copies["comp"]), expected)
    same_array(labels[0], expected[:2])
    if grow:
        same_array(labels[1], expected[2:])
    same_array(np.asarray(copies["torn"]), np.zeros(len(expected), bool))
    np.testing.assert_array_equal(copies["bounds"], [0, 2, 3] if grow else [0, 2])
    assert copies["cbounds"] == ([0, 2, 3] if grow else [0, 2])
    primary = copies["primary_rings"][0]
    assert primary["property"] is prop
    same_array(np.asarray(primary["net"]), expected[:2][::-1])
    new_area, new_perimeter, measured = copies["kept_totals"][0]
    assert measured
    same_array(np.asarray(new_area), np.array([12], np.int64) if grow else areas)
    same_array(np.asarray(new_perimeter), np.array([20], np.int64) if grow else perimeters)


def test_flat_stack_views_and_budget(monkeypatch):
    dense = np.arange(5, dtype=np.int64)
    streams = [rectangles([0, 5], np.int64), rectangles([], np.int32), rectangles([1, 7, 14], np.int32)]
    events = []

    def extract(host, links, threads, lane_min_rings, lane_budget):
        events.append((links, threads, lane_min_rings, lane_budget))
        return dense, {"nets": 5}

    monkeypatch.setattr(_cppgpu, "nets_request", lambda n: (events.append(n) or (128, 9)))
    monkeypatch.setattr(_kernel, "net_components", extract)
    monkeypatch.setattr(_cppgpu, "note_nets", lambda stats: events.append(stats))
    labels, n = cppnets.flat_labels(streams, [(0, 2)] * 2, 3)
    assert events == [5, ([(0, 0), (0, 2), (1, 1), (2, 2)], 3, 9, 128), {"nets": 5}]
    assert n == 5
    for got, ref in zip(labels, np.split(dense, [2, 2])):
        same_array(got, ref)
    labels[-1][0] = 28
    assert dense[2] == 28


def test_unchanged_stack_with_forced_copy_source():
    source = np.array([0, 0], np.int32)
    ids = np.array([0, 1, 0], np.int64)
    copies = dict(bounds=[0, 1, 2], cbounds=[0, 1, 3], torn_sources={1: source})
    old_labels = [ids[:1], ids[1:]]
    args = (old_labels, copies, np.array([0, 1]), ids, [0, 1, 3], (None, [], []))
    labels, torn, sources = cppnets._relabelled(*args, {1})
    for got, want in zip(labels, old_labels):
        same_array(got, want)
    same_array(torn, np.array([False, True]))
    assert sources[1] is source


@pytest.mark.parametrize("n", [80, 800])
def test_large_partner_checks_each_receiver_once(n):
    small = rectangles(range(0, 4 * n, 4), np.int32)
    ticks = np.arange(-1, 4 * n + 1, dtype=np.int32)
    x = np.r_[ticks, ticks[::-1]]
    y = np.repeat(np.array([-1, 4], np.int32), ticks.size)
    partner = x, y, np.array([len(x)], np.int64)
    labels, stats = _kernel.net_components([small, partner], [(0, 1)], 1)
    same_array(labels, np.zeros(n + 1, np.int64))
    assert stats["nets"] == 1 and stats["exact_tests"] == n


def test_incremental_stream_reader_can_change_declarations(monkeypatch):
    stream = rectangles([0], np.int32)
    added = [(0, 1)]
    seen = []

    def read(k):
        seen.append(k)
        added.append((1, 1))
        return stream

    def components(joined, links, threads):
        assert joined == [stream, stream] and threads == 1
        assert links == [(0, 1), (1, 1)]
        return np.array([0, 0], np.int64), {}

    monkeypatch.setattr(cppnets, "_net_components", components)
    got, bounds = cppnets._join_new_pairs(SimpleNamespace(stream_once=read), [stream], 1, added, 1)
    same_array(got, np.array([0, 0], np.int64))
    assert seen == [0] and bounds == {0: 0, 1: 1}


def test_relabelling_finishes_each_gather_before_reading_next_layer():
    ids = np.array([1, 0], np.int64)

    class Later:
        def __array__(self, dtype=None, copy=None):
            ids[:] = [0, 1]
            return ids

    copies = dict(bounds=[0, 2, 4], cbounds=[0, 2, 4], torn_sources={})
    remap = np.array([4, 5], np.int64)
    got, flags, sources = cppnets._relabelled(
        [ids, Later()], copies, remap, np.empty(0, np.int64), [0, 2, 4], (None, [], []))
    same_array(got[0], np.array([5, 4], np.int64))
    same_array(got[1], np.array([4, 5], np.int64))
    same_array(flags, np.zeros(4, bool))
    assert sources == {}


def test_projection_releases_source_export_before_reading_coordinates():
    import weakref

    source_refs = []
    empty = np.empty(0, np.int64)

    class Projected:
        def __getitem__(self, key):
            if key == 3:
                source = np.array([1], np.int64)
                source_refs.append(weakref.ref(source))
                return source
            assert source_refs[0]() is None
            return empty

    tree = SimpleNamespace(expand=lambda *args, **kwargs: Projected())
    got = _kernel.port_p4_project_net_rings(tree, (empty, empty, [], []), [7, 3], 0)
    same_array(got[-1], np.array([3], np.int64))


@pytest.mark.parametrize("name", ["component_totals", "component_merged_totals"])
def test_component_ids_owned_across_take_conversion(name):
    x, y, sizes = rectangles([0, 7], np.int32)
    comp = np.array([0, 1], np.int64)

    class Take:
        def __array__(self, dtype=None, copy=None):
            comp[:] = [1, 0]
            sizes[:] = [8, 0]
            return np.array([1, 0], dtype=dtype)

    got = getattr(_kernel, name)(x, y, sizes, comp, 2, True, take=Take(), threads=1)
    np.testing.assert_array_equal(got[0], [6, 0])
    np.testing.assert_array_equal(got[1], [10, 0])
    assert comp.tolist() == [1, 0] and sizes.tolist() == [8, 0]


def test_overlapping_clipped_torn_slices():
    flags = np.zeros(4096, bool)
    flags[28] = True
    bounds = np.array([0, len(flags), -7, -1, -5000, 100, 0, 28, 29], np.int64)
    expected = {k for k in range(len(bounds) - 1) if flags[bounds[k]:bounds[k + 1]].any()}
    assert _kernel.port_p5_torn_layers(flags, bounds, len(bounds) - 1) == expected
