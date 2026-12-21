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
"""The net stack's extension column work against the preserved bodies of 67173255.

The oracles below are the 67173255 bodies of ``_first_ring_order``,
``_carried_totals``, ``_renamed_rings`` and ``_torn_sources`` copied as they
were (their ``_kernel`` calls resolve to the kernels the base called).
"""
import gc
import os

import numpy as np
import pytest

from davinci import _kernel, cppnets
from davinci._port_p5_cmds import column, host

pytestmark = pytest.mark.host

COUNT = "graph: negative count"
INDEX = "graph: index outside the node range"
BIG = 2 ** 62


def base_first_ring_order(n_old, roots, new_roots, n_cc):
    """67173255 ``_first_ring_order``."""
    return _kernel.port_p5_first_ring_order(roots, new_roots, n_cc)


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


def base_renamed_rings(primary_rings, net_of_old):
    """67173255 ``_renamed_rings``."""
    out = {}
    for k, held in primary_rings.items():
        out[k] = dict(held, net=column(_kernel.port_p5_gather(net_of_old, held["net"])))
    return out


def base_torn_sources(sources, torn, counts):
    """67173255 ``_torn_sources``."""
    out, at = {}, 0
    for k, (src, n) in enumerate(zip(sources, counts)):
        if src is not None and not _kernel.port_p5_all_equal(torn[at:at + n], 0):
            out[k] = src
        at += n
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


def totals_view(out):
    """A carried-totals answer as plain lists."""
    return {k: (ints(a), None if p is None else ints(p), h) for k, (a, p, h) in out.items()}


def rings_view(out):
    """A renamed-rings answer: the net as a list, every other value by identity."""
    return {k: {name: ints(v) if name == "net" else v for name, v in held.items()} for k, held in out.items()}


class Spy:
    """Counts the calls of a kernel and passes them on."""

    def __init__(self, monkeypatch, name):
        self.calls = 0
        self.real = getattr(_kernel, name)
        monkeypatch.setattr(_kernel, name, self)

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.real(*args, **kwargs)


# ---------------------------------------------------------------- first ring order

def numpy_rank(roots, new_roots, groups):
    """Stable rank by the first position naming each component (an independent model)."""
    key = np.full(groups, np.iinfo(np.int64).max, dtype=np.int64)
    positions = np.concatenate([np.asarray(roots, dtype=np.int64), np.asarray(new_roots, dtype=np.int64)])
    np.minimum.at(key, positions, np.arange(len(positions), dtype=np.int64))
    order = np.argsort(key, kind="stable")
    rank = np.empty(groups, dtype=np.int64)
    rank[order] = np.arange(groups)
    return rank


def rank_cases():
    rng = np.random.default_rng(121)
    yield [], [], 0
    yield [], [], 3
    yield [0], [], 1
    yield [], [0], 1
    yield [2, 2, 0], [1, 3, 3], 5
    yield [1, 0, 1, 2], [3, 0, 4, 4], 6
    for n_old, n_new, groups in ((50, 70, 40), (1000, 3000, 900), (200_000, 150_000, 120_000)):
        roots = rng.integers(0, groups, n_old)
        new_roots = rng.integers(0, groups, n_new)
        yield roots, new_roots, groups
    # merged nets numbered by their smallest ring: every component named, dense
    roots = np.array([0, 1, 0, 2, 1, 3])
    yield roots, np.array([4, 2, 5]), 6


CASES = list(rank_cases())


@pytest.mark.parametrize("case", range(len(CASES)))
def test_first_ring_order_matches_the_base(case):
    roots, new_roots, groups = CASES[case]
    want = base_first_ring_order(len(roots), roots, new_roots, groups)
    got = cppnets._first_ring_order(len(roots), roots, new_roots, groups)
    assert isinstance(got, np.ndarray) and got.dtype == want.dtype
    assert got.tolist() == want.tolist() == numpy_rank(roots, new_roots, groups).tolist()


@pytest.mark.parametrize("make", [list, lambda v: np.asarray(v, dtype=np.int32),
                                  lambda v: np.asarray(v, dtype=np.int64)[::-1][::-1],
                                  lambda v: column(np.asarray(v, dtype=np.int64))])
def test_first_ring_order_takes_every_column_form_the_base_took(make):
    roots, new_roots, groups = [3, 3, 1, 0], [2, 5, 1], 7
    want = base_first_ring_order(4, make(roots), make(new_roots), groups)
    got = cppnets._first_ring_order(4, make(roots), make(new_roots), groups)
    assert ints(got) == ints(want)


@pytest.mark.parametrize("args", [
    ([], [], -1),
    ([5], [], -1),                       # the count is refused before any id
    ([0, 3], [], 3),
    ([-1], [], 3),
    ([0], [3], 3),
    ([0], [-1], 3),
    ([3], [9], 3),                       # two bad ids: the earlier column's, first
    ([0, 1, 7], [9, 8], 3),
    (np.zeros((2, 2), dtype=np.int64), [0], 3),
    ([0], np.zeros((2, 2), dtype=np.int64), 3),
    (np.array([0.5]), [0], 3),
    ([0], [0], 2 ** 70),
])
def test_first_ring_order_refuses_what_the_base_refused_in_the_same_order(args):
    want = outcome(base_first_ring_order, 0, *args)
    got = outcome(cppnets._first_ring_order, 0, *args)
    assert want[0] != "ok"
    assert got == want


def test_first_ring_order_text_of_the_two_refusals():
    assert outcome(cppnets._first_ring_order, 0, [], [], -1) == (ValueError, COUNT)
    assert outcome(cppnets._first_ring_order, 0, [0, 3], [], 3) == (ValueError, INDEX)


def test_first_ring_order_runs_the_native_binding_only(monkeypatch):
    native = Spy(monkeypatch, "port_netstack_first_ring_order")
    old = Spy(monkeypatch, "port_p5_first_ring_order")
    assert ints(cppnets._first_ring_order(2, [1, 0], [2], 3)) == [1, 0, 2]
    assert native.calls == 1 and old.calls == 0


# ---------------------------------------------------------------- carried totals

def kept_of(specs):
    """A fresh ``kept`` dict from ``{layer: (area, perimeter, has_perimeter)}`` (lists or arrays)."""
    return {k: (None if a is None else np.asarray(a, dtype=np.int64),
                None if p is None else np.asarray(p, dtype=np.int64), h) for k, (a, p, h) in specs.items()}


SPECS = {
    0: ([1, 2, 3, 4, 5], [5, 4, 3, 2, 1], True),
    1: ([7, 8, 9, 10, 11], None, False),
    2: ([-3, 0, 3, -6, 6], [10, 20, 30, 40, 50], True),
}
REMAP = np.array([2, 0, 2, 1, 0], dtype=np.int64)


@pytest.mark.parametrize("carry", [{0, 1, 2}, {1}, {0, 2}, {2}, set(), {9}])
def test_carried_totals_match_the_base(carry):
    want_kept, got_kept = kept_of(SPECS), kept_of(SPECS)
    want = base_carried_totals(want_kept, REMAP, 3, carry)
    got = cppnets._carried_totals(got_kept, REMAP, 3, carry)
    assert totals_view(got) == totals_view(want)
    assert list(got) == list(want) == [k for k in SPECS if k in carry]
    assert want_kept == {} and got_kept == {}
    for area, perimeter, _ in got.values():
        assert isinstance(area, _kernel.PortP5Column)
        assert perimeter is None or isinstance(perimeter, _kernel.PortP5Column)


def test_carried_totals_keep_a_none_perimeter_and_the_flag_as_they_were():
    got = cppnets._carried_totals(kept_of(SPECS), REMAP, 3, {1, 2})
    assert got[1][1] is None and got[1][2] is False and got[2][2] is True
    assert ints(got[1][0]) == [8 + 11, 10, 7 + 9]
    assert ints(got[2][1]) == [20 + 50, 40, 10 + 30]


@pytest.mark.parametrize("kind", ["native", "int32"])
def test_carried_totals_over_native_columns_and_int32_columns(kind):
    if kind == "native":
        kept = {k: (column(np.asarray(a, dtype=np.int64)),
                    None if p is None else column(np.asarray(p, dtype=np.int64)), h)
                for k, (a, p, h) in SPECS.items()}
        rename = column(REMAP)
    else:
        kept = {k: (np.asarray(a, dtype=np.int32), None if p is None else np.asarray(p, dtype=np.int32), h)
                for k, (a, p, h) in SPECS.items()}
        rename = REMAP.astype(np.int32)
    want = base_carried_totals(dict(kept), rename, 3, {0, 1, 2})
    got = cppnets._carried_totals(dict(kept), rename, 3, {0, 1, 2})
    assert totals_view(got) == totals_view(want)


@pytest.mark.parametrize("columns,rows", [(2, 70_000), (6, 150_000), (8, 33_001)])
def test_carried_totals_team_pass_matches_the_base(columns, rows):
    rng = np.random.default_rng(columns)
    nets = rows // 3 + 1
    rename = rng.integers(0, nets, rows).astype(np.int64)
    specs = {k: (rng.integers(-1000, 1000, rows), None if k % 2 else rng.integers(0, 1000, rows), k % 3 == 0)
             for k in range(columns)}
    carry = {k for k in specs if k != 1}
    want = base_carried_totals(kept_of(specs), rename, nets, carry)
    got = cppnets._carried_totals(kept_of(specs), rename, nets, carry)
    assert totals_view(got) == totals_view(want)


def test_carried_totals_read_nothing_when_no_layer_is_carried():
    junk = object()
    kept = kept_of(SPECS)
    assert cppnets._carried_totals(kept, junk, -5, set()) == {}
    assert kept == {}
    assert base_carried_totals(kept_of(SPECS), junk, -5, set()) == {}
    assert cppnets._carried_totals({}, junk, -5, {0}) == {}


def spec_two_fault(first, second):
    """Layer 0 and layer 1 area columns over a remap whose row 9 names a net outside the range."""
    rows = 12
    remap = np.zeros(rows, dtype=np.int64)
    return rows, remap, {0: (first, None, False), 1: (second, None, False)}


def overflow_at(row, rows=12):
    values = np.zeros(rows, dtype=np.int64)
    values[row - 1] = BIG
    values[row] = BIG
    return values


@pytest.mark.parametrize("case", [
    "overflow_before_bad_id",            # one column: the sum fails at row 5, the id at row 9
    "bad_id_before_overflow",            # the id fails at row 4, the sum at row 8
    "first_column_decides_over_second",  # column 0 has the bad id; column 1 would overflow
    "overflow_first_column_then_shape",  # column 0 overflows; column 1 is the wrong length
    "shape_second_column",               # column 0 fine; column 1 the wrong length
    "negative_net_count",
    "short_remap",
    "admission_after_overflow",          # column 0 overflows; column 1 holds floats
    "admission_after_clean_column",      # column 0 fine; column 1 holds floats
    "admission_after_bad_id",            # column 0 hits the bad id; column 1 holds floats
    "overflow_in_third_column",
    "perimeter_float_after_area_overflow",
])
def test_carried_totals_refuse_in_the_base_order(case):
    rows = 12
    remap = np.zeros(rows, dtype=np.int64)
    zeros = np.zeros(rows, dtype=np.int64)
    nets = 2
    if case == "overflow_before_bad_id":
        remap[9] = 7
        specs = {0: (overflow_at(5), None, False)}
    elif case == "bad_id_before_overflow":
        remap[4] = 7
        specs = {0: (overflow_at(8), None, False)}
    elif case == "first_column_decides_over_second":
        remap[9] = 7
        specs = {0: (zeros, None, False), 1: (overflow_at(3), None, False)}
    elif case == "overflow_first_column_then_shape":
        specs = {0: (overflow_at(6), None, False), 1: (zeros[:5], None, False)}
    elif case == "shape_second_column":
        specs = {0: (zeros, None, False), 1: (zeros[:5], None, False)}
    elif case == "negative_net_count":
        specs, nets = {0: (zeros, None, False)}, -1
    elif case == "short_remap":
        specs, remap = {0: (zeros, None, False)}, remap[:5]
    elif case == "admission_after_overflow":
        specs = {0: (overflow_at(6), None, False), 1: (np.full(rows, 0.5), None, False)}
    elif case == "admission_after_clean_column":
        specs = {0: (zeros, None, False), 1: (np.full(rows, 0.5), None, False)}
    elif case == "admission_after_bad_id":
        remap[2] = 9
        specs = {0: (zeros, None, False), 1: (np.full(rows, 0.5), None, False)}
    elif case == "overflow_in_third_column":
        specs = {0: (zeros, None, False), 1: (zeros, None, False), 2: (overflow_at(7), None, False)}
    else:
        specs = {0: (overflow_at(4), np.full(rows, 0.5), True)}

    def build():
        return {k: (a, p, h) for k, (a, p, h) in specs.items()}

    carry = set(specs)
    want = outcome(base_carried_totals, build(), remap, nets, carry)
    got = outcome(cppnets._carried_totals, build(), remap, nets, carry)
    assert want[0] != "ok"
    assert got == want


def test_a_refused_carry_leaves_the_earlier_totals_for_a_retry():
    rows = 12
    kept = {0: (np.arange(rows, dtype=np.int64), None, False), 1: (overflow_at(6), None, True)}
    before = dict(kept)
    with pytest.raises(OverflowError):
        cppnets._carried_totals(kept, np.zeros(rows, dtype=np.int64), 2, {0, 1})
    assert list(kept) == [0, 1] and all(kept[k] is before[k] for k in kept)
    kept[1] = (np.arange(rows, dtype=np.int64), np.arange(rows, dtype=np.int64), True)
    got = cppnets._carried_totals(kept, np.zeros(rows, dtype=np.int64), 2, {0, 1})
    assert kept == {} and ints(got[1][1]) == [66, 0]


def test_carried_totals_run_the_native_binding_once_for_every_column(monkeypatch):
    native = Spy(monkeypatch, "port_netstack_carry_totals")
    old = Spy(monkeypatch, "port_p5_carry_totals")
    got = cppnets._carried_totals(kept_of(SPECS), REMAP, 3, {0, 1, 2})
    assert native.calls == 1 and old.calls == 0 and sorted(got) == [0, 1, 2]


# ---------------------------------------------------------------- renamed rings

def held_of(nets, tag):
    return {"stream": ("stream", tag), "ctid": ("ctid", tag), "area": ("area", tag),
            "net": column(np.asarray(nets, dtype=np.int64))}


def test_renamed_rings_match_the_base_and_share_every_other_column():
    rename = np.array([3, 0, 2, 2, 1], dtype=np.int64)
    rings = {5: held_of([0, 1, 4, 4, 2], "a"), 2: held_of([], "b"), 9: held_of([3, 3, 3, 0], "c")}
    want = base_renamed_rings(rings, rename)
    got = cppnets._renamed_rings(rings, rename)
    assert rings_view(got) == rings_view(want)
    assert list(got) == list(want) == [5, 2, 9]
    for k, held in got.items():
        assert held is not rings[k] and list(held) == list(rings[k])
        assert isinstance(held["net"], _kernel.PortP5Column)
        for name in ("stream", "ctid", "area"):
            assert held[name] is rings[k][name]
    assert ints(rings[5]["net"]) == [0, 1, 4, 4, 2]


@pytest.mark.parametrize("kind", ["array", "int32", "list", "native"])
def test_renamed_rings_take_the_net_columns_the_base_took(kind):
    nets = [1, 0, 1, 2]
    make = {"array": lambda v: np.asarray(v, dtype=np.int64), "int32": lambda v: np.asarray(v, dtype=np.int32),
            "list": list, "native": lambda v: column(np.asarray(v, dtype=np.int64))}[kind]
    rename = column(np.array([4, 5, 6], dtype=np.int64)) if kind == "native" else np.array([4, 5, 6], dtype=np.int64)
    rings = {0: {"net": make(nets), "other": 1}}
    assert rings_view(cppnets._renamed_rings(rings, rename)) == rings_view(base_renamed_rings(rings, rename))


def test_renamed_rings_team_pass_matches_the_base():
    rng = np.random.default_rng(7)
    rename = rng.integers(0, 1000, 200_000).astype(np.int64)
    rings = {k: held_of(rng.integers(0, 200_000, 150_000 + k), k) for k in range(4)}
    assert rings_view(cppnets._renamed_rings(rings, rename)) == rings_view(base_renamed_rings(rings, rename))


def test_renamed_rings_read_nothing_when_there_are_no_layers():
    assert cppnets._renamed_rings({}, object()) == {}
    assert base_renamed_rings({}, object()) == {}


@pytest.mark.parametrize("case", [
    "index_out_of_range",
    "range_then_missing_net",           # layer 0 refuses; layer 1 has no "net"
    "clean_then_missing_net",
    "missing_net_before_bad_remap",     # the lookup of "net" precedes the remap's admission
    "bad_remap_with_a_clean_layer",
    "range_then_float_net",
    "clean_then_float_net",
    "negative_index",
    "empty_remap",
    "second_layer_out_of_range",
])
def test_renamed_rings_refuse_in_the_base_order(case):
    rename = np.array([4, 5, 6], dtype=np.int64)
    ok, bad = {"net": [0, 1, 2]}, {"net": [0, 3]}
    if case == "index_out_of_range":
        rings = {0: bad}
    elif case == "range_then_missing_net":
        rings = {0: bad, 1: {"other": 1}}
    elif case == "clean_then_missing_net":
        rings = {0: ok, 1: {"other": 1}}
    elif case == "missing_net_before_bad_remap":
        rings, rename = {0: {"other": 1}}, np.zeros((2, 2), dtype=np.int64)
    elif case == "bad_remap_with_a_clean_layer":
        rings, rename = {0: ok}, np.zeros((2, 2), dtype=np.int64)
    elif case == "range_then_float_net":
        rings = {0: bad, 1: {"net": np.array([0.5])}}
    elif case == "clean_then_float_net":
        rings = {0: ok, 1: {"net": np.array([0.5])}}
    elif case == "negative_index":
        rings = {0: {"net": [-1]}}
    elif case == "empty_remap":
        rings, rename = {0: {"net": [0]}}, np.empty(0, dtype=np.int64)
    else:
        rings = {0: ok, 1: bad, 2: {"other": 1}}
    want = outcome(base_renamed_rings, rings, rename)
    got = outcome(cppnets._renamed_rings, rings, rename)
    assert want[0] != "ok"
    assert got == want


def test_renamed_rings_run_the_native_binding_once_for_every_layer(monkeypatch):
    native = Spy(monkeypatch, "port_netstack_gather_rings")
    old = Spy(monkeypatch, "port_p5_gather")
    rings = {0: held_of([0, 1], "a"), 1: held_of([1], "b")}
    got = cppnets._renamed_rings(rings, np.array([8, 9], dtype=np.int64))
    assert native.calls == 1 and old.calls == 0 and ints(got[1]["net"]) == [9]


# ---------------------------------------------------------------- torn sources (kept as one native call)

@pytest.mark.parametrize("torn_rows", [[], [0], [3], [0, 5], [2, 3, 6]])
def test_torn_sources_match_the_base(torn_rows, monkeypatch):
    sources = [np.arange(4, dtype=np.int64), None, np.arange(3, dtype=np.int64)]
    counts = [3, 2, 2]
    torn = np.zeros(7, dtype=bool)
    for at in torn_rows:
        torn[at] = True
    want = base_torn_sources(sources, torn, counts)
    native = Spy(monkeypatch, "port_p5_torn_sources")
    equal = Spy(monkeypatch, "port_p5_all_equal")
    got = cppnets._torn_sources(sources, torn, counts)
    assert native.calls == 1 and equal.calls == 0
    assert list(got) == list(want)
    assert all(got[k] is want[k] for k in got)


# ---------------------------------------------------------------- retained memory

def resident_bytes():
    with open("/proc/self/statm", encoding="ascii") as handle:
        return int(handle.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def test_repeated_extensions_do_not_retain_memory():
    rows, nets = 60_000, 20_000
    rename = (np.arange(rows, dtype=np.int64) * 7919) % nets

    def stage():
        kept = {k: (np.arange(rows, dtype=np.int64) % 97, np.arange(rows, dtype=np.int64) % 89, True) for k in range(3)}
        rings = {k: held_of(np.arange(rows, dtype=np.int64) % rows, k) for k in range(3)}
        totals = cppnets._carried_totals(kept, rename, nets, {0, 1, 2})
        renamed = cppnets._renamed_rings(rings, rename)
        order = cppnets._first_ring_order(rows, rename, rename[:100], nets)
        assert len(totals) == 3 and len(renamed) == 3 and len(order) == nets

    for _ in range(5):
        stage()
    gc.collect()
    before = resident_bytes()
    for _ in range(60):
        stage()
    gc.collect()
    assert resident_bytes() - before < 48 << 20
