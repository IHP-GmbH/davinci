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
"""The net stack's column casts and one-call row answer against the preserved bodies of 67173255."""

import numpy as np
import pytest

from davinci import _kernel, cppnets

pytestmark = pytest.mark.host

INTEGERS = ("bool", "uint8", "int8", "int16", "uint16", "int32", "uint32", "int64", "uint64")


def same(got, want):
    """Dtype, shape and bytes alike."""
    assert isinstance(got, np.ndarray)
    assert got.dtype == want.dtype
    assert got.shape == want.shape
    assert got.tobytes() == want.tobytes()


def column(dtype, n):
    """``n`` values of ``dtype`` over the whole range of the type."""
    dt = np.dtype(dtype)
    if dt.kind == "b":
        return (np.arange(n) % 3 == 0).astype(dt)
    info = np.iinfo(dt)
    raw = (np.arange(n, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)).view(np.uint64)
    out = raw.astype(dt)
    if n >= 2:
        out[0], out[1] = info.min, info.max
    return out


def outcome(call, *args):
    try:
        return "ok", call(*args)
    except Exception as exc:  # noqa: BLE001
        return type(exc), str(exc)


def past_int64(values):
    """Whether an integer array holds a value past int64 (the base's astype wrapped it)."""
    arr = np.asarray(values)
    return arr.dtype.kind == "u" and arr.size > 0 and int(arr.max()) > np.iinfo(np.int64).max


def outside_uint32(values):
    """Whether an integer array holds a value outside uint32 (the base's astype wrapped it)."""
    arr = np.asarray(values)
    return (arr.dtype.kind in "iu" and arr.size > 0
            and (int(arr.min()) < 0 or int(arr.max()) > np.iinfo(np.uint32).max))


def check_int64(values, **kw):
    """astype's int64 answer, or the named refusal where astype wrapped."""
    if past_int64(values):
        with pytest.raises(OverflowError, match="^column holds a value outside int64$"):
            _kernel.port_netstack_int64(values, **kw)
    else:
        same(_kernel.port_netstack_int64(values, **kw), np.asarray(values).astype(np.int64, copy=False))


def check_uint32(values):
    """astype's uint32 answer (always a copy), or the named refusal where astype wrapped."""
    if outside_uint32(values):
        with pytest.raises(OverflowError, match="^column holds a value outside uint32$"):
            _kernel.port_netstack_uint32(values)
    else:
        got = _kernel.port_netstack_uint32(values)
        same(got, np.asarray(values).astype(np.uint32))
        assert not np.shares_memory(got, values)


@pytest.mark.parametrize("dtype", INTEGERS)
@pytest.mark.parametrize("n", [0, 1, 7, 300_000])
def test_int64_cast_matches_astype(dtype, n):
    values = column(dtype, n)
    check_int64(values, typed=False)
    check_int64(values)
    if not past_int64(values):
        same(_kernel.port_netstack_int64(values), np.asarray(values, dtype=np.int64))


@pytest.mark.parametrize("dtype", INTEGERS)
@pytest.mark.parametrize("n", [0, 1, 7, 300_000])
def test_uint32_cast_matches_astype_and_always_copies(dtype, n):
    values = column(dtype, n)
    check_uint32(values)
    if n >= 2 and dtype != "bool":
        assert outside_uint32(values) == (np.iinfo(np.dtype(dtype)).min < 0 or np.dtype(dtype).itemsize == 8)


def test_read_only_unaligned_strided_and_foreign_inputs():
    signed = column("int32", 20_001)
    for base in (signed, signed & np.int32(0x7FFFFFFF)):  # negative values, then none
        ro = base.copy()
        ro.flags.writeable = False
        raw = np.frombuffer(b"\x00" + base.tobytes(), dtype=np.uint8)
        unaligned = raw[1:].view(np.int32)
        assert not unaligned.flags.aligned or unaligned.ctypes.data % 4
        for values in (ro, unaligned, base[::-1], base[3::5], base.astype(">i4")):
            check_int64(values, typed=False)
            check_uint32(values)
    for bad in (np.array([1.5, -2.5]), np.arange(6, dtype=np.int32).reshape(2, 3)):
        same(_kernel.port_netstack_int64(bad, typed=False), bad.astype(np.int64, copy=False))
        same(_kernel.port_netstack_uint32(bad), bad.astype(np.uint32))


def test_other_shapes_and_byte_orders_are_checked_like_a_column():
    shaped = np.arange(6, dtype=">i4").reshape(3, 2)[::-1]
    same(_kernel.port_netstack_int64(shaped, typed=False), shaped.astype(np.int64))
    same(_kernel.port_netstack_uint32(shaped), shaped.astype(np.uint32))
    same(_kernel.port_netstack_int64(np.uint8(7), typed=False), np.uint8(7).astype(np.int64))
    for past in (np.array([[1, 2], [3, 2**63]], dtype=np.uint64), np.array([1, 2**63], dtype=">u8")):
        with pytest.raises(OverflowError, match="^cells holds a value outside int64$"):
            _kernel.port_netstack_int64(past, name="cells")
    for outside in (np.array([[1, -2]], dtype=np.int64), np.array([2**32], dtype=">i8")):
        with pytest.raises(OverflowError, match="^owner holds a value outside uint32$"):
            _kernel.port_netstack_uint32(outside, name="owner")


def test_the_q_int64_input_is_returned_as_it_is():
    values = np.arange(5, dtype=np.dtype("q"))
    assert _kernel.port_netstack_int64(values) is values
    assert _kernel.port_netstack_int64(values, typed=False) is values
    ro = values.copy()
    ro.flags.writeable = False
    assert _kernel.port_netstack_int64(ro) is ro
    widened = _kernel.port_netstack_int64(np.arange(5, dtype=np.int32))
    assert widened.dtype == np.int64 and widened.dtype.char == "q"


def untyped(values):
    """The untyped form: ``asarray`` then astype, refusing by name where astype wrapped."""
    if past_int64(values):
        raise OverflowError("column holds a value outside int64")
    return np.asarray(values).astype(np.int64, copy=False)


def test_typed_and_untyped_lists_keep_each_base_form():
    for source in ([2 ** 63], [2 ** 63, 1], (2 ** 64 - 1,), [-1, 2], [], 5, [1.5, 2.5]):
        for typed, base in ((True, lambda v: np.asarray(v, dtype=np.int64)), (False, untyped)):
            # [2 ** 63, 1] reads as float64 (NumPy 2.5), and its untyped cast to
            # int64 is invalid in the base and in the port alike: the cast is
            # what is compared, so NumPy's "invalid value" warning is expected.
            with np.errstate(invalid="ignore"):
                want_kind, want = outcome(base, source)
                got_kind, got = outcome(lambda v: _kernel.port_netstack_int64(v, typed=typed), source)
            assert got_kind is want_kind
            if want_kind == "ok":
                same(got, want)
            else:
                assert got == want
    with pytest.raises(OverflowError):
        _kernel.port_netstack_int64([2 ** 63])
    with pytest.raises(OverflowError, match="^column holds a value outside int64$"):
        _kernel.port_netstack_int64([2 ** 63], typed=False)


def test_cppnets_int64_is_the_untyped_form():
    for source in (np.arange(4, dtype=np.uint32), np.arange(4, dtype=np.int64), [2 ** 63 - 1]):
        same(cppnets._int64(source), np.asarray(source).astype(np.int64, copy=False))
    # astype wrapped a size past int64; the untyped form refuses it, naming the column
    with pytest.raises(OverflowError, match="^sizes holds a value outside int64$"):
        cppnets._int64([2 ** 63])


# The preserved body (67173255), verbatim, as the oracle.
def ref_rows_and_forks(dense, sources, counts, cbounds, per_copy=()):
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


def assert_same_answer(*args, native=True):
    """``cppnets._rows_and_forks`` equals the oracle; ``native`` says whether the one call answers it.

    The binding itself is run too: for ordinary inputs it must answer (not None) and give the
    oracle's answer or refusal; for foreign inputs it must decline with None.
    """
    padded = args if len(args) == 5 else (*args, ())
    want_kind, want = outcome(ref_rows_and_forks, *args)
    got_kind, got = outcome(cppnets._rows_and_forks, *args)
    ran_kind, ran = outcome(_kernel.port_netstack_rows_and_forks, *padded)
    assert got_kind is want_kind
    if native:
        assert ran_kind is want_kind
        if want_kind != "ok":
            assert ran == want
    else:
        assert ran_kind == "ok" and ran is None
    if want_kind != "ok":
        assert got == want
        return
    answers = [got] + ([ran] if native else [])
    for answer in answers:
        assert answer is not None and len(answer[0]) == len(want[0])
        for a, b in zip(answer[0], want[0]):
            same(a, b)
        same(answer[1], want[1])


def stack(layer_rows, copies_per_row=1, tear=(), seed=3):
    """A dense column and sources for layers of given stored rows; ``tear`` layers get a split row."""
    rng = np.random.default_rng(seed)
    dense, sources, counts, bounds = [], [], [], [0]
    for k, rows in enumerate(layer_rows):
        count = rows * copies_per_row
        src = np.repeat(np.arange(rows, dtype=np.int64), copies_per_row) if copies_per_row else None
        rng.shuffle(src) if src is not None else None
        nets = rng.integers(0, 50, size=rows, dtype=np.int64)
        labels = nets[src] if src is not None else rng.integers(0, 50, size=count, dtype=np.int64)
        if src is not None and k in tear and count:
            labels[0] += 1
        dense.append(labels)
        sources.append(src)
        counts.append(rows)
        bounds.append(bounds[-1] + count)
    return np.concatenate(dense) if dense else np.zeros(0, dtype=np.int64), sources, counts, bounds


@pytest.mark.parametrize("tear", [(), (1,), (0, 2)])
@pytest.mark.parametrize("copies", [1, 3])
def test_one_call_answer_matches_the_layer_loop(tear, copies):
    dense, sources, counts, bounds = stack([4, 6, 5], copies, tear)
    sources[1] = None if copies == 1 else sources[1]
    for per_copy in ((), {0}, {1, 2}):
        assert_same_answer(dense, sources, counts, bounds, per_copy)


def test_empty_and_degenerate_stacks():
    assert_same_answer(np.zeros(0, dtype=np.int64), [], [], [0])
    assert_same_answer(np.zeros(0, dtype=np.int64), [None, None], [0, 0], [0, 0, 0])
    assert_same_answer(np.zeros(0, dtype=np.int64), [np.zeros(0, dtype=np.int64)], [0], [0, 0])
    dense, sources, counts, bounds = stack([3, 2], 2, ())
    assert_same_answer(dense, [None, None], [3, 2], bounds)
    assert_same_answer(dense.astype(np.int32), sources, counts, bounds, {1})
    # a row with no copy keeps net 0
    assert_same_answer(np.array([7, 7], dtype=np.int64), [np.array([0, 0], dtype=np.int64)], [3], [0, 2])


def test_answer_views_and_foreign_inputs():
    dense, sources, counts, bounds = stack([4, 4], 2, (1,))
    labels, torn = cppnets._rows_and_forks(dense, sources, counts, bounds, {0})
    assert np.shares_memory(labels[0], dense) and np.shares_memory(labels[1], dense)
    assert torn.dtype == np.bool_
    assert_same_answer(dense, tuple(sources), tuple(counts), tuple(bounds), frozenset({1}))
    assert_same_answer(dense, sources, counts, bounds, {1}, native=True)
    # int32 sources are ordinary too (the expansion keeps its rows as int32 where they fit)
    assert_same_answer(dense, [s.astype(np.int32) for s in sources], counts, bounds, native=True)
    # inputs outside the ordinary shapes are answered layer by layer, identically
    assert_same_answer(dense, sources, [counts[0], np.int64(counts[1])], bounds, native=False)
    assert_same_answer(dense.astype(">i8"), sources, counts, bounds, native=False)
    assert_same_answer(dense, sources, [True, counts[1]], bounds, native=False)
    assert_same_answer(dense, sources, [-1, counts[1]], bounds, native=False)


@pytest.mark.parametrize("faults", ["index", "size", "index_then_size", "size_then_index"])
def test_refusals_come_in_layer_order(faults):
    dense = np.arange(8, dtype=np.int64)
    good = np.array([0, 1, 2, 3], dtype=np.int64)
    bad_index = np.array([0, 1, 2, 9], dtype=np.int64)
    short = np.array([0, 1, 2], dtype=np.int64)
    layers = {"index": [bad_index, good], "size": [short, good],
              "index_then_size": [bad_index, short], "size_then_index": [short, bad_index]}[faults]
    assert_same_answer(dense, layers, [4, 4], [0, 4, 8])
    # a negative row count is not an ordinary input: the layer loop answers it, in order
    assert_same_answer(dense, [good, bad_index], [-1, 4], [0, 4, 8], native=False)
