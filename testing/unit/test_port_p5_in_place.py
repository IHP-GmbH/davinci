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
"""The p5 binding reads its input columns in place and hands its answers back without a copy (W324: counted).

1.2.0's numpy bodies read their arrays where they lay. The port's binding had copied every input column into a
std::vector (an int32 one widened to int64) and every answer back into numpy, and the extraction record copied
its columns once more into native storage. ``port_p5_bytes_copied`` counts what the binding still copies in and
out, and what a kernel widens; for int32 and int64 input on the stack extension's paths all three are zero.
"""

import numpy as np
import pytest

from davinci import _kernel as core
from davinci import cppnets


@pytest.fixture
def copied():
    """The binding's byte counters, zeroed before the test; read them by calling the fixture."""
    core.port_p5_bytes_copied(reset=True)
    return lambda: core.port_p5_bytes_copied(reset=True)


NOTHING = {"into": 0, "out_of": 0, "widened": 0}


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_rows_and_forks_reads_its_columns_in_place(dtype, copied):
    """``_rows_and_forks``: 1.2.0's scatter (a row takes one copy's net; torn where a copy disagrees), with no byte
    copied into or out of the binding and none widened."""
    rng = np.random.default_rng(3)
    dense = rng.integers(0, 5, 400).astype(dtype)
    src = [rng.integers(0, 60, 150).astype(dtype), None, rng.integers(0, 90, 150).astype(dtype)]
    counts, cbounds = [60, 100, 90], [0, 150, 250, 400]
    labels, torn = cppnets._rows_and_forks(dense, src, counts, cbounds)
    assert copied() == NOTHING
    flags = []
    for k, s in enumerate(src):  # loop-ok: oracle
        mine = dense[cbounds[k]:cbounds[k + 1]].astype(np.int64)
        if s is None:
            np.testing.assert_array_equal(labels[k], mine)
            flags.append(np.zeros(counts[k], bool))
            continue
        row = np.zeros(counts[k], np.int64)
        row[s] = mine
        split = np.zeros(counts[k], bool)
        split[s[row[s] != mine]] = True
        np.testing.assert_array_equal(labels[k], row if not split.any() else mine)
        flags.append(split)
    assert torn.dtype == bool
    np.testing.assert_array_equal(torn, np.concatenate(flags))


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_merged_nets_reads_its_columns_in_place(dtype, copied):
    """``_merged_nets`` (the join's extension): the known answer, with no byte copied or widened."""
    old = np.array([0, 1, 0, 2], dtype=dtype)
    sub = np.array([0, 0, 0, 1], dtype=dtype)
    new_streams = [(np.zeros(8, dtype), np.zeros(8, dtype), np.array([4, 4], dtype=np.int64))]
    got, remap, count = cppnets._merged_nets(old, np.array([0, 2, 4]), 3, sub, {0: 0, 2: 2}, new_streams, 2)
    assert copied() == NOTHING
    assert count == 3
    assert got.tolist() == [0, 0, 0, 1, 0, 2]
    assert remap.tolist() == [0, 0, 1]


def test_retain_record_holds_the_extraction_columns(copied):
    """``retain_record``: the record's columns are held, not copied -- each shares the engine array's memory."""
    from davinci._port_p5_cmds import retain_record

    comp = np.arange(1000, dtype=np.int64) % 7
    torn = np.zeros(300, dtype=bool)
    bounds = np.array([0, 300, 1000], dtype=np.int64)
    net_frame = np.full(7, 3, dtype=np.int64)
    source = np.arange(500, dtype=np.int32)
    record = retain_record({"comp": comp, "frame": np.broadcast_to(np.int64(3), (1000,)), "bounds": bounds,
                            "torn": torn, "net_frame": net_frame, "torn_sources": {1: source}})
    assert copied() == NOTHING
    for name, array in (("comp", comp), ("torn", torn), ("bounds", bounds), ("net_frame", net_frame)):
        assert np.shares_memory(np.asarray(record[name]), array), name
    assert np.shares_memory(np.asarray(record["torn_sources"][1]), source)
    assert np.asarray(record["frame"]).strides == (0,)


def test_an_int32_stream_is_read_at_its_own_width(copied):
    """Coordinates at the stream's width: an int32 ring stream gathers, measures and labels with no byte copied
    or widened, and answers what the int64 stream does."""
    x = np.array([0, 10, 10, 0, 20, 30, 30, 20], dtype=np.int32)
    y = np.array([0, 0, 10, 10, 0, 0, 5, 5], dtype=np.int32)
    sizes = np.array([4, 4], dtype=np.int64)
    taken = core.port_p5_take_rings(x, y, sizes, np.array([1, 0], dtype=np.int32))
    areas = core.port_p5_ring_areas(x, y, sizes)
    assert copied() == NOTHING
    wide = [np.asarray(c, dtype=np.int64) for c in (x, y, sizes)]
    for got, want in zip(taken, core.port_p5_take_rings(*wide, np.array([1, 0]))):  # loop-ok: three columns
        np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(areas, core.port_p5_ring_areas(*wide))
    assert areas.tolist() == [100, 50]


def test_a_copy_is_counted_where_the_binding_still_makes_one(copied):
    """What is not int32 / int64 / bool, or not contiguous, is copied once -- and counted; a kernel that needs
    int64 memory widens an int32 column at its own call, also counted."""
    labels = np.arange(10, dtype=np.int16)
    core.port_p5_rows_and_forks(labels, np.arange(10, dtype=np.int64), 10)
    assert copied()["into"] == labels.size * 8
    strided = np.arange(20, dtype=np.int64)[::2]
    core.port_p5_rows_and_forks(strided, np.arange(10, dtype=np.int64), 10)
    assert copied()["into"] == strided.size * 8
    a, b = np.array([0, 1], dtype=np.int32), np.array([1, 2], dtype=np.int32)
    got = core.port_p5_interaction_groups(a, b, 3)
    # edge_components reads int64 pair memory (a and b widened at that call), and the result owns its indices (b)
    assert copied() == {"into": 0, "out_of": 0, "widened": (a.size + 2 * b.size) * 8}
    assert got["group_of"].tolist() == [0, 0, 0]


def test_an_answer_is_viewed_over_the_native_buffer():
    """An answer is a numpy array over the C++ vector it came in (no copy back), writable, alive past the call."""
    import gc

    got = core.port_p5_ring_starts(np.array([3, 4, 5], dtype=np.int32))
    assert not got.flags.owndata and got.flags.writeable and got.dtype == np.int64
    gc.collect()
    assert got.tolist() == [0, 3, 7, 12]
    got[0] = 1
    assert got[0] == 1
