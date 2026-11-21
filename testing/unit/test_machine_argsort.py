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
"""The math interface's ArgSort (``src/kernel/machine/math.hpp``).

Row indices ordered by one to eight int64 key columns, ties by row: one
meaning on every backend, held here to numpy's stable ``lexsort``. The keys
are read in place -- separate columns, or the columns of one interleaved
row-major table (strided) -- and the order is uint32 or int64.
"""

import json
import time

import numpy as np
import pytest

from davinci import _kernel


@pytest.fixture(scope="module")
def router():
    """GPU off, no optional libraries: the CPU backend answers."""
    text, _ = _kernel.machine_probe(cache_mode="skip")
    return _kernel.machine_math_router(text, gpu="off", max_threads=4, scale=1 / 64,
                                       blas_libraries=[], graphblas_libraries=[])


def _reference(columns):
    """numpy's lexicographic order (stable; the first column most significant)."""
    return np.lexsort(tuple(reversed([np.asarray(c, dtype=np.int64) for c in columns]))) \
        if len(columns) > 1 else np.argsort(np.asarray(columns[0], dtype=np.int64), kind="stable")


@pytest.mark.parametrize("key_count", [1, 2, 3, 5, 8])
@pytest.mark.parametrize("wide", [False, True])
def test_order_equals_a_stable_lexicographic_sort(router, key_count, wide):
    """Few distinct values in the leading keys, so later keys and the row decide ties."""
    rng = np.random.default_rng(key_count)
    n = 300_000
    columns = [rng.integers(-3, 4, size=n) for _ in range(key_count - 1)]
    columns.append(rng.integers(-(1 << 62), 1 << 62, size=n))
    columns[0][::7] = np.iinfo(np.int64).min                    # extremes order correctly
    columns[-1][::11] = np.iinfo(np.int64).max
    order, ran = router.arg_sort(columns, wide=wide)
    assert ran == "cpu"
    assert order.dtype == (np.int64 if wide else np.uint32)
    assert np.array_equal(order.astype(np.int64), _reference(columns))


def test_strided_keys_read_in_place(router):
    """Interleaved (x, y) rows: the order by (y, x) without separating the columns."""
    rng = np.random.default_rng(3)
    rows = rng.integers(-1000, 1000, size=(200_000, 2))
    swapped = np.ascontiguousarray(rows[:, ::-1])
    order, _ = router.arg_sort(swapped)
    assert np.array_equal(order.astype(np.int64), _reference([rows[:, 1], rows[:, 0]]))


def test_equal_keys_keep_row_order_and_small_inputs(router):
    """All keys equal: the identity. Empty and one-row inputs."""
    order, _ = router.arg_sort([np.zeros(1000, dtype=np.int64)])
    assert np.array_equal(order, np.arange(1000, dtype=np.uint32))
    assert router.arg_sort([np.zeros(0, dtype=np.int64)])[0].size == 0
    assert router.arg_sort([np.array([5])])[0].tolist() == [0]
    with pytest.raises(ValueError):
        router.arg_sort([np.zeros(3), np.zeros(4)])
    with pytest.raises(ValueError):
        router.arg_sort([np.zeros(2)] * 9)


def test_the_cpu_form_is_calibrated_exact(router):
    """The CPU form is measured like every other op."""
    cost, = [c for c in json.loads(router.costs()) if c["op"] == "arg_sort" and c["backend"] == "cpu"]
    assert cost["measured"] and cost["exact"], cost


def test_ten_times_the_rows_costs_about_ten_times(router):
    """n log n, not worse: 10N against N (untimed, generous)."""
    rng = np.random.default_rng(9)

    def timed(n):
        keys = [rng.integers(0, 50, size=n), rng.integers(0, 1 << 40, size=n)]
        best = float("inf")
        for _ in range(3):
            began = time.perf_counter()
            router.arg_sort(keys)
            best = min(best, time.perf_counter() - began)
        return best

    small, large = timed(200_000), timed(2_000_000)
    assert large < 40 * max(small, 1e-3), (small, large)
