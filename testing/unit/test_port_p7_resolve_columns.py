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
"""Resolve cell gathering and exact output-width admission use native columns."""

from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _cppresolve, _kernel

pytestmark = pytest.mark.host


class _NoReduction(np.ndarray):
    """An oracle column that prevents Python from doing the old width reductions."""

    def min(self, *args, **kwargs):
        """Reject the former Python minimum reduction."""
        raise AssertionError("Python minimum executed")

    def max(self, *args, **kwargs):
        """Reject the former Python maximum reduction."""
        raise AssertionError("Python maximum executed")


@pytest.mark.parametrize("values,expected", [
    ([], True), ([0], True), ([-2**31, 2**31-1], True),
    ([-2**31-1], False), ([2**31], False), ([-2**63, 2**63-1], False),
])
def test_coordinate_width_closed_integer_range(values, expected):
    """Both axes use the asymmetric int32 range, including its negative endpoint."""
    zeros = np.zeros(len(values), dtype=np.int64)
    assert _kernel.p7_coordinates_fit(values, zeros, -2**31, 2**31-1) is expected
    assert _kernel.p7_coordinates_fit(zeros, values, -2**31, 2**31-1) is expected
    assert _kernel.p7_coordinates_fit(values, values, -2**63, 2**63-1)


def test_coordinate_width_validates_columns():
    """Mismatched lengths, ranks and reversed ranges fail before native reduction."""
    with pytest.raises(ValueError, match="columns differ"):
        _kernel.p7_coordinates_fit([0], [], 0, 1)
    with pytest.raises(ValueError, match="one-dimensional"):
        _kernel.p7_coordinates_fit([[0]], [[0]], 0, 1)
    with pytest.raises(ValueError, match="invalid coordinate range"):
        _kernel.p7_coordinates_fit([], [], 1, 0)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("endpoint", [-2**63, -2**31-1, -2**31, 0, 2**31-1, 2**31, 2**63-1])
def test_resolve_facade_calls_native_gather_and_width(monkeypatch, dtype, endpoint):
    """The facade preserves the old width refusal while delegating both row operations."""
    x, y, sizes, starts = np.array([0], dtype=dtype), np.array([0], dtype=dtype), [1], np.array([0, 1])
    layer = SimpleNamespace(_layout=object(), polygon_array=SimpleNamespace(cell_trans_id=[1]),
                            _host_row_vertices=lambda: (x, y, sizes, starts))
    plan = {"cell_of": np.array([7, 9]), "vq": [0], "vm": [0]}
    monkeypatch.setattr(_cppresolve, "operand_plan", lambda *_: plan)
    monkeypatch.setattr(_cppresolve, "halo_pairs", lambda *a, **k: ([], [], []))
    output = np.array([endpoint], dtype=np.int64).view(_NoReduction)
    calls, take, fits = [], _kernel.p7_take, _kernel.p7_coordinates_fit

    def resolved(_plan, rows, *args, **kwargs):
        assert rows["cell"].tolist() == [9]
        return output, output, sizes, [0], [0]

    def gather(*args):
        calls.append("gather")
        return take(*args)

    def width(*args):
        calls.append("width")
        return fits(*args)

    monkeypatch.setattr(_kernel, "resolve_rows", resolved)
    monkeypatch.setattr(_kernel, "p7_take", gather)
    monkeypatch.setattr(_kernel, "p7_coordinates_fit", width)
    got = _cppresolve.resolved(layer, 1)
    if dtype == np.int32 and not -2**31 <= endpoint <= 2**31-1:
        assert got is None
    else:
        assert got[0].dtype == dtype and got[0].tolist() == [endpoint]
        assert got[1].dtype == dtype and got[1].tolist() == [endpoint]
    assert calls == (["gather", "width"] if dtype == np.int32 else ["gather"])
