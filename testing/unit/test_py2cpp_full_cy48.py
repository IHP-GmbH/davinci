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
"""Graph column admission, owned outputs and byte accounting on the CPU."""

import numpy as np
import pytest

import _gdsgen as gds
import davinci
from davinci import _kernel
from davinci.settings import settings

pytestmark = pytest.mark.host
I32 = np.iinfo(np.int32)


@pytest.fixture(autouse=True)
def cpu():
    before = settings.device
    try:
        settings.device = "cpu"
        _kernel.port_p5_bytes_copied(True)
        yield
    finally:
        _kernel.port_p5_bytes_copied(True)
        settings.device = before


class Columns:
    """Reference for the byte counters and integer column adapters at 67173255."""

    def __init__(self):
        self.bytes = dict(into=0, out_of=0, widened=0)

    def read(self, values):
        if values is None:
            return np.empty(0, np.int64)
        a = np.asarray(values)
        if a.ndim != 1:
            raise ValueError(f"ring stream: graph column must be 1-D, not {a.ndim}-D")
        if a.dtype == np.bool_:
            if not a.flags.c_contiguous:
                a = np.ascontiguousarray(a)
                self.bytes["into"] += a.nbytes
            return a.view(np.uint8)
        if a.size and a.dtype.kind not in "iu":
            raise TypeError(f"ring stream: graph column must hold integers, not {a.dtype}")
        if a.dtype in (np.int64, np.int32, np.uint8) and a.flags.c_contiguous:
            return a
        a = np.ascontiguousarray(a, dtype=np.int64)
        self.bytes["into"] += a.nbytes
        return a

    def copy(self, values):
        a = self.read(values).astype(np.int64, copy=True)
        self.bytes["into"] += a.nbytes
        return a

    def take(self, values, dtype=np.int64):
        a = np.asarray(values, dtype=np.int64)
        if a.dtype != np.dtype(dtype):
            a = a.astype(dtype)
            self.bytes["out_of"] += a.nbytes
        return a

    def gather(self, values, indices):
        a, take = self.read(values), self.read(indices)
        if np.any((take < 0) | (take >= len(a))):
            raise ValueError("gather: index out of range")
        return self.take(a[take])


def _same(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert actual.flags.c_contiguous and actual.flags.writeable
    np.testing.assert_array_equal(actual, expected)


def _check_counts(model):
    assert _kernel.port_p5_bytes_copied() == model.bytes
    assert _kernel.port_p5_bytes_copied(reset=True) == model.bytes
    assert _kernel.port_p5_bytes_copied() == Columns().bytes


@pytest.mark.parametrize("values,indices", [
    (None, None), (np.empty(0, dtype=object), []), (np.empty(0, dtype="S3"), []),
    ([99], [0, 0]), ([I32.min, I32.max, I32.min], np.array([2, 1, 0], np.uint8)),
    (np.array([2**64-1, 2**63], dtype=np.uint64), np.array([0, 1], dtype=np.int16)),
    (np.array([1, 0, 254, 0], dtype=np.uint8).view(bool), np.arange(4)),
    (np.array([True, False, False, True])[::-2], [0, 1]),
    (np.broadcast_to(np.int32(-31), (5,)), np.arange(4)[::-1]),
    (np.arange(11, dtype=">i4")[::-3], np.arange(4, dtype=">u4")),
    (np.arange(10, dtype=np.uint8)[1::3], np.array([0, 2], dtype=np.uint16)),
    (np.arange(8, dtype=np.int32)[::2], np.arange(4, dtype=np.int64)[::-1]),
    (np.ndarray((3,), dtype="i8", buffer=bytes(range(25)), offset=1), [2, 0]),
    (np.empty((2, 0), bool), [1.0]), (np.array([2.0]), np.array([[3]])),
    (42, [2.0]), (np.array([1], dtype=object), [["bad"]]), ([], [0]),
    (np.array([1, 2], dtype=">u2"), np.array([3.5])), (None, np.array([True])),
    (np.empty(0, dtype=[("x", "<i4"), ("y", "<i4")]), [[2]]),
])
def test_admission_order_values_and_byte_counts(values, indices):
    model = Columns()
    try:
        expected = model.gather(values, indices)
    except (TypeError, ValueError, IndexError) as exc:
        with pytest.raises(type(exc)) as caught:
            _kernel.port_p5_gather(values, indices)
        assert type(caught.value) is type(exc)
        assert str(caught.value) == str(exc)
    else:
        _same(_kernel.port_p5_gather(values, indices), expected)
    _check_counts(model)


@pytest.mark.parametrize("size", [0, 1, 7])
@pytest.mark.parametrize("force", [False, True])
def test_owned_int64_and_flag_outputs(size, force):
    model = Columns()
    labels = np.array([I32.min, I32.max, 0, -1, I32.max, I32.min, I32.min], np.int32)[:size]
    rows = np.array([0, 2, 0, 2, 5, 5, 6], np.uint32)[:size]
    nrows = 0 if size == 0 else size + 2
    values, source = model.read(labels), model.read(rows)
    expected = np.zeros(nrows, np.int64)
    expected[source] = values
    split = np.full(nrows, force, dtype=bool)
    split[source[expected[source] != values]] = True
    result = _kernel.port_p5_rows_and_forks(labels, rows, nrows, force)
    result_slices = [col[:] for col in result]
    del result, labels, rows
    for held, want in zip(result_slices, (model.take(expected), split)):
        _same(held, want)
        if held.size:
            held[0] = 1
            assert held[0] == 1
    _check_counts(model)


def _antenna(gate, metal):
    zero = np.zeros(len(gate), dtype=np.int32)
    return _kernel.port_p5_antenna_verdict(2, (gate, zero, 1, 0), (metal, zero, 1, 0), [], 1, threads=1)


@pytest.mark.parametrize("size", [0, 1, 5])
def test_copy_into_owned_operand_and_narrow_boolean_answer(size):
    model = Columns()
    a = np.array([1, 2, 3, 2, 2], dtype=">i2")[:size]
    b = np.array([10, 4, 7, 0, 8], dtype=np.uint16)[:size]
    zero = np.zeros(size, dtype=np.int32)
    gate = model.copy(a)
    model.copy(zero)
    metal = model.copy(b)
    model.copy(zero)
    expected = model.take((gate > 1) & (metal > 2 * gate), bool)
    _same(_antenna(a, b), expected)
    _check_counts(model)


def _lift(x, y):
    names = ("s_parent s_ref_cell s_ref_ct s_dx s_dy a_parent a_ref_cell a_ref_ct "
             "a_x a_y a_cols a_rows a_csx a_csy a_rsx a_rsy").split()
    plan = dict.fromkeys(names, np.empty(0, dtype=np.int64))
    plan.update(n_cells=1, level=[0], cell_of=[0], ct_angle=[0.0], ct_mag=[1.0], ct_mirror=[0])
    return _kernel.port_p5_lift_groups(plan, x, y, [len(x)], [0], [0], [0], threads=1)


@pytest.mark.parametrize("width", [np.int32, np.int64, np.uint8, np.int16, ">i4", ">u8"])
def test_coordinate_output_width(width):
    model = Columns()
    x = np.array([0, 8, 8, 0], dtype=width)
    y = np.array([-2, 301, 2, -2], dtype=np.int64)
    expected = [model.take(model.read(c), x.dtype) for c in (x, y)]
    out = _lift(x, y)
    _same(out[0], expected[0])
    _same(out[1], expected[1])
    _same(out[2], model.take([4]))
    _same(out[3], model.take([0]))
    _check_counts(model)


@pytest.mark.parametrize("width", [np.float64, object, "S3", np.int32])
def test_zero_vertex_result_has_requested_width(width):
    model = Columns()
    x = np.empty(0, width)
    out = _lift(x, [])
    _same(out[0], model.take(model.read(x), width))
    _same(out[1], model.take(model.read([]), width))
    _check_counts(model)


def test_all_counters_accumulate_and_reset_together():
    model = Columns()
    a = np.array([0, 1, 2], np.uint8)
    b = np.array([1, 2, 3], np.int32)
    _kernel.port_p5_interaction_groups(a, b, 4, threads=1)
    model.bytes["widened"] += (len(a) + 2 * len(b)) * np.dtype(np.int64).itemsize
    operand = np.array([1, 2], np.int16)
    zero = np.zeros(2, np.int32)
    _antenna(operand, operand)
    for value in (operand, zero, operand, zero):
        model.copy(value)
    model.take([False, False], bool)
    _check_counts(model)


def test_read_layer_token_and_first_stale_column(tmp_path):
    outer_with_hole = [(0, 0), (0, 20), (20, 20), (20, 0), (0, 0),
                       (5, 5), (15, 5), (15, 15), (5, 15), (5, 5)]
    path = tmp_path / "rows.gds"
    path.write_bytes(gds.library(gds.structure("TOP", gds.boundary(1, 0, outer_with_hole))))
    layout = davinci.Layout(str(path))
    layer = layout.read_layer(1, 0)
    col = layout._column_token(1, 0, "x")
    select = np.arange(layer.x.size, dtype=np.int64)[::-1].copy()
    expected = Columns().gather(layer.x, select)
    got = _kernel.port_p5_gather(col, select)
    assert layout._forget(1, 0, "polygon")
    with pytest.raises(RuntimeError) as caught:
        _kernel.port_p5_gather(col, np.empty((1, 1)))
    assert type(caught.value) is RuntimeError
    assert str(caught.value) == ("layer 1/0 has been forgotten -- its arrays viewed engine memory "
                                 "that is now released. Read it again to get a live layer.")
    _same(got, expected)
