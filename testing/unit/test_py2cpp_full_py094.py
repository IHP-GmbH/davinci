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
"""Attribution columns of the shape generator against the 1.2.0 NumPy bodies."""


import numpy as np
import pytest

from davinci import _kernel
from davinci import _native_builders as builders

pytestmark = pytest.mark.host


def _top_variant(plan):
    return int(plan["ident"][int(plan["top"])])


def _attributed(sizes, ctid, plan, generated):
    sizes = np.asarray(sizes).astype(np.int64, copy=False)
    if generated:
        return sizes, np.full(sizes.shape[0], _top_variant(plan), np.int64)
    if ctid is None or ctid.shape[0] != sizes.shape[0]:
        return None
    return sizes, np.asarray(ctid).astype(np.int64, copy=False)


@pytest.mark.parametrize("top", [0, 2, -1, -3])
@pytest.mark.parametrize("dtype", ["i4", "i8", "u4"])
def test_top_variant_matches_indexing(top, dtype):
    plan = {"ident": np.array([7, 9, 2**31 - 5], dtype), "top": top}
    assert builders.top_variant(plan) == _top_variant(plan)


@pytest.mark.parametrize("top", [3, -4])
def test_top_variant_out_of_range_is_index_error(top):
    plan = {"ident": np.array([7, 9, 4], "i8"), "top": top}
    with pytest.raises(IndexError) as want:
        _top_variant(plan)
    with pytest.raises(IndexError) as got:
        builders.top_variant(plan)
    assert str(got.value) == str(want.value)


@pytest.mark.parametrize("sizes", [[], [4], [0, 4, 3, 0, 2**31 - 1]])
@pytest.mark.parametrize("generated", [True, False])
@pytest.mark.parametrize("dtype", ["i4", "i8", "u4"])
def test_attributed_columns_match(sizes, generated, dtype):
    plan = {"ident": np.array([5, 6, 8], "i8"), "top": 1}
    sizes = np.array(sizes, "i8")
    ctid = None if generated else np.arange(len(sizes), dtype=dtype) + 1
    want = _attributed(sizes, ctid, plan, generated)
    got = _kernel.generate_attributed(sizes, ctid, plan["ident"], plan["top"])
    assert got[0].dtype == got[1].dtype == np.int64
    assert got[0].tolist() == want[0].tolist() and got[1].tolist() == want[1].tolist()


def test_attributed_columns_refuse_length_mismatch():
    plan = {"ident": np.array([5, 6], "i8"), "top": 0}
    assert _kernel.generate_attributed(np.array([3, 3], "i8"), np.array([1], "u4"), plan["ident"], 0) is None
    assert _kernel.generate_attributed(np.array([], "i8"), np.array([1], "u4"), plan["ident"], 0) is None


@pytest.mark.parametrize("values", [[], [0], [1, 2**32 - 1, 7, 2**31]])
def test_owner_columns_cast_like_astype(values):
    sizes = np.array(values[::-1], "i8")
    ctid = np.array(values, "i8")
    column, counts = _kernel.generate_owner_columns(sizes, ctid)
    assert column.dtype == counts.dtype == np.uint32
    assert column.tolist() == ctid.astype(np.uint32).tolist()
    assert counts.tolist() == sizes.astype(np.uint32).tolist()


@pytest.mark.parametrize("values", [[-1, 5], [2**33 + 5, 1], [1, 2**32]])
def test_owner_columns_refuse_what_astype_wrapped(values):
    outside, fits = np.array(values, "i8"), np.array([1] * len(values), "i8")
    with pytest.raises(OverflowError, match="^variants holds a value outside uint32$"):
        _kernel.generate_owner_columns(outside, outside)
    with pytest.raises(OverflowError, match="^sizes holds a value outside uint32$"):
        _kernel.generate_owner_columns(outside, fits)


@pytest.mark.parametrize("values", [[1, 2**63 - 1], [1, 2**63], [2**64 - 1, 5]])
def test_owner_columns_refuse_uint64_past_uint32(values):
    column = np.array(values, "u8")
    with pytest.raises(OverflowError, match="^variants holds a value outside uint32$"):
        _kernel.generate_owner_columns(column, column)
    fits = np.array([7, 2**32 - 1], "u8")
    got, counts = _kernel.generate_owner_columns(fits, fits)
    assert got.tolist() == counts.tolist() == [7, 2**32 - 1]


def test_attributed_columns_refuse_uint64_above_int64():
    ident = np.array([1], "i8")
    with pytest.raises(OverflowError):
        _kernel.generate_attributed(np.array([1, 2**63], "u8"), np.array([0, 0], "i8"), ident, 0)
    with pytest.raises(OverflowError):
        _kernel.generate_attributed(np.array([1, 2], "i8"), np.array([0, 2**63], "u8"), ident, 0)
    got = _kernel.generate_attributed(np.array([1, 2**63 - 1], "u8"), None, ident, 0)
    assert got[0].tolist() == [1, 2**63 - 1] and got[1].tolist() == [1, 1]


def test_matching_dtype_columns_are_returned_uncopied():
    ident = np.array([1], "i8")
    sizes, variants = np.array([3, 4], "i8"), np.array([7, 8], "i8")
    got = _kernel.generate_attributed(sizes, variants, ident, 0)
    assert np.shares_memory(got[0], sizes) and np.shares_memory(got[1], variants)
    column, counts = np.array([3, 4], "u4"), np.array([7, 8], "u4")
    got = _kernel.generate_owner_columns(counts, column)
    assert np.shares_memory(got[0], column) and np.shares_memory(got[1], counts)
    strided = np.arange(8, dtype="i8")[::2]
    got = _kernel.generate_attributed(strided, strided, ident, 0)
    assert not np.shares_memory(got[0], strided) and got[0].tolist() == strided.tolist()


def test_big_endian_columns_are_converted():
    ident = np.array([1], "i8")
    sizes = np.array([3, 4], ">i8")
    got = _kernel.generate_attributed(sizes, sizes, ident, 0)
    assert got[0].dtype == np.int64 and got[0].tolist() == [3, 4] and got[1].tolist() == [3, 4]
    column = np.array([3, 4], ">u4")
    got = _kernel.generate_owner_columns(column, column)
    assert got[0].dtype == np.uint32 and got[0].tolist() == [3, 4] and got[1].tolist() == [3, 4]
