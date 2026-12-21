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
"""Uniform vertex counts and the stored-polygon selection helpers, against the stored bodies."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _cpphier as hier, _cpphier_polygons as polys, _kernel
from davinci.cpproute import CppLayer
from test_py2cpp_full_py048 import cpu, outcome  # noqa: F401 - cpu is an autouse fixture

pytestmark = pytest.mark.host


# ----------------------------------------------------- the 67173255 bodies, as the oracle

def ref_sizes(layer):
    if not (layer._hier_usable() and hier._PARTIAL[0]) or layer._hjoin is not None \
            or hier._HANDLE_SLOT.__get__(layer, CppLayer) is not None:
        return CppLayer.sizes.fget(layer)
    counts = layer._haudit.impl.polygon_vertex_counts(layer._hier_present())
    if layer._hpart is not None:
        counts = _kernel.p7_concat((counts, layer._hpart._cpp_region().rings()[2]))
    if not _kernel.p7_all_equal(counts, int(counts[0]) if counts.size else 0):
        polys._refuse("sizes", "mixed vertex counts require route row order", layer)
        return CppLayer.sizes.fget(layer)
    hier._ANSWERED["sizes"] += 1
    return _kernel.facade_sequence(layer.size, value=int(counts[0]) if counts.size else 0)


def ref_select(layer, rows):
    if layer._hier_usable() and hier._PARTIAL[0] and layer._hjoin is None \
            and isinstance(rows, (np.ndarray, list, tuple, _kernel._P3Column)):
        checked = _kernel.port_p3_checked(layer.size, rows)
        if len(checked) == 0:
            hier._ANSWERED["select"] += 1
            return layer._hier_subset(checked, None)
        if len(checked) == layer.size:
            hier._ANSWERED["select"] += 1
            return layer._hier_subset(layer._hier_rows(), layer._hpart)
        polys._refuse("select", "selection depends on placed row order", layer)
    return CppLayer.select(layer, rows)


@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    monkeypatch.setattr(hier, "_HANDLE_SLOT", SimpleNamespace(__get__=lambda *args: None))
    monkeypatch.setattr(hier, "_REFUSED", Counter())
    monkeypatch.setattr(hier, "_ANSWERED", Counter())
    monkeypatch.setattr(CppLayer, "sizes", property(lambda self: np.array([3, 4], dtype=np.int64)))
    monkeypatch.setattr(CppLayer, "select", lambda self, rows: ("route", repr(rows)))
    monkeypatch.setattr("davinci._flatlog.note", lambda layer, reason: None)


def make_layer(counts, part, usable=True, join=None, size=6):
    audit = SimpleNamespace(polygon_vertex_counts=lambda present: np.asarray(counts, dtype=np.int64))
    fragment = None if part is None else SimpleNamespace(_cpp_region=lambda: SimpleNamespace(
        rings=lambda: (None, None, np.asarray(part, dtype=np.int64))))
    return SimpleNamespace(
        _hier_usable=lambda: usable, _hjoin=join, size=size, _hier_present=lambda: None,
        _haudit=SimpleNamespace(impl=audit), _hpart=fragment, _hier_rows=lambda: "ROWS",
        _hier_subset=lambda rows, part: ("subset", np.asarray(rows).tolist(), part))


def run(fn, *args):
    hier._REFUSED.clear()
    hier._ANSWERED.clear()
    got = outcome(fn, *args)
    return got, dict(hier._REFUSED), dict(hier._ANSWERED)


def same_answer(got, want):
    assert got[1:] == want[1:]
    assert got[0][0] == want[0][0]
    if isinstance(want[0][1], np.ndarray):
        assert got[0][1].dtype == want[0][1].dtype
        np.testing.assert_array_equal(got[0][1], want[0][1])
    else:
        assert got[0][1] == want[0][1]


class Spy:
    """Counts the native calls a test expects."""

    def __init__(self, monkeypatch):
        self.calls = 0
        real = _kernel.selection_uniform_counts

        def spy(*args):
            self.calls += 1
            return real(*args)

        monkeypatch.setattr(_kernel, "selection_uniform_counts", spy)


COUNT_CASES = [
    ([], None, 0), ([], None, 3), ([], [], 2), ([4], None, 1), ([4], [], 1), ([4, 4], [4], 3), ([3, 4], None, 2),
    ([4], [3], 2), ([], [3], 1), ([], [3, 3], 2), ([], [3, 4], 2), ([4, 4, 4], [4, 4, 5], 6), ([0, 0], [0], 3),
    ([7], None, 5), ([5, 5], [5, 5], 4),
]


@pytest.mark.parametrize("counts,part,size", COUNT_CASES)
def test_sizes_match_the_stored_body(counts, part, size, monkeypatch):
    layer = make_layer(counts, part, size=size)
    want = run(ref_sizes, layer)
    spy = Spy(monkeypatch)
    got = run(polys.sizes, layer)
    same_answer(got, want)
    assert spy.calls == 1
    uniform = len({*counts, *(part or [])}) <= 1
    assert ("sizes" in got[2]) == uniform and bool(got[1]) == (not uniform)


@pytest.mark.parametrize("usable,join", [(False, None), (True, object())])
def test_sizes_refused_before_the_native_call(usable, join, monkeypatch):
    layer = make_layer([4], None, usable=usable, join=join)
    spy = Spy(monkeypatch)
    same_answer(run(polys.sizes, layer), run(ref_sizes, layer))
    assert spy.calls == 0


def test_sizes_partial_switch_off(monkeypatch):
    monkeypatch.setattr(hier, "_PARTIAL", [False])
    layer = make_layer([4], None)
    same_answer(run(polys.sizes, layer), run(ref_sizes, layer))


def test_sizes_handle_slot_set(monkeypatch):
    monkeypatch.setattr(hier, "_HANDLE_SLOT", SimpleNamespace(__get__=lambda *args: object()))
    layer = make_layer([4], None)
    same_answer(run(polys.sizes, layer), run(ref_sizes, layer))


# ------------------------------------------------------------------- the native kernel alone

INT_DTYPES = [np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64]


@pytest.mark.parametrize("dtype", INT_DTYPES)
@pytest.mark.parametrize("big", [False, True])
def test_kernel_dtypes_and_team(dtype, big):
    n = 200_000 if big else 9
    first = np.full(n, 4, dtype=dtype)
    second = np.full(n + 1, 4, dtype=dtype)
    got = _kernel.selection_uniform_counts(first, second, 7)
    assert got.dtype == np.int64 and got.tolist() == [4] * 7
    for column in (first, second):
        for at in (0, column.size // 2, column.size - 1):
            old = column[at]
            column[at] = 5
            assert _kernel.selection_uniform_counts(first, second, 7) is None
            column[at] = old
    assert _kernel.selection_uniform_counts(first, None, 2).tolist() == [4, 4]
    assert _kernel.selection_uniform_counts(first[:0], second, 2).tolist() == [4, 4]


def test_kernel_strided_and_zero_value():
    base = np.array([[9, 4], [8, 4], [7, 4]], dtype=np.int64)
    assert _kernel.selection_uniform_counts(base[:, 1], None, 3).tolist() == [4, 4, 4]
    assert _kernel.selection_uniform_counts(base[:, 0], None, 3) is None
    assert _kernel.selection_uniform_counts(np.zeros(0, dtype=np.int64), None, 2).tolist() == [0, 0]
    assert _kernel.selection_uniform_counts(np.zeros(3, dtype=np.int64), None, 0).tolist() == []
    big_endian = np.array([4], dtype=">i8")
    assert _kernel.selection_uniform_counts(big_endian, big_endian, 1).tolist() == [4]


def test_kernel_value_outside_the_narrow_type():
    # 300 does not fit uint8 and -1 is not 255, so a uint8 column cannot equal either.
    assert _kernel.selection_uniform_counts(np.array([300], dtype=np.int64), np.array([44], dtype=np.uint8), 1) is None
    assert _kernel.selection_uniform_counts(np.array([-1], dtype=np.int64), np.array([255], dtype=np.uint8), 1) is None


def test_kernel_refuses_a_float_column():
    bad = np.array([1.0])
    with pytest.raises(ValueError, match="expected an integer column"):
        _kernel.selection_uniform_counts(np.array([4]), bad, 1)
    with pytest.raises(ValueError, match="expected an integer column"):
        _kernel.selection_uniform_counts(bad, None, 1)


def test_kernel_refuses_a_dtype_the_column_admission_lacks():
    # float32 is not a column type of the shared admission; its own refusal comes first.
    bad = np.array([4, 4], dtype=np.float32)
    for args in ((np.array([4]), bad, 1), (bad, None, 1)):
        with pytest.raises(TypeError, match="expected a one-dimensional numeric column"):
            _kernel.selection_uniform_counts(*args)


def test_kernel_first_fault_is_the_type_check():
    with pytest.raises(ValueError, match="expected an integer column"):
        _kernel.selection_uniform_counts(np.array([2**63], dtype=np.uint64), np.array([1.0]), 1)


def test_kernel_count_above_int64():
    with pytest.raises(OverflowError):
        _kernel.selection_uniform_counts(np.array([2**63], dtype=np.uint64), None, 1)


# ------------------------------------------------------------------ the kept bodies

@pytest.mark.parametrize("usable,partial", [(True, True), (False, True), (True, False)])
def test_usable_and_refuse(usable, partial, monkeypatch):
    monkeypatch.setattr(hier, "_PARTIAL", [partial])
    layer = SimpleNamespace(_hier_usable=lambda: usable)
    assert polys._usable(layer, "x") is (usable and partial)
    assert dict(hier._REFUSED) == ({} if usable and partial else {"x: hierarchy or partial switch off": 1})


@pytest.mark.parametrize("rows", [
    [], [0, 1, 2, 3, 4, 5], [1, 3], (0, 1, 2, 3, 4, 5), np.array([], dtype=np.int64), np.arange(6)[::-1].copy(),
    np.array([0, 0, 1, 2, 3, 4, 5]), [7], [-1], [0.5], np.array([True, False]), "text", None, {1: 2}, 5,
])
@pytest.mark.parametrize("usable", [True, False])
def test_select_matches_the_stored_body(rows, usable):
    layer = make_layer([4], None, usable=usable)
    layer._hpart = "PART"
    same_answer(run(polys.select, layer, rows), run(ref_select, layer, rows))


def test_select_pins_each_branch():
    layer = make_layer([4], None)
    none = run(polys.select, layer, [])
    every = run(polys.select, layer, list(range(6)))
    some = run(polys.select, layer, [1, 2])
    assert none[0][1] == ("subset", [], None) and none[2] == {"select": 1}
    assert every[0][1] == ("subset", "ROWS", None) and every[2] == {"select": 1}
    assert some[0][1][0] == "route" and some[1] == {"select: selection depends on placed row order": 1}


def test_select_with_a_join_goes_to_the_route():
    layer = make_layer([4], None, join=object())
    same_answer(run(polys.select, layer, [1]), run(ref_select, layer, [1]))
