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
"""The per-row meeting decision of an audited layer, against the stored body."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _cppmeets, _cpphier, _kernel

pytestmark = pytest.mark.host

TWINS = [[0, 0, 10, 10], [0, 0, 10, 10], [30, 0, 40, 20], [50, 0, 60, 10], [70, 0, 80, 10],
         [90, 0, 100, 10], [110, 0, 120, 10], [130, 0, 140, 10]]


# ----------------------------------------------------- the 67173255 body, as the oracle

def ref_decide_rows(view, theirs, rows, name, touching, negate=False):
    from davinci import _cpphier, _kernel
    from davinci.settings import settings

    if theirs.is_empty():
        return (rows if negate else rows[:0]), rows[:0]
    audit = view._haudit
    keep = audit.native.mask(rows)
    threads = int(settings.threads) if settings.threads is not None else 0
    try:
        bits = audit.impl.relate_images(*theirs.hull_and_hole_rings(), keep, threads=threads,
                                        touching=touching, wound=True)
    except ValueError:
        _cpphier._REFUSED[f"{name}: other not related"] += 1
        return None
    stored, flat, refused = audit.native.decide(
        rows, _kernel.p7_take(bits, rows), mode=1, negate=negate, share=_cpphier.MAX_FLAT_SHARE)
    if refused:
        _cpphier._REFUSED[f"{name}: most goes flat"] += 1
        return None
    return stored, flat


def ref_decide(native, rows, bits, negate, share):
    return native.decide(rows, _kernel.p7_take(bits, rows), mode=1, negate=negate, share=share)


# ------------------------------------------------------------------------------ fixtures

def audit_of(boxes):
    hierarchy = {"cell_count": 1, "tops": [0]}
    hierarchy.update({key: [] for key in (
        "s_parent", "s_child", "s_code", "s_x", "s_y", "a_parent", "a_child", "a_code",
        "a_x", "a_y", "a_cols", "a_rows", "a_cx", "a_cy", "a_rx", "a_ry")})
    cells = np.zeros(len(boxes), dtype=np.int64)
    x, y, sizes = _kernel.p7_box_rings(np.array(boxes, dtype=np.int64).reshape(-1, 4))
    audit = _kernel.HierMergeAudit(hierarchy, {"x": x, "y": y, "sizes": sizes, "cell": cells}, threads=1)
    return audit, _kernel.P7Rows(audit, cells)


def region_of_boxes(boxes, empty=False):
    x, y, sizes = _kernel.p7_box_rings(np.array(boxes, dtype=np.int64).reshape(-1, 4))
    return SimpleNamespace(is_empty=lambda: empty, hull_and_hole_rings=lambda: (x, y, sizes))


def outcome(fn, *args):
    try:
        got = fn(*args)
    except Exception as error:  # the comparison is of the class and the text
        return type(error), str(error)
    stored, flat, refused = got
    return "value", (np.asarray(stored).tolist(), np.asarray(flat).tolist(), bool(refused))


@pytest.fixture(autouse=True)
def counters(monkeypatch):
    monkeypatch.setattr(_cpphier, "_REFUSED", Counter())
    monkeypatch.setattr(_cpphier, "_ANSWERED", Counter())


class Spy:
    def __init__(self, monkeypatch):
        self.calls = 0
        real = _kernel.selection_decide_meets

        def spy(*args):
            self.calls += 1
            return real(*args)

        monkeypatch.setattr(_kernel, "selection_decide_meets", spy)


# --------------------------------------------------------------------------- the kernel

def test_pins_stored_flat_and_refused():
    _audit, native = audit_of(TWINS[:4])
    rows = native.clean()
    bits = np.array([3, 1, 1, 2], dtype=np.uint8)
    stored, flat, refused = _kernel.selection_decide_meets(native, rows, bits, False, 1.0)
    assert stored.tolist() == [2] and flat.tolist() == [0, 1] and not refused
    assert _kernel.selection_decide_meets(native, rows, bits, False, 0.49)[2]
    stored, flat, refused = _kernel.selection_decide_meets(native, rows, bits, True, 1.0)
    assert stored.tolist() == [3] and flat.tolist() == [0, 1] and not refused


@pytest.mark.parametrize("negate", [False, True])
@pytest.mark.parametrize("share", [1.0, 0.5, 0.0])
@pytest.mark.parametrize("order", ["clean", "reversed", "subset", "empty"])
def test_decision_matches_take_then_decide(negate, share, order):
    _audit, native = audit_of(TWINS)
    clean = np.asarray(native.clean())
    rows = {"clean": clean, "reversed": clean[::-1].copy(), "subset": np.array([5, 2, 3], dtype=np.int64),
            "empty": clean[:0]}[order]
    for seed in range(25):
        bits = np.random.default_rng(seed).integers(0, 8, size=11).astype(np.uint8)
        assert outcome(_kernel.selection_decide_meets, native, rows, bits, negate, share) == \
            outcome(ref_decide, native, rows, bits, negate, share), seed


@pytest.mark.parametrize("rows,length", [
    ([0, 1, 8], 8), ([0, -1], 8), ([9], 8), ([0, 0, 2], 8), ([0, 1, 2], 2), ([1, 99, 0, 0], 8), ([], 0)])
def test_refused_rows_have_the_base_class_and_text(rows, length):
    _audit, native = audit_of(TWINS)
    rows = np.array(rows, dtype=np.int64)
    bits = np.full(length, 2, dtype=np.uint8)
    got = outcome(_kernel.selection_decide_meets, native, rows, bits, False, 1.0)
    assert got == outcome(ref_decide, native, rows, bits, False, 1.0)


def test_a_row_outside_the_bits_is_refused_before_the_decision():
    _audit, native = audit_of(TWINS)
    # row 99 is outside the bits and also outside the audit: the gather's refusal comes first
    got = outcome(_kernel.selection_decide_meets, native, np.array([0, 99], dtype=np.int64),
                  np.zeros(8, dtype=np.uint8), False, 1.0)
    assert got == (IndexError, "row outside column")


@pytest.mark.parametrize("dtype", [np.uint8, np.bool_, np.int64])
def test_bit_dtypes(dtype):
    _audit, native = audit_of(TWINS[:4])
    rows = native.clean()
    bits = np.array([1, 1, 0, 1], dtype=dtype)
    assert outcome(_kernel.selection_decide_meets, native, rows, bits, False, 1.0) == \
        outcome(ref_decide, native, rows, bits, False, 1.0)


def test_a_team_sized_gather():
    n = 150_000
    _audit, native = audit_of([[20 * i, 0, 20 * i + 10, 10] for i in range(n)])
    rows = np.asarray(native.clean())[::-1].copy()
    bits = np.random.default_rng(3).integers(0, 3, size=n).astype(np.uint8)
    assert outcome(_kernel.selection_decide_meets, native, rows, bits, False, 1.0) == \
        outcome(ref_decide, native, rows, bits, False, 1.0)
    bad = rows.copy()
    bad[n // 2] = n
    assert outcome(_kernel.selection_decide_meets, native, bad, bits, False, 1.0) == \
        (IndexError, "row outside column")


# ------------------------------------------------------------------------ _decide_rows

def view_of(boxes, impl=None):
    audit, native = audit_of(boxes)
    return SimpleNamespace(_haudit=SimpleNamespace(native=native, impl=audit if impl is None else impl)), \
        np.asarray(native.clean())


def run(fn, *args):
    _cpphier._REFUSED.clear()
    got = fn(*args)
    return got, dict(_cpphier._REFUSED)


def same(got, want):
    assert got[1] == want[1]
    if want[0] is None:
        assert got[0] is None
    else:
        assert [np.asarray(c).tolist() for c in got[0]] == [np.asarray(c).tolist() for c in want[0]]
        assert [np.asarray(c).dtype for c in got[0]] == [np.asarray(c).dtype for c in want[0]]


REGIONS = {"cuts": [[25, -5, 45, 15]], "covers": [[-5, -5, 75, 25]], "far": [[500, 0, 510, 10]],
           "two": [[0, 0, 5, 5], [55, 0, 65, 10]]}


@pytest.mark.parametrize("region", sorted(REGIONS))
@pytest.mark.parametrize("touching", [False, True])
@pytest.mark.parametrize("negate", [False, True])
@pytest.mark.parametrize("share", [1.0, 0.0])
def test_decide_rows_matches_the_stored_body(region, touching, negate, share, monkeypatch):
    monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", share)
    view, rows = view_of(TWINS)
    theirs = region_of_boxes(REGIONS[region])
    want = run(ref_decide_rows, view, theirs, rows, "outside", touching, negate)
    spy = Spy(monkeypatch)
    got = run(_cppmeets._decide_rows, view, theirs, rows, "outside", touching, negate)
    same(got, want)
    assert spy.calls == 1


CRAFTED = np.array([3, 1, 1, 2, 2, 1, 4, 2], dtype=np.uint8)


@pytest.mark.parametrize("negate", [False, True])
@pytest.mark.parametrize("share", [1.0, 0.1])
def test_decide_rows_on_a_relation_with_images_on_both_sides(negate, share, monkeypatch):
    monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", share)
    impl = SimpleNamespace(relate_images=lambda *args, **kwargs: CRAFTED)
    view, rows = view_of(TWINS, impl=impl)
    theirs = region_of_boxes(REGIONS["cuts"])
    want = run(ref_decide_rows, view, theirs, rows, "not_outside", False, negate)
    spy = Spy(monkeypatch)
    got = run(_cppmeets._decide_rows, view, theirs, rows, "not_outside", False, negate)
    same(got, want)
    assert spy.calls == 1
    if share == 1.0:
        assert got[0] is not None and got[0][1].tolist() == [0, 1] and got[0][0].size
    else:
        assert got == (None, {"not_outside: most goes flat": 1})


@pytest.mark.parametrize("negate", [False, True])
def test_decide_rows_empty_region_skips_the_native_call(negate, monkeypatch):
    view, rows = view_of(TWINS)
    theirs = region_of_boxes([[0, 0, 1, 1]], empty=True)
    spy = Spy(monkeypatch)
    want = run(ref_decide_rows, view, theirs, rows, "x", False, negate)
    same(run(_cppmeets._decide_rows, view, theirs, rows, "x", False, negate), want)
    assert spy.calls == 0


def test_decide_rows_unrelated_region_is_refused_before_the_decision(monkeypatch):
    def refuse(*args, **kwargs):
        raise ValueError("rings run both ways")

    view, rows = view_of(TWINS, impl=SimpleNamespace(relate_images=refuse))
    theirs = region_of_boxes(REGIONS["cuts"])
    spy = Spy(monkeypatch)
    want = run(ref_decide_rows, view, theirs, rows, "interacting", True, False)
    got = run(_cppmeets._decide_rows, view, theirs, rows, "interacting", True, False)
    same(got, want)
    assert got == (None, {"interacting: other not related": 1}) and spy.calls == 0
