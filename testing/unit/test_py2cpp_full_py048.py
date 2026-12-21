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
"""Stored-row counts, tile reach and touch budget of the hierarchical read view."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _cpphier as hier, _kernel
from davinci.cpproute import CppLayer
from davinci.settings import settings
from test_port_p7_rows import _audit
from test_py2cpp_full_py042 import read, rectangle

pytestmark = pytest.mark.host

DISJOINT = [[0, 0, 10, 10], [20, 0, 30, 20], [40, 5, 60, 15], [70, 0, 71, 90]]
TWINS = [[0, 0, 10, 10], [0, 0, 10, 10], [30, 0, 40, 20], [50, 0, 60, 10]]


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(hier, "_ENABLED", [True])
    monkeypatch.setattr(hier, "_PARTIAL", [True])
    monkeypatch.setattr(hier, "_ROUTE_MODE", "force_hier")


def with_triangle():
    """An audit whose last stored row is a triangle, so not every row is a rectangle."""
    hierarchy = {"cell_count": 1, "tops": [0]}
    hierarchy.update({key: [] for key in (
        "s_parent", "s_child", "s_code", "s_x", "s_y", "a_parent", "a_child", "a_code",
        "a_x", "a_y", "a_cols", "a_rows", "a_cx", "a_cy", "a_rx", "a_ry")})
    x, y, sizes = _kernel.p7_box_rings(np.array([[0, 0, 10, 10]], dtype=np.int64))
    x = np.concatenate([np.asarray(x), [100, 100, 110]]).astype(np.int64)
    y = np.concatenate([np.asarray(y), [0, 10, 0]]).astype(np.int64)
    sizes = np.array([4, 3], dtype=np.int64)
    cells = np.zeros(2, dtype=np.int64)
    audit = _kernel.HierMergeAudit(hierarchy, {"x": x, "y": y, "sizes": sizes, "cell": cells}, threads=1)
    return audit, _kernel.P7Rows(audit, cells)


def words(values):
    return np.asarray(values, dtype=np.int64)


def outcome(fn, *args):
    try:
        return "value", fn(*args)
    except Exception as error:  # the comparison is of the class and the text
        return type(error), str(error)


def same(got, want):
    assert got[0] == want[0]
    if got[0] == "value":
        assert got[1] == want[1] and type(got[1]) is type(want[1])
    else:
        assert got[1] == want[1]


# ----------------------------------------------------- the 67173255 bodies, as the oracle

def ref_count(impl, native, rows):
    stats = impl.stats()
    return native.images(rows) if stats["twins"] == 0 and stats["ties"] == 0 else None


def ref_tile(native, rows, d, square):
    if not native.rectangles(rows):
        return None
    reach = 2 * d if square else d
    halo = reach + 1 + native.max_span(rows)
    return reach, halo, math.isqrt(2 * d * d) + 2 if square else d + 1


def ref_touch(impl, native, rows, loose, reach, cap):
    keep = native.mask(rows)
    grown = _kernel.p7_grown_boxes(loose, reach)
    found = impl.placed_rows_touching(grown, keep, cap=cap)
    return found.shape[0] > cap


# ------------------------------------------------------------------------------- count

@pytest.mark.parametrize("boxes", [DISJOINT, TWINS])
@pytest.mark.parametrize("rows", [[], [0], [3, 1], [0, 1, 2, 3], [2, 2]])
def test_count_plan_matches_the_stored_body(boxes, rows):
    audit, native = _audit(boxes)
    got = outcome(_kernel.hier_count_plan, audit, native, words(rows))
    same(got, outcome(ref_count, audit, native, words(rows)))
    assert (got[1] is None) == (boxes is TWINS)


def test_count_plan_refuses_in_the_bodys_order():
    audit, native = _audit(DISJOINT)
    for rows in ([9], [-1], [0, 4]):
        same(outcome(_kernel.hier_count_plan, audit, native, words(rows)),
             outcome(ref_count, audit, native, words(rows)))
    # a twin audit never reads the rows
    twins, native = _audit(TWINS)
    assert _kernel.hier_count_plan(twins, native, words([9])) is None


def test_count_plan_keeps_a_substituted_decision_owner():
    audit, native = _audit(DISJOINT)
    stub = SimpleNamespace(images=lambda rows: 77)
    got = _kernel.hier_count_plan(SimpleNamespace(stats=lambda: {"twins": 0, "ties": 0}), stub, words([0]))
    assert got == 77
    assert _kernel.hier_count_plan(SimpleNamespace(stats=lambda: {"twins": 0, "ties": 1}), stub, words([0])) is None
    assert _kernel.hier_count_plan(audit, native, words([0, 1])) == native.images(words([0, 1]))


# ------------------------------------------------------------------------------- tiles

@pytest.mark.parametrize("d", [0, 1, 7, 150, 1 << 30, (1 << 40) - 1, 1 << 40, 1 << 62, -3])
@pytest.mark.parametrize("square", [False, True])
@pytest.mark.parametrize("rows", [[], [0], [1, 3], [0, 1, 2, 3]])
def test_tile_plan_matches_the_stored_body(d, square, rows):
    audit, native = _audit(DISJOINT)
    got = outcome(_kernel.hier_tile_plan, native, words(rows), d, square)
    want = outcome(ref_tile, native, words(rows), d, square)
    same(got, want)
    if got[0] == "value":
        assert all(type(v) is int for v in got[1])


@pytest.mark.parametrize("d", [0, 12, 1 << 30])
@pytest.mark.parametrize("square", [False, True])
def test_tile_plan_refuses_a_row_that_is_not_a_rectangle(d, square):
    _, native = with_triangle()
    assert _kernel.hier_tile_plan(native, words([0, 1]), d, square) is None
    assert _kernel.hier_tile_plan(native, words([1]), d, square) is None
    same(outcome(_kernel.hier_tile_plan, native, words([0]), d, square), outcome(ref_tile, native, words([0]), d, square))


def test_tile_plan_square_root_is_exact_around_perfect_squares():
    _, native = _audit(DISJOINT)
    for d in list(range(0, 300)) + [(1 << 30) - 1, 1 << 30, 3_037_000_499, 3_037_000_500, (1 << 39) + 12345]:
        got = _kernel.hier_tile_plan(native, words([0]), d, True)
        assert got == ref_tile(native, words([0]), d, True), d


def test_tile_plan_with_the_widest_rows_the_audit_admits():
    _, native = _audit([[-(1 << 59), 0, (1 << 59), 10]])
    for d in (1, 1 << 39):
        for square in (False, True):
            same(outcome(_kernel.hier_tile_plan, native, words([0]), d, square),
                 outcome(ref_tile, native, words([0]), d, square))
    got = _kernel.hier_tile_plan(native, words([0]), (1 << 40) - 1, True)
    assert got == ref_tile(native, words([0]), (1 << 40) - 1, True)


def test_tile_plan_errors_follow_the_rectangles_check_first():
    _, native = _audit(DISJOINT)
    for rows in ([9], [-1]):
        same(outcome(_kernel.hier_tile_plan, native, words(rows), 5, False),
             outcome(ref_tile, native, words(rows), 5, False))


# --------------------------------------------------------------------- the touch budget

LOOSE = [[0, 0, 10, 10], [200, 200, 210, 210], [18, 0, 19, 5], [-1000, -1000, 1000, 1000]]


@pytest.mark.parametrize("rows", [[0, 1, 2, 3], [1, 3], [], [0]])
@pytest.mark.parametrize("loose", [LOOSE[:1], LOOSE[1:2], LOOSE[2:3], LOOSE[3:], LOOSE])
@pytest.mark.parametrize("reach", [0, 1, 10, 25, -5])
@pytest.mark.parametrize("cap", [0, 1, 2, 100_000])
def test_touch_budget_matches_the_stored_body(rows, loose, reach, cap):
    audit, native = _audit(DISJOINT)
    boxes = words(loose).reshape(-1, 4)
    got = outcome(_kernel.hier_touch_exceeds, audit, native, words(rows), boxes, reach, cap)
    same(got, outcome(ref_touch, audit, native, words(rows), boxes, reach, cap))


def test_touch_budget_counts_each_image_a_placement_gives():
    hierarchy = {"cell_count": 2, "tops": [0], "s_parent": [0, 0, 0], "s_child": [1, 1, 1],
                 "s_code": [0, 0, 0], "s_x": [0, 100, 200], "s_y": [0, 0, 0]}
    hierarchy.update({key: [] for key in (
        "a_parent", "a_child", "a_code", "a_x", "a_y", "a_cols", "a_rows", "a_cx", "a_cy", "a_rx", "a_ry")})
    audit, native = _audit([[0, 0, 10, 10]], hierarchy, [1])
    boxes = words([[0, 0, 300, 10]]).reshape(-1, 4)
    for cap in (0, 1, 2, 3, 4):
        assert _kernel.hier_touch_exceeds(audit, native, words([0]), boxes, 0, cap) is (cap < 3)
        assert ref_touch(audit, native, words([0]), boxes, 0, cap) is (cap < 3)


def test_touch_budget_errors_in_the_bodys_order():
    audit, native = _audit(DISJOINT)
    boxes = words(LOOSE).reshape(-1, 4)
    for rows, reach in (([9], 0), ([0], 1 << 64), ([0], -(1 << 64)), ([0], 2.5), ([0], "1")):
        same(outcome(_kernel.hier_touch_exceeds, audit, native, words(rows), boxes, reach, 10),
             outcome(ref_touch, audit, native, words(rows), boxes, reach, 10))
    # Pinned to the current order: the reach is converted before the rows are checked (the stored
    # body checked the rows first and raised IndexError).
    now = outcome(_kernel.hier_touch_exceeds, audit, native, words([9]), boxes, 1 << 64, 10)
    assert now[0] is OverflowError
    assert outcome(ref_touch, audit, native, words([9]), boxes, 0, 10)[0] is IndexError
    for shape in ((3,), (2, 3)):
        bad = np.zeros(shape, dtype=np.int64)
        same(outcome(_kernel.hier_touch_exceeds, audit, native, words([0]), bad, 0, 10),
             outcome(ref_touch, audit, native, words([0]), bad, 0, 10))


def test_touch_budget_keeps_a_substituted_decision_owner():
    calls = []
    native = SimpleNamespace(mask=lambda rows: calls.append("mask") or "keep")

    class Impl:
        def placed_rows_touching(self, grown, keep, cap):
            calls.append((keep, cap))
            return np.zeros((cap + 1, 4), dtype=np.int64)

    assert _kernel.hier_touch_exceeds(Impl(), native, words([0]), words([[0, 0, 1, 1]]).reshape(-1, 4), 0, 3) is True
    assert calls == ["mask", ("keep", 3)]


# ------------------------------------------------------------------------ the read view

def view_of(tmp_path, name, rings, copies=3, mirror=False):
    _, layer = read(tmp_path / name, rings, copies=copies, mirror=mirror)
    return hier.hier_view(layer)


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("rings", [
    [rectangle()], [rectangle(), rectangle(20, 0, 30, 5)],
    [rectangle(), rectangle()], [rectangle(), rectangle(20, 0, 30, 5), rectangle(40, 0, 44, 3)]])
def test_size_and_emptiness_agree_with_the_flat_route(tmp_path, rings, mirror):
    view = view_of(tmp_path, "a.gds", rings, mirror=mirror)
    other = view_of(tmp_path, "b.gds", rings, mirror=mirror)
    assert view is not None and other is not None, "the hierarchical view must take the read"
    assert view._hier_usable()
    answered = hier._ANSWERED["size"]
    stored = (view.size, len(view), view.is_empty())
    assert hier._ANSWERED["size"] == answered + 2, "size and len are answered from the stored rows"
    flat = (CppLayer.size.fget(other), len(other), CppLayer.is_empty(other))
    assert stored == flat
    assert type(view.size) is int


# ----------------------------------------------------------------------------- scaling


def test_an_empty_read_answers_zero_whichever_route_takes_it(tmp_path):
    _, layer = read(tmp_path / "empty.gds", [], copies=3)
    assert (layer.size, layer.is_empty()) == (0, True)
    view = hier.hier_view(layer)
    assert view is None or (view.size, len(view), view.is_empty()) == (0, 0, True)
