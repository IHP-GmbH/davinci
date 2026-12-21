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
"""Width, attribution and pruning at regular frame command boundaries."""

import numpy as np
import pytest

from davinci import _kernel as kernel
from davinci.settings import settings

pytestmark = pytest.mark.host
SINGLE = "s_parent s_ref_cell s_ref_ct s_parent_ct s_dx s_dy".split()
ARRAY = "a_parent a_ref_cell a_ref_ct a_parent_ct a_x a_y a_cols a_rows a_csx a_csy a_rsx a_rsy".split()
LOW, HIGH = -(2**31), 2**31 - 1


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def frame_plan():
    """A top and two leaves, with identity, quarter-turn and bent variants."""
    plan = {k: np.empty(0, np.int64) for k in SINGLE + ARRAY}
    plan.update(top=0, n_cells=3, level=np.array([0, 1, 1]), e_parent=np.empty(0, np.int64),
                e_child=np.empty(0, np.int64), cell_of=np.array([0, 1, 2, 1, 2]),
                ct_angle=np.array([0, 0, 0, 90, 45]), ct_mag=np.array([1, 1, 1, 1, 2]),
                ct_mirror=np.array([0, 0, 0, 1, 0], bool), vq=np.array([0, 0, 0, 1, 0], np.uint8),
                vm=np.array([0, 0, 0, 1, 0], np.uint8))
    return plan


def add_placements(plan, columns, children, variants, offsets):
    n = len(children)
    for key in columns:
        plan[key] = np.zeros(n, np.int32)
    prefix = columns[0][:2]
    plan[prefix + "ref_cell"] = np.asarray(children, np.int16)
    plan[prefix + "ref_ct"] = np.asarray(variants, np.uint32)
    plan[("s_dx" if prefix == "s_" else "a_x")] = np.asarray(offsets, np.int32)
    if prefix == "a_":
        plan["a_cols"] += 2
        plan["a_rows"] += 1
        plan["a_csx"] += 43
    plan["e_parent"] = np.r_[plan["e_parent"], np.zeros(n, np.int64)]
    plan["e_child"] = np.r_[plan["e_child"], np.int64(children)]


def frame_rows(rings, owners, dtype=np.int32):
    xy = np.array([p for ring in rings for p in ring], dtype=dtype).reshape(-1, 2)
    counts = np.array([len(ring) for ring in rings], np.uint32)
    starts = np.cumsum(np.r_[0, counts], dtype=np.int64)[:-1]
    return xy[:, 0].copy(), xy[:, 1].copy(), starts, counts, np.asarray(owners, np.int64)


def box(left, bottom=0, width=10, height=4):
    return [(left, bottom), (left, bottom + height), (left + width, bottom + height), (left + width, bottom)]


def _restore(source, dtype):
    if source.dtype == dtype:
        return source
    if any(v < LOW or v > HIGH for v in source):
        raise OverflowError("frame sizing: coordinate exceeds run width")
    return source.astype(dtype)


def _width(stream, dtype):
    return _restore(stream[0], dtype), _restore(stream[1], dtype), stream[2]


def _equal(actual, expected):
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(got, want, strict=True)


def assert_error(cls, message, func, *args):
    with pytest.raises(cls) as err:
        func(*args)
    assert type(err.value) is cls and str(err.value) == message


@pytest.mark.parametrize("values", [[], [0], [LOW, HIGH, LOW], [HIGH + 1], [LOW - 1]])
def test_restore_coordinate_width(values):
    x = np.asarray(values, np.int64)
    sizes = np.array([len(x)], np.uint32)
    y = x[::-1].copy()
    stream = x, y, sizes
    wide = kernel.frame_run_width(stream, np.int64)
    assert all(a is b for a, b in zip(stream, wide))
    if any(v < LOW or v > HIGH for v in values):
        # The overflow in x precedes the bad rank of y.
        assert_error(OverflowError, "frame sizing: coordinate exceeds run width",
                     kernel.frame_run_width, (x, y[:, None], sizes), np.int32)
    else:
        want = _width(stream, np.int32)
        got = kernel.frame_run_width(stream, np.int32)
        _equal(got, want)
        assert got[2] is sizes
        pins = tuple(kernel.facade_column(v, _native=True) for v in stream)
        got = kernel.frame_run_width(pins, np.int32)
        assert got[2] is pins[2]
        _equal([v.export() for v in got], want)


def _sized_box(rings, dtype, delta, owner):
    # The flat box shortcut emits the clockwise path from its upper left.
    sized = []
    for ring in dict.fromkeys(map(tuple, rings)):
        x, y = zip(*ring)
        l, b, r, t = min(x) - delta, min(y) - delta, max(x) + delta, max(y) + delta
        if l < r and b < t:
            sized.append([(l, t), (r, t), (r, b), (l, b)])
    xs, ys, _, counts, _ = frame_rows(sized, [0] * len(sized), np.int64)
    return _width((xs, ys, counts.astype(np.int64)), dtype), np.full(len(counts), owner, np.uint32)


@pytest.mark.parametrize("rings,delta", [([], 1), ([box(4)], 1), ([box(-30)] * 2, -1), ([box(0)], -3)])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_patch_bounds_and_attribution(rings, delta, dtype):
    owner = 2**32 - 1
    x, y, _, sizes, _ = frame_rows(rings, [0] * len(rings), dtype)
    want, who = _sized_box(rings, dtype, delta, owner)
    actual, got = kernel.sized_frame_patch(1, x, y, sizes, delta, delta, 2, owner)
    _equal((*actual, got), (*want, who))
    pins = [kernel.facade_column(c, _native=True) for c in (x, y, sizes)]
    actual, got = kernel.sized_frame_patch(1, *pins, delta, delta, 2, owner, _native=True)
    _equal([p.export() for p in (*actual, got)], (*want, who))


def test_patch_refusal_order():
    x, y, _, counts, _ = frame_rows([box(0)], [0])
    assert_error(ValueError, "sized: unknown corner mode", kernel.sized_frame_patch, 0, x, y, counts, -1, 1, 9, 0)
    assert_error(NotImplementedError, "local frame sizing: flat kernel refusal 1",
                 kernel.sized_frame_patch, 0, x, y, counts, -1, 1, 2, 0)
    assert_error(ValueError, "ring stream: x and y have 4 and 3 vertices",
                 kernel.sized_frame_patch, 0, x, y[:-1], [99], -1, 1, 9, 0)


def retained(plan, first, second=None):
    """Seed live cells from either operand, propagate to parents, then gather in input order."""
    owners = np.array(list(first) + ([] if second is None else list(second)), np.int64)
    angles, mag, mirrors = (np.asarray(plan[k]) for k in ("ct_angle", "ct_mag", "ct_mirror"))
    cells = plan["cell_of"]
    if not (len(angles) == len(mag) == len(mirrors) == len(cells)):
        raise ValueError("retained plan: unequal variant column lengths")
    if np.any((owners < 0) | (owners >= len(cells))):
        raise ValueError("regular sizing: invalid variant")
    live = set(cells[owners])
    used = set(owners)
    regular = all(angles[v] == 0 and mag[v] == 1 and not mirrors[v] for v in owners)
    for c in np.argsort(plan["level"])[::-1]:
        if c in live:
            live.update(plan["e_parent"][plan["e_child"] == c])
    out, parent, child = dict(plan), [], []
    for keys in (SINGLE, ARRAY):
        kept = np.flatnonzero(np.isin(plan[keys[1]], list(live)))
        for key in keys:
            out[key] = plan[key].astype(np.int64)[kept].astype(plan[key].dtype)
        for v in out[keys[2]]:
            used.add(v)
            regular = regular and mag[v] == 1 and angles[v] % 90 == 0
        parent.extend(out[keys[0]])
        child.extend(out[keys[1]])
    mask = np.isin(np.arange(len(cells)), list(used))
    out.update(e_parent=np.array(parent, np.int64), e_child=np.array(child, np.int64),
               ct_angle=np.where(mask, angles, 0.).astype(np.float64), ct_mag=np.where(mask, mag, 1.).astype(np.float64),
               ct_mirror=mask & (mirrors != 0), vm=(mask & (mirrors != 0)).astype(np.uint8),
               vq=np.where(mask, (np.floor(angles / 90) + 4) % 4, 0).astype(np.uint8), _regular=bool(regular))
    return out


@pytest.mark.parametrize("first,second", [([], None), ([1, 1], []), ([1], [2]), ([3], None)])
def test_retained_fields_and_independent_copies(first, second):
    plan = frame_plan()
    add_placements(plan, SINGLE, [2, 1, 1], [4, 3, 1], [HIGH, LOW, 123])
    add_placements(plan, ARRAY, [1, 2], [3, 4], [4, 8])
    plan["a_parent_ct"] = np.array([3.75, 4.5], np.float64)
    plan["s_parent_ct"] = np.array([65535, 80, 92], np.uint16)[::-1]
    expected = retained(plan, first, second)
    answer = kernel.retained_plan(plan, first, second)
    assert answer.keys() == expected.keys() and answer["_regular"] is expected["_regular"]
    assert answer["level"] is plan["level"]
    changed = SINGLE + ARRAY + "e_parent e_child ct_angle ct_mag ct_mirror vm vq".split()
    _equal([answer[k] for k in changed], [expected[k] for k in changed])
    answer["ct_mirror"][:] = ~answer["ct_mirror"]
    np.testing.assert_array_equal(answer["vm"], expected["vm"], strict=True)
    pins = {k: kernel.facade_column(v, _native=True) if isinstance(v, np.ndarray) else v for k, v in plan.items()}
    native = kernel.retained_plan(pins, first, second, _native=True)
    _equal([native[k].export() for k in changed], [expected[k] for k in changed])


def test_short_retained_metadata():
    plan = frame_plan()
    add_placements(plan, SINGLE, [1], [1], [0])
    plan["s_parent_ct"] = np.empty(0, np.int32)
    got = kernel.retained_plan(plan, [1])
    np.testing.assert_array_equal(got["s_parent_ct"], np.array([0], np.int32), strict=True)
    add_placements(plan, SINGLE, [1, 1], [1, 1], [10, 20])
    plan["s_parent_ct"] = np.array([0], np.int32)
    assert_error(IndexError, "column row out of range", kernel.retained_plan, plan, [1])


def test_retained_error_order():
    plan = frame_plan()
    assert_error(ValueError, "regular sizing: invalid variant", kernel.retained_plan, plan, [5])
    plan["ct_mag"] = []
    assert_error(ValueError, "retained plan: unequal variant column lengths", kernel.retained_plan, plan, [5])
    del plan["s_dx"]
    assert_error(KeyError, "'s_dx'", kernel.retained_plan, plan, [5])


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_regular_lift_orders_arrivals_before_placements(dtype):
    # Child and top boxes meet at x=70. The child has a second, distant image.
    plan = frame_plan()
    add_placements(plan, SINGLE, [1, 1, 2], [1, 1, 4], [70, -150, 800])
    hole = [(0, 0), (0, 12), (10, 12), (10, 0), (0, 0), (2, 2),
            (8, 2), (8, 8), (2, 8), (2, 2), (0, 0)]
    rows = frame_rows([hole, box(69)], [1, 0], dtype)
    placed = [box(69)] + [[(x + dx, y) for x, y in hole] for dx in (70, -150)]
    x, y, _, sizes, frame = frame_rows(placed, [0, 0, 0], dtype)
    want = x, y, sizes.astype(np.int64), frame
    _equal(kernel.regular_frame_operand(plan, *rows, 1), want)
    pins = [kernel.facade_column(v, _native=True) for v in rows]
    got = kernel.regular_frame_operand(plan, *pins, 1, _native=True)
    _equal([v.export() for v in got], want)


def test_regular_windows_and_errors():
    plan = frame_plan()
    rows = frame_rows([], [], np.int64)
    _equal(kernel.regular_frame_operand(plan, *rows, 0), (rows[0], rows[1], rows[2], rows[4]))
    x, y, starts, sizes, owners = frame_rows([box(0)], [3])
    assert_error(ValueError, "regular sizing: a retained placement bends its frame", kernel.regular_frame_operand,
                 plan, x, y, starts - 1, sizes, owners, 0)
    assert_error(ValueError, "regular sizing: invalid row window", kernel.regular_frame_operand,
                 plan, x, y, starts - 1, sizes, [0], 0)
    plan["ct_mag"] = []
    assert_error(ValueError, "regular sizing: unequal column lengths", kernel.regular_frame_operand,
                 plan, x, y[:-1], starts - 1, sizes, owners, 0)


def test_forget_after_core_frame_handoff(tmp_path):
    from test_py2cpp_full_f0 import STALE, _open

    layout = _open(tmp_path)
    layer = layout.read_layer(1)
    pins = [layout._column_token(1, 0, k) for k in ("x", "y", "sizes")]
    starts = np.cumsum(np.r_[0, layer.sizes], dtype=np.int64)[:-1]
    owners = np.zeros(len(starts), np.int64)
    plan = frame_plan()
    expected = kernel.regular_frame_operand(plan, layer.x, layer.y, starts, layer.sizes, owners, 0)
    result = kernel.regular_frame_operand(plan, pins[0], pins[1], starts, pins[2], owners, 0, _native=True)
    assert layout._forget(1, 0, "polygon")
    _equal([pin.export() for pin in result], expected)
    assert_error(RuntimeError, STALE, kernel.frame_run_width, (pins[0], pins[1], pins[2]), np.int32)


def test_region_handoff_keeps_frame_width():
    x, y, _, sizes, _ = frame_rows([box(0)], [0], np.int32)
    region = kernel.Region.from_rings(0, x, y, sizes)
    expected = _width(region.rings(), np.int32)
    result = kernel.frame_run_width(region, "int32", _from_region=True)
    del region
    _equal([col.export() for col in result], expected)
