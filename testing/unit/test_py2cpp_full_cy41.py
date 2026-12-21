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
"""Differential checks for native filter, marker and selection columns."""

from fractions import Fraction

import numpy as np
import pytest

import _gdsgen as gds
import davinci
from davinci import _kernel as kernel
from davinci._port_p3_cmds import corner_bound
from davinci.settings import settings
from test_py2cpp_full_f0 import _open, STALE

pytestmark = pytest.mark.host
SORT_ERROR = ("a reference array must be sorted ascending with no repeats -- "
              "it is a SET of the referenced layer's rows")


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    """Pin the device and restore the thread count after the test."""
    monkeypatch.setattr(settings, "device", "cpu")
    previous = kernel.max_threads()
    kernel.set_threads(1)
    try:
        yield
    finally:
        kernel.set_threads(previous)


def _box(left, bottom, width, height):
    """Clockwise boundary with a fixed starting vertex."""
    return [(left, bottom), (left, bottom + height),
            (left + width, bottom + height), (left + width, bottom)]


def _columns(rings, dtype):
    """Flatten independent rings in their original order."""
    coords = np.array([point for ring in rings for point in ring], dtype=dtype).reshape(-1, 2)
    return coords[:, 0].copy(), coords[:, 1].copy(), np.array(list(map(len, rings)), np.int64)


def _region(rings, dtype=np.int32, merged=False):
    """Build either raw rows or a pre-merged sequence with known winding."""
    cols = _columns(rings, dtype)
    if merged:
        return kernel.Region.from_merged_rings(0, *cols)
    return kernel.Region.from_rings(0, *cols, merge=False)


def _audit(rings, turned=False):
    """Store rows in a leaf and place it upright, optionally also quarter-turned."""
    keys = "a_parent a_child a_code a_x a_y a_cols a_rows a_cx a_cy a_rx a_ry"
    count = 2 if turned else 1
    hierarchy = dict.fromkeys(keys.split(), ())
    hierarchy.update(cell_count=2, tops=[0], s_parent=[0] * count, s_child=[1] * count,
                     s_code=[0, 1][:count], s_x=[0, 1000000][:count], s_y=[0] * count)
    x, y, sizes = _columns(rings, np.int32)
    cells = np.ones(len(rings), np.int64)
    return kernel.HierMergeAudit(hierarchy, dict(x=x, y=y, sizes=sizes, cell=cells), threads=1), cells


def _check(actual, expected, dtype=np.int64, width=None):
    """Require the public dtype and the exact shape and order, even when empty."""
    ref = np.asarray(expected, dtype=dtype)
    if width is not None:
        ref = ref.reshape(-1, width)
    assert isinstance(actual, np.ndarray)
    assert actual.dtype == ref.dtype
    np.testing.assert_array_equal(actual, ref)


def _error(cls, message, command, *args, **kwargs):
    """Require the exact first refusal."""
    with pytest.raises(cls) as caught:
        command(*args, **kwargs)
    assert type(caught.value) is cls
    assert str(caught.value) == message


def _window(value, lo, hi, inclusive=False, negate=False):
    """Apply an exact scalar interval to one integer or rational."""
    low = lo is None or value >= Fraction(lo)
    high = hi is None or (value <= Fraction(hi) if inclusive else value < Fraction(hi))
    return (low and high) != negate


def _square(ring):
    """Recognize either alternating axis order, including four identical points."""
    if len(ring) != 4:
        return False
    sides = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(ring, ring[1:] + ring[:1])]
    box = any(all(edge[(axis + i) % 2] == 0 for i, edge in enumerate(sides)) for axis in (0, 1))
    return box and abs(ring[2][0] - ring[0][0]) == abs(ring[2][1] - ring[0][1])


@pytest.mark.parametrize("values", [[], [0], [-2**63, -2, 0, 2, 2, 2**53 + 1, 2**63 - 1]])
@pytest.mark.parametrize("lo,hi,inclusive,negate", [
    (None, "5/2", False, False), ("2", 2, True, False), ("2", -2, False, True),
    (2**53, 2**53 + 1, True, False)])
def test_window(values, lo, hi, inclusive, negate):
    """Compare end points and rational bounds without narrowing the column."""
    source = np.array(values, dtype=">i8")[::-1]
    expected = [_window(int(v), lo, hi, inclusive, negate) for v in source]
    _check(kernel.port_p3_window_mask(source, lo, hi, inclusive, negate), expected, bool)


@pytest.mark.parametrize("count", [0, 1, 7])
def test_square_and_alignment(count):
    """Repeated, degenerate, redundant and near-limit vertices keep their identity."""
    square = _box(2**31 - 7, -2**31, 6, 6)
    rings = [square, square, [(3, 3)] * 4, _box(-80, 3, 8, 2),
             square + [square[0]], [], [(0, 0), (2, 2), (4, 0), (2, -2)]][:count]
    x, y, sizes = _columns(rings, np.int32)
    _check(kernel.port_p3_square_rings(x, y.astype(">i8"), sizes.astype(np.uint32)),
           [_square(row) for row in rings], bool)
    for cols in ([], [x, y[::2], []], [sizes * 6]):
        expected = all(int(v) % 2 == int(v) % 3 == 0 for col in cols for v in col)
        assert kernel.port_p3_grids_aligned(cols, 2, 3) is expected


def _measures(ring):
    """Integer shoelace and bounding-box measures of a source ring."""
    x, y = zip(*ring)
    w, h = max(x) - min(x), max(y) - min(y)
    area2 = abs(sum(a * d - b * c for (a, b), (c, d) in zip(ring, ring[1:] + ring[:1])))
    return dict(area=area2 // 2, area2=area2, width=w, height=h, square=int(_square(ring)),
                min=min(w, h), max=max(w, h), aspect=Fraction(max(w, h), min(w, h)),
                area_ratio=Fraction(2 * w * h, area2))


def _audited_filter(rings, rows, name, lo, hi, turned):
    """Reduce upright and turned images to either row ids or a disagreement sentinel."""
    result = []
    for row in rows:
        values = _measures(rings[row])
        keep = _window(values[name], lo, hi, True)
        other = {"height": "width", "width": "height"}.get(name, name)
        if turned and keep != _window(values[other], lo, hi, True):
            return [-1]
        if keep:
            result.append(row)
    return result


def _audited_ratio(rings, rows, measure, lo, hi, empty, whole, negate):
    """Floating ratios fall back if either finite bound cannot be distinguished."""
    if whole or empty:
        return list(rows) if whole else []
    result = []
    for row in rows:
        v = float(_measures(rings[row])[measure])
        if any(abs(bound - v) <= 1e-9 * max(1.0, abs(bound)) for bound in (lo, hi)):
            return [-1]
        if (lo <= v <= hi) != negate:
            result.append(row)
    return result


AUDIT_RINGS = [_box(-8, 3, 4, 4), _box(12, 5, 6, 3), [(40, 0), (40, 6), (48, 0)]]


@pytest.mark.parametrize("rows", [[], [1], [2, 1, 0, 1]])
@pytest.mark.parametrize("turned", [False, True])
def test_audited_columns(rows, turned):
    """Selected occurrences can be absent, duplicated, or ordered by the caller."""
    audit, owners = _audit(AUDIT_RINGS, turned)
    for name in ("width", "height", "square", "area", "min", "max"):
        want = _audited_filter(AUDIT_RINGS, rows, name, 3, 4, turned)
        _check(kernel.port_p3_audited_filter(audit, owners.astype(">i4"), rows, name, 3, 4, True), want)
    windows = [(1.5, 2.5, False, False), (1, 4, False, False),
               (2, 1, True, False), (0, 3, False, True)]
    for area in (True, False):
        for lo, hi, empty, whole in windows:
            for negate in (False, True):
                want = _audited_ratio(AUDIT_RINGS, rows, "area_ratio" if area else "aspect",
                                      lo, hi, empty, whole, negate)
                _check(kernel.port_p3_audited_ratio(audit, rows, area, lo, hi, empty, whole, negate), want)
    for lo, hi, negate in [(3, 4, False), (12, 19, False), (0, 100, True)]:
        sides = [int(_measures(AUDIT_RINGS[r])[name]) for r in rows for name in ("width", "height")]
        want = any(_window(v, lo, hi, False, negate) for v in sides)
        assert kernel.port_p3_audited_lengths_any(audit, rows, lo, hi, False, negate) is want


@pytest.mark.parametrize("dtype,origin", [(np.int32, -2**31), (np.int32, 2**31 - 60), (np.int64, 2**36)])
@pytest.mark.parametrize("count", [0, 1, 3])
def test_filter_and_weighted_cell_total(dtype, origin, count):
    """The same source polygon can contribute multiple times at different placements."""
    rings = [_box(origin, 0, 8, 4), _box(origin + 9, 4, 4, 6), _box(origin, 0, 8, 4)][:count]
    region = _region(rings, dtype)
    for name in ("area", "width", "height", "aspect", "square"):
        values = [_measures(r)[name] for r in rings]
        for lo, hi in [(None, 5), ("3/2", 32), (32, 32)]:
            want = [i for i, v in enumerate(values) if _window(v, lo, hi, True)]
            _check(kernel.port_p3_filter(region, name, lo, hi, True), want)
    owners, cells, weights = np.array([2, 1, 0][:count], np.int32), [1, 0, 1], [11, 3]
    for measure in ("area", "perimeter"):
        values = [_measures(r) for r in rings]
        v = [m["area"] if measure == "area" else 2 * (m["width"] + m["height"]) for m in values]
        want = sum(x * weights[cells[o]] for x, o in zip(v, owners))
        got = kernel.port_p3_cell_frame_total(region, owners, cells, weights, measure)
        assert type(got) is int and got == want


def test_owned_hole_filter_and_total():
    """A hole contributes a negative area and its own boundary to the perimeter."""
    outer, inner = _box(-18, -6, 32, 30), _box(-10, -4, 8, 7)
    region = _region([outer, inner[::-1]], merged=True)
    area = _measures(outer)["area"] - _measures(inner)["area"]
    assert kernel.port_p3_cell_frame_total(region, [0], [0], [7], "area") == area * 7
    for measure, value in [("holes", 1), ("area", area), ("perimeter", 2 * (32 + 30 + 8 + 7))]:
        for bound in (value, value + 1):
            _check(kernel.port_p3_filter(region, measure, bound, bound, True), [0] if bound == value else [])


@pytest.mark.parametrize("reference", [True, False])
@pytest.mark.parametrize("negate", [True, False])
@pytest.mark.parametrize("mode", ["inside", "outside", "interacting", "overlapping", "covering"])
def test_rectangle_relation(mode, reference, negate):
    """The bounding boxes completely determine these exact rectangle relations."""
    shapes = [(1, 1, 9, 9), (0, 8, 6, 13), (20, 0, 30, 10), (-2, -2, 14, 14)]
    rings = [_box(x, y, u - x, v - y) for x, y, u, v in shapes]
    region, other = _region(rings), _region([_box(0, 0, 10, 10)])
    expected = []
    for i, (x, y, u, v) in enumerate(shapes):
        inside = 0 <= x <= u <= 10 and 0 <= y <= v <= 10
        covers = x <= 0 <= 10 <= u and y <= 0 <= 10 <= v
        overlap = max(x, 0) < min(u, 10) and max(y, 0) < min(v, 10)
        touches = max(x, 0) <= min(u, 10) and max(y, 0) <= min(v, 10)
        if dict(inside=inside, outside=not overlap, covering=covers,
                overlapping=overlap, interacting=touches)[mode] != negate:
            expected.append(i)
    _check(kernel.port_p3_relation(region, other, mode, negate=negate, _reference=reference), expected)


def test_raw_partner_identities():
    """Equal outlines collapse after the identity exclusion applied to each receiver."""
    box = _box(-3, -2, 8, 7)
    mine, other = _region([box, box]), _region([box])
    _check(kernel.port_p3_relation(mine, other, "interacting", 1, 1, False,
                                   [2, 3], [2], independent_argument=True), [1])
    _check(kernel.port_p3_relation(mine, other, "interacting", 1, 1, True,
                                   [2, 3], [2], independent_argument=True), [0])
    _check(kernel.port_p3_relation(_region([]), other, "interacting"), [])


@pytest.mark.parametrize("raw", [True, False])
@pytest.mark.parametrize("count", [0, 1, 2])
def test_marker_order_and_width(raw, count):
    """Merged and raw walks visit clockwise rectangle corners in different orders."""
    rings = [_box(-2**31, 2**31 - 8, 6, 5), _box(2**33 - 4, 2, 8, 4)][:count]
    region = _region(rings, np.int64, merged=not raw)
    for gx, gy in [(0, 3), (2, 0), (3, 2), (0, 0)]:
        markers = [p + p for ring in rings for p in ring[::-1]
                   if (gx and p[0] % gx) or (gy and p[1] % gy)]
        _check(kernel.port_p3_grid(region, gx, gy, raw=raw), markers, width=4)
    for lo, hi, negate in [(0, 100, False), (1, 87, True), (92, 200, False), (330, 30, False)]:
        keep = (lo <= 90 < hi) != negate
        first, second = [], []
        for ring in rings:
            for i in range(4) if raw else reversed(range(4)):
                if keep:
                    first.append(ring[(i - 1) % 4] + ring[i])
                    second.append(ring[i] + ring[(i + 1) % 4])
        if raw:
            answer = kernel.port_p3_corners(region, corner_bound(lo), corner_bound(hi), negate)
        else:
            answer = kernel.port_p3_merged_corners(region, lo, hi, negate)
        _check(answer[0], first, width=4)
        _check(answer[1], second, width=4)


@pytest.mark.parametrize("mine", [[], [4], [9, -7, 4, 9, 2**31, 4]])
@pytest.mark.parametrize("conditions", [[], [[], [4]], [[4, 9, 9], [-7, 9]]])
def test_identity_algebra(mine, conditions):
    """Selection names positions in the receiver and retains duplicate identities."""
    for mode in (0, 1, 2, 3):
        pred = [all, any, lambda v: not any(v), any][mode]
        rows = [i for i, k in enumerate(mine) if pred(k in other for other in conditions)]
        want_complement = [i for i in range(len(mine)) if i not in rows]
        _check(kernel.port_p3_combine(mine, conditions, mode), rows)
        _check(kernel.port_p3_complement(len(mine), rows), want_complement)
        _check(kernel.port_p3_checked(len(mine), np.asarray(rows, dtype=">i4")), rows)


@pytest.mark.parametrize("source,kept", [([], []), ([3], [0]), ([2, 2, 3, 0], [0, 1, 3]),
                                         ([2, 2, 3, 0], [0, 2]), ([1, 1, 1], [])])
def test_agreed_images(source, kept):
    """Each stored row receives all, none, or conflicting decisions from its images."""
    verdict = [{i in kept for i, v in enumerate(source) if v == r} for r in range(4)]
    want = [-1] if any(len(v) > 1 for v in verdict) else [r for r, v in enumerate(verdict) if v == {True}]
    _check(kernel.port_p3_agreed(4, source, kept), want)


@pytest.mark.parametrize("value,cls,msg", [
    (None, RuntimeError, "Could not infer dtype of NoneType"),
    ("bad", TypeError, "new(): invalid data type 'str'"),
    (np.ones((1, 1), bool), ValueError, "rows: a reference array is one-dimensional, got shape (1, 1)"),
    (np.array([2], dtype=np.uint64), TypeError, "rows: reference indices must use an integer dtype"),
    ([-2.0, -2.0], TypeError, "rows: reference indices must use an integer dtype"),
    ([-2, -2], ValueError, "rows: " + SORT_ERROR),
    ([-2, 5], ValueError, "rows: reference names rows -2..5 of a layer with 3 rows"),
])
def test_checked_error_order(value, cls, msg):
    """Argument type, shape, ordering and bounds retain their diagnostic precedence."""
    _error(cls, msg, kernel.port_p3_checked, 3, value, "rows")


def test_selection_error_order():
    """A malformed image index precedes a bad stored id."""
    _error(ValueError, "select: " + SORT_ERROR, kernel.port_p3_complement, 1, [2, 2])
    _error(ValueError, "select: " + SORT_ERROR, kernel.port_p3_agreed, 1, [-1], [2, 1])
    _error(ValueError, "image row outside stored owner", kernel.port_p3_agreed, 1, [1], [])
    _check(kernel.port_p3_checked(2, np.empty(0, dtype=object)), [])


def test_stream_error_order():
    """Structure, selector and rational-bound errors retain the first diagnostic."""
    _error(ValueError, "square rings: coordinate count mismatch", kernel.port_p3_square_rings, [3], [], [-4])
    _error(ValueError, "square rings: invalid vertex count", kernel.port_p3_square_rings, [3], [7], [-4])
    _error(ValueError, "square rings: unused vertices", kernel.port_p3_square_rings, [3], [7], [])
    _error(ValueError, "stored grid: grids must be positive", kernel.port_p3_grids_aligned, [], 0, -1)
    _error(ValueError, "invalid integer bound", kernel.port_p3_window_mask, [], "x", "4/0")
    _error(ValueError, "nonpositive filter denominator", kernel.port_p3_window_mask, [], "4/0", "x")
    _error(OverflowError, "filter bound exceeds 125 bits", kernel.port_p3_window_mask, [], 2**130, "x")


def test_geometry_error_order():
    """Geometry admission and owner validation run in the pinned order."""
    region = _region([AUDIT_RINGS[0]])
    _error(ValueError, "invalid integer bound", kernel.port_p3_filter, region, "unknown", "bad")
    _error(ValueError, "unknown polygon measure", kernel.port_p3_filter, region, "unknown")
    _error(ValueError, "cell-frame total: area or perimeter", kernel.port_p3_cell_frame_total,
           region, [], [], [], "unknown")
    _error(ValueError, "cell-frame total: one owner per row", kernel.port_p3_cell_frame_total,
           region, [], [], [], "area")
    _error(IndexError, "cell-frame total: owner variant outside the plan", kernel.port_p3_cell_frame_total,
           region, [1], [], [], "area")
    _error(IndexError, "cell-frame total: owner cell outside the plan", kernel.port_p3_cell_frame_total,
           region, [0], [1], [], "area")
    _error(ValueError, "covering: identity length mismatch", kernel.port_p3_relation,
           region, region, "unknown", subject_ids=[2, 3], argument_ids=[])
    _error(ValueError, "unknown polygon relation", kernel.port_p3_relation, region, region, "unknown")
    _error(ValueError, "ongrid requires a positive grid value", kernel.port_p3_grid, region, -1, -1)
    _error(ValueError, "with_angle: an angle bound is not a number", kernel.port_p3_merged_corners,
           region, float("nan"), -1)
    _error(ValueError, "corners: a merged layer's corners are merged_corners'", kernel.port_p3_corners,
           region, corner_bound(0), corner_bound(180), raw=False)


def test_audit_error_order():
    """Audit row, measure and ownership checks precede parsing the bound."""
    audit, cells = _audit(AUDIT_RINGS)
    _error(ValueError, "stored filter: row outside audit", kernel.port_p3_audited_filter,
           audit, [], [-1], "unknown", "bad")
    _error(ValueError, "unknown stored measure", kernel.port_p3_audited_filter, audit, [], [1], "unknown", "bad")
    _error(ValueError, "stored filter: owner count mismatch", kernel.port_p3_audited_filter,
           audit, [], [0], "width", "bad")
    _error(ValueError, "stored filter: owner outside audit", kernel.port_p3_audited_filter,
           audit, cells + 10, [0], "height", "bad")
    _error(ValueError, "stored filter: row outside audit", kernel.port_p3_audited_ratio,
           audit, [-1], True, 0, 1, True, True, False)
    _error(ValueError, "stored filter: row outside audit", kernel.port_p3_audited_lengths_any,
           audit, [-1], "bad", 1, True, True)


def test_native_result_chain_and_stale_read(tmp_path):
    """Feed owned row ids and layout tokens to subsequent commands before exporting."""
    layout = _open(tmp_path)
    layer = layout.read_layer(1)
    token = layout._column_token(1, 0, "sizes")
    expected = [0 < int(n) < 5 for n in layer.sizes]
    flags = kernel.port_p3_window_mask(token, 1, 5, _owned=True)
    assert layout._forget(1, 0, "polygon")
    _check(flags.export(), expected, bool)
    _error(RuntimeError, STALE, kernel.port_p3_window_mask, token, 0, 10)
    ids = kernel.port_p3_checked(5, np.array([0, 2, 3], dtype=np.int16), _owned=True)
    other = kernel.port_p3_complement(5, ids, _owned=True)
    del ids
    _check(kernel.port_p3_window_mask(other, "3/2", 5), [False, True], bool)


def test_layer_filter_chain(tmp_path):
    """Count the disjoint GDS rows surviving two successive public filters."""
    rings = [_box(8000 * i, 0, w, h) for i, (w, h) in enumerate(
        [(1000, 1000), (2000, 1000), (1000, 2000), (3000, 1500)])]
    shapes = b"".join(gds.boundary(1, 0, ring) for ring in rings)
    path = tmp_path / "filtered.gds"
    path.write_bytes(gds.library(gds.structure("TOP", shapes)))
    layer = davinci.Layout(str(path)).read_layer(1, 0)
    expected = [r for r in rings if _window(_measures(r)["area"], 1000000, 3000000)
                and _window(_measures(r)["width"], 1500, 2500)]
    selected = layer.with_area(1.0, 3.0).with_bbox_width(1.5, 2.5)
    assert selected.size == len(expected)
    assert int(selected.area().record()["value_dbu2"]) == sum(_measures(r)["area"] for r in expected)


def test_stored_index_and_net_export(tmp_path):
    """A nested selection shares its native ids with later explicit writable exports."""
    shapes = b"".join(gds.boundary(1, 0, _box(50 * i, 0, 11, 7)) for i in range(3))
    path = tmp_path / "three.gds"
    path.write_bytes(gds.library(gds.structure("TOP", shapes)))
    layer = davinci.Layout(str(path)).read_layer(1)
    layer._net = np.arange(layer.size, dtype=np.int32) + 11
    selected = layer.select(kernel.port_p3_checked(layer.size, [0, 2], _owned=True))
    nested = selected.select(kernel.port_p3_checked(2, [1], _owned=True))
    for attribute, handle, expected, dtype in [
            ("index_ref", nested._index_ref, [2], np.int64),
            ("net_ids", nested._net, [13], np.int32)]:
        assert isinstance(handle, kernel._P3Column)
        exported = getattr(nested, attribute)
        _check(exported, expected, dtype)
        assert getattr(nested, attribute) is exported
        exported[0] += 1
        _check(handle.export(), [expected[0] + 1], dtype)
    for bad, message in [([3, 1], "rows must lie inside the layer"),
                         ([2, 1, 3], "rows must be strictly ascending and unique")]:
        invalid = kernel.port_p3_gather(np.asarray(bad, np.int64), range(len(bad)), _owned=True)
        _error(ValueError, message, layer.select, invalid)
    layer._net = np.array([7.125, -1.75, np.nan], dtype=np.float64)
    chosen = layer.select(kernel.port_p3_checked(3, [0, 1], _owned=True))
    _check(chosen.net_ids, [7.125, -1.75], np.float64)
    chosen._index_ref = np.array([2, 1], dtype=np.uint32)
    _check(chosen.select(kernel.port_p3_checked(2, [0], _owned=True)).index_ref, [2])
    layer._net = np.array([4], np.int64)
    _error(IndexError, "column row outside bounds", layer.select, kernel.port_p3_checked(3, [2], _owned=True))


@pytest.mark.parametrize("value", [-1, 7, 2**32 + 2])
def test_variant_constant(value):
    """Top variants retain the uint32 conversion used in polygon metadata."""
    for n in (0, 1, 3):
        _check(kernel._p3_variant_constant(n, value).export(), [value % 2**32] * n, np.uint32)


@pytest.mark.parametrize("wide", [False, True])
def test_native_marker_pairs(wide):
    """Marker endpoints transpose into a packed pair owner at the run width."""
    box = _box(2**31 - 9, -2**31, 7, 11)
    region = _region([box])
    first, second = kernel.port_p3_corners(region, corner_bound(0), corner_bound(181), _owned=True)
    pairs = kernel._p3_marker_pairs(first, second, wide)
    incoming = np.array([box[i-1] + box[i] for i in range(4)], np.int64)
    outgoing = np.array([box[i] + box[(i+1) % 4] for i in range(4)], np.int64)
    dtype = np.int64 if wide else np.int32
    for name, expected in zip(("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2"),
                              [*incoming.T, *outgoing.T]):
        _check(getattr(pairs, name), expected, dtype)
    _check(pairs.symmetric, [False] * len(box), bool)
    bad = kernel.port_p3_constant(4, 2**31, _owned=True)
    _error(OverflowError, "the route's answer has a coordinate that does not fit the run's int32 width",
           kernel._p3_marker_pairs, bad, bad, False)


def _label_layout(tmp_path, n):
    """One source label is repeated along the two axes of the top array."""
    path = tmp_path / f"labels_{n}.gds"
    leaf = gds.structure("LEAF", gds.text(27, 0, 3, -7, "MARK"))
    arrays = (gds.aref("LEAF", -60 + 10 * start, 30, min(16_384, n - start), 2, 10, 20)
              for start in range(0, n, 16_384))
    top = gds.structure("TOP", b"".join(arrays))
    path.write_bytes(gds.library(leaf + top))
    return davinci.Layout(str(path))


def test_label_projection_and_boxes(tmp_path):
    """Placed one-point labels become boxes centered on the same DBU coordinates."""
    layout = _label_layout(tmp_path, 3)
    layer = layout.read_labels(27, 0)
    boxes = layer.texts("MARK", davinci.as_boxes)
    x, y, sizes, offsets = boxes._host_row_vertices()
    assert sizes.tolist() == [4] * 6 and x.dtype == y.dtype == np.int32
    centers = sorted((int(min(x[a:a+n])) + 1, int(min(y[a:a+n])) + 1)
                     for a, n in zip(offsets, sizes))
    assert centers == sorted((-57 + i * 10, 23 + j * 20) for i in range(3) for j in range(2))


def _scaling_inputs(name, n):
    """Construct the operands of the selected entry point outside its timing."""
    rows = np.arange(n, dtype=np.int64)
    if name in ("window_mask", "grids_aligned", "combine", "complement", "checked", "agreed"):
        return {"window_mask": (rows, 0, n), "grids_aligned": ([rows, rows[::-1]], 2, 2),
                "combine": (rows, [rows[::2], rows[::3]], 1), "complement": (n, rows[::2]),
                "checked": (n, rows), "agreed": (n, rows, rows[::2])}[name]
    rings = [_box(10 * i, 0, 4, 6) for i in range(n)]
    if name.startswith("audited_"):
        audit, cells = _audit(rings)
        return {"audited_filter": (audit, cells, rows, "width", 1, 6),
                "audited_ratio": (audit, rows, False, 1.1, 2.1, False, False, False),
                "audited_lengths_any": (audit, rows, 1, 6, True, False)}[name]
    if name == "square_rings":
        return _columns(rings, np.int32)
    if name in ("corners", "cell_frame_total"):
        raw = _region(rings)
        if name == "corners":
            return raw, corner_bound(0), corner_bound(180)
        return raw, np.ones(n, np.int64), [0, 1], [1, 2], "area"
    merged = _region(rings, merged=True)
    if name == "relation":
        return merged, _region([_box(-1, -1, n * 10 + 4, 12)], merged=True), "interacting"
    return {"filter": (merged, "width", 1, 6), "grid": (merged, 3, 4),
            "merged_corners": (merged, 0, 180)}[name]


def test_interaction_work_with_one_enclosing_argument():
    work = []
    for n in (512, 5120):
        args = _scaling_inputs("relation", n)
        before = kernel.port_p3_relation_work()[0]
        selected = kernel.port_p3_relation(*args)
        work.append(kernel.port_p3_relation_work()[0] - before)
        np.testing.assert_array_equal(selected, np.arange(n))
    # The argument sees four candidate edges per receiver at both sizes.
    assert 0 < work[0] and work[1] < 12 * work[0], work
