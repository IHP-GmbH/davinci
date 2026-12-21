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
"""Row decisions, variant columns and hierarchy acceptance on the CPU."""

import numpy as np
import pytest

from davinci import _kernel as kernel
from davinci.settings import settings
from test_py2cpp_full_cy57 import _audit, _equal, _pin, _refusal

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def _window(values, lo, hi, exact=False, negate=False):
    values = np.asarray(values, dtype=np.int64)
    keep = np.ones(len(values), bool)
    if lo is not None:
        keep &= values >= lo
    if hi is not None:
        keep &= values <= hi if exact else values < hi
    return keep != negate


def _join(rows, pieces, groups):
    bits = np.ascontiguousarray(pieces, dtype=np.uint8).reshape(len(pieces), len(rows))
    stored = np.all(bits == 2, axis=0)
    flat = np.any(bits != 0, axis=0) & ~np.any(bits == 1, axis=0) & ~stored
    tied = stored & np.isin(groups[rows], groups[rows[flat]])
    return stored & ~tied, flat | tied


def _decide(rows, bits, groups, rectangles, mode, negate, share):
    b = np.asarray(bits, np.uint8)
    if mode:
        cuts, apart = (b & 4) != 0, (b & 2) != 0
        meets = ((b & 1) != 0) | cuts
        flat = (meets & apart) | (cuts & ~rectangles[rows])
        keep = (b != 0) & (apart if negate else meets)
    else:
        flat = ~np.isin(b, [0, 1, 2])
        keep = b != (1 if negate else 2)
    flat = np.isin(groups[rows], groups[rows[flat]])
    return rows[keep & ~flat], rows[flat], bool(flat.any() and flat.sum() > share * len(rows))


@pytest.mark.parametrize("selected", [[], [2], [0, 2, 1, 2, 3, 4]])
@pytest.mark.parametrize("negate", [False, True])
def test_stored_windows_and_twin_closure(selected, negate):
    boxes = np.array([[0, 1, 4, 5], [0, 1, 4, 5], [16, 2, 24, 4],
                      [-2**31, -5, -2**31+4, 8], [30, 0, 32, 3]], np.int64)
    audit, consumer = _audit(boxes)
    assert audit.release_index()
    rows = np.array(selected, np.int64)
    ids = _pin(rows)
    groups = np.array([0, 0, 2, 3, 4])
    widths, heights = (boxes[rows, 2:]-boxes[rows, :2]).T
    bits = np.resize(np.array([4, 3, 2, 1, 0, 2], np.uint8), len(rows))
    pieces = [bits, np.full(len(rows), 2, np.uint8)]
    _equal(consumer.join_flags(ids, [_pin(p) for p in pieces], _native=True), _join(rows, pieces, groups), True)
    _equal(consumer.join_flags(ids, _pin(np.concatenate(pieces))), _join(rows, pieces, groups))
    _equal(consumer.join_flags(rows, []), _join(rows, [], groups))
    _equal(consumer.rectangles(ids), True)
    _equal(consumer.squares(ids, negate, _native=True), (widths == heights) != negate, True)
    _equal(consumer.max_span(ids), int(max(widths.max(initial=0), heights.max(initial=0))))
    for dx, dy in ((-2, -3), (-1, 0), (2, 2)):
        keep = ~((dx < 0) & (dy < 0) & (np.minimum(widths, heights) <= 2*min(-dx, -dy)))
        _equal(consumer.shrink_survivors(ids, dx, dy, _native=True), rows[keep], True)
    for lo, hi, exact in ((2, 4, True), (None, 8, False), (5, None, False)):
        passed = _window(widths, lo, hi, exact, negate) | _window(heights, lo, hi, exact, negate)
        _equal(consumer.lengths_kept(ids, (lo, hi, exact), negate), bool(passed.any()))
        for name, measure in (("min", np.minimum(widths, heights)), ("max", np.maximum(widths, heights)),
                              ("width", widths), ("height", heights), ("area", widths*heights)):
            ref = _window(measure, lo, hi, exact, negate)
            _equal(consumer.window(ids, name, lo, hi, exact, negate, _native=True), ref, True)
            _equal(kernel.p7_window_mask(_pin(measure), lo, hi, exact, negate, _native=True), ref, True)
    for mode in (0, 1):
        expected = _decide(rows, bits, groups, np.ones(len(boxes), bool), mode, negate, 0.5)
        _equal(consumer.decide(ids, _pin(bits), mode, negate, 0.5, _native=True), expected, True)


def _variants(cols, nc):
    cells = np.asarray(cols["cell"], np.int64)
    angle, mag = [np.ascontiguousarray(cols[k], np.float64) for k in ("angle", "mag")]
    mirror = np.ascontiguousarray(cols["mirror"], np.uint8) != 0
    q = angle/90
    rounded = np.rint(q)
    code = (rounded.astype(np.int64) % 4) + 4*mirror.astype(np.int64)
    ortho = (np.abs(rounded-q) < 1e-9) & (mag == 1)
    exact = (np.fmod(angle, 90) == 0) & (mag == 1)
    ident = np.full(nc, -1, np.int64)
    for i in np.flatnonzero((angle == 0) & (mag == 1) & ~mirror):
        ident[cells[i]] = i
    return dict(cell=cells, code=code, ortho=ortho, identity=ortho & (code == 0), ident=ident,
                exact=exact, q=(np.floor(q) % 4).astype(np.uint8), m=mirror,
                nvid=np.flatnonzero(~exact).astype(np.int64), angle=angle[~exact], mag=mag[~exact],
                mirror=mirror[~exact])


@pytest.mark.parametrize("n", [0, 1, 7])
def test_variant_quarters_nonorthogonal_doubles_and_duplicate_identities(n):
    cols = dict(cell=np.array([0, 1, 0, 0, 2, 1, 2], np.int16)[:n],
                angle=np.array([0, -90, 0, 270, 45, -45, 90+1e-8], np.float64)[:n],
                mag=np.array([1, 1, 1, 1, 1.5, 2, 1], np.float32)[:n],
                mirror=np.array([0, 2, 0, 1, 0, 0, 0], np.uint8)[:n])
    expected = _variants(cols, 4)
    _equal(kernel.p7_variants(cols, 4), expected)
    pins = {k: _pin(v.astype(np.float64) if v.dtype == np.float32 else v) for k, v in cols.items()}
    _equal(kernel.p7_variants(pins, 4, _native=True), expected, True)


def _levels(cells, nc, parents, children, chosen):
    edges = []
    for parent, child in zip(parents, children):
        if not (0 <= parent < len(cells) and 0 <= child < len(cells)):
            raise IndexError("placement variant outside table")
        a, b = cells[parent], cells[child]
        if not (0 <= a < nc and 0 <= b < nc):
            raise IndexError("placement cell outside layout")
        edges.append((a, b))
    depth = [0] * nc
    for _ in range(300):
        nxt = depth.copy()
        for a, b in edges:
            nxt[b] = max(nxt[b], depth[a]+1)
        if nxt == depth:
            break
        depth = nxt
    else:
        raise RuntimeError("flatten: hierarchy deeper than 300 or cyclic")
    if chosen > 1:
        raise RuntimeError(f"flatten: the chosen top names {chosen} cells, and duplicate names cannot root one flatten")
    roots = set(range(nc)) - {b for _, b in edges}
    if chosen <= 0 and len(roots) != 1:
        raise RuntimeError(f"flatten needs exactly one top cell, found {len(roots)}")


@pytest.mark.parametrize("cells,nc,parents,children,chosen", [
    ([], 0, [], [], 0), ([0], 1, [], [], 0), ([0, 1, 1], 2, [0, 0], [1, 2], 0),
    ([0], 3, [], [], 1), ([0], 3, [], [], 2), ([0], 1, [0], [0], 2),
    ([-1], 1, [0], [0], 2), ([0], 1, [1], [0], 2),
    (range(301), 301, range(300), range(1, 301), 1),
])
def test_level_checks_in_refusal_order(cells, nc, parents, children, chosen):
    cols = dict(cell=_pin(np.array(cells, np.int32)))
    edges = dict(parent_cell_trans_id=_pin(np.array(parents, np.int64)),
                 ref_cell_trans_id=_pin(np.array(children, np.uint32)))
    try:
        expected = _levels(cells, nc, parents, children, chosen)
    except (IndexError, RuntimeError) as error:
        _refusal(type(error), str(error), kernel.p7_level_check, cols, nc, edges, chosen)
    else:
        _equal(kernel.p7_level_check(cols, nc, edges, chosen), expected)


@pytest.mark.parametrize("rows", [None, [], [4], [5, 0, 5, 2]])
def test_implicit_edge_owners_and_column_equality(rows):
    v = np.array([3, 15, 4, 9], np.int16)
    offsets = np.array([0, 2, 2, 5, 6], np.int32)
    ids = np.arange(6) if rows is None else np.array(rows, np.int64)
    got = kernel.p7_edge_variants(_pin(v), _pin(offsets), None if rows is None else _pin(ids), 6, _native=True)
    ref = v[np.searchsorted(offsets[1:], ids, side="right")].astype(np.int64)
    _equal(got, ref, True)
    for value in (3, 4, 9):
        _equal(kernel.p7_all_equal(got, value), bool(np.all(ref == value)))


@pytest.mark.parametrize("sizes,starts", [([], []), ([0], [0]), ([2, 1, 0, 2], [0, 0, 4, 2]),
                                          ([2, 2], [2, 2])])
def test_signed_lower_median(sizes, starts):
    x = np.array([-2**31, 2**31-1, -1, 2], np.int32)
    y = np.array([-2**31, 2**31-1, 5, 11], np.int64)
    areas = []
    for size, start in zip(sizes, starts):
        xs, ys = x[start:start+size].tolist(), y[start:start+size].tolist()
        area = (max(xs)-min(xs))*(max(ys)-min(ys)) if size else 0
        areas.append((area + 2**63) % 2**64 - 2**63)
    expected = sorted(areas)[(len(areas)-1)//2] if areas else 0
    _equal(kernel.p7_median_box_area(_pin(x), _pin(y), starts, sizes), expected)


def test_argument_order_in_audit_and_variant_commands():
    _, rows = _audit([[0, 0, 3, 3]])
    _refusal(KeyError, "'other'", rows.window, [[1]], "other", 1, 2)
    _refusal(ValueError, "hier mask must be one-dimensional", rows.decide, [-1], [[4]])
    _refusal(IndexError, "hier rows: row outside audit", rows.decide, [-1], [])
    _refusal(ValueError, "hier decision: bit count differs from rows", rows.decide, [0], [])
    try:
        _join(np.array([0]), [[1, 2]], np.array([0]))
    except ValueError as error:
        _refusal(ValueError, str(error), rows.join_flags, [-1], [[1, 2]])
    _refusal(ValueError, "Buffer has wrong number of dimensions (expected 1, got 2)",
             kernel.p7_variants, dict(cell=[0], angle=[[1]]), 1)
    bad = dict(cell=[-1], angle=[np.nan], mag=[1], mirror=[0])
    _refusal(IndexError, "variant cell outside layout", kernel.p7_variants, bad, 1)
    _refusal(ValueError, "nonfinite variant", kernel.p7_variants, dict(bad, cell=[0]), 1)
    _refusal(ValueError, "edge variant offsets differ from polygons", kernel.p7_edge_variants, [4], [], [-1])
    _refusal(IndexError, "edge outside polygon stream", kernel.p7_edge_variants, [4], [0, 1], [-1])
    _refusal(ValueError, "ring column counts differ", kernel.p7_median_box_area, [1], [], [-1], [2])


def test_mixed_pinned_relation_columns_and_foreign_shape_errors():
    _, consumer = _audit([[0, 0, 4, 4], [10, 2, 12, 5]])
    ids = np.array([1, 0, 1], np.int64)
    bits = np.array([2, 4, 0], np.int16)
    other = [2, 2, 1]
    got = consumer.join_flags(_pin(ids), [other, _pin(bits)], _native=True)
    _equal(got, _join(ids, [other, bits], np.arange(2)), True)
    ragged = [[0, 1], [1]]
    with pytest.raises(ValueError) as expected:
        _join(ids, ragged, np.arange(2))
    _refusal(ValueError, str(expected.value), consumer.join_flags, [-1]*3, ragged)


@pytest.mark.parametrize("codes", [[0], [1], [0, 1]])
def test_width_and_height_windows_in_placed_axes(codes):
    fields = "a_parent a_child a_code a_x a_y a_cols a_rows a_cx a_cy a_rx a_ry"
    h = dict.fromkeys(fields.split(), ())
    h.update(cell_count=2, tops=[0], s_parent=[0]*len(codes), s_child=[1]*len(codes),
             s_code=codes, s_x=[40*i for i in range(len(codes))], s_y=[0]*len(codes))
    columns = dict(x=np.array([0, 0, 4, 4], np.int32), y=np.array([0, 9, 9, 0], np.int32),
                   sizes=[4], cell=[1])
    consumer = kernel.P7Rows(kernel.HierMergeAudit(h, columns, threads=1), [1])
    for kind, dims in (("width", [4, 9]), ("height", [9, 4])):
        for lo, hi in ((4, 5), (0, 10)):
            placed = _window([dims[c % 2] for c in codes], lo, hi)
            expected = None if placed.any() != placed.all() else placed[:1]
            _equal(consumer.window([0], kind, lo, hi, _native=True), expected, True)


def test_cut_nonrectangle_projects_at_either_polarity():
    fields = "s_parent s_child s_code s_x s_y a_parent a_child a_code a_x a_y a_cols a_rows a_cx a_cy a_rx a_ry"
    h = dict.fromkeys(fields.split(), ()) | dict(cell_count=1, tops=[0])
    t = dict(x=np.array([0, 4, 0], np.int32), y=np.array([0, 0, 7], np.int32), sizes=[3], cell=[0])
    rows = np.array([0, 0], np.int64)
    bits = np.array([4, 2], np.uint8)
    consumer = kernel.P7Rows(kernel.HierMergeAudit(h, t, threads=1), [0])
    assert not consumer.rectangles(rows)
    _equal(consumer.shrink_survivors(rows, -10, -10), rows)
    for negate in (True, False):
        want = _decide(rows, bits, np.array([0]), np.array([False]), 1, negate, 0.9)
        _equal(consumer.decide(rows, bits, 1, negate, 0.9, _native=True), want, True)
