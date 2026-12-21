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
"""Merged-view admission, hole topology and ordered hierarchical routing."""
import numpy as np
import pytest

from davinci import _cppcmds as cmds, _cpphier, _cpphier_cover, _kernel as kernel
from davinci.cpproute import CppLayer
from davinci.layer import Layer
from davinci.settings import settings
from test_cmd_edges import _ring_edges, _source
from test_py2cpp_full_py030 import box, columns, same_columns

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)


def _polygon(rings):
    return kernel.Region.from_rings(1, *columns(rings, np.int64), merge=False)


def _rect(x0, y0, x1, y1):
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


def test_lazy_merge_retains_hole_and_rows():
    bars = [_rect(0, 0, 12, 2), _rect(0, 10, 12, 12), _rect(0, 0, 2, 12), _rect(10, 0, 12, 12)]
    pieces = _polygon(bars + bars[:1])
    holder = CppLayer.born("polygon", _source([]), pieces, merged=False)
    assert cmds._held_region(holder) is None
    assert not cmds._empty_source(holder)
    assert holder._cpp_rows_region() is pieces
    merged = holder._cpp_region()
    # Union of the four bars, counting the overlapping corners only once.
    covered = {(x, y) for x in range(12) for y in range(12) if x < 2 or y < 2 or x >= 10 or y >= 10}
    assert (merged.exact_area(), merged.count(), merged.bbox()) == (len(covered), 1, (0, 0, 12, 12))
    x, y, sizes = merged.hull_and_hole_rings()
    assert len(sizes) == 2
    for xx, yy, expected in zip(np.split(x, sizes.cumsum()[:-1]), np.split(y, sizes.cumsum()[:-1]), [-288, 128]):
        assert sum(xx * np.roll(yy, -1) - yy * np.roll(xx, -1)) == expected
    assert cmds._stitchable("join", merged) is merged
    assert cmds._held_region(holder) is holder._cpp_region() is merged
    assert holder._handle is pieces


@pytest.mark.parametrize("points", [None, [], [(0, 0)], [(1, 3), (1, 3), ((1 << 31) - 8, -2)]])
def test_window_layer_registration_and_winding(points):
    layer = _source([])
    meas = cmds._RegionMeasure(layer, None)
    corners = None if points is None else np.asarray(points, dtype=np.int32).reshape(-1, 2).T
    out = meas.windows(corners, (6, 7))
    wanted = []
    for x, y in points or []:
        # The point box starts counter-clockwise and tidy reverses that sequence.
        wanted.append([(x, y + 7), (x + 6, y + 7), (x + 6, y), (x, y)])
    same_columns(out.row_vertices()[:3], columns(wanted, np.int32))
    assert out._layout is layer._layout and out._lay_id is not None and not out._clean


def test_empty_sources_edge_rows_and_closing_edge():
    plain = _source([])
    adopted = CppLayer.adopt(plain)
    assert cmds._flat_row_count(plain) == 0
    assert cmds._empty_source(plain) and cmds._empty_source(adopted)
    assert adopted._handle is None
    assert adopted._cpp_region().count() == 0
    assert not cmds._empty_source(adopted) and cmds._empty_source(adopted, built_ok=True)
    rings = [box(-10), box(-10), [(0, 0), (0, 3), (3, 3)]]
    source = _source(rings)
    edges = Layer.from_edge_array(source, _ring_edges(source))
    want = np.asarray([(*p, *q) for ring in rings for p, q in zip(ring, ring[1:] + ring[:1])], dtype=np.int64)
    np.testing.assert_array_equal(cmds._edge_rows(edges), want)
    assert cmds._flat_row_count(edges) is None
    for n in range(len(rings) + 1):
        axes = all(p[0] == q[0] or p[1] == q[1] for ring in rings[:n]
                   for p, q in zip(ring, ring[1:] + ring[:1]))
        assert cmds._host_rectilinear(*columns(rings[:n], np.int32)) == axes
    with pytest.raises(NotImplementedError) as error:
        cmds._edge_rows(source)
    assert str(error.value) == "no C++ bridge for a 'polygon' layer here"
    with pytest.raises(NotImplementedError) as error:
        CppLayer.adopt(edges)._cpp_region()
    assert str(error.value) == "a C++ region needs polygons"


@pytest.mark.parametrize("left,right,share", [(0, 0, 0.), (1, 1, 1.), (3, 1, .5), (1, 3, .25)])
def test_join_count_order(monkeypatch, left, right, share):
    like = _source([])
    a, b = (_polygon([box(i * 10) for i in range(n)]) for n in (left, right))
    layers = [CppLayer.born("polygon", like, h) for h in (a, b)]
    observed = []
    marker = object()

    def union(big, small, op):
        observed.append((big, small, op))
        return marker, None

    monkeypatch.setattr(cmds, "_boolean_of", union)
    monkeypatch.setattr(cmds, "_JOIN_UNION_SHARE", share)
    result = cmds._joined_view(*layers)
    order = sorted([(left, a), (right, b)], key=lambda t: t[0])
    accepted = order[0][0] <= share * order[1][0]
    assert result is (marker if accepted else False)
    assert observed == ([(order[1][1], order[0][1], "or")] if accepted else [])


@pytest.mark.parametrize("op,kept,fresh,cover,built", [
    ("not", True, False, False, False), ("or", False, True, True, True), ("and", False, True, True, True),
    ("not", False, False, False, True), ("and", False, False, True, False), ("not", False, False, True, True),
])
def test_cell_route_order(monkeypatch, op, kept, fresh, cover, built):
    calls = []

    def note(tag, result):
        calls.append(tag)
        return result

    monkeypatch.setattr(cmds, "_kept_deep", lambda *args: note("keep", "stored" if kept else None))
    monkeypatch.setattr(cmds, "_deep_pair_wanted",
                        lambda *args, built_ok=False: note("built" if built_ok else "fresh", built if built_ok else fresh))
    monkeypatch.setattr(_cpphier_cover, "cover_takes", lambda *args: note("cover", cover))
    monkeypatch.setattr(cmds, "_deep_lifted",
                        lambda *args, native_only, built_ok=False: note(("lift", native_only, built_ok), "lifted"))
    monkeypatch.setattr(_cpphier, "hier_boolean", lambda *args, lift: note("hier", None) or (lift() if lift else None))
    got = cmds._answered_in_cells(object(), object(), op, native_only=True)
    expected = ["keep"]
    if not kept:
        if op in ("and", "not"):
            expected += ["fresh"] + ([] if fresh else ["cover"] + (["built"] if cover else []))
        expected += ["hier"]
        if op in ("and", "not") and (fresh or cover and built):
            expected.append(("lift", True, not fresh))
    assert calls == expected
    assert got == ("stored" if kept else "lifted" if isinstance(expected[-1], tuple) else None)


@pytest.mark.parametrize("input_ok,repair", [(True, None), (False, "valid"), (False, None), (False, "invalid")])
def test_answer_validation_precedes_publication(input_ok, repair):
    from types import SimpleNamespace

    calls = []
    placed = None if repair is None else SimpleNamespace(exportable=lambda: calls.append("placed") or repair == "valid")
    handle = SimpleNamespace(exportable=lambda: calls.append("source") or input_ok,
                             with_stranded_holes_placed=lambda: calls.append("repair") or placed)
    if input_ok or repair == "valid":
        assert cmds._stitchable("xor", handle) is (handle if input_ok else placed)
    else:
        with pytest.raises(NotImplementedError) as error:
            cmds._stitchable("xor", handle)
        assert str(error.value) == "xor: a hole of the answer is not inside its hull, so its rings cannot be stitched"
    assert calls == (["source"] if input_ok else ["source", "repair"] + ([] if placed is None else ["placed"]))
