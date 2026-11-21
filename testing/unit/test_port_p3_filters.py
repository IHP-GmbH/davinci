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
"""Native filter columns and route proofs on small flat and placed inputs."""
import json
import pathlib

import numpy as np
import pytest
import _gdsgen as g

import davinci
from davinci import _kernel
from davinci.settings import settings
from davinci.cpproute import CppLayer


@pytest.fixture(autouse=True)
def host():
    before = settings.device, settings.flat_ratio_force_flattening
    settings.device = "cpu"
    settings.flat_ratio_force_flattening = 0.0
    yield
    settings.device, settings.flat_ratio_force_flattening = before


def region(rings):
    return _kernel.Region.from_rings(0, np.array([x for r in rings for x, y in r], dtype=np.int64),
                                     np.array([y for r in rings for x, y in r], dtype=np.int64),
                                     np.array([len(r) for r in rings], dtype=np.int64), merge=False)


def test_raw_shape_and_exact_integer_windows():
    rings = [[(0, 0), (0, 10), (10, 10), (10, 0)],
             [(20, 0), (20, 10), (25, 10), (30, 10), (30, 0)],
             [(40, 0), (50, 10), (60, 0)]]
    r = region(rings)
    assert _kernel.port_p3_filter(r, "box", "1", "1", True).tolist() == [0]
    assert _kernel.port_p3_filter(r, "rectilinear", "1", "1", True).tolist() == [0, 1]
    assert _kernel.port_p3_filter(r, "area", "100", "100", True).tolist() == [0, 1, 2]
    assert _kernel.port_p3_filter(r, "area", "100", "100", False, True).tolist() == [0, 1, 2]
    assert _kernel.port_p3_total(r, "area") == 300
    assert _kernel.port_p3_filter(r, "relative_height", "1", "1", True).tolist() == [0, 1]


def test_perimeter_cancels_a_retraced_hole_cut():
    donut = [(0, 0), (0, 20), (20, 20), (20, 0), (0, 0),
             (5, 5), (15, 5), (15, 15), (5, 15), (5, 5), (0, 0)]
    r = region([donut])
    assert _kernel.port_p3_total(r, "perimeter") == 120
    assert _kernel.port_p3_total(r, "area") == 300


def test_area_beyond_double_integer_precision():
    n = 1 << 28
    r = region([[(0, 0), (0, n), (n, n), (n, 0)]])
    area = n*n
    assert _kernel.port_p3_filter(r, "area", str(area), str(area), True).tolist() == [0]
    assert _kernel.port_p3_filter(r, "area", str(area+1), None).tolist() == []
    assert _kernel.port_p3_total(r, "area2") == area*2


def fixture(tmp_path, deep):
    shapes = g.boundary(1, 0, [(0, 0), (0, 1000), (2000, 1000), (2000, 0)])
    shapes += g.boundary(1, 0, [(4000, 0), (4000, 1000), (5000, 1000), (5000, 0)])
    shapes += g.boundary(1, 0, [(7000, 0), (7500, 1500), (8000, 0)])
    if deep:
        cells = g.structure("LEAF", shapes)
        cells += g.structure("INNER", g.sref("LEAF", 0, 0))
        cells += g.structure("MIDDLE", g.sref("INNER", 0, 0))
        placements = b"".join(g.sref("MIDDLE", q*20000, 0, reflect=bool(q % 2), angle=q*90) for q in range(4))
        placements += g.aref("MIDDLE", 100000, 0, 2, 2, 20000, 20000)
        cells += g.structure("TOP", placements)
    else:
        cells = g.structure("TOP", shapes)
    path = tmp_path / ("deep.gds" if deep else "flat.gds")
    path.write_bytes(g.library(cells))
    return str(path)


def rings_of(layer):
    x, y, sizes, off = layer.as_flat()._host_row_vertices()
    result = []
    for n, a in zip(sizes, off):
        points = list(zip(x[a:a+n].tolist(), y[a:a+n].tolist()))
        forms = [tuple(points[k:] + points[:k]) for k in range(len(points))]
        rev = points[::-1]
        forms += [tuple(rev[k:] + rev[:k]) for k in range(len(rev))]
        result.append(min(forms) if forms else ())
    return sorted(result)


def refused(*args, **kwargs):
    raise AssertionError("preserved body executed")


FILTERS = [
    ("with_area", (1.0, None)), ("without_area", (1.0,)),
    ("with_perimeter", (4.0, 7.0)), ("without_perimeter", (4.0,)),
    ("rectangles", ()), ("non_rectangles", ()),
    ("rectilinear", ()), ("non_rectilinear", ()),
    ("with_relative_height", (.5, 1.0)), ("without_relative_height", (.5, 1.0)),
    ("with_bbox_min", (1.0,)), ("without_bbox_max", (1.0,)),
    ("with_area_ratio", (1.0, 2.0)), ("without_bbox_aspect_ratio", (1.0,)),
    ("squares", ()), ("non_squares", ()),
    ("without_bbox_min", (1.0,)), ("with_bbox_max", (1.0, None)),
    ("with_bbox_width", (1.0,)), ("without_bbox_width", (1.0, None)),
    ("with_bbox_height", (None, 1.5)), ("without_bbox_height", (1.0,)),
    ("without_area_ratio", (1.0,)), ("with_bbox_aspect_ratio", (1.0, 3.0)),
    ("area_ratio", (1.0, 2.0)), ("bbox_aspect_ratio", (1.0, 3.0)),
    ("with_holes", ()), ("without_holes", ()),
]


# The rows each filter selected when the 1.2.0 bodies answered, frozen
# once (data/frozen/port_p3_filters.json) and keyed by filter and input.
def frozen(key):
    path = pathlib.Path(__file__).parent / "data" / "frozen" / "port_p3_filters.json"
    return json.loads(path.read_text(encoding="utf-8"))["answers"][key]


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("name,args", FILTERS)
def test_filters_equal_the_frozen_answers_without_fallback(tmp_path, monkeypatch, deep, raw, name, args):
    path = fixture(tmp_path, deep)
    expected = [tuple(map(tuple, ring)) for ring in frozen(f"{name}|deep={int(deep)}|raw={int(raw)}")]
    native = davinci.Layout(path).read_layer(1, 0)
    native = native.raw() if raw else native
    monkeypatch.setattr(CppLayer, "_cpp_fallback", refused)
    monkeypatch.setattr(CppLayer, "_cpp_interface", refused)
    answer = getattr(native, name)(*args)
    assert rings_of(answer) == expected


@pytest.mark.parametrize("mode", ["inside", "outside", "interacting", "covering", "overlapping"])
def test_raw_duplicate_relations_keep_row_identity(mode):
    box = [(0, 0), (0, 10), (10, 10), (10, 0)]
    receiver = region([box, box])
    argument = region([[(-1, -1), (-1, 11), (11, 11), (11, -1)]])
    yes = _kernel.port_p3_relation(receiver, argument, mode).tolist()
    no = _kernel.port_p3_relation(receiver, argument, mode, negate=True).tolist()
    assert sorted(yes + no) == [0]
    assert yes in ([], [0])


def test_native_condition_identity_algebra():
    mine = [3, 8, 9]
    assert _kernel.port_p3_combine(mine, [[3, 9], [8, 9]], 0).tolist() == [2]
    assert _kernel.port_p3_combine(mine, [], 0).tolist() == [0, 1, 2]
    assert _kernel.port_p3_combine(mine, [], 1).tolist() == []
    assert _kernel.port_p3_combine(mine, [[3, 9]], 2).tolist() == [1]


def test_perimeter_at_a_far_int64_origin():
    origin = 1 << 45
    ring = [(origin, origin), (origin, origin + 10), (origin + 10, origin + 10), (origin + 10, origin)]
    assert _kernel.port_p3_total(region([ring]), "perimeter") == 40


def test_perimeter_of_a_row_wider_than_the_native_edge_cache():
    top = [(i*1000000000, 100 + (i % 2)*10) for i in range(6)]
    bottom = [(i*1000000000, (i % 2)*10) for i in range(5, -1, -1)]
    ring = top + bottom
    # KLayout's integer polygon holds int32 coordinates; this row spans 5e9 dbu,
    # so it is measured on KLayout's double polygon (every vertex is exact there).
    import klayout.db as kdb
    expected = round(kdb.DSimplePolygon([kdb.DPoint(x, y) for x, y in ring], True).perimeter())
    assert _kernel.port_p3_total(region([ring]), "perimeter") == expected == 10000000200


def test_raw_overflow_does_not_reject_a_safe_merged_area():
    from _scalarcases import registered
    side = 1 << 28
    ring = [(0, 0), (0, side), (side, side), (side, 0)]
    layer = registered([ring]*128, dtype=np.int64)
    assert layer.area().value == side*side
    with pytest.raises(OverflowError, match="total area"):
        layer.raw().area()
