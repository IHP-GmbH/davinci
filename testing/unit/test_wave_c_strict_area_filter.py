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
"""Area, perimeter and box filters measured from the set's own paths, never a keyhole export.

1.2.0's compiled route measured a merged set as it holds it (a hull's area
less its holes'); the port exported every polygon as a stitched keyhole ring
first -- 2 s for one GF180 field polygon with half a million holes. The
answers are klayout.db's, merged and raw, and the work counter shows no
export is made for these measures.
"""

import klayout.db as kdb
import pytest

import davinci
from davinci import _kernel


@pytest.fixture(autouse=True)
def native(monkeypatch):
    """The compiled route."""


def _plate(holes):
    """A plate with `holes` square holes in a row."""
    plate = kdb.Polygon(kdb.Box(0, 0, 3000 * holes + 1000, 3000))
    for i in range(holes):  # loop-ok: fixture
        plate.insert_hole(kdb.Box(3000 * i + 1000, 1000, 3000 * i + 2000, 2000))
    return plate


SHAPES = [kdb.Polygon(kdb.Box(0, 10000, 1000, 11000)), kdb.Polygon(kdb.Box(500, 10000, 1500, 11000)),  # overlap
          kdb.Polygon(kdb.Box(5000, 10000, 5400, 10400)), _plate(40)]


def _layer(tmp_path):
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    for polygon in SHAPES:  # loop-ok: fixture
        top.shapes(layout.layer(1, 0)).insert(polygon)
    path = tmp_path / "area.gds"
    layout.write(str(path))
    return davinci.Layout(str(path)).read_layer(1, 0)


def _region(layer):
    """A layer's rows as a klayout region."""
    x, y, sizes, offsets = layer.as_flat()._host_row_vertices()
    region = kdb.Region()
    for n, at in zip(sizes.tolist(), offsets.tolist()):  # loop-ok: answer rows
        region.insert(kdb.Polygon([kdb.Point(int(x[k]), int(y[k])) for k in range(at, at + n)]))
    return region


@pytest.mark.parametrize("raw", [False, True], ids=["merged", "raw"])
@pytest.mark.parametrize("command,bounds,reference", [
    ("with_area", (1.2, None), lambda r: r.with_area(1200000, None, False)),
    ("with_area", (0, 0.5), lambda r: r.with_area(0, 500000, False)),
    ("with_perimeter", (5.0, None), lambda r: r.with_perimeter(5000, None, False)),
    ("with_bbox_width", (1.2, None), lambda r: r.with_bbox_width(1200, None, False)),
])
def test_filters_equal_klayout(tmp_path, raw, command, bounds, reference):
    """Overlapping boxes and a plate with holes: klayout.db's selection, merged and raw."""
    layer = _layer(tmp_path)
    layer = layer.raw() if raw else layer
    want = kdb.Region(SHAPES)
    want.merged_semantics = not raw
    got = _region(getattr(layer, command)(*bounds))
    assert (got ^ reference(want)).is_empty()


def test_totals_equal_klayout(tmp_path):
    """The area total of the merged layer is klayout's merged area (both in dbu^2, exact)."""
    layer = _layer(tmp_path)
    assert layer.area().value == kdb.Region(SHAPES).merged().area()


def test_no_keyhole_export_for_stored_measures(tmp_path):
    """Area, perimeter, holes and box filters on a merged set make no keyhole export (W324, counted)."""
    layer = _layer(tmp_path).merged()
    before = _kernel.port_p3_keyhole_exports()
    layer.with_area(0.5, None)
    layer.with_perimeter(1.0, None)
    layer.with_holes(1)
    layer.with_bbox_width(1.0, None)
    layer.area()
    assert _kernel.port_p3_keyhole_exports() == before
