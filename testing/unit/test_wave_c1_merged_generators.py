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
"""``snap`` / ``snapped`` / ``extent_refs`` read their receiver MERGED.

Merged semantics is the default of every command that does not say
otherwise, and the reference's: abutting or overlapping rows are one
polygon, snapped as one and given one reference box. These commands read
the stored rows instead -- on flat and hierarchical input alike -- so on the
corpus's arrays, rows, overlaps, twins, mixed and frames families they
answered per row (rows: four 1000-dbu rails snapped where the reference has
one 4000-dbu rail). The answers are KLayout 0.30.9's own through
``klayout.db``, on the flat file, and equal to its deep answer.
"""

import klayout.db as db
import numpy as np
import pytest

import davinci
from davinci.cpproute import CppLayer, route_counts
from davinci.settings import settings
from hiercorpus import write
from hiercorpus.compare import snapshot, kl_snapshot

pytestmark = [pytest.mark.host]

FAMILIES = ["arrays", "rows", "overlaps", "twins", "mixed", "frames"]


@pytest.fixture(autouse=True)
def native_route(monkeypatch):
    """The C++ route, one thread; the command's interface may not be handed the call."""
    monkeypatch.setattr(settings, "threads", 1)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("the command's interface was handed the call")

    monkeypatch.setattr(CppLayer, "_cpp_interface", forbidden)


def _reference(flat_path):
    """Layer 1/0 of the flat file as a flat klayout.db region."""
    layout = db.Layout()
    layout.read(str(flat_path))
    return layout, db.Region(layout.top_cell().begin_shapes_rec(layout.layer(1, 0)))


def _counted(layer, name, *args):
    """Run ``name`` on the layer, asserting the C++ route answered it."""
    before = route_counts()["cpp"].get(name, 0)
    got = getattr(layer, name)(*args)
    assert route_counts()["cpp"].get(name, 0) > before
    return got


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("hier", [False, True])
@pytest.mark.parametrize("name", ["snapped", "snap"])
def test_snapping_reads_merged_polygons(tmp_path, family, hier, name):
    """``snapped(0.005, 0.007)``: the reference's ``Region.snapped(5, 7)``."""
    paths = write(tmp_path, family)
    _layout, region = _reference(paths[1])
    a = davinci.Layout(str(paths[0 if hier else 1]), top_cell="TOP").read_layer(1, 0)
    got = _counted(a, name, 0.005, 0.007)
    assert snapshot(got, properties=False) == kl_snapshot(region.snapped(5, 7))


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("hier", [False, True])
def test_extent_refs_reads_merged_polygons(tmp_path, family, hier):
    """One reference box per MERGED polygon: ``Region.extent_refs``."""
    paths = write(tmp_path, family)
    _layout, region = _reference(paths[1])
    a = davinci.Layout(str(paths[0 if hier else 1]), top_cell="TOP").read_layer(1, 0)
    got = _counted(a, "extent_refs", 0.25, 0.25, 0.75, 0.75)
    assert snapshot(got, properties=False) == kl_snapshot(region.extent_refs(0.25, 0.25, 0.75, 0.75, 0, 0))


@pytest.mark.parametrize("width", [32, 64])
def test_raw_rows_still_snap_one_by_one(tmp_path, width):
    """``raw()`` is the escape from merged semantics: each row alone.

    Two overlapping boxes as generated rows of the given width: raw, each is
    snapped by itself (the reference's raw region); merged, as their union.
    """
    paths = write(tmp_path, "deep")
    layout = davinci.Layout(str(paths[1]), top_cell="TOP")
    boxes = [(0, 0, 1003, 1001), (500, 500, 1507, 1509)]
    x = np.array([v for b in boxes for v in (b[0], b[0], b[2], b[2])], dtype=f"int{width}")
    y = np.array([v for b in boxes for v in (b[1], b[3], b[3], b[1])], dtype=f"int{width}")
    rows = davinci.Layer.from_vertices(201, 0, x, y, np.array([4, 4]), layout=layout)
    raw_ref = db.Region()
    raw_ref.merged_semantics = False
    for b in boxes:
        raw_ref.insert(db.Box(*b))
    merged_ref = db.Region([db.Box(*b) for b in boxes])
    got_raw = _polygons(rows.raw().snapped(0.005, 0.007))
    got_merged = _polygons(rows.snapped(0.005, 0.007))
    assert got_raw == sorted(db.Polygon(p).to_s() for p in raw_ref.snapped(5, 7).each())
    assert got_merged == sorted(db.Polygon(p).to_s() for p in merged_ref.snapped(5, 7).each())


def _polygons(layer):
    """A generated layer's rows as sorted normalised polygon strings."""
    x, y, sizes = layer.row_vertices()[:3]
    out, at = [], 0
    for size in sizes:
        poly = db.Polygon([db.Point(int(x[i]), int(y[i])) for i in range(at, at + int(size))])
        out.append(poly.to_s())
        at += int(size)
    return sorted(out)
