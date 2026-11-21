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
"""A routed selection of a reference, over a deep read.

``overlapping`` (a ``select``) answers a reference whose
rows are the deep read's stored rows, one per shape of a cell. The C++ route
reads such a layer as its merged flat region -- one polygon per placed image
-- so a selection's rows are positions in that region, not in the
reference. They must name the region's rows (its merged view), never be
composed with the reference's index as if they were its own: the GF180 deck's
MIMTM.2 (``top_via.overlapping(mimtm_virtual).not_outside(topmin1_metal)``)
raised ``IndexError`` on caravel_180014fb that way.

The scene: cell A holds two vias (1/0), placed three times; a box (2/0)
over every image; metal (3/0) over the third placement's second via only,
and a metal box that covers the first placement's both vias.
"""

import pytest

import davinci
from davinci import cpproute
from davinci.settings import settings

pytestmark = pytest.mark.host

VIA, VIRTUAL, METAL = (1, 0), (2, 0), (3, 0)


@pytest.fixture(autouse=True)
def _cpp_route():
    """The C++ route on a CPU run.

    Yields
    ------
    None
        Nothing; the session's route and device afterwards.
    """
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


def _planted(path, metal_boxes):
    """Write the scene of the module docstring with the given metal boxes."""
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.dbu = 0.001
    via, virtual, metal = (layout.layer(*lp) for lp in (VIA, VIRTUAL, METAL))  # loop-ok: three
    a = layout.create_cell("A")
    a.shapes(via).insert(kdb.Box(0, 0, 100, 100))
    a.shapes(via).insert(kdb.Box(300, 0, 400, 100))
    top = layout.create_cell("TOP")
    for dx in (0, 1000, 2000):  # loop-ok: fixture
        top.insert(kdb.CellInstArray(a.cell_index(), kdb.Trans(dx, 0)))
    top.shapes(virtual).insert(kdb.Box(-50, -50, 2450, 150))
    for box in metal_boxes:  # loop-ok: fixture
        top.shapes(metal).insert(kdb.Box(*box))
    layout.write(path)


def _boxes(layer):
    """A polygon layer's merged polygons as sorted boxes (x0, y0, x1, y1), in dbu."""
    x, y, sizes = cpproute.CppLayer.adopt(layer)._cpp_region().rings()
    out, start = [], 0
    for size in sizes.tolist():  # loop-ok: a handful
        xs, ys = x[start:start + size], y[start:start + size]
        out.append((int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))
        start += size
    return sorted(out)


def _kl(path, name):
    """KLayout 0.30.9's answer of ``via.overlapping(virtual).<name>(metal)``."""
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.read(path)
    top = layout.top_cell()
    via, virtual, metal = (kdb.Region(top.begin_shapes_rec(layout.layer(*lp)))  # loop-ok: three
                           for lp in (VIA, VIRTUAL, METAL))
    got = getattr(via.overlapping(virtual), name)(metal)
    return sorted((b.left, b.bottom, b.right, b.top) for b in (p.bbox() for p in got.each()))  # loop-ok: few


@pytest.mark.parametrize("name", ["not_outside", "outside", "overlapping", "not_overlapping",
                                  "interacting", "not_interacting"])
@pytest.mark.parametrize("metal_boxes", [[(2250, -50, 2450, 150)],
                                         [(2250, -50, 2450, 150), (-50, -50, 450, 150)]])
def test_a_selection_of_a_deep_reference_names_the_regions_rows(tmp_path, name, metal_boxes):
    path = str(tmp_path / "ref.gds")
    _planted(path, metal_boxes)
    layout = davinci.Layout(path)
    picked = layout.read_layer(*VIA).overlapping(layout.read_layer(*VIRTUAL))
    assert picked.is_ref
    got = getattr(picked, name)(layout.read_layer(*METAL))
    assert _boxes(got) == _kl(path, name)
