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
"""A deep layer's merge on a CPU run is the C++ one, sloped edges included.

``merged()`` of a deep receiver keeps its rows in their cells (the merge of
each interaction group in the frame it resolves in). On a CPU run that merge
is the geometry core's (``_cppcmds._host_deep_merge``), for curved layouts
too: these tests hold its answer, projected flat, to the flat merge of the
flattened layer -- the same covered area, the same polygons -- and to
KLayout's deep merge.
"""

import numpy as np
import pytest

import _gdsgen as G
import davinci
from davinci.settings import settings

pytestmark = pytest.mark.host

#: A 2 um x 1 um box and a sloped triangle overlapping it, in one cell.
BOX = [(0, 0), (2000, 0), (2000, 1000), (0, 1000)]
TRI = [(1500, 500), (3500, 500), (2500, 2300)]


@pytest.fixture(autouse=True)
def _a_cpu_run():
    """Every test on a CPU run, the session's device afterwards.

    Yields
    ------
    None
        Nothing.
    """
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


def _deep_layer(tmp_path):
    """Read 1/0 of a layout whose cell is placed four times, two copies abutting.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Where the GDS is written.

    Returns
    -------
    davinci.Layer
        The deep read layer.
    """
    leaf = G.structure("LEAF", G.boundary(1, 0, BOX) + G.boundary(1, 0, TRI))
    places = (G.sref("LEAF", 0, 0) + G.sref("LEAF", 3000, 0)
              + G.sref("LEAF", 0, 10000, angle=90.0)
              + G.sref("LEAF", 10000, 10000, reflect=True))
    path = tmp_path / "sloped.gds"
    path.write_bytes(G.library(leaf + G.structure("TOP", places)))
    layer = davinci.Layout(str(path)).read_layer(1, 0)
    assert layer.flatness_ratio <= 0.9, "the layer routed flat; the case tests nothing"
    return layer


def _area_and_count(layer):
    """Total area (dbu^2, exact) and polygon count of a layer's flat merge.

    Parameters
    ----------
    layer : davinci.Layer
        Any polygon layer.

    Returns
    -------
    tuple
        ``(area2, count)``: twice the merged flat area, and how many merged
        polygons the flat projection has.
    """
    flat = layer.flatten().merged()
    x, y = np.asarray(flat.x, dtype=np.int64), np.asarray(flat.y, dtype=np.int64)
    sizes = np.asarray(flat.sizes, dtype=np.int64)
    area2, start = 0, 0
    for n in sizes.tolist():
        xs, ys = x[start:start + n], y[start:start + n]
        area2 += abs(int(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))))
        start += n
    return area2, int(sizes.size)


def test_the_deep_merge_is_the_flat_merge_without_the_tensor_body(tmp_path):
    layer = _deep_layer(tmp_path)
    want = _area_and_count(layer)
    from davinci._cppcmds import _host_deep_merge

    got = _host_deep_merge(layer)
    assert got is not None
    assert got._deep_rows
    assert _area_and_count(got) == want


def _klayout_deep_merged(path):
    """KLayout's deep ``merged()`` of 1/0, flattened (each point placed once): its polygons as strings."""
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.read(str(path))
    store = kdb.DeepShapeStore()
    merged = kdb.Region(layout.top_cell().begin_shapes_rec(layout.layer(1, 0)), store).merged()
    merged.flatten()
    got = sorted(str(kdb.Polygon(p)) for p in merged.each())
    del merged, store
    return got


def _flat_polygons(layer):
    """A deep answer's flattened polygons (no merge after placing), as KLayout writes them."""
    import klayout.db as kdb

    flat = layer.flatten()
    x, y = np.asarray(flat.x, dtype=np.int64), np.asarray(flat.y, dtype=np.int64)
    out, start = [], 0
    for n in np.asarray(flat.sizes, dtype=np.int64).tolist():
        out.append(str(kdb.Polygon([kdb.Point(int(a), int(b)) for a, b in zip(x[start:start + n], y[start:start + n])])))
        start += n
    return sorted(out)


#: A 45-degree triangle overlapping BOX: every crossing with it lands on the grid, so the cell's own merge is exact
#: in any engine and the comparison with KLayout reads the placement alone.
TRI45 = [(1500, 500), (3500, 500), (2500, 1500)]


def _magnified(tmp_path, apart):
    leaf = G.structure("LEAF", G.boundary(1, 0, BOX) + G.boundary(1, 0, TRI45))
    places = (G.sref("LEAF", 0, 0) + G.sref("LEAF", 5000 if apart else 1000, 0)
              + G.sref("LEAF", 0, 9000, mag=2.0) + G.sref("LEAF", 9000, 9000, angle=30.0, reflect=True))
    path = tmp_path / f"mag_{int(apart)}.gds"
    path.write_bytes(G.library(leaf + G.structure("TOP", places)))
    return path, davinci.Layout(str(path)).read_layer(1, 0)


def test_a_magnified_placement_merges_in_the_cell_frame(tmp_path):
    """Magnified and turned images apart: each cell merged in its own frame, KLayout's deep answer."""
    from davinci._cppcmds import _host_deep_merge

    path, layer = _magnified(tmp_path, apart=True)
    got = _host_deep_merge(layer)
    assert got is not None and got._deep_rows
    assert _flat_polygons(got) == _klayout_deep_merged(path)


def test_touching_images_under_a_magnified_placement_merge_in_clusters(tmp_path):
    """Two images of the cell overlapping on a bending plan: the cluster pass merges them, KLayout's deep answer."""
    from davinci._cppcmds import _host_deep_merge

    path, layer = _magnified(tmp_path, apart=False)
    got = _host_deep_merge(layer)
    assert got is not None and got._deep_rows
    assert _flat_polygons(got) == _klayout_deep_merged(path)
