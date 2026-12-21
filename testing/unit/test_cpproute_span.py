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
"""The C++ route reads a layer through the placement tree (the span form).

The route's read used to be release 1.2.0's Python composition, an int64 widening and a
``Paths64`` copy before the merge (``Region.from_rings`` over
``Layer._flatten_compose``). It is now the placement tree's projection,
written once at the run's width and already clockwise
(``PlacementTree.project``), merged where it lies (``Region.from_spans``).
The old bridge is the oracle here: the merged region must be IDENTICAL --
every path, vertex for vertex, in the same order. Its answers (and the old
compose's rows) were computed once, by the old code itself, and are frozen
in ``data/frozen/test_cpproute_span.json`` (see ``_frozen``).

A projection the run's width cannot hold is REFUSED, never wrapped: a
coordinate past int32 on an int32 run, a size past 63 bits, more memory
than the process's box. The route then hands the command to its
interface.
"""

import struct

import numpy as np
import pytest

import _gdsgen as G
import davinci
from davinci import _cppcmds, _kernel, cpproute
from davinci.placement import native_flatten, route_projection
from davinci.settings import settings
from _frozen import Frozen

# THE ROUTE IS THE HOST: its projection is numpy arrays read by the C++
# merge, and the route answers only on a CPU run, so a device trace judges
# every test here by design rather than as a dropped device.
pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def _a_cpu_run():
    """Every test on a CPU run, the session's device afterwards.

    Yields
    ------
    None
        Nothing.

    Notes
    -----
    THE ORACLE HERE (the old bridge, the 1.2.0 compose, frozen) is compared
    with host arrays, so its cases are CPU-run cases whatever device the
    session chose. What a device run does with the tree's answer is the deep
    commands' subject (``test_deep_*``, ``test_placement_device.py``).
    """
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


RECT = [(0, 0), (2000, 0), (2000, 1000), (0, 1000)]
TRI = [(0, 0), (0, 4000), (3000, 0)]
ODD = [(10, 10), (1710, 30), (1690, 1250), (330, 1990), (-70, 870)]


def _leaf():
    """The leaf: rings drawn in both windings, overlapping when placed."""
    return G.structure("LEAF", G.boundary(1, 0, RECT) + G.boundary(1, 0, TRI)
                       + G.boundary(1, 0, ODD))


def _tree_gds():
    """Every transform kind, lattices, and images that overlap each other."""
    mid = G.structure("MID", (
        G.sref("LEAF", 0, 0)
        + G.sref("LEAF", 500, 0, angle=90.0)
        + G.sref("LEAF", 0, 700, reflect=True)
        + G.sref("LEAF", 900, 900, reflect=True, angle=180.0)
        + G.aref("LEAF", 20000, 0, 3, 2, 1500, 1200, angle=270.0)
        + G.sref("LEAF", 300, 300, angle=30.0)
        + G.sref("LEAF", 333, 777, reflect=True, mag=0.5, angle=45.0)))
    top = G.structure("TOP", (
        G.sref("MID", 0, 0)
        + G.sref("MID", 1000, 0, reflect=True)
        + G.sref("MID", 0, 1000, angle=90.0)
        + G.aref("MID", 60000, 0, 2, 2, 30000, 30000, reflect=True)
        + G.boundary(1, 0, [(0, 0), (0, 500), (500, 500), (500, 0)])))
    return G.library(_leaf() + mid + top)


def _chain_gds(levels, step):
    """A chain of `levels` cells, each placing the next `step` dbu along x."""
    cells = G.structure("C0", G.boundary(1, 0, RECT))
    for k in range(1, levels + 1):
        cells += G.structure(f"C{k}", G.sref(f"C{k - 1}", step, 0))
    return G.library(cells)


def _flat_overlap_gds():
    """One cell: two overlapping rectangles drawn in OPPOSITE windings.

    Read as they lie, the reversed one would cancel the other where they
    overlap under the non-zero rule and the merge would cut a hole.
    """
    shifted = [(x + 1000, y + 500) for x, y in RECT]
    return G.library(G.structure("TOP", G.boundary(1, 0, RECT)
                                 + G.boundary(1, 0, shifted[::-1])))


def _wide_aref(name, cols, rows, step):
    """An AREF of up to 65,535 x 65,535 sites (COLROW is read unsigned)."""
    pts = [(0, 0), (cols * step, 0), (0, rows * step)]
    return (G.rec(G.AREF) + G.rec(G.SNAME, name.encode())
            + G.rec(G.COLROW, struct.pack(">HH", cols, rows))
            + G.rec(G.XY, G.i4(*[c for p in pts for c in p]))
            + G.rec(G.ENDEL))


def _huge_gds(nested):
    """A box placed 65,535 x 65,535 times -- twice over when `nested`."""
    leaf = G.structure("BOX", G.boundary(1, 0, [(0, 0), (1, 0), (1, 1), (0, 1)]))
    if not nested:
        return G.library(leaf + G.structure("TOP", _wide_aref("BOX", 65535, 65535, 2)))
    mid = G.structure("MID", _wide_aref("BOX", 65535, 65535, 2))
    return G.library(leaf + mid + G.structure("TOP", _wide_aref("MID", 65535, 65535, 2)))


@pytest.fixture(name="opened")
def fixture_opened(tmp_path):
    """Open a GDS made by one of the builders, in the test's directory."""
    def opened(name, data):
        path = tmp_path / f"{name}.gds"
        path.write_bytes(data)
        return davinci.Layout(str(path))
    return opened


FROZEN = Frozen(__file__)


def _old_compose(request):
    """Release 1.2.0's compose rows ``(x, y, sizes)`` of the test's layer, NOT oriented,
    frozen with their dtypes (``Layer._flatten_compose`` on ``flatten_plan_reference``)."""
    frozen = FROZEN.stored(request, suffix="compose")
    return tuple(np.asarray(c, dtype=d) for c, d in zip(frozen["columns"], frozen["dtypes"]))


def _old_bridge(request):
    """The route's read before the span form (the 1.2.0 compose rows, then from_rings) of the
    test's layer, frozen: its merged region's ring columns, polygon count and area."""
    return FROZEN.stored(request, suffix="old-bridge")


def _is_old_bridge(got, want):
    """Assert a region holds the frozen old bridge's paths, vertex for vertex, in order."""
    for g, w, what in zip(got.rings(), want["rings"], ("x", "y", "sizes")):
        assert np.asarray(g).tolist() == w, what
    assert got.count() == want["count"]


def _same_region(got, want):
    """Assert two regions hold the same paths, vertex for vertex, in order."""
    for g, w, what in zip(got.rings(), want.rings(), ("x", "y", "sizes")):
        assert np.array_equal(g, w), what
    assert got.count() == want.count()


KEY = 1 << 16


def test_the_projection_is_the_native_flatten(request, opened):
    """project() writes what expand() writes, as numpy, in the same order."""
    layer = opened("tree", _tree_gds()).read_layer(1, 0)
    sizes, x, y, merged_cells = route_projection(layer)
    assert merged_cells is False
    want = native_flatten(layer)
    assert isinstance(x, np.ndarray) and x.dtype == np.int32
    for g, w in zip((sizes, x, y), want):
        assert np.array_equal(g, np.asarray(w))

    # and it is release 1.2.0's oriented answer (compose, then orient_negative), frozen
    tx, ty = FROZEN.stored(request, suffix="oriented")
    assert x.tolist() == tx and y.tolist() == ty


def test_the_span_read_equals_the_old_bridge(request, opened):
    """The merged region, path for path, as the old (1.2.0 compose rows) bridge built it."""
    layer = opened("tree", _tree_gds()).read_layer(1, 0)
    got = _cppcmds._bridged_region(layer, KEY)
    _is_old_bridge(got, _old_bridge(request))
    assert got.count() > 1


def test_unsettled_rings_are_turned_as_from_rings_turns_them(request):
    """clockwise=False: each ring's way round decided by its area.

    The input is release 1.2.0's compose rows of the ``tree`` fixture's
    1/0, NOT oriented (frozen); both sides of the comparison are the
    geometry core's own.
    """
    x, y, sizes = _old_compose(request)
    stream = _kernel.check_stream(np.asarray(x), np.asarray(y), np.asarray(sizes))
    _same_region(_kernel.Region.from_spans(KEY, np.asarray(x), np.asarray(y), np.asarray(sizes)),
                 _kernel.Region.from_rings(KEY, *stream, merge=True))


def test_a_flat_layer_is_read_in_place(opened):
    """Rows that are the projection go to the merge without a widened copy."""
    layer = opened("flat", _flat_overlap_gds()).read_layer(1, 0)
    x, y, sizes, clockwise, merged_cells = _cppcmds._flat_rows(layer)
    assert clockwise is False and merged_cells is False and x.dtype == np.int32
    stream = _kernel.check_stream(x, y, sizes)
    got = _cppcmds._bridged_region(layer, KEY)
    _same_region(got, _kernel.Region.from_rings(KEY, *stream, merge=True))
    # one polygon, no hole: both rings were turned the same way round
    assert got.count() == 1 and got.rings()[2].tolist() == [8]
    assert int(got.area()) == 2 * 2000 * 1000 - 1000 * 500


def test_int64_spans_equal_from_rings():
    """The int64 overload reads its columns in place, the same answer."""
    x = np.array([0, 10, 10, 0, 5, 5, 20, 20], dtype=np.int64) + (1 << 40)
    y = np.array([0, 0, 10, 10, 5, 20, 20, 5], dtype=np.int64)
    sizes = np.array([4, 4], dtype=np.int64)
    _same_region(_kernel.Region.from_spans(KEY, x, y, sizes),
                 _kernel.Region.from_rings(KEY, x, y, sizes, merge=True))
    assert _kernel.Region.from_spans(KEY, x, y, sizes).count() == 1


# EVERY ROUTE: computes on the session's own route before it pins its own.
def test_a_route_command_reads_the_span_form(request, opened):
    """A routed boolean answers on the span read what the old bridge gave."""
    layer = opened("tree", _tree_gds()).read_layer(1, 0)
    want = _old_bridge(request)
    try:
        got = layer | layer
        assert isinstance(got, cpproute.CppLayer)
        assert int(got.area().value) == want["area"]
        assert got.size == want["count"]
    finally:
        pass


def test_a_deep_chain_is_exact(request, opened):
    """64 levels: the projection and the merged read equal the old bridge's (frozen)."""
    layer = opened("chain64", _chain_gds(64, 1000)).read_layer(1, 0)
    sizes, x, _y, _apart = route_projection(layer)
    assert sizes.tolist() == [4] and int(x.min()) == 64000
    _is_old_bridge(_cppcmds._bridged_region(layer, KEY), _old_bridge(request))


def test_the_widest_projection_that_fits_is_written(opened):
    """Eight levels of 2.6e8 dbu: 2.08e9, inside int32, exact."""
    layout = opened("chain8", _chain_gds(8, 260_000_000))
    assert layout.core.coord_width == "int32"
    sizes, x, _y, _apart = route_projection(layout.read_layer(1, 0))
    assert sizes.tolist() == [4]
    assert int(x.max()) == 8 * 260_000_000 + 2000


def test_a_projection_past_int32_is_refused(opened):
    """Nine levels of 2.6e8 dbu reach 2.34e9: refused, never wrapped."""
    layout = opened("chain9", _chain_gds(9, 260_000_000))
    assert layout.core.coord_width == "int32"
    layer = layout.read_layer(1, 0)
    with pytest.raises(OverflowError, match="run width"):
        route_projection(layer)
    with pytest.raises(NotImplementedError, match="refused"):
        _cppcmds._bridged_region(layer, KEY)


def test_a_projection_past_the_memory_box_is_refused(opened, monkeypatch):
    """65,535 x 65,535 boxes: 1.7e10 vertices, refused before allocating.

    The box is the least of the machine's memory, the cgroup's limit and
    ``settings.max_memory_gb``: pinned here, or a machine with more memory
    than the projection needs builds it (minutes, tens of GB) instead of
    refusing it.
    """
    monkeypatch.setattr(settings, "max_memory_gb", 8)
    layer = opened("huge", _huge_gds(nested=False)).read_layer(1, 0)
    with pytest.raises(MemoryError, match="budget"):
        route_projection(layer)
    with pytest.raises(NotImplementedError, match="refused"):
        _cppcmds._bridged_region(layer, KEY)


def test_a_projection_past_63_bits_is_refused(opened):
    """Two nested 65,535 x 65,535 lattices: 1.8e19 occurrences."""
    layer = opened("huger", _huge_gds(nested=True)).read_layer(1, 0)
    with pytest.raises(OverflowError):
        route_projection(layer)
    with pytest.raises(NotImplementedError, match="refused"):
        _cppcmds._bridged_region(layer, KEY)


@pytest.mark.parametrize("sizes,error", [
    ([4, 5], ValueError),       # overruns the columns
    ([4, 3], ValueError),       # leaves a vertex out
    ([9, -1], ValueError),      # a negative size
])
def test_a_stream_that_does_not_tile_is_refused(sizes, error):
    """The merge checks the sizes before it reads a ring."""
    x = np.zeros(8, dtype=np.int32)
    with pytest.raises(error):
        _kernel.Region.from_spans(KEY, x, x, np.array(sizes, dtype=np.int64))


def test_columns_of_two_lengths_or_widths_are_refused():
    """x and y must be one column pair."""
    x = np.zeros(8, dtype=np.int32)
    with pytest.raises(ValueError):
        _kernel.Region.from_spans(KEY, x, x[:4], np.array([4, 4]))
    with pytest.raises(TypeError):
        _kernel.Region.from_spans(KEY, x, x.astype(np.int64), np.array([4, 4]))


INT64 = np.iinfo(np.int64)


@pytest.mark.parametrize("clockwise", [False, True])
@pytest.mark.parametrize("far", [1 << 61, INT64.min, INT64.max])
def test_an_int64_coordinate_past_the_flat_range_is_refused(far, clockwise):
    """+-2**60 is the geometry core's range, tested on every ring first.

    On the unsettled path (clockwise=False) a ring's area
    was taken in the same pass as its range test, so a ring at INT64_MIN
    overflowed int64 inside the area before the stream was refused. A good
    ring comes first so the bad one is not the first one read.
    """
    x = np.array([0, 1, 1, 0, 0, 1, 1, 0], dtype=np.int64)
    y = np.array([0, 0, 1, 1, 0, 0, far, 1], dtype=np.int64)
    with pytest.raises(OverflowError):
        _kernel.Region.from_spans(KEY, x, y, np.array([4, 4]), clockwise=clockwise)


def test_an_empty_stream_is_an_empty_region():
    """No rings, no paths."""
    got = _kernel.Region.from_spans(KEY, np.zeros(0, np.int32),
                                    np.zeros(0, np.int32), np.zeros(0, np.int64))
    assert got.is_empty() and got.count() == 0
