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
"""Per-polygon shape measures under bent placements, taken in the cell's own frame.

Whether a polygon is a box, a square or rectilinear, and its bounding box, are
not preserved by a placement off the quarter turn (a rotated box is not a box)
and only up to rounding by a magnification. The deep reference (KLayout 0.30.9
with a DeepShapeStore) measures the shape as its cell holds it and places the
answer. The engine does the same in C++ when ``port_p1_isolated_frames``
certifies that no two placed images and no two rows of one cell share a point;
otherwise it keeps the top-frame evaluation.

Answers are compared as flattened geometry: NOT both ways must be empty
(exact, no tolerance).
"""

import time

import klayout.db as db
import numpy as np
import pytest

import davinci
import _gdsgen as g
from davinci import _kernel, cpproute
from davinci._port_p1_cmds import cell_frame_rows
from davinci.settings import settings
from hiercorpus.compare import kl_snapshot, snapshot

COMMANDS = [
    ("extents", ()), ("extent_refs", (0.25, 0.25, 0.75, 0.75)),
    ("rectangles", ()), ("non_rectangles", ()), ("squares", ()), ("non_squares", ()),
    ("rectilinear", ()), ("non_rectilinear", ()),
]

BOX = [(0, 0), (0, 200), (400, 200), (400, 0)]
ELL = [(600, 0), (600, 503), (1001, 503), (1001, 301), (801, 301), (801, 0)]
SQUARE = [(1200, 0), (1200, 300), (1500, 300), (1500, 0)]
SLANT = [(1700, 0), (1800, 300), (2100, 300), (2000, 0)]


@pytest.fixture(autouse=True)
def native_route(monkeypatch):
    """Keep the small fixtures deep on the C++ route; settings are restored afterwards."""
    monkeypatch.setattr(settings, "threads", 1)
    monkeypatch.setattr(settings, "flat_ratio_force_flattening", 0.99)


def _leaf():
    return g.structure("LEAF", b"".join(g.boundary(1, 0, p) for p in (BOX, ELL, SQUARE, SLANT)))


def _write(tmp_path, kind, wide=False):
    """One hierarchy per kind; every image is apart unless the kind says otherwise."""
    cells = _leaf()
    if kind == "oblique":
        top = (g.sref("LEAF", 0, 0, angle=30) + g.sref("LEAF", 6000, 0, angle=137, reflect=True)
               + g.sref("MID", 12000, 4000, angle=90, reflect=True))
        cells += g.structure("MID", g.sref("LEAF", 0, 0, angle=45))
    elif kind == "magnified":
        top = (g.sref("LEAF", 0, 0, mag=0.5) + g.sref("LEAF", 6000, 0, mag=1.5, reflect=True)
               + g.sref("MID", 14000, 0, angle=270))
        cells += g.structure("MID", g.sref("LEAF", 0, 0, mag=2.0, angle=37))
    elif kind == "array":
        # A lattice of the cell in a plan that also bends it elsewhere. (A
        # lattice NESTED under an off-quarter placement is not here: its input
        # projection already differs from the deep reference by a dbu, before
        # any measure runs.)
        top = g.aref("LEAF", 0, 0, 3, 2, 4000, 4000) + g.sref("LEAF", 20000, 0, angle=137, reflect=True)
    elif kind == "mixed":
        top = g.sref("LEAF", 0, 0, angle=90) + g.sref("LEAF", 6000, 0, angle=30, mag=1.5)
    elif kind == "touching":
        # Two images of one cell overlap: no certificate, the top frame decides.
        top = g.sref("LEAF", 0, 0, angle=30) + g.sref("LEAF", 100, 50, angle=30)
    elif kind == "flat":
        top = b""
    else:
        raise ValueError(kind)
    if kind == "flat":
        rotated = [db.ICplxTrans(1, 30, False, 0, 0) * db.Point(*p) for p in ELL]
        body = g.boundary(1, 0, [(p.x, p.y) for p in rotated]) + g.boundary(1, 0, SQUARE)
        cells = g.structure("TOP", body + g.path(99, 0, [(2000000000, 0), (2000000000, 10)], 2000000000))
    else:
        spare = g.path(99, 0, [(2000000000, 0), (2000000000, 10)], 2000000000)
        cells += g.structure("TOP", top + spare)
    path = tmp_path / f"{kind}.gds"
    path.write_bytes(g.library(cells))
    layout = davinci.Layout(str(path), top_cell="TOP")
    if wide:
        layout.read_layer(99, 0)
    assert layout.core.coord_width == ("int64" if wide else "int32")
    return path, layout.read_layer(1, 0)


def _deep_reference(path, command, args):
    """KLayout deep on the hierarchical file, flattened into one Region."""
    layout = db.Layout()
    layout.read(str(path))
    store = db.DeepShapeStore()
    store.threads = 2
    store.max_vertex_count = 0
    store.max_area_ratio = 0
    region = db.Region(layout.top_cell().begin_shapes_rec(layout.layer(1, 0)), store)
    if command == "extent_refs":
        answer = region.extent_refs(*args, 0, 0)
    else:
        answer = getattr(region, command)()
    flat = _region(kl_snapshot(answer))
    del store
    return flat


def _region(snap):
    """A flat Region of a polygon snapshot."""
    kind, rows = snap
    assert kind == "polygon", kind
    out = db.Region()
    for row in rows:
        for contour in (row if isinstance(row, tuple) else (row,)):
            out.insert(db.Polygon.from_s(contour))
    return out


def _assert_same_geometry(got, want):
    """NOT both ways empty: the flattened answers cover exactly the same area."""
    extra, missing = (got - want).merged(), (want - got).merged()
    assert extra.is_empty() and missing.is_empty(), (
        f"engine-only {[str(p) for p in extra.each()][:3]}, deep-only {[str(p) for p in missing.each()][:3]}")


def _top_frame_forbidden(monkeypatch):
    """Make the top-frame legs raise, so a pass proves the cell-frame route answered."""
    from davinci import _port_p1_cmds, _port_p3_cmds

    def forbidden(*_args, **_kwargs):
        raise AssertionError("top-frame evaluation ran")

    monkeypatch.setattr(_port_p1_cmds, "_ring_columns", forbidden)
    monkeypatch.setattr(_port_p3_cmds.Mixin, "_p3_region", forbidden)


MAGNIFIED = frozenset(("magnified", "mixed"))
CASES = [(kind, command, args) for kind in ("oblique", "magnified", "array", "mixed")
         for command, args in COMMANDS
         # extent_refs on a magnified plan keeps the top frame (see below)
         if not (command == "extent_refs" and kind in MAGNIFIED)]


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("kind,command,args", CASES)
def test_cell_frame_measures_match_the_deep_reference(tmp_path, monkeypatch, kind, wide, command, args):
    """Bent, mirrored, nested and arrayed placements: the C++ cell-frame route equals KLayout deep."""
    path, layer = _write(tmp_path, kind, wide)
    want = _deep_reference(path, command, args)
    _top_frame_forbidden(monkeypatch)
    before = cpproute.route_counts()
    answer = getattr(layer, command)(*args)
    after = cpproute.route_counts()
    assert after["cpp"].get(command, 0) > before["cpp"].get(command, 0)
    assert after["fallback"].get(command, 0) == before["fallback"].get(command, 0)
    assert cell_frame_rows(layer) is not None
    _assert_same_geometry(_region(snapshot(answer, properties=False)), want)


@pytest.mark.parametrize("command,args", [("extent_refs", (0.25, 0.25, 0.75, 0.75)), ("middle", ())])
def test_reference_points_keep_the_top_frame_on_magnified_plans(tmp_path, monkeypatch, command, args):
    """A box's reference point re-rounds under magnification: those forms keep the image frame.

    The deep reference keeps the magnification in its measuring frame and
    rounds the point its own way (within a dbu of the image answer, as for a
    move or a corner marker), so a magnified plan answers in the image frame
    and only an unmagnified bent plan in the cell frame.
    """
    from davinci import _port_p1_cmds

    cells = _leaf() + g.structure("TOP", g.sref("LEAF", 0, 0, mag=0.5) + g.sref("LEAF", 6000, 0, mag=1.5))
    path = tmp_path / "magnified_only.gds"
    path.write_bytes(g.library(cells))
    layer = davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0)
    assert cell_frame_rows(layer) is not None
    assert _port_p1_cmds._cell_frame_extents(layer, command, (), False) is None
    before = cpproute.route_counts()
    getattr(layer, command)(*args)
    assert cpproute.route_counts()["cpp"].get(command, 0) > before["cpp"].get(command, 0)


FRAME_COMMANDS = [("corners", (-90,)), ("rounded_corners", (0.02, 0.03, 16))]


def _deep_frame_reference(path, command):
    """KLayout deep's corner markers / rounded corners / area / perimeter on the hierarchical file."""
    layout = db.Layout()
    layout.read(str(path))
    store = db.DeepShapeStore()
    store.threads = 2
    region = db.Region(layout.top_cell().begin_shapes_rec(layout.layer(1, 0)), store)
    if command in ("area", "perimeter"):
        return int(getattr(region, command)())
    answer = region.corners(-90, -90, 1) if command == "corners" else region.rounded_corners(20, 30, 16)
    flat = _region(kl_snapshot(answer))
    del store
    return flat


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("kind", ["oblique", "array"])
@pytest.mark.parametrize("command,args", FRAME_COMMANDS)
def test_corner_forms_off_the_quarter_turn_match_the_deep_reference(tmp_path, monkeypatch, kind, wide,
                                                                    command, args):
    """Corner markers and rounded corners are made as the cell holds its shapes, then placed."""
    path, layer = _write(tmp_path, kind, wide)
    want = _deep_frame_reference(path, command)
    from davinci import _port_p1_cmds

    def forbidden(*_args, **_kwargs):
        raise AssertionError("top-frame evaluation ran")

    monkeypatch.setattr(_port_p1_cmds, "_ring_columns", forbidden)
    monkeypatch.setattr(_port_p1_cmds, "_region", forbidden)
    before = cpproute.route_counts()
    answer = getattr(layer, command)(*args)
    assert cpproute.route_counts()["cpp"].get(command, 0) > before["cpp"].get(command, 0)
    _assert_same_geometry(_region(snapshot(answer, properties=False)), want)


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("kind", ["oblique", "array"])
@pytest.mark.parametrize("command", ["area", "perimeter"])
def test_area_and_perimeter_off_the_quarter_turn_match_the_deep_reference(tmp_path, monkeypatch, kind,
                                                                          wide, command):
    """A turned box keeps its area and perimeter in its cell: each cell's rows, once per image."""
    path, layer = _write(tmp_path, kind, wide)
    want = _deep_frame_reference(path, command)
    calls = []
    real = _kernel.port_p3_cell_frame_total

    def counted(*rest):
        calls.append(rest[-1])
        return real(*rest)

    monkeypatch.setattr(_kernel, "port_p3_cell_frame_total", counted)
    got = getattr(layer, command)()
    assert calls == [command]
    assert int(got.record()["value_dbu2" if command == "area" else "value_dbu"]) == want


def _nested_layout(tmp_path, label, wide):
    """The projection fixtures: bent chains of more than one level, and a turned 8,000-vertex ring."""
    import math

    leaf = _leaf()
    spare = g.path(99, 0, [(2000000000, 0), (2000000000, 10)], 2000000000) if wide else b""
    if label == "lattice_in_turned_cell":
        cells = leaf + g.structure("ROW", g.aref("LEAF", 0, 0, 3, 2, 4000, 4000)) + g.structure(
            "TOP", g.sref("ROW", 0, 0, angle=30) + g.sref("ROW", 30000, 0, angle=137, reflect=True) + spare)
    elif label == "turned_lattice":
        cells = leaf + g.structure("TOP", g.aref("LEAF", 0, 0, 3, 2, 4000, 4000, angle=30) + spare)
    elif label == "three_levels":
        cells = leaf + g.structure("ROW", g.aref("LEAF", 0, 0, 3, 2, 4000, 4000)) + g.structure(
            "MID", g.sref("ROW", 1001, 3, angle=37)) + g.structure(
            "TOP", g.sref("MID", 0, 0, angle=21, reflect=True) + spare)
    else:
        ring = [(int(round(4000 * math.cos(2 * math.pi * k / 8000))),
                 int(round(4000 * math.sin(2 * math.pi * k / 8000)))) for k in range(8000)]
        cells = g.structure("RING", g.boundary(1, 0, ring)) + g.structure(
            "TOP", g.sref("RING", 0, 0, angle=13) + g.sref("RING", 20000, 0, angle=200, reflect=True) + spare)
    path = tmp_path / f"{label}.gds"
    path.write_bytes(g.library(cells))
    layout = davinci.Layout(str(path), top_cell="TOP")
    if wide:
        layout.read_layer(99, 0)
    return path, layout.read_layer(1, 0)


def _deep_merged(path):
    layout = db.Layout()
    layout.read(str(path))
    store = db.DeepShapeStore()
    flat = _region(kl_snapshot(db.Region(layout.top_cell().begin_shapes_rec(layout.layer(1, 0)), store).merged()))
    del store
    return flat


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("label", ["lattice_in_turned_cell", "turned_lattice", "three_levels", "turned_ring"])
def test_bent_chains_place_each_point_with_one_rounding(tmp_path, wide, label):
    """The placed input itself: a chain's displacement is kept exact and each point rounded once.

    A lattice offset taken through a turned parent is fractional; rounding it at
    every level and the point again put vertices a dbu away from the deep
    reference, before any command ran.
    """
    path, layer = _nested_layout(tmp_path, label, wide)
    _assert_same_geometry(_region(snapshot(layer.merged(), properties=False)), _deep_merged(path))
    for command in ("extents", "non_rectangles"):
        _assert_same_geometry(_region(snapshot(getattr(layer, command)(), properties=False)),
                              _deep_reference(path, command, ()))


SMOOTH_SHAPES = {
    "box7": [(0, 0), (0, 7), (7, 7), (7, 0)],
    "box4": [(0, 0), (0, 4), (4, 4), (4, 0)],
    "notch": [(0, 0), (0, 100), (48, 100), (48, 97), (52, 97), (52, 100), (100, 100), (100, 0)],
    "jog": [(0, 0), (0, 50), (30, 50), (30, 53), (60, 53), (60, 0)],
    "counter_clockwise": [(0, 0), (40, 0), (40, 40), (0, 40)],
}


@pytest.mark.parametrize("keep_hv", [False, True])
@pytest.mark.parametrize("name", sorted(SMOOTH_SHAPES))
def test_smoothing_reads_each_contour_in_its_normal_form(tmp_path, name, keep_hv):
    """Smoothed as the reference smooths: hull clockwise from its smallest point.

    Fed counter-clockwise, every convex corner took the concave branch and a
    7 x 7 fill box smoothed by 5 vanished; the reference keeps it.
    """
    layout = db.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    top.shapes(layout.layer(1, 0)).insert(db.Polygon([db.Point(*p) for p in SMOOTH_SHAPES[name]]))
    path = tmp_path / f"{name}.gds"
    layout.write(str(path))
    store = db.DeepShapeStore()
    want = _region(kl_snapshot(db.Region(layout.top_cell().begin_shapes_rec(layout.layer(1, 0)), store)
                               .smoothed(5, keep_hv)))
    del store
    got = davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0).smoothed(0.005, keep_hv)
    _assert_same_geometry(_region(snapshot(got, properties=False)), want)
    assert not want.is_empty()


@pytest.mark.parametrize("kind", ["magnified", "mixed"])
@pytest.mark.parametrize("command,args", [("extent_refs", (0.25, 0.25, 0.75, 0.75)), ("middle", ())])
def test_reference_points_on_magnified_turned_plans_answer_within_a_dbu(tmp_path, kind, command, args):
    """A placement that magnifies and turns: answered in the cell's frame, within the gate's 1-dbu opening.

    The image form has no answer there (it refused). The deep reference rounds a
    magnified reference point by a rule of its own, so the cell frame's answer is
    not exact; every difference vanishes under a 1-dbu opening (the deck gate's
    polygon step).
    """
    path, layer = _write(tmp_path, kind)
    before = cpproute.route_counts()
    answer = getattr(layer, command)(*args)
    assert cpproute.route_counts()["cpp"].get(command, 0) > before["cpp"].get(command, 0)
    layout = db.Layout()
    layout.read(str(path))
    store = db.DeepShapeStore()
    region = db.Region(layout.top_cell().begin_shapes_rec(layout.layer(1, 0)), store)
    reference = (region.extent_refs(0.25, 0.25, 0.75, 0.75, 0, 0) if command == "extent_refs"
                 else region.extent_refs(0.5, 0.5, 0.5, 0.5, 1, 1))
    want = _region(kl_snapshot(reference))
    del store
    got = _region(snapshot(answer, properties=False))
    for surplus in ((got - want).merged(), (want - got).merged()):
        assert surplus.interacting(surplus.sized(-1)).is_empty()


def _comb(tmp_path, teeth):
    """One spine with `teeth` long bars across it: a single touching group with many long edges."""
    shapes = g.boundary(1, 0, [(0, 0), (0, teeth * 400), (100, teeth * 400), (100, 0)])
    for i in range(teeth):
        shapes += g.boundary(1, 0, [(0, i * 400), (0, i * 400 + 200), (20000, i * 400 + 200), (20000, i * 400)])
    path = tmp_path / f"comb_{teeth}.gds"
    path.write_bytes(g.library(g.structure("TOP", shapes)))
    return path, davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0)


def test_smoothing_a_long_edged_group_scales_with_its_size(tmp_path):
    """N vs 10N teeth: the vertex re-insertion after the union reads each edge's own line, not every vertex.

    The union of one touching group can hide straight joints; the vertices that
    lie on its output edges are put back. Indexed both ways, a long horizontal
    edge reads the vertices on its own line only, where one x-ordered scan read
    all of them (O(edges x vertices)). The answer is exact against KLayout deep.
    """
    path, small = _comb(tmp_path, 150)
    _, large = _comb(tmp_path, 1500)
    small.smoothed(0.005)
    start = time.perf_counter()
    answer = small.smoothed(0.005)
    t_small = time.perf_counter() - start
    start = time.perf_counter()
    large.smoothed(0.005)
    t_large = time.perf_counter() - start
    assert t_large < 40 * t_small + 1.0, (t_small, t_large)
    layout = db.Layout()
    layout.read(str(path))
    store = db.DeepShapeStore()
    want = _region(kl_snapshot(db.Region(layout.top_cell().begin_shapes_rec(layout.layer(1, 0)), store)
                               .smoothed(5, False)))
    del store
    _assert_same_geometry(_region(snapshot(answer, properties=False)), want)


def _deep_moved(path, dx, dy):
    """KLayout deep's move of the hierarchical file, flattened."""
    layout = db.Layout()
    layout.read(str(path))
    store = db.DeepShapeStore()
    flat = _region(kl_snapshot(db.Region(layout.top_cell().begin_shapes_rec(layout.layer(1, 0)), store)
                               .moved(dx, dy)))
    del store
    return flat


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("kind", ["oblique", "magnified", "array", "mixed", "touching"])
@pytest.mark.parametrize("command", ["moved", "move"])
def test_a_deep_move_moves_each_copy_in_its_cell_frame(tmp_path, kind, wide, command):
    """Bent, magnified, mirrored, nested and arrayed copies move exactly as KLayout deep moves them.

    The vector goes back through each copy's placement into its cell's frame,
    is rounded half away from zero there, and the moved shape is placed: under
    a magnification or a turn off the quarter that is up to a dbu away from
    moving the placed copy. No isolation is needed (a move merges nothing), so
    the touching kind is here too.
    """
    path, layer = _write(tmp_path, kind, wide)
    before = cpproute.route_counts()
    answer = getattr(layer, command)(0.017, -0.019)
    assert cpproute.route_counts()["cpp"].get(command, 0) > before["cpp"].get(command, 0)
    _assert_same_geometry(_region(snapshot(answer, properties=False)), _deep_moved(path, 17, -19))


def test_a_deep_move_is_one_moved_expansion(tmp_path, monkeypatch):
    """One whole-layer expansion carries the vector; no projection is moved afterwards."""
    import davinci.placement as placement

    _, layer = _write(tmp_path, "oblique")
    calls = []
    real = placement.layout_tree

    class Counted:
        """The real tree, with its expansions' move vectors recorded."""

        def __init__(self, tree):
            self._tree = tree

        def __getattr__(self, name):
            return getattr(self._tree, name)

        def expand(self, *args, **kwargs):
            calls.append(kwargs.get("move"))
            return self._tree.expand(*args, **kwargs)

    monkeypatch.setattr(placement, "layout_tree", lambda core: Counted(real(core)))
    layer.moved(0.017, -0.019)
    assert calls == [(17, -19)]


def test_the_certificate_is_kept_once_per_layer(tmp_path, monkeypatch):
    """The projection and the joins run once; later commands read the kept verdict."""
    _, layer = _write(tmp_path, "oblique")
    calls = []
    real = _kernel.port_p1_isolated_frames

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(_kernel, "port_p1_isolated_frames", counted)
    layer.extents()
    layer.rectangles()
    layer.non_squares()
    assert len(calls) == 1


@pytest.mark.parametrize("command,args", COMMANDS)
def test_touching_images_keep_the_top_frame(tmp_path, command, args):
    """Overlapping images give no certificate; the command still answers natively."""
    _, layer = _write(tmp_path, "touching")
    assert cell_frame_rows(layer) is None
    before = cpproute.route_counts()
    answer = getattr(layer, command)(*args)
    after = cpproute.route_counts()
    assert after["fallback"].get(command, 0) == before["fallback"].get(command, 0)
    assert answer.lay_type.startswith("polygon")


def _projection_counted(monkeypatch):
    """Count the certificate's projections (``layout_tree(...).expand``) and its image halves."""
    from davinci import placement

    calls = {"expand": 0, "images": 0}
    tree = placement.layout_tree

    def counted_tree(core):
        built = tree(core)

        class Counted:
            def __getattr__(self, name):
                return getattr(built, name)

            def expand(self, *args, **kwargs):
                calls["expand"] += 1
                return built.expand(*args, **kwargs)
        return Counted()

    whole = _kernel.port_p1_isolated_frames

    def counted_whole(*args, **kwargs):
        calls["images"] += 1
        return whole(*args, **kwargs)

    monkeypatch.setattr(placement, "layout_tree", counted_tree)
    monkeypatch.setattr(_kernel, "port_p1_isolated_frames", counted_whole)
    return calls


def test_touching_rows_of_a_cell_refuse_before_the_projection(tmp_path, monkeypatch):
    """Two rows of one cell sharing an edge: no certificate, and no projection built for it.

    The stored-row half (``port_p1_isolated_cell_rows``) refuses first; the
    images are never projected for the certificate.
    """
    cells = (g.structure("LEAF", g.boundary(1, 0, BOX) + g.boundary(1, 0, [(x + 400, y) for x, y in BOX]))
             + g.structure("TOP", g.sref("LEAF", 0, 0, angle=30) + g.sref("LEAF", 9000, 0, angle=137)))
    path = tmp_path / "rows_touch.gds"
    path.write_bytes(g.library(cells))
    layer = davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0)
    calls = _projection_counted(monkeypatch)
    assert cell_frame_rows(layer, any_route=True) is None
    assert calls == {"expand": 0, "images": 0}


@pytest.mark.parametrize("kind,certified", [("oblique", True), ("touching", False)])
def test_rows_apart_still_ask_the_images(tmp_path, monkeypatch, kind, certified):
    """Rows of each cell apart: the images decide, through the projection, as before."""
    _, layer = _write(tmp_path, kind)
    calls = _projection_counted(monkeypatch)
    assert (cell_frame_rows(layer) is not None) == certified
    assert calls == {"expand": 1, "images": 1}


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("command,args", COMMANDS)
def test_flat_input_is_measured_as_placed(tmp_path, wide, command, args):
    """A flat layout has no cell frame to measure in: the placed shape is the shape."""
    path, layer = _write(tmp_path, "flat", wide)
    assert cell_frame_rows(layer) is None
    want = _deep_reference(path, command, args)
    _assert_same_geometry(_region(snapshot(getattr(layer, command)(*args), properties=False)), want)


def test_quarter_turn_layouts_are_not_certified_here(tmp_path):
    """Unit quarter turns keep their existing deep paths: the certificate is for bent plans only."""
    cells = _leaf() + g.structure("TOP", g.sref("LEAF", 0, 0, angle=90) + g.sref("LEAF", 6000, 0, reflect=True))
    path = tmp_path / "quarter.gds"
    path.write_bytes(g.library(cells))
    layer = davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0)
    assert cell_frame_rows(layer) is None


def _array_layout(tmp_path, columns, huge=False):
    """A `columns` x 4 lattice beside one bent image; optionally a huge bent ring as well."""
    cells = _leaf()
    top = g.aref("LEAF", 0, 0, columns, 4, 4000, 4000) + g.sref("LEAF", -9000, 0, angle=30)
    if huge:
        # An 8,000-vertex circle (GDS holds at most 8,191 points per boundary)
        # centred at (-0.8 R, -0.8 R): its box covers the first images of the
        # lattice (box candidates to test exactly), but every image lies well
        # outside the circle itself. Placed unturned: the 30-degree image
        # already bends the plan, and a turned 8,000-vertex ring would test
        # the input projection's rounding rather than the measures.
        t = np.linspace(0, 2 * np.pi, 8000, endpoint=False)
        radius = 4000 * columns
        ring = [(int(round(radius * np.cos(a))), int(round(radius * np.sin(a)))) for a in t]
        cells += g.structure("RING", g.boundary(1, 0, ring))
        top += g.sref("RING", -int(0.8 * radius), -int(0.8 * radius))
    cells += g.structure("TOP", top)
    path = tmp_path / f"array_{columns}_{int(huge)}.gds"
    path.write_bytes(g.library(cells))
    return path, davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0)


def _certify_seconds(layer):
    start = time.perf_counter()
    assert cell_frame_rows(layer) is not None
    return time.perf_counter() - start


def test_certificate_scales_with_the_images(tmp_path):
    """N vs 10N images: the joins are box-tree searches, not all pairs (a generous factor)."""
    _, small = _array_layout(tmp_path, 50)
    _, large = _array_layout(tmp_path, 500)
    t_small, t_large = _certify_seconds(small), _certify_seconds(large)
    assert t_large < 40 * t_small + 0.5, (t_small, t_large)


def test_a_huge_ring_among_many_images(tmp_path, monkeypatch):
    """One 8,000-vertex ring beside 400 bent images: certified, exact, and bounded in time."""
    path, layer = _array_layout(tmp_path, 100, huge=True)
    start = time.perf_counter()
    assert cell_frame_rows(layer) is not None
    assert time.perf_counter() - start < 20.0
    _top_frame_forbidden(monkeypatch)
    for command, args in (("extents", ()), ("non_rectangles", ())):
        _assert_same_geometry(_region(snapshot(getattr(layer, command)(*args), properties=False)),
                              _deep_reference(path, command, args))
