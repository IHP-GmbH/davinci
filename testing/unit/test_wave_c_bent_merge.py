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
"""merged() of touching and overlapping images under bending placements: the cluster pass, never the preserved body.

Each scene's expected answer is KLayout's deep merged(), flattened (klayout.db), never either engine's: the answer
must cover exactly its area (NOT both ways empty) and meet every one of its polygons (NOT INTERACT both ways empty).
Scenes: a two-level probe (overlapping 30-degree images under a 45-degree parent, a lone magnified mirrored image)
and twins whose two images touch at an edge, touch at a vertex or overlap, under 45 and 30.5 degrees, magnification
2 and mirror + 135 degrees, placed in turn at 37 degrees -- the vertex twins and the probe are where the preserved
body differs from the reference. A control proves the check can fail: one rounding of the composed placement (the
flat merge) differs from the reference on the same scenes.
"""

import math

import klayout.db as db
import pytest

import davinci
from davinci import _cppbent
from hiercorpus.compare import snapshot

W, H = 1003, 517
TWINS = [(name, contact) for name in ("45", "30.5", "mag2", "mirror135") for contact in ("edge", "vertex", "overlap")]
LINEAR = {"45": (1.0, 45.0, False), "30.5": (1.0, 30.5, False), "mag2": (2.0, 0.0, False),
          "mirror135": (1.0, 135.0, True)}


def _leaf(ly, L):
    cell = ly.create_cell("LEAF")
    cell.shapes(L).insert(db.Box(0, 0, W, H))
    cell.shapes(L).insert(db.Polygon([db.Point(0, H), db.Point(W, H), db.Point(401, H + 794)]))
    return cell


def _rounded(t, x, y):
    p = db.DCplxTrans(t.mag, t.angle, t.is_mirror(), 0, 0) * db.DPoint(x, y)
    half_away = lambda v: int(math.floor(v + 0.5)) if v >= 0 else -int(math.floor(-v + 0.5))  # noqa: E731
    return half_away(p.x), half_away(p.y)


def _twin(path, name, contact):
    """MID: two LEAF images that touch / overlap, and one apart; TOP: MID at 37 degrees."""
    ly = db.Layout()
    ly.dbu = 0.001
    L = ly.layer(1, 0)
    leaf = _leaf(ly, L)
    mid, top = ly.create_cell("MID"), ly.create_cell("TOP")
    first = db.ICplxTrans(*LINEAR[name], 50, 20)
    dx, dy = _rounded(first, *{"edge": (W, 0), "vertex": (W, H), "overlap": (W / 2, H / 3)}[contact])
    for t in (first, db.ICplxTrans(*LINEAR[name], 50 + dx, 20 + dy), db.ICplxTrans(*LINEAR[name], 9000, 0)):
        mid.insert(db.CellInstArray(leaf.cell_index(), t))
    top.insert(db.CellInstArray(mid.cell_index(), db.ICplxTrans(1.0, 37.0, False, 101, 37)))
    ly.write(str(path))
    return path


def _probe(path):
    ly = db.Layout()
    ly.dbu = 0.001
    L = ly.layer(1, 0)
    leaf = _leaf(ly, L)
    mid, top = ly.create_cell("MID"), ly.create_cell("TOP")
    for x, y in ((0, 0), (397, 211), (9000, 0)):  # loop-ok: three images
        mid.insert(db.CellInstArray(leaf.cell_index(), db.ICplxTrans(1.0, 30.0, False, x, y)))
    top.insert(db.CellInstArray(mid.cell_index(), db.ICplxTrans(1.0, 45.0, False, 101, 37)))
    top.insert(db.CellInstArray(leaf.cell_index(), db.ICplxTrans(2.0, 45.0, True, 30000, 0)))
    ly.write(str(path))
    return path


def _reference(path):
    """KLayout's deep merged(), flattened."""
    ly = db.Layout()
    ly.read(str(path))
    store = db.DeepShapeStore()
    got = db.Region(ly.top_cell().begin_shapes_rec(ly.layer(1, 0)), store).merged()
    got.flatten()
    out = db.Region()
    for poly in got.each():
        out.insert(poly)
    del store
    return out


def _composed(path):
    """The control: every row placed with its composed transform (one rounding), merged flat."""
    ly = db.Layout()
    ly.read(str(path))
    return db.Region(ly.top_cell().begin_shapes_rec(ly.layer(1, 0))).merged()


def _engine(path):
    """davinci's merged(), flattened."""
    layer = davinci.Layout(str(path)).read_layer(1, 0)
    kind, rows = snapshot(layer.merged(), properties=False)
    assert kind == "polygon", kind
    out = db.Region()
    for row in rows:
        for contour in (row if isinstance(row, tuple) else (row,)):
            out.insert(db.Polygon.from_s(contour))
    return out


def _assert_equal(got, want):
    assert (got - want).is_empty() and (want - got).is_empty(), (
        f"area: engine-only {(got - want).area()}, reference-only {(want - got).area()}")
    assert got.not_interacting(want).is_empty() and want.not_interacting(got).is_empty()


@pytest.mark.parametrize("name,contact", TWINS)
def test_touching_twins_are_the_references_merge(tmp_path, name, contact):
    """Two bent images touching or overlapping: the cluster pass answers, KLayout deep's area and polygons."""
    path = _twin(tmp_path / f"{name}_{contact}.gds", name, contact)
    before = _cppbent.BENT_MERGES["cluster_pass"]
    _assert_equal(_engine(path), _reference(path))
    assert _cppbent.BENT_MERGES["cluster_pass"] == before + 1


def _curved(path, angle, contact):
    """MID: a curved leaf (a 48-vertex annular sector, the shape a bend's slots take) placed twice at an arbitrary
    angle, the second along the first's arc so they touch (`edge`) or overlap; TOP: MID at 21.57 degrees."""
    ly = db.Layout()
    ly.dbu = 0.001
    L = ly.layer(1, 0)
    leaf, mid, top = ly.create_cell("LEAF"), ly.create_cell("MID"), ly.create_cell("TOP")
    outer = [db.Point(round(5000 * math.cos(math.radians(a))), round(5000 * math.sin(math.radians(a))))
             for a in (k * 30.0 / 23 for k in range(24))]
    inner = [db.Point(round(4500 * math.cos(math.radians(a))), round(4500 * math.sin(math.radians(a))))
             for a in (k * 30.0 / 23 for k in reversed(range(24)))]
    leaf.shapes(L).insert(db.Polygon(outer + inner))
    first = db.ICplxTrans(1.0, angle, False, 50, 20)
    turn = db.ICplxTrans(1.0, angle + (30.0 if contact == "edge" else 25.0), False, 50, 20)
    for t in (first, turn):  # loop-ok: two images
        mid.insert(db.CellInstArray(leaf.cell_index(), t))
    top.insert(db.CellInstArray(mid.cell_index(), db.ICplxTrans(1.0, 21.5723320578, False, 101, 37)))
    ly.write(str(path))
    return path


CROSSINGS = ("the exact merge rounds where two sloped edges cross differently from the reference: on identical "
             "placed images it keeps or drops a crossing vertex the reference does not (within 1 dbu)")


@pytest.mark.parametrize("angle", [20.535980017, 33.3, 45.0])
@pytest.mark.parametrize("contact", ["edge",
                                     pytest.param("overlap", marks=pytest.mark.xfail(strict=True, reason=CROSSINGS))])
def test_curved_twins_are_the_references_merge(tmp_path, angle, contact):
    """Curved images (many short sloped edges) meeting or overlapping under arbitrary angles: KLayout deep's area and
    polygons exactly, no tolerance."""
    path = _curved(tmp_path / f"curved_{angle}_{contact}.gds", angle, contact)
    before = _cppbent.BENT_MERGES["cluster_pass"]
    _assert_equal(_engine(path), _reference(path))
    assert _cppbent.BENT_MERGES["cluster_pass"] == before + 1


@pytest.mark.parametrize("angle", [20.535980017, 33.3, 45.0])
def test_overlapping_curved_twins_are_the_references_merge_within_a_dbu(tmp_path, angle):
    """The overlapping curved twins: every polygon meets the reference's and the area differs only within 1 dbu of
    the outline (the difference opened by 1 dbu is empty) -- the crossing rounding above, nothing else."""
    path = _curved(tmp_path / f"curved_{angle}_overlap.gds", angle, "overlap")
    got, want = _engine(path), _reference(path)
    assert got.not_interacting(want).is_empty() and want.not_interacting(got).is_empty()
    assert (got ^ want).merged().sized(-1).is_empty()


def test_the_probe_scene_is_the_references_merge(tmp_path):
    """Two levels of bending, an overlap merged one level down, a lone magnified mirrored image."""
    path = _probe(tmp_path / "probe.gds")
    _assert_equal(_engine(path), _reference(path))


@pytest.mark.parametrize("scene", ["probe", "45_vertex", "30.5_vertex"])
def test_the_check_can_fail(tmp_path, scene):
    """The control: one composed rounding of every row, merged flat, is NOT the reference's answer here."""
    path = (_probe(tmp_path / "probe.gds") if scene == "probe"
            else _twin(tmp_path / f"{scene}.gds", *scene.split("_")))
    flat, reference = _composed(path), _reference(path)
    assert not ((flat - reference).is_empty() and (reference - flat).is_empty())


def _counting_flat_reads(monkeypatch):
    """Count the route's flat merged reads (``_cppcmds._bridged_region``), still answering them."""
    from davinci import _cppcmds

    calls = []
    real = _cppcmds._bridged_region

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(_cppcmds, "_bridged_region", counted)
    return calls


def test_a_bent_merge_builds_no_flat_view(tmp_path, monkeypatch):
    """Under a bending placement merged() is the cluster pass's, in the cells: the layer is never read flat, and the
    answer is still the reference's."""
    path = _twin(tmp_path / "45_overlap.gds", "45", "overlap")
    calls = _counting_flat_reads(monkeypatch)
    before = _cppbent.BENT_MERGES["cluster_pass"]
    _assert_equal(_engine(path), _reference(path))
    assert _cppbent.BENT_MERGES["cluster_pass"] == before + 1
    assert not calls


def test_the_flat_view_count_can_fail(tmp_path, monkeypatch):
    """The control: a quarter-turn layer's merged() keeps the routed flat view, which reads the layer flat once."""
    ly = db.Layout()
    ly.dbu = 0.001
    L = ly.layer(1, 0)
    leaf = _leaf(ly, L)
    top = ly.create_cell("TOP")
    top.insert(db.CellInstArray(leaf.cell_index(), db.Trans(db.Trans.R90, 0, 0)))
    path = tmp_path / "quarter_view.gds"
    ly.write(str(path))
    calls = _counting_flat_reads(monkeypatch)
    snapshot(davinci.Layout(str(path)).read_layer(1, 0).merged(), properties=False)
    assert calls


def test_a_quarter_turn_plan_never_enters_the_cluster_pass(tmp_path):
    """Quarter turns at magnification 1: the regular deep merge answers; the cluster pass is not entered."""
    ly = db.Layout()
    ly.dbu = 0.001
    L = ly.layer(1, 0)
    leaf = _leaf(ly, L)
    mid, top = ly.create_cell("MID"), ly.create_cell("TOP")
    for t in (db.Trans(db.Trans.R90, 0, 0), db.Trans(db.Trans.R90, H, W)):  # loop-ok: two images
        mid.insert(db.CellInstArray(leaf.cell_index(), t))
    top.insert(db.CellInstArray(mid.cell_index(), db.Trans(db.Trans.R180, 101, 37)))
    path = tmp_path / "quarter.gds"
    ly.write(str(path))
    before = _cppbent.BENT_MERGES["cluster_pass"]
    layer = davinci.Layout(str(path)).read_layer(1, 0)
    snapshot(layer.merged(), properties=False)
    assert _cppbent.BENT_MERGES["cluster_pass"] == before
