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
"""Deep generators retain exact image geometry through the native route."""

import klayout.db as db
import pytest

import davinci
import _gdsgen as g
from davinci import cpproute
from davinci.settings import settings
from hiercorpus.compare import assert_equal, kl_snapshot, snapshot


CASES = [
    ("moved", (0.017, -0.019)), ("move", (0.017, -0.019)),
    ("rotated", (90,)), ("rotate", (90,)), ("scaled", (1.5,)),
    ("transformed", (90, 1, True, 0.017, -0.019)),
    ("snapped", (0.005, 0.007)), ("snap", (0.005, 0.007)),
    ("hulls", ()), ("extents", ()), ("middle", ()),
    ("extent_refs", (0.25, 0.25, 0.75, 0.75)), ("corners", (-90,)),
    ("rounded_corners", (0.02, 0.03, 16)), ("smoothed", (0.005,)),
]


# Bounding-box measures, corner markers and rounded corners under an off-quarter
# placement are taken on the shape as its cell holds it and then placed, as the
# deep reference does; a flat layout
# has no cell frame, so its answer is the placed shape's. A magnification keeps
# the image convention: the box commutes with it, and a reference point is
# re-rounded by the deep reference within a dbu, as a move is.
CELL_FRAME = frozenset(("extents", "extent_refs", "middle", "corners", "rounded_corners"))
BENT = frozenset(("oblique",))
# A move of a deep layer goes back through each copy's placement into its
# cell's frame (rounded half away from zero there) for any bent placement,
# magnified ones included: the deep reference's move.
DEEP_MOVES = frozenset(("moved", "move"))
MOVE_BENT = frozenset(("oblique", "magnified"))


def _deep_form(kind, command):
    """Whether the deep reference's answer is the expected one for this form."""
    return (kind in BENT and command in CELL_FRAME) or (kind in MOVE_BENT and command in DEEP_MOVES)


@pytest.fixture(autouse=True)
def native_route(monkeypatch):
    """Keep the small fixtures deep and restore all run settings afterwards."""
    monkeypatch.setattr(settings, "threads", 1)
    monkeypatch.setattr(settings, "flat_ratio_force_flattening", 0.99)


def _layout(tmp_path, kind, wide):
    """Write a bounded hierarchy with nested arrays and odd dimensions."""
    points = [(0, 0), (0, 503), (1001, 503), (1001, 301),
              (401, 301), (401, 0)]
    leaf = g.structure("LEAF", g.boundary(1, 0, points))
    if kind == "oblique":
        mid = g.structure("MID", g.sref("LEAF", 0, 0))
        nest = g.structure("NEST", g.sref("MID", 0, 0, reflect=True))
    else:
        mid = g.structure("MID", g.aref("LEAF", 0, 0, 2, 2, 3001, 2003))
        nest = g.structure("NEST", g.sref("MID", 103, -207, reflect=True))
    angle, mag = {"quarter": (90, 1), "magnified": (0, 2),
                  "oblique": (37, 1), "flat": (0, 1)}[kind]
    top = g.sref("NEST", -2003, 7001, angle=angle, mag=mag)
    top += g.sref("NEST", 20011, -3007, angle=270, reflect=True)
    spare = g.path(99, 0, [(2000000000, 0), (2000000000, 10)], 2000000000)
    if kind == "flat":
        blob = g.structure("TOP", g.boundary(1, 0, points) + spare)
    else:
        blob = leaf + mid + nest + g.structure("TOP", top + spare)
    path = tmp_path / "generators.gds"
    path.write_bytes(g.library(blob))
    opened = davinci.Layout(str(path), top_cell="TOP")
    if wide:
        opened.read_layer(99, 0)
    assert opened.core.coord_width == ("int64" if wide else "int32")
    return path, opened.read_layer(1, 0)


def _oracle(path, command, args, deep=False):
    """Evaluate in the image frame, optionally retaining reference hierarchy."""
    layout = db.Layout()
    layout.read(str(path))
    store = db.DeepShapeStore()
    store.max_vertex_count = 0
    store.max_area_ratio = 0
    iterator = layout.cell("TOP").begin_shapes_rec(layout.layer(1, 0))
    region = db.Region(iterator, store) if deep else db.Region(iterator)
    if command in ("rotated", "rotate", "scaled", "transformed"):
        params = {"rotated": (1, 90, False, 0, 0), "rotate": (1, 90, False, 0, 0),
                  "scaled": (1.5, 0, False, 0, 0),
                  "transformed": ()}
        if command == "transformed":
            params[command] = (args[1], args[0], args[2], round(args[3] * 1000), round(args[4] * 1000))
        result = region.transformed(db.ICplxTrans(*params[command]))
    elif command == "corners":
        result = region.corners(-90, -90, 1)
    elif command in ("move", "moved"):
        result = region.moved(17, -19)
    elif command in ("snap", "snapped"):
        result = region.snapped(5, 7)
    elif command == "rounded_corners":
        result = region.rounded_corners(20, 30, 16)
    elif command == "smoothed":
        result = region.smoothed(5, False)
    elif command == "middle":
        result = region.extent_refs(0.5, 0.5, 0.5, 0.5, 1, 1)
    elif command == "extent_refs":
        result = region.extent_refs(*args, 0, 0)
    else:
        result = getattr(region, command)(*args)
    return kl_snapshot(result)


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("kind", ["flat", "quarter", "magnified", "oblique"])
@pytest.mark.parametrize("command,args", CASES)
def test_deep_and_flat_native_geometry(request, tmp_path, monkeypatch, kind, command, args, wide):
    """Every public form runs in C++ and matches its exact reference.

    The reference is KLayout deep on the hierarchical file for a cell-frame
    measure under bent placements, and the image answer (equal to the
    flattened layer's own answer) everywhere else. The flattened layer's
    answer on the preserved body is frozen in
    ``data/frozen/test_wave_1_generators.json`` (see ``_frozen``).
    """
    from _frozen import Frozen
    from davinci._command_bodies.builders import PolygonBuildMixin

    path, source = _layout(tmp_path, kind, wide)
    cell_frame = _deep_form(kind, command)
    want = _oracle(path, command, args, deep=cell_frame)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("preserved generator executed")

    monkeypatch.setattr(PolygonBuildMixin, command, forbidden)
    before = cpproute.route_counts()
    actual = getattr(source, command)(*args)
    after = cpproute.route_counts()
    assert after["cpp"].get(command, 0) > before["cpp"].get(command, 0)
    assert after["fallback"].get(command, 0) == before["fallback"].get(command, 0)
    assert_equal(snapshot(actual, properties=False), want)
    if not cell_frame:
        got, flat_answer = Frozen(__file__).expect(request, snapshot(actual, properties=False))
        assert got == flat_answer


@pytest.mark.parametrize("command,args", [("extents", ()), ("hulls", ())])
def test_safe_generators_keep_shared_frames(tmp_path, monkeypatch, command, args):
    """Independent repeated cells are evaluated once without projecting the layer."""
    from davinci import placement

    path, source = _layout(tmp_path, "quarter", False)
    want = _oracle(path, command, args)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("whole-layer projection executed")

    monkeypatch.setattr(placement, "route_projection", forbidden)
    actual = getattr(source, command)(*args)
    assert actual._deep_rows
    assert actual.size < actual.count()
    assert_equal(snapshot(actual, properties=False), want)


@pytest.mark.parametrize("command,args", [
    ("moved", (0.017, -0.019)), ("move", (0.017, -0.019)),
    ("transformed", (0, 1, False, 0.017, -0.019)),
    ("snapped", (0.005, 0.007)), ("snap", (0.005, 0.007)),
    ("middle", ()), ("extent_refs", (0.25, 0.25, 0.75, 0.75)),
    ("smoothed", (0.005,)),
])
def test_commuting_rows_keep_hierarchy(tmp_path, monkeypatch, command, args):
    """Translation-only placements and aligned lattices keep their symbolic reuse."""
    from davinci import placement

    leaf = g.structure("LEAF", g.boundary(1, 0, [(0, 0), (0, 503), (1001, 503), (1001, 0)]))
    top = g.structure("TOP", g.aref("LEAF", -2000, 7000, 2, 2, 3000, 2002))
    path = tmp_path / "commuting.gds"
    path.write_bytes(g.library(leaf + top))
    want = _oracle(path, command, args)
    source = davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("whole-layer projection executed")

    monkeypatch.setattr(placement, "route_projection", forbidden)
    actual = getattr(source, command)(*args)
    assert actual._deep_rows
    assert actual.size == source.size
    assert_equal(snapshot(actual, properties=False), want)


@pytest.mark.parametrize("angles,mirror,rotation,transform_mirror,retained", [
    ((0, 90, 180, 270), False, 90, False, True),
    ((0, 180), False, 0, True, True),
    ((0, 90, 180, 270), True, 90, False, False),
])
def test_transform_commutation_includes_mirror_order(
        tmp_path, monkeypatch, angles, mirror, rotation, transform_mirror, retained):
    """Only commuting linear transforms may reuse the original placement tree."""
    from davinci import placement

    leaf = g.structure("LEAF", g.boundary(1, 0, [(100, 100), (100, 303), (507, 303), (507, 100)]))
    top = g.structure("TOP", b"".join(g.sref("LEAF", 0, 0, angle=a, reflect=mirror) for a in angles))
    path = tmp_path / "transform_order.gds"
    path.write_bytes(g.library(leaf + top))
    source = davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0)
    args = (rotation, 1, transform_mirror, 0, 0)
    want = _oracle(path, "transformed", args)
    assert_equal(want, _oracle(path, "transformed", args, deep=True))

    def forbidden(*_args, **_kwargs):
        raise AssertionError("whole-layer projection executed")

    if retained:
        monkeypatch.setattr(placement, "route_projection", forbidden)
    before = cpproute.route_counts()
    actual = source.transformed(*args)
    after = cpproute.route_counts()
    assert after["cpp"].get("transformed", 0) > before["cpp"].get("transformed", 0)
    assert after["fallback"].get("transformed", 0) == before["fallback"].get("transformed", 0)
    assert bool(actual._deep_rows) == retained
    assert_equal(snapshot(actual, properties=False), want)


@pytest.mark.parametrize("kind,command,args,side", [
    ("magnified", "moved", (0.017, -0.019), "deep"),
    ("magnified", "corners", (-90,), "image"),
    ("oblique", "extents", (), "deep"),
])
def test_reference_frame_conventions_are_distinct(tmp_path, kind, command, args, side):
    """The image and deep conventions differ here; the engine answers the named one.

    A move goes back through each copy's placement into its cell's frame, as
    the deep reference moves it; a bounding box is the stored shape's, placed.
    A magnified corner marker keeps the image form: the deep reference rounds
    it by a rule no single frame reproduces (within 1 dbu).
    """
    path, source = _layout(tmp_path, kind, False)
    image, deep = _oracle(path, command, args), _oracle(path, command, args, deep=True)
    assert image != deep
    want = deep if side == "deep" else image
    assert_equal(snapshot(getattr(source, command)(*args), properties=False), want)


@pytest.mark.parametrize("command,args", [
    ("extents", ()), ("hulls", ()), ("smoothed", (0.005,)),
    ("moved", (0.017, -0.019)), ("snapped", (0.005, 0.007)),
])
def test_deep_generators_follow_run_promotion(tmp_path, command, args):
    """A receiver read before promotion must produce the current run width."""
    _, source = _layout(tmp_path, "quarter", False)
    assert source.coord_dtype.itemsize == 4
    source.layout.read_layer(99, 0)
    assert source.layout.coord_width == "int64"
    actual = getattr(source, command)(*args)
    assert actual.coord_dtype.itemsize == 8


def test_reference_generation_ignores_prior_oracle_mutation(tmp_path):
    """Each deep reference must start with the original rows, independently."""
    from hiercorpus import write
    from hiercorpus.commands import COMMANDS
    from hiercorpus.oracle import Oracle
    from test_hier_equiv_matrix import test_deep_reference as compare_reference

    hier, flat = write(tmp_path, "arrays")
    reused = Oracle(hier)
    for command in (c for c in COMMANDS if c.oracle):
        if command.name == "moved":
            break
        reused.run(command)
    fresh = Oracle(hier)
    assert kl_snapshot(reused.run(command)) != kl_snapshot(fresh.run(command))
    compare_reference(("arrays", tmp_path, (hier, flat), reused), command, tmp_path)
