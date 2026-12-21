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
"""Image predicates, rounded totals and generated fill operands."""

import klayout.db as db
import numpy as np
import pytest

import davinci
from davinci import _kernel
from davinci.cpproute import CppLayer, route_counts
from davinci.settings import settings
from hiercorpus import write
from hiercorpus.compare import snapshot, kl_snapshot
from hiercorpus.oracle import Oracle

pytestmark = [pytest.mark.host]


@pytest.fixture(autouse=True)
def native_route(monkeypatch):
    """Exercise native commands on one thread."""
    monkeypatch.setattr(settings, "threads", 1)


def _forbidden(*_args, **_kwargs):
    raise AssertionError("preserved geometry body executed")


def _spy_predicate(monkeypatch, command):
    """Count the native predicate evaluations a command makes.

    ``split_if`` evaluates once for both halves (``port_p2_expression_partition``) or, on the
    deep route, per row set (``port_p2_expression_rows``); the selectors use ``port_p3_expression``.
    """
    calls = []
    names = (("port_p2_expression_partition", "port_p2_expression_rows") if command == "split_if"
             else ("port_p3_expression",))
    for name in names:  # loop-ok: the bindings
        original = getattr(_kernel, name)

        def record(*args, _original=original, **kwargs):
            calls.append(1)
            return _original(*args, **kwargs)

        monkeypatch.setattr(_kernel, name, record)
    return calls


@pytest.mark.parametrize("family", ["magnified", "oblique", "deep", "empty"])
@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("command", ["select_if", "selected_if", "split_if"])
def test_predicate_evaluates_each_integer_image(tmp_path, monkeypatch, family, flat, command):
    """The independent deep iterator supplies transformed shapes for selection."""
    from davinci._command_bodies.splitsel import SelectSplitMixin

    paths = write(tmp_path, family)
    oracle = Oracle(paths[0])
    images = list(oracle.region(1).each())
    yes = db.Region([p for p in images if p.area() > 50000])
    no = db.Region([p for p in images if p.area() <= 50000])
    a = davinci.Layout(str(paths[int(flat)]), top_cell="TOP").read_layer(1, 0)
    monkeypatch.setattr(SelectSplitMixin, command, _forbidden, raising=False)
    monkeypatch.setattr(CppLayer, "_cpp_interface", _forbidden)
    calls = _spy_predicate(monkeypatch, command)
    got = getattr(a, command)("shape.area > 0.05")
    assert calls
    if command == "split_if":
        assert snapshot(got[0], properties=False) == kl_snapshot(yes)
        assert snapshot(got[1], properties=False) == kl_snapshot(no)
    else:
        assert snapshot(got, properties=False) == kl_snapshot(yes)


@pytest.mark.parametrize("family", ["oblique", "magnified", "orientations", "empty"])
@pytest.mark.parametrize("flat", [False, True])
def test_totals_use_rounded_image_vertices(tmp_path, monkeypatch, family, flat):
    """Count and doubled area agree with the deep module's integer images."""
    paths = write(tmp_path, family)
    oracle = Oracle(paths[0])
    polygons = list(oracle.region(1).each())
    # The doubled shoelace retains half-dbu areas as well as whole areas.
    area2 = 0
    for polygon in polygons:
        points = list(polygon.each_point_hull())
        area2 += abs(sum(a.x * b.y - b.x * a.y
                         for a, b in zip(points, points[1:] + points[:1])))
    a = davinci.Layout(str(paths[int(flat)]), top_cell="TOP").read_layer(1, 0)
    monkeypatch.setattr(CppLayer, "_cpp_interface", _forbidden)
    before = route_counts()["cpp"].get("multiplicity_totals", 0)
    assert a.multiplicity_totals() == (len(polygons), area2)
    assert route_counts()["cpp"].get("multiplicity_totals", 0) > before


@pytest.mark.parametrize("family", ["deep", "arrays", "magnified", "oblique", "empty"])
@pytest.mark.parametrize("left", [False, True])
@pytest.mark.parametrize("width", [32, 64])
def test_generated_clip_can_feed_native_fill(tmp_path, monkeypatch, family, left, width):
    """A generated top-frame clip carries native metadata before the boolean."""
    paths = write(tmp_path, family)
    layout = davinci.Layout(str(paths[0]), top_cell="TOP")
    a = layout.read_layer(1, 0)
    x = np.array([0, 2000, 2000, 0], dtype=f"int{width}")
    y = np.array([0, 0, 2000, 2000], dtype=f"int{width}")
    clip = davinci.Layer.from_vertices(201, 0, x, y, np.array([4]), layout=layout)
    assert clip.polygon_array.cell_trans_id.dtype == np.uint32
    assert not layout.core.store.base(clip.lay_id).is_original
    room = a & clip
    oracle = Oracle(paths[0])
    expected_room = oracle.region(1) & db.Region(db.Box(0, 0, 2000, 2000))
    # Independently enumerate the small fixed lattice using module booleans.
    footprints = db.Region()
    for px in range(0, 2000, 200):
        for py in range(0, 2000, 200):
            footprint = db.Region(db.Box(px, py, px + 100, py + 100))
            if (footprint - expected_room).is_empty():
                footprints += footprint
    monkeypatch.setattr(CppLayer, "_cpp_interface", _forbidden)
    before = _kernel.port_p6_fill_stats()[0]
    command = room.fill_with_left if left else room.fill
    got = command((0, 0, 0.1, 0.1), hstep=(0.2, 0), vstep=(0, 0.2), origin=(0, 0))
    assert _kernel.port_p6_fill_stats()[0] == before + 1
    placed = got[0] if left else got
    assert snapshot(placed, properties=False, merged=True) == kl_snapshot(footprints, merged=True)
    if left:
        assert snapshot(got[1], properties=False, merged=True) == kl_snapshot(expected_room - footprints, merged=True)


def _nested_images(tmp_path):
    """A reused leaf below magnified, mirrored, rotated and arrayed parents."""
    layout = db.Layout()
    layout.dbu = 0.001
    leaf = layout.create_cell("LEAF")
    mid = layout.create_cell("MID")
    nest = layout.create_cell("NEST")
    top = layout.create_cell("TOP")
    layer = layout.layer(1, 0)
    leaf.shapes(layer).insert(db.Box(0, 0, 400, 200))
    leaf.shapes(layer).insert(db.Box(700, 0, 1100, 400))
    mid.insert(db.CellInstArray(leaf.cell_index(), db.ICplxTrans(0.5, 90, True, 0, 0)))
    mid.insert(db.CellInstArray(leaf.cell_index(), db.ICplxTrans(2, 0, False, 3000, 0)))
    nest.insert(db.CellInstArray(mid.cell_index(), db.Trans(1, False, 0, 0),
                                 db.Vector(10000, 0), db.Vector(0, 10000), 2, 2))
    top.insert(db.CellInstArray(nest.cell_index(), db.Trans(0, True, 50000, 0)))
    path = tmp_path / "nested.gds"
    layout.write(str(path))
    return path


@pytest.mark.parametrize("command", ["selected_if", "select_if", "split_if"])
@pytest.mark.parametrize("reference", [False, True])
def test_magnified_images_keep_numeric_and_text_properties(tmp_path, monkeypatch, command, reference):
    """Per-image predicates retain original payloads through reused nesting."""
    from davinci.props import Props
    from davinci import expressions

    path = _nested_images(tmp_path)
    a = davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0)
    a._props = Props(a.size)
    a._props.put("tag", np.array([10., 20.]))
    a._props.put("label", np.array(["small", "large"], dtype=object))
    if reference:
        a = a.select([1])
    monkeypatch.setattr(expressions, "_eval", _forbidden)
    monkeypatch.setattr(CppLayer, "_cpp_interface", _forbidden)
    result = getattr(a, command)("shape.area > threshold", {"threshold": 0.05})
    yes = result[0] if command == "split_if" else result
    expected_tags = [20.] * 4 if reference else [10.] * 4 + [20.] * 4
    assert sorted(yes.props["tag"]) == expected_tags
    assert sorted(yes.props["label"]) == sorted("small" if t == 10 else "large" for t in expected_tags)
    if command == "split_if":
        assert sorted(result[1].props["tag"]) == expected_tags
    oracle = Oracle(path)
    expected = db.Region([p for p in oracle.region(1).each()
                          if p.area() > 50000 and (not reference or p.area() > 400000)])
    assert snapshot(yes, properties=False) == kl_snapshot(expected)


@pytest.mark.parametrize("text", [False, True])
def test_magnified_split_projects_variable_columns(tmp_path, monkeypatch, text):
    """Scalar and row-valued parameters follow the same native image identity."""
    path = _nested_images(tmp_path)
    a = davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0)
    values = np.array(["no", "yes"], dtype=object) if text else np.array([0., 1.])
    expression = "shape.area > 0.05 && v == 'yes'" if text else "shape.area > 0.05 && v > 0"
    monkeypatch.setattr(CppLayer, "_cpp_interface", _forbidden)
    yes, no = a.split_if(expression, {"v": values})
    assert yes.count() == 4
    assert no.count() == 12


@pytest.mark.parametrize("left", [False, True])
@pytest.mark.parametrize("options", [dict(), dict(origin=(0, 0)), dict(multi=True, margin=0.01)])
def test_generated_room_and_exclusion_are_native(tmp_path, monkeypatch, left, options):
    """Generated geometry feeds both fill operands, auto origins and repetition."""
    path = _nested_images(tmp_path)
    layout = davinci.Layout(str(path), top_cell="TOP")
    x = np.array([0, 0, 1000, 1000], dtype=np.int32)
    y = np.array([0, 1000, 1000, 0], dtype=np.int32)
    room = davinci.Layer.from_vertices(1, 0, x, y, np.array([4]), layout=layout)
    excluded = davinci.Layer.from_vertices(2, 0, x, y, np.array([4]), layout=layout)
    monkeypatch.setattr(CppLayer, "_cpp_interface", _forbidden)
    before = _kernel.port_p6_fill_stats()[0]
    command = room.fill_with_left if left else room.fill
    result = command((0, 0, 0.1, 0.1), exclude=excluded, **options)
    assert _kernel.port_p6_fill_stats()[0] == before + 1
    if left:
        assert result[0].size == result[1].size == 0
    else:
        assert result.size == 0


@pytest.mark.parametrize("family", ["magnified", "oblique"])
@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("command", ["selected_if", "select_if", "split_if"])
def test_predicates_keep_int64_image_inputs(tmp_path, monkeypatch, family, flat, command):
    """Wide source buffers use the same per-image native predicate path."""
    paths = write(tmp_path, family)
    owner = davinci.Layout(str(paths[int(flat)]), top_cell="TOP").read_layer(1, 0)
    layer = davinci.Layer.from_vertices(1, 0, np.asarray(owner.x, dtype=np.int64),
                                        np.asarray(owner.y, dtype=np.int64), owner.sizes,
                                        polygon_array=owner.polygon_array, layout=owner.layout)
    # Read owners carry hierarchy through their original registration. This
    # copied generated owner must explicitly retain those stored deep frames.
    layer._deep_rows = not flat
    layer._register(owner.layout.store, is_original=False)
    assert layer.coord_dtype == np.dtype("int64")
    reference = Oracle(paths[0])
    polygons = list(reference.region(1).each())
    want = db.Region([p for p in polygons if p.area() > 50000])
    monkeypatch.setattr(CppLayer, "_cpp_interface", _forbidden)
    calls = _spy_predicate(monkeypatch, command)
    result = getattr(layer, command)("shape.area > 0.05")
    assert calls
    yes = result[0] if command == "split_if" else result
    assert snapshot(yes, properties=False) == kl_snapshot(want)
    if command == "split_if":
        no = db.Region([p for p in polygons if p.area() <= 50000])
        assert snapshot(result[1], properties=False) == kl_snapshot(no)
