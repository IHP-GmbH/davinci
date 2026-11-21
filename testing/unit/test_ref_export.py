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
"""Selection exports retain geometry, properties and the owner's column identity.

A reference shares its actual owner's full vertex columns. Stored-row access
keeps that frame; flattening exports only selected rows already in the top
frame. Child-frame selections require projection before selecting again.
"""

# Run this file directly for the standard-library helper checks only.
import ast
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import klayout.db as kdb
import numpy as np
import pytest

from davinci.layer import _host_array


def _box(layer, x0, y0, x1, y1):
    """One rectangle boundary.

    Parameters
    ----------
    layer : int
        GDS layer, datatype 0.
    x0, y0, x1, y1 : int
        Corners in dbu.

    Returns
    -------
    bytes
        The element.
    """
    import _gdsgen as g

    return g.boundary(layer, 0, [(x0, y0), (x0, y1), (x1, y1), (x1, y0)])


def _planted(tmp_path):
    """A planted contact / metal hierarchy, opened: one leaf of contacts
    (33/0) and their metal (34/0) placed plain, shifted, mirrored, rotated,
    as an array and through a middle cell, with metal patches in the parents.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Where the file goes.

    Returns
    -------
    davinci.Layout
        The layout (1 nm dbu).
    """
    import _gdsgen as g
    import _layoutgen

    import davinci

    leaf = g.structure("LEAF", _box(33, 0, 0, 220, 220) + _box(34, -100, -100, 320, 320)
                       + _box(33, 1000, 0, 1220, 220) + _box(34, 998, -100, 1320, 320)
                       + _box(33, 2000, 0, 2220, 220))
    mid = g.structure("MID", g.sref("LEAF", 0, 0) + _box(34, 1900, -100, 2320, 320))
    top = g.structure(
        "TOP",
        g.sref("LEAF", 0, 0)
        + g.sref("LEAF", 10000, 0) + _box(34, 11900, -100, 12320, 320)
        + g.sref("LEAF", 20000, 0, reflect=True)
        + g.sref("LEAF", 30000, 5000, angle=90.0)
        + _box(34, 29680, 5900, 30100, 6100)
        + g.aref("LEAF", 0, 20000, 2, 2, 5000, 3000)
        + g.sref("MID", 40000, 0) + g.sref("MID", 40000, 10000, reflect=True)
        + _box(33, 50000, 0, 50220, 220) + _box(34, 49998, -100, 50320, 320))
    path = _layoutgen.write(str(tmp_path / "co6plant.gds"),
                            g.library(leaf + mid + top))
    return davinci.Layout(path)


class ReferenceExportHelperTests(unittest.TestCase):
    """Exercise the actual helper without importing native dependencies."""

    def setUp(self):
        """Load only the helper and substitute its two engine dependencies."""
        source = Path(__file__).resolve().parents[2] / "python/davinci/_command_bodies/layer.py"
        tree = ast.parse(source.read_text())
        function = next(node for node in tree.body
                        if isinstance(node, ast.FunctionDef)
                        and node.name == "_flatten_reference")
        namespace = {}
        exec(compile(ast.Module(body=[function], type_ignores=[]),
                     str(source), "exec"), namespace)
        self.flatten = namespace["_flatten_reference"]
        self.flatness = SimpleNamespace(
            _is_flat_already=Mock(return_value=False),
            _all_in_top=Mock(return_value=False))
        builder = SimpleNamespace(from_rings=Mock(side_effect=self.make_owner))
        package, layer_module = ModuleType("davinci"), ModuleType("davinci.layer")
        package.flatness = self.flatness
        layer_module.Layer = builder
        modules = patch.dict("sys.modules", {"davinci": package, "davinci.layer": layer_module})
        modules.start()
        self.addCleanup(modules.stop)

    @staticmethod
    def make_owner(source, x, y, sizes):
        """Keep the gathered stream visible for exact geometry assertions."""
        return SimpleNamespace(x=x, y=y, sizes=sizes, _props=None)

    @staticmethod
    def reference(empty=False):
        """Model a selected row distinct from the owner's full stream."""
        stream = ([], [], [], [0]) if empty else (
            [20, 20, 30, 30], [0, 10, 10, 0], [4], [0, 4])
        return SimpleNamespace(size=0 if empty else 1, _props=None,
                               _check=Mock(), row_vertices=Mock(return_value=stream))

    def test_top_rows_in_hierarchical_design(self):
        """A top-cell subset exports the exact gathered vertices."""
        ref = self.reference()
        self.flatness._all_in_top.return_value = True
        got = self.flatten(ref)
        self.assertEqual((got.x, got.y, got.sizes),
                         ([20, 20, 30, 30], [0, 10, 10, 0], [4]))
        ref._check.assert_called_once_with()

    def test_empty_reference(self):
        """An empty selection exports empty columns without classifying cells."""
        ref = self.reference(empty=True)
        got = self.flatten(ref)
        self.assertEqual((got.x, got.y, got.sizes), ([], [], []))
        self.flatness._all_in_top.assert_not_called()

    def test_child_frame_reference_is_refused(self):
        """Nonempty child-frame rows cannot be exported by a flat gather."""
        ref = self.reference()
        with self.assertRaisesRegex(TypeError, "cells' frames"):
            self.flatten(ref)
        ref.row_vertices.assert_not_called()

    def test_liveness_precedes_empty_shortcut(self):
        """A forgotten reference must fail before gathering any columns."""
        ref = self.reference(empty=True)
        ref._check.side_effect = RuntimeError("forgotten")
        with self.assertRaisesRegex(RuntimeError, "forgotten"):
            self.flatten(ref)
        ref.row_vertices.assert_not_called()

    def test_selected_properties_are_independent(self):
        """Selected numeric and string columns survive without shared storage."""
        ref = self.reference()
        ref._props = {"tag": [17], "label": ["selected"]}
        self.flatness._is_flat_already.return_value = True
        got = self.flatten(ref)
        self.assertEqual((got.x, got.y, got.sizes),
                         ([20, 20, 30, 30], [0, 10, 10, 0], [4]))
        self.assertEqual(got._props, ref._props)
        got._props["tag"][0] = 99
        got._props["label"][0] = "changed"
        self.assertEqual(ref._props, {"tag": [17], "label": ["selected"]})

    def test_empty_property_columns_survive(self):
        """Empty selections retain the names of their property columns."""
        ref = self.reference(empty=True)
        ref._props = {"tag": [], "label": []}
        self.flatness._is_flat_already.return_value = True
        got = self.flatten(ref)
        self.assertEqual((got.x, got.y, got.sizes), ([], [], []))
        self.assertEqual(got._props, {"tag": [], "label": []})
        self.assertIsNot(got._props["tag"], ref._props["tag"])


class ReferenceExportDocumentationTests(unittest.TestCase):
    """Keep both public export descriptions aligned with ownership and frames."""

    def test_owner_and_frame_contract(self):
        """Both guides must state the actual owner and the projection boundary."""
        root = Path(__file__).resolve().parents[2]
        for name in ("USAGE.md", "SYNTAX.md"):
            with self.subTest(guide=name):
                words = " ".join((root / "docs" / name).read_text().split())
                for sentence in (
                    "A reference's owner may be the receiver's merged flat view.",
                    "`vertices_of(i)` reads stored-frame coordinates without projecting placements.",
                    # 1.3.0: flatten() projects a selection's child-cell rows,
                    # once per placed copy, and keeps the subset (checked on
                    # both routes: rows [0, 1] of the demo's 8/0 -> 7 flat
                    # polygons); the earlier "flatten the owner first" advice
                    # no longer applies.
                    "once per placed copy",
                ):
                    self.assertIn(sentence, words)


OPS = ("interacting", "not_interacting", "inside", "outside")


def _region(x, y, sizes):
    """A merged KLayout region of a ragged ring stream.

    Parameters
    ----------
    x, y, sizes : array-like
        Vertices, rings adjacent, and vertices per ring.

    Returns
    -------
    klayout.db.Region
        The merged region.
    """
    reg, at = kdb.Region(), 0
    xs, ys = _host_array(x).tolist(), _host_array(y).tolist()
    for n in _host_array(sizes).tolist():  # loop-ok: a few dozen rings
        reg.insert(kdb.Polygon([kdb.Point(xs[at + k], ys[at + k]) for k in range(n)], True))
        at += n
    reg.merge()
    return reg


def _exported(layer):
    """A layer's polygons through the export path: ``flatten()``'s columns.

    Parameters
    ----------
    layer : davinci.Layer
        Any polygon answer.

    Returns
    -------
    klayout.db.Region
        Its polygons in the top cell's frame.
    """
    flat = layer.flatten()
    return _region(flat.x, flat.y, flat.sizes)


def _by_vertices_of(layer):
    """A flat layer's polygons read one row at a time with ``vertices_of``.

    Parameters
    ----------
    layer : davinci.Layer
        A layer whose rows are already in the top cell's frame.

    Returns
    -------
    klayout.db.Region
        Its polygons.
    """
    reg = kdb.Region()
    for row in range(int(layer.size)):  # loop-ok: a few dozen rows
        pts = layer.vertices_of(row)
        reg.insert(kdb.Polygon([kdb.Point(int(px), int(py)) for px, py in pts], True))
    reg.merge()
    return reg


@pytest.mark.parametrize("route", ["cpp"])
def test_selection_export_matches_klayout(tmp_path, monkeypatch, route):
    """Every selection, exported through ``flatten()``, is KLayout's answer."""
    layout = _planted(tmp_path)
    co, m1 = layout.read_layer(33, 0), layout.read_layer(34, 0)
    ref_co, ref_m1 = _exported(co), _exported(m1)
    for op in OPS:  # loop-ok: four commands
        got = _exported(getattr(co, op)(m1))
        want = getattr(ref_co, op)(ref_m1)
        assert (got ^ want).is_empty(), (route, op, (got ^ want).area())
    assert (_exported(co - m1) ^ (ref_co - ref_m1)).is_empty()


@pytest.mark.parametrize("route", ["cpp"])
def test_flattened_selection_rows_read_one_by_one(tmp_path, monkeypatch, route):
    """Both export forms match an independent selection of the input regions."""
    layout = _planted(tmp_path)
    co, m1 = layout.read_layer(33, 0), layout.read_layer(34, 0)
    flat = co.interacting(m1).flatten()
    assert (_by_vertices_of(flat) ^ _region(flat.x, flat.y, flat.sizes)).is_empty()
    expected = _exported(co).interacting(_exported(m1))
    assert (_by_vertices_of(flat) ^ expected).is_empty()


def _top_and_child(tmp_path, width=32):
    """Build known top rows, a holed row and translated child-frame rows."""
    from davinci import Layout

    drawing = kdb.Layout()
    drawing.dbu = 0.001
    top, child = drawing.create_cell("TOP"), drawing.create_cell("CHILD")
    shift = 0 if width == 32 else (1 << 30) + 4096
    for x, side in ((0, 10), (30, 20), (70, 30)):  # loop-ok: three fixture rows
        box = kdb.Box(shift + x, 0, shift + x + side, side)
        top.shapes(drawing.layer(1, 0)).insert(box)
        top.shapes(drawing.layer(3, 0)).insert(box)
    hole = kdb.Polygon(kdb.Box(shift + 120, 0, shift + 160, 40))
    hole.insert_hole(kdb.Box(shift + 130, 10, shift + 150, 30))
    top.shapes(drawing.layer(4, 0)).insert(hole)
    for number in (2, 3):  # loop-ok: separate and mixed child layers
        child.shapes(drawing.layer(number, 0)).insert(kdb.Box(-40, -20, -10, -5))
    top.insert(kdb.CellInstArray(child.cell_index(), kdb.Trans(500, 500)))
    path = tmp_path / "selection.gds"
    drawing.write(str(path))
    return Layout(str(path), top_cell="TOP")


def _assert_selected_export(owner, rows, ref):
    """Compare exact source rows and the complete stream, keeping owner identity."""
    expected = [owner.vertices_of(int(row)).copy() for row in rows]
    base = ref._refbase()
    assert ref.x is base.x
    assert ref.y is base.y
    assert ref.offsets is base.offsets
    flat = ref.flatten()
    assert not flat.is_ref
    np.testing.assert_array_equal(_host_array(flat.sizes), [len(row) for row in expected])
    vertices = np.concatenate(expected) if expected else np.empty((0, 2), dtype=np.int64)
    np.testing.assert_array_equal(_host_array(flat.x), vertices[:, 0])
    np.testing.assert_array_equal(_host_array(flat.y), vertices[:, 1])
    for index, row in enumerate(expected):  # loop-ok: a few fixture rows
        np.testing.assert_array_equal(flat.vertices_of(index), row)
    assert ref.x is base.x
    assert ref.y is base.y
    assert ref.offsets is base.offsets
    return flat


@pytest.mark.parametrize("route", ["cpp"])
@pytest.mark.parametrize("case", ["partial", "all", "empty", "mixed", "chained", "hole"])
def test_top_cell_reference_export(tmp_path, monkeypatch, route, case):
    """Top-only selections stay flat even with placed children elsewhere."""
    layout = _top_and_child(tmp_path)
    owner = layout.read_layer(3 if case == "mixed" else 4 if case == "hole" else 1, 0)
    if case == "mixed":
        rows = np.array([i for i in range(int(owner.size))
                         if owner.vertices_of(i)[:, 0].min() >= 0], dtype=np.int64)
    elif case == "empty":
        rows = np.array([], dtype=np.int64)
    elif case in ("all", "hole"):
        rows = np.arange(int(owner.size), dtype=np.int64)
    else:
        rows = np.array([1], dtype=np.int64)
    ref = owner.select(rows)
    if case == "chained":
        ref = owner.select(np.array([0, 1], dtype=np.int64)).select(rows)
    _assert_selected_export(owner, rows, ref)


@pytest.mark.parametrize("route", ["cpp"])
def test_child_frame_projection_and_empty_export(tmp_path, monkeypatch, route):
    """Selected child rows project to the same known top-frame box."""
    layout = _top_and_child(tmp_path)
    owner = layout.read_layer(2, 0)
    ref = owner.select(np.array([0], dtype=np.int64))
    np.testing.assert_array_equal(ref.vertices_of(0), owner.vertices_of(0))
    expected = kdb.Region(kdb.Box(460, 480, 490, 495))
    assert (_by_vertices_of(ref.flatten()) ^ expected).is_empty()
    assert (_exported(ref) ^ expected).is_empty()
    projected = owner.flatten()
    picked = projected.select(np.array([0], dtype=np.int64))
    assert (_by_vertices_of(picked) ^ expected).is_empty()
    assert (_exported(picked) ^ expected).is_empty()
    rows = np.array([], dtype=np.int64)
    _assert_selected_export(owner, rows, owner.select(rows))


@pytest.mark.parametrize("route", ["cpp"])
@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("case", ["constant", "partial", "all", "empty", "chained", "hole"])
def test_reference_export_preserves_properties(tmp_path, monkeypatch, route, width, case):
    """An exported reference retains its selected properties at either width."""
    layout = _top_and_child(tmp_path, width)
    owner = layout.read_layer(4 if case == "hole" else 1, 0).flatten()
    assert owner.coord_dtype == np.dtype("int32" if width == 32 else "int64")
    owner.evaluate("put('tag', 17); put('width', shape.bbox.width); "
                   "put('label', shape.bbox.width > 0.015 ? 'wide' : 'narrow')")
    original = owner.props
    if case == "empty":
        rows = np.array([], dtype=np.int64)
    elif case in ("all", "hole"):
        rows = np.arange(int(owner.size), dtype=np.int64)
    elif case == "chained":
        rows = np.array([2], dtype=np.int64)
    else:
        rows = np.array([1], dtype=np.int64)
    ref = owner.select(rows)
    if case == "chained":
        ref = owner.select(np.array([0, 2], dtype=np.int64)).select(
            np.array([1], dtype=np.int64))
    expected = {key: [values[int(row)] for row in rows]
                for key, values in original.items()}
    assert ref.props == expected
    flat = _assert_selected_export(owner, rows, ref)
    assert flat.coord_dtype == owner.coord_dtype
    assert flat.props == expected
    assert flat._props is not ref._props
    flat.evaluate("put('tag', 99); put('label', 'changed')", keep_properties=True)
    assert ref.props == expected
    assert owner.props == original
    if len(rows):
        assert flat.props["tag"] == [99] * len(rows)
        assert flat.props["label"] == ["changed"] * len(rows)


@pytest.mark.parametrize("route", ["cpp"])
def test_selection_columns_belong_to_actual_owner(tmp_path, monkeypatch, route):
    """A routed selection shares its actual owner and exports the selected region."""
    layout = _top_and_child(tmp_path)
    receiver = layout.read_layer(1, 0)
    picked = receiver.interacting(receiver)
    expected = kdb.Region()
    for x, side in ((0, 10), (30, 20), (70, 30)):  # loop-ok: known fixture rows
        expected.insert(kdb.Box(x, 0, x + side, side))
    if picked.is_ref:
        owner = picked._refbase()
        assert picked.x is owner.x
        assert picked.y is owner.y
        assert picked.offsets is owner.offsets
    assert picked.is_ref
    assert picked.x is not receiver.x
    assert (_by_vertices_of(picked) ^ expected).is_empty()
    assert (_exported(picked) ^ expected).is_empty()
