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
"""Continuation oracle checks for native corners, counts, grids and label rows.

The preserved 1.2.0 bodies' answers on these inputs are frozen in
``data/frozen/test_port_p3_continuation.json`` (see ``_frozen``).
"""
import math

import numpy as np
import pytest

import _gdsgen as g
import davinci
from _frozen import Frozen
from davinci import cpproute
from davinci.cpproute import CppLayer
from davinci.settings import settings
from test_port_p3_filters import refused, rings_of

FROZEN = Frozen(__file__)


def _matches(request, got, suffix=""):
    """Whether a native answer equals the preserved body's frozen answer."""
    got, want = FROZEN.expect(request, got, suffix)
    return got == want


@pytest.fixture(autouse=True)
def host():
    before = settings.device, settings.flat_ratio_force_flattening
    settings.device, settings.flat_ratio_force_flattening = "cpu", 0.0
    yield
    settings.device, settings.flat_ratio_force_flattening = before


def design(tmp_path, deep):
    rings = [
        [(0, 0), (0, 1000), (1000, 1000), (1000, 0)],
        [(2000, 0), (2000, 1000), (3000, 1000), (3000, 0)],
        [(3000, 0), (3000, 1000), (4000, 1000), (4000, 0)],
        [(5000, 0), (5000, 2000), (5500, 2000), (5500, 500), (7000, 500), (7000, 0)],
        [(8000, 0), (8237, 900), (9000, 0)],
        [(10000 + round(500*math.cos(k*math.tau/24)),
          1000 + round(500*math.sin(k*math.tau/24))) for k in range(24)],
    ]
    shapes = b"".join(g.boundary(1, 0, r) for r in rings)
    shapes += g.boundary(2, 0, [(-100, -100), (-100, 2100), (11000, 2100), (11000, -100)])
    shapes += g.text(63, 0, 123, 456, "match") + g.text(63, 0, 999, 111, "other")
    if deep:
        cells = g.structure("LEAF", shapes)
        cells += g.structure("INNER", g.sref("LEAF", 0, 0))
        cells += g.structure("MIDDLE", g.sref("INNER", 0, 0))
        refs = b"".join(g.sref("MIDDLE", k*30000, 0, angle=k*90, reflect=bool(k % 2)) for k in range(4))
        refs += g.aref("MIDDLE", 150000, 0, 2, 2, 30000, 30000)
        cells += g.structure("TOP", refs)
    else:
        cells = g.structure("TOP", shapes)
    path = tmp_path / "continuation.gds"
    path.write_bytes(g.library(cells))
    return str(path)


def pairs(layer):
    arr = layer.edge_pair_array
    columns = [np.asarray(getattr(arr, key)).tolist() for key in
               ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2")]
    return sorted(zip(*columns))


def klayout_corner_pairs(path, name, bounds):
    """KLayout 0.30.9's corner edge pairs of the flattened merged layer 1/0, as sorted 8-tuples.

    One angle is the ``[a, a + 1e-4)`` sliver; both bounds are clamped to
    ``[0, 360]`` and an inverted window keeps nothing, as the command reads them.
    """
    import klayout.db as db

    layout = db.Layout()
    layout.read(path)
    region = db.Region()
    for polygon in db.Region(layout.top_cell().begin_shapes_rec(layout.find_layer(1, 0))).each():
        region.insert(polygon)
    region.merged_semantics = True
    lo = bounds[0]
    hi = bounds[1] if len(bounds) == 2 else lo + 1e-4
    lo, hi = min(max(lo, 0.0), 360.0), min(max(hi, 0.0), 360.0)
    found = region.with_angle(lo, max(lo, hi), name == "without_angle")
    return sorted((p.first.x1, p.first.y1, p.first.x2, p.first.y2,
                   p.second.x1, p.second.y1, p.second.x2, p.second.y2) for p in found.each())


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("name", ["with_angle", "without_angle"])
@pytest.mark.parametrize("bounds", [(90,), (0, 87), (87, 181), (181, 360),
                                    (-1000, 1000), (-100, -1), (400, 500), (100, 0)])
def test_corner_forms_equal_old_pairs(request, tmp_path, monkeypatch, deep, raw, name, bounds):
    """Raw corners equal the preserved body's; merged corners equal KLayout 0.30.9's.

    The preserved body read a merged layer with the collinear seam vertex
    where two abutting boxes meet (3000, 1000 here) as a corner edge's end;
    KLayout's merged polygon has no such vertex, so its corner edges run the
    full side, as the native merged walk's do.
    """
    path = design(tmp_path, deep)
    expected = None if raw else klayout_corner_pairs(path, name, bounds)
    native = davinci.Layout(path).read_layer(1, 0)
    native = native.raw() if raw else native
    monkeypatch.setattr(CppLayer, "_cpp_fallback", refused)
    before = cpproute.route_counts()["cpp"].get(name, 0)
    got = pairs(getattr(native, name)(*bounds))
    # raw: the preserved body's pairs, frozen; merged: KLayout 0.30.9's
    assert _matches(request, got) if raw else got == expected
    assert cpproute.route_counts()["cpp"].get(name, 0) == before + 1


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("grid", [(0,), (0, .003), (.003, 0)])
def test_disabled_grid_axes_equal_old_pairs(request, tmp_path, monkeypatch, deep, raw, grid):
    path = design(tmp_path, deep)
    native = davinci.Layout(path).read_layer(1, 0)
    native = native.raw() if raw else native
    monkeypatch.setattr(CppLayer, "_cpp_fallback", refused)
    assert _matches(request, pairs(native.ongrid(*grid)))


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("negate", [False, True])
def test_label_box_columns_equal_old_order(request, tmp_path, monkeypatch, deep, negate):
    path = design(tmp_path, deep)
    command = "texts_not" if negate else "texts"
    native = davinci.Layout(path).read_labels(63, 0)
    monkeypatch.setattr(CppLayer, "_cpp_fallback", refused)
    from davinci._command_bodies import labels
    monkeypatch.setattr(labels, "label_boxes", refused)
    actual = tuple(np.asarray(c).tolist() for c in getattr(native, command)("match", davinci.as_boxes)._host_row_vertices())
    assert _matches(request, actual)


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("command", ["covering", "not_covering", "interacting", "not_interacting"])
@pytest.mark.parametrize("counts", [(1, 1), (2, 2), (6, 6)])
def test_counted_raw_argument_rows_equal_old(request, tmp_path, monkeypatch, deep, command, counts):
    path = design(tmp_path, deep)
    layout = davinci.Layout(path)
    a, b = layout.read_layer(2, 0), layout.read_layer(1, 0).raw()
    monkeypatch.setattr(CppLayer, "_cpp_fallback", refused)
    assert _matches(request, rings_of(getattr(a, command)(b, *counts)))


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("command", ["covering", "not_covering"])
@pytest.mark.parametrize("separate", [False, True])
def test_raw_self_cover_excludes_its_own_placed_row(request, tmp_path, monkeypatch, deep, command, separate):
    path = design(tmp_path, deep)
    base = davinci.Layout(path).read_layer(1, 0)
    native = base.raw()
    monkeypatch.setattr(CppLayer, "_cpp_fallback", refused)
    assert _matches(request, rings_of(getattr(native, command)(base.raw() if separate else native)))


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("name,bounds", [("with_angle", (0, 181)), ("without_angle", (0, 181))])
def test_hole_corner_pairs_preserve_both_edge_sides(request, tmp_path, monkeypatch, deep, raw, name, bounds):
    ring = [(0, 0), (0, 5000), (5000, 5000), (5000, 0), (0, 0),
            (1000, 1000), (4000, 1000), (4000, 4000), (1000, 4000), (1000, 1000), (0, 0)]
    shapes = g.boundary(1, 0, ring)
    refs = g.sref("LEAF", 0, 0) + g.sref("LEAF", 20000, 0, angle=90, reflect=True)
    cells = g.structure("LEAF", shapes) + g.structure("TOP", refs) if deep else g.structure("TOP", shapes)
    path = tmp_path / "hole.gds"
    path.write_bytes(g.library(cells))
    native = davinci.Layout(str(path)).read_layer(1, 0)
    native = native.raw() if raw else native
    monkeypatch.setattr(CppLayer, "_cpp_fallback", refused)
    assert _matches(request, pairs(getattr(native, name)(*bounds)))


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("name", ["with_angle", "without_angle"])
@pytest.mark.parametrize("args", [(None, 90), (None, 45, True), (45, None),
                                  (0, 90, True), (-90, 90, True),
                                  ("ortho", True), ("diagonal", False),
                                  ("diagonal_only", None), (0, 45, None), (False,)])
def test_edge_angle_optional_forms_equal_old(request, tmp_path, monkeypatch, deep, name, args):
    path = design(tmp_path, deep)
    native = davinci.Layout(path).read_layer(1, 0).to_edges()
    monkeypatch.setattr(CppLayer, "_cpp_fallback", refused)
    answer = getattr(native, name)(*args).edge_array
    actual = sorted(zip(*(np.asarray(getattr(answer, key)).tolist() for key in ("x1", "y1", "x2", "y2"))))
    assert _matches(request, actual)


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("command", ["interacting", "not_interacting", "inside", "outside",
                                     "covering", "not_covering", "overlapping", "not_overlapping",
                                     "select_inside", "select_interacting", "select_covering"])
def test_keyword_relations_on_plain_references_stay_native(request, tmp_path, monkeypatch, deep, command):
    path = design(tmp_path, deep)
    layout = davinci.Layout(path)
    native, partner = layout.read_layer(1, 0).raw(), layout.read_layer(2, 0)
    from davinci._command_bodies.selects import RowSelectsMixin
    base = command.removeprefix("select_")
    monkeypatch.setattr(RowSelectsMixin, command if hasattr(RowSelectsMixin, command) else base, refused)
    monkeypatch.setattr(CppLayer, "_cpp_fallback", refused)
    names = {command, base}
    before = sum(cpproute.route_counts()["cpp"].get(n, 0) for n in names)
    result = getattr(native, command)(other=partner)
    assert _matches(request, rings_of(result))
    assert sum(cpproute.route_counts()["cpp"].get(n, 0) for n in names) == before + 1


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("reference", [False, True])
def test_winding_wrapping_avoids_hierarchy_computation(request, tmp_path, monkeypatch, deep, reference):
    ring = [(0, 0), (1000, 1000), (0, 1000), (1000, 0)]
    shapes = g.boundary(1, 0, ring)
    cells = g.structure("LEAF", shapes) + g.structure("TOP", g.aref("LEAF", 0, 0, 2, 2, 20000, 20000)) if deep else g.structure("TOP", shapes)
    path = tmp_path / "winding.gds"
    path.write_bytes(g.library(cells))
    native = davinci.Layout(str(path)).read_layer(1, 0)
    native = native.select([0]) if reference else native
    monkeypatch.setattr(CppLayer, "_cpp_fallback", refused)
    from davinci import _kernel
    _kernel.strange_polygon_stats(True)
    result = native.strange_polygon_check()
    # the preserved body's rows and their variants, frozen
    assert _matches(request, tuple(np.asarray(c).tolist() for c in result._host_row_vertices()), "rows")
    assert _matches(request, np.asarray(result.polygon_array.cell_trans_id).tolist(), "variants")
    assert _kernel.strange_polygon_stats()["flagged"] == 1
    if deep:
        assert result._deep_rows and result._in_cells
        assert result.count() == 4*result.hier_count()


def test_raw_cover_deduplicates_after_excluding_identity(request, tmp_path, monkeypatch):
    box = g.boundary(1, 0, [(0, 0), (0, 1000), (1000, 1000), (1000, 0)])
    path = tmp_path / "duplicate.gds"
    path.write_bytes(g.library(g.structure("TOP", box+box)))
    native = davinci.Layout(str(path)).read_layer(1, 0).raw()
    monkeypatch.setattr(CppLayer, "_cpp_fallback", refused)
    got = rings_of(native.select([0]).raw().covering(native, 1, 1))
    assert len(got) == 1
    assert _matches(request, got)


@pytest.mark.parametrize("deep", [False, True])
def test_raw_subset_cover_tracks_placed_identity(request, tmp_path, monkeypatch, deep):
    outer = g.boundary(1, 0, [(0, 0), (0, 2000), (2000, 2000), (2000, 0)])
    inner = g.boundary(1, 0, [(500, 500), (500, 1500), (1500, 1500), (1500, 500)])
    cells = g.structure("LEAF", outer+inner) + g.structure("TOP", g.aref("LEAF", 0, 0, 2, 2, 20000, 20000)) if deep else g.structure("TOP", outer+inner)
    path = tmp_path / "subset.gds"
    path.write_bytes(g.library(cells))
    native = davinci.Layout(str(path)).read_layer(1, 0)
    picked, argument = native.select([0]).raw(), native.raw()
    monkeypatch.setattr(CppLayer, "_cpp_fallback", refused)
    got = rings_of(picked.covering(argument, 1, 1))
    assert len(got) == (4 if deep else 1)
    # the frozen answer is the body's flat with_area subset covering the layer
    assert _matches(request, got)


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("receiver", ["edge", "edge_pair", "text"])
@pytest.mark.parametrize("command", ["if_all", "if_any", "if_none"])
@pytest.mark.parametrize("conditions", [False, True])
def test_nonpolygon_condition_row_sets_are_native(request, tmp_path, monkeypatch, deep, receiver, command,
                                                  conditions):
    path = design(tmp_path, deep)

    def source():
        layout = davinci.Layout(path)
        if receiver == "text":
            return layout.read_labels(63, 0)
        polygons = layout.read_layer(1, 0)
        return polygons.to_edges() if receiver == "edge" else polygons.ongrid(.003)

    native = source()
    args = (native.select([0, 1]), native.select([1])) if conditions else ()
    from davinci._command_bodies.splitsel import SelectSplitMixin
    monkeypatch.setattr(SelectSplitMixin, "_if_rows", refused)
    monkeypatch.setattr(CppLayer, "_cpp_fallback", refused)
    before = cpproute.route_counts()["cpp"].get(command, 0)
    out = getattr(native, command)(*args)
    assert _matches(request, out.index_ref.tolist())
    assert cpproute.route_counts()["cpp"].get(command, 0) == before + 1


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("command", ["with_holes", "without_holes"])
@pytest.mark.parametrize("bounds", [(.5,), (False,), (.5, 1.5)])
def test_hole_count_parameters_keep_integer_conversion(request, tmp_path, monkeypatch, deep, raw, command, bounds):
    path = design(tmp_path, deep)
    native = davinci.Layout(path).read_layer(1, 0)
    native = native.raw() if raw else native
    monkeypatch.setattr(CppLayer, "_cpp_fallback", refused)
    assert _matches(request, rings_of(getattr(native, command)(*bounds)))


@pytest.mark.parametrize("deep", [False, True])
def test_chained_text_matching_and_count_avoid_row_materialization(request, tmp_path, monkeypatch, deep):
    path = design(tmp_path, deep)
    native = davinci.Layout(path).read_labels(63, 0)
    monkeypatch.setattr(CppLayer, "_cpp_fallback", refused)
    picked = native.texts("match").texts("m*")
    boxes = picked.texts_not("other", davinci.as_boxes)
    rows = tuple(np.asarray(c).tolist() for c in boxes._host_row_vertices())
    # the frozen answer is the body's texts("match", as_boxes) on the source
    assert _matches(request, rows)
    assert picked.count() == len(rows[2])
    assert picked.hier_count() == 1


@pytest.mark.parametrize("deep", [False, True])
def test_implicit_edge_counts_only_read_native_metadata(request, tmp_path, monkeypatch, deep):
    path = design(tmp_path, deep)
    native = davinci.Layout(path).read_layer(1, 0).select_edges([0, 1, 5])
    monkeypatch.setattr(CppLayer, "_cpp_fallback", refused)
    assert _matches(request, native.count())
    assert native.if_all(native.select([0, 2])).count() == (16 if deep else 2)
