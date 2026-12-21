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
"""The placed boxes, the file walk and the transformed read against the reference bodies (67173255).

Every PY023 body is interface around compiled reductions (ported earlier, CY62 and its family):
``cell_extent`` seeds the cells' own boxes and sweeps them up the placements (one native call on
the core layout); ``deep_boxes`` sweeps a layer's local boxes; ``bounds`` reduces one point
stream; ``native_bbox`` bounds a read, flat or deep; ``transform_read`` maps a flattened read;
``Layer._local_bboxes`` / ``local_bbox_array`` / ``_deep_bboxes`` / ``deep_bbox_array`` bind them;
``Layout.placed_points`` multiplies probe counts natively. ``_maps_boxes_exactly`` is gone (its
one caller, the extent, no longer maps a box: PY024). Each body is compared with its 67173255
body, copied verbatim: the walk on every quarter-turn fixture, sub-tops and off-quarter ones, the
deep boxes and read boxes of polygon, edge and reference layers, flat and deep, point streams at
both widths and their limits, reads under global transforms, and the placed point counts.
"""
import numpy as np
import pytest

from davinci import _kernel, _port_p8_cmds as p8
from davinci.layout import Layout

pytestmark = pytest.mark.usefixtures("layouts")

NAMES = ("hier", "flat", "placed_extent", "chip_extent", "sibs", "sibsdeep", "skiplev", "edgemix",
         "mirrorall", "twins", "lifted", "deepnets", "clip", "promo", "promo2", "empty_cell", "oasis",
         "nest", "skew", "frac_mag", "label_only_cell", "labelled_skew")  # multi-top files: below


def base_cell_extent(layout):
    """``cell_extent`` at 67173255, verbatim."""
    from davinci.placement import layout_tree

    if layout._gtrans is not None or len(layout._top_ids) != 1:
        return False
    core = layout.core
    seed = _kernel.facade_cell_box_seed(
        core.cell_geometry_boxes(), core.cell_trans_columns())
    if not seed:
        return False
    boxes, has, ident, cell, matrix = list(seed[:4]), seed[4], seed[5], seed[6], list(seed[7:])
    layout_tree(core).variant_boxes(boxes, has, matrix, ident, cell)
    top = int(ident[int(layout._top_ids[0])])
    return tuple(int(column[top]) for column in boxes) if has[top] else None  # loop-ok: four corners


def base_deep_boxes(layer, local):
    """``deep_boxes`` at 67173255, verbatim."""
    from davinci._core import linear_entries
    from davinci.arrays import BBoxArray
    from davinci.placement import layout_tree

    ct = layer._layout.cell_trans_columns()
    ortho, quarter, mirror, non, ident = _kernel.facade_matrix_info(
        ct["angle"], ct["mag"], ct["mirror"], ct["cell"],
        layer._layout.cell_count)
    work = "float64" if non.size else "int64"
    matrix = _kernel.facade_dense_entries(
        linear_entries(ct["angle"], ct["mag"], ct["mirror"]),
        quarter, mirror, ortho)
    boxes = [_kernel.facade_column(c, work) for c in  # loop-ok: box columns
             (local.x_ll, local.y_ll, local.x_ur, local.y_ur)]
    has = _kernel.facade_column(local.has, "uint8")
    layout_tree(layer._layout).variant_boxes(
        boxes, has, matrix, ident, _kernel.facade_column(ct["cell"], "int64"))
    cols = tuple(_kernel.facade_round(c, layer.coord_dtype, k >= 2, has=has)
                 for k, c in enumerate(boxes))  # loop-ok: box columns
    return BBoxArray(*cols, _kernel.facade_column(has, "bool"))


def base_bounds(x, y):
    """``bounds`` at 67173255, verbatim."""
    if not len(x):
        return None
    sizes = _kernel.facade_sequence(1, value=len(x))
    owner = _kernel.facade_sequence(1, "uint32")
    boxes = _kernel.facade_local_boxes(x, y, sizes, owner, 1)
    return tuple(int(c[0]) for c in boxes[:4])  # loop-ok: box corners


def base_native_bbox(layer):
    """``native_bbox`` at 67173255, verbatim."""
    from davinci.placement import layout_tree
    from davinci.results import Box

    layer._check()
    kind = layer._lay_type.removesuffix("_ref")
    if kind == "polygon":
        x, y, sizes, offsets = layer._host_row_vertices()
    elif kind == "edge":
        array = layer.edge_array
        x = _kernel.facade_points(array.x1, array.x2).reshape(-1)
        y = _kernel.facade_points(array.y1, array.y2).reshape(-1)
        sizes = _kernel.facade_sequence(array.size, value=2)
        offsets = _kernel.facade_offsets(sizes)
    else:
        raise TypeError("bbox reduces a polygon or edge layer")
    if p8.is_flat_rows(layer):
        coords = base_bounds(x, y)
    else:
        coords = layout_tree(layer._layout).scalar_reduce(
            x, y, offsets[:-1], sizes, p8.row_variants(layer), "bbox")
    width = 64 if layer.coord_dtype.name == "int64" else 32
    return Box(coords, layer._dbu(), width,
               source=(layer._layout, layer.layer, layer.datatype))


def base_placed_points(self):
    """``Layout.placed_points`` at 67173255, verbatim."""
    from davinci.placement import layout_tree

    counts = self.core.probe_counts()
    facts = layout_tree(self.core).multiplicity_columns()
    if facts["overflow"]:
        raise OverflowError("placement multiplicity exceeds the tree limit")
    return _kernel.facade_placed_points(
        counts["cell_offsets"], counts["points"], facts["multiplicity"])


def boxes_of(array):
    """A BBoxArray as comparable columns."""
    return [(str(np.asarray(c).dtype), np.asarray(c).tolist())
            for c in (array.x_ll, array.y_ll, array.x_ur, array.y_ur, array.has)]  # loop-ok: five columns


def fixture(layouts, name):
    if name not in layouts:
        pytest.fail(f"fixture {name} unavailable")
    return layouts[name]


@pytest.mark.parametrize("name", NAMES)
def test_the_file_walk_and_points_match_the_reference(layouts, name):
    layout = Layout(fixture(layouts, name))
    assert p8.cell_extent(layout) == base_cell_extent(layout)
    assert layout.placed_points() == base_placed_points(layout)
    layout.global_transform(rotation=90)
    assert p8.cell_extent(layout) is False and base_cell_extent(layout) is False


@pytest.mark.parametrize("name, top", [("two_top_same", "ALPHA"), ("two_top_same", "BETA"),
                                       ("labelled_extent", "TOP"), ("labelled_extent", "OTHER"),
                                       ("skew_sub_tops", "PIN"), ("skew_sub_tops", "BLK")])
def test_the_walk_of_a_chosen_top_matches_the_reference(layouts, name, top):
    layout = Layout(fixture(layouts, name), top_cell=top)
    assert p8.cell_extent(layout) == base_cell_extent(layout)
    assert layout.placed_points() == base_placed_points(layout)


@pytest.mark.parametrize("name", ["hier", "placed_extent", "mirrorall", "skew", "frac_mag", "nest", "twins"])
def test_the_boxes_of_reads_match_the_reference(layouts, name):
    layout = Layout(fixture(layouts, name))
    for lay, dt in layout.core.layers:  # loop-ok: layers
        layer = layout.read_layer(int(lay), int(dt))
        local = layer.local_bbox_array
        assert boxes_of(p8.deep_boxes(layer, local)) == boxes_of(base_deep_boxes(layer, local)), (lay, dt)
        assert boxes_of(layer.deep_bbox_array) == boxes_of(base_deep_boxes(layer, local)), (lay, dt)
        for form in (layer, layer.to_edges(), layer.select(list(range(min(2, layer.size)))),
                     layer.flatten()):  # loop-ok: forms
            got, want = p8.native_bbox(form), base_native_bbox(form)
            assert (got.coords_dbu, got.empty) == (want.coords_dbu, want.empty), (lay, dt, form.lay_type)
            if form.lay_type == "polygon" and p8.is_flat_rows(form):
                x, y, _sizes, _offsets = form._host_row_vertices()
                assert p8.bounds(x, y) == base_bounds(x, y) == got.coords_dbu
    pairs = layer.space(0.001)  # an edge-pair layer: refused by both bodies
    for body in (p8.native_bbox, base_native_bbox):  # loop-ok: the pair
        with pytest.raises(TypeError, match="bbox reduces a polygon or edge layer"):
            body(pairs)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_point_bounds_match_the_reference(dtype):
    info = np.iinfo(np.int32)
    rng = np.random.default_rng(23)
    for x, y in ((np.zeros(0, dtype), np.zeros(0, dtype)),
                 (np.array([5], dtype), np.array([-7], dtype)),
                 (np.array([info.min, info.max, 0], dtype), np.array([info.max, info.min, 3], dtype)),
                 (rng.integers(-10 ** 6, 10 ** 6, 1000).astype(dtype),
                  rng.integers(-10 ** 6, 10 ** 6, 1000).astype(dtype))):  # loop-ok: cases
        assert p8.bounds(x, y) == base_bounds(x, y)


@pytest.mark.parametrize("spec", [{"dx": 10.0}, {"rotation": 90}, {"rotation": 30}, {"mirror": True, "dy": -2.5},
                                  {"rotation": 30, "magnification": 1.5}])
def test_a_transformed_read_matches_the_reference(layouts, spec):
    layout = Layout(fixture(layouts, "labelled_extent"), top_cell="TOP")
    plain = layout.read_layer(1, 0)
    got = p8.transform_read(plain, spec)
    x, y, sizes, _ = p8.flatten_layer(plain)._host_row_vertices()
    want_x, want_y = _kernel.facade_transform(
        x, y, float(spec.get("rotation", 0)), float(spec.get("magnification", 1)),
        bool(spec.get("mirror", False)), p8.signed_distance(spec.get("dx", 0), plain._dbu()),
        p8.signed_distance(spec.get("dy", 0), plain._dbu()))
    if spec.get("mirror", False):
        want_x, want_y = _kernel.facade_reverse_rings(want_x, want_y, sizes)
    gx, gy, gs, _ = got._host_row_vertices()
    assert np.asarray(gx).tolist() == np.asarray(want_x).tolist()
    assert np.asarray(gy).tolist() == np.asarray(want_y).tolist()
    assert np.asarray(gs).tolist() == np.asarray(sizes).tolist()


def test_the_box_test_of_a_transform_is_gone():
    import davinci.layout as module

    assert not hasattr(module, "_maps_boxes_exactly")
