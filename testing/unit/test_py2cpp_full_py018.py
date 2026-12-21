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
"""Layout opens and read decisions against file-order cell and ring models."""

from collections import deque
from copy import copy, deepcopy
import pickle

import numpy as np
import pytest

import _gdsgen as gds
import _oasisgen as oasis
from davinci import Cells, Layout, settings
from davinci.layout import _hier_depth, design_is_flat

pytestmark = pytest.mark.host

RECT = [(1, 2), (1, 16), (9, 16), (9, 2)]
LABEL_ERROR = ("read_labels under a global_transform is not implemented: transformed has no text receiver yet, "
               "and labels that ignored the transform beside polygons that honoured it would misregister every text")


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def _gds(tmp_path, names, edges=(), bodies=None):
    bodies = [bytearray(body) for body in (bodies or [b""] * len(names))]
    for parent, child in edges:
        bodies[parent].extend(gds.sref(names[child], 2, 0))
    path = tmp_path / "design.gds"
    path.write_bytes(gds.library(b"".join(gds.structure(n, b) for n, b in zip(names, bodies))))
    return path


def _peel(names, edges):
    children = [[] for _ in names]
    incoming = [0] * len(names)
    for p, c in set(edges):
        children[p].append(c)
        incoming[c] += 1
    tops = [i for i, degree in enumerate(incoming) if not degree]
    queue = deque(tops)
    while queue:
        for c in children[queue.popleft()]:
            incoming[c] -= 1
            if not incoming[c]:
                queue.append(c)
    return children, tops, [i for i, degree in enumerate(incoming) if degree]


def _depth(children, selected):
    depths = np.full(len(children), -1, dtype=np.int64)
    queue = deque(selected)
    depths[selected] = 0
    while queue:
        p = queue.popleft()
        for c in children[p]:
            if depths[c] < 0:
                depths[c] = depths[p] + 1
                queue.append(c)
    return depths.clip(0, 255).astype(np.uint8)


def _open_reference(path, names, edges, wanted):
    children, tops, stuck = _peel(names, edges)
    if not tops:
        raise RuntimeError("layout probe: no top-level structure found")
    if stuck:
        raise RuntimeError(f"{path}: cyclic cell hierarchy -- cell {names[stuck[0]]!r} is placed inside its own "
                           f"subtree ({len(stuck)} cell(s) on or below a cycle); a cyclic layout has no "
                           "flattening and is refused")
    if wanted is not None:
        wanted = str(wanted)
        ids = [i for i, name in enumerate(names) if name == wanted]
        if not ids:
            raise ValueError(f"{path}: top_cell {wanted!r} is not a cell of this layout")
    else:
        ids = tops
        if len(ids) > 1:
            shown = ", ".join(names[i] for i in ids[:8]) + (", ..." if len(ids) > 8 else "")
            raise RuntimeError(f"{path}: {len(ids)} top cells ({shown}) -- a multi-top layout needs an explicit "
                               'choice, because the top decides every downstream answer. Reopen with '
                               'Layout(path, top_cell="NAME").')
        wanted = names[ids[0]]
    return ids, wanted, len(names) == 1 and not edges, _depth(children, ids)


@pytest.mark.parametrize("names,edges,requested", [
    ([], [], "absent"), (["only"], [], None),
    (["A", "B"], [(0, 1), (1, 0)], "absent"),
    (["free", "B", "C", "below"], [(1, 2), (2, 1), (1, 3)], "absent"),
    ([f"top{i}" for i in range(10)], [], None),
    (["A", "B"], [], "isn't there"),
    (["A", "B", "C", "D"], [(0, 1), (1, 2), (0, 2), (0, 2)], "A"),
    ([f"C{i}" for i in range(260)], [(i, i + 1) for i in range(259)], None),
])
def test_file_order_top_refusals_and_depth(tmp_path, names, edges, requested):
    path = _gds(tmp_path, names, edges)
    try:
        ids, top, flat, depths = _open_reference(path, names, edges, requested)
    except (RuntimeError, ValueError) as expected:
        with pytest.raises(type(expected)) as actual:
            Layout(path, top_cell=requested)
        assert type(actual.value) is type(expected) and str(actual.value) == str(expected)
        return
    layout = Layout(path, top_cell=requested)
    assert layout._top_ids == layout.core.chosen_top_cells == ids and layout.top_cell == top
    assert design_is_flat(layout.core) is design_is_flat(layout) is layout.is_flat is flat
    assert layout.hier_depth.dtype == depths.dtype
    np.testing.assert_array_equal(layout.hier_depth, depths)
    endpoints = np.array(edges, dtype=np.int64).reshape(-1, 2)
    np.testing.assert_array_equal(_hier_depth(endpoints[:, 1], endpoints[:, 0], len(names), ids), depths)


def test_depth_export_empty_and_first_invalid_endpoint():
    child, parent = np.array([], np.int32), np.array([], np.int64)
    got = _hier_depth(child, parent, 0, [])
    expected = _depth([], [])
    assert got.dtype == expected.dtype
    np.testing.assert_array_equal(got, expected)
    with pytest.raises(IndexError) as invalid:
        _hier_depth(np.array([2], np.int32), np.array([0], np.int64), 1, [3])
    assert type(invalid.value) is IndexError and str(invalid.value) == "cell outside graph"


def test_flat_adapter_short_circuit(tmp_path):
    class Adapter:
        cell_count = 2

        def variant_edges(self):
            return {}

    adapter = Adapter()
    assert design_is_flat(adapter) is False
    adapter.cell_count = 1
    with pytest.raises(KeyError) as missing:
        design_is_flat(adapter)
    assert missing.value.args == ("ref_cell_trans_id",)
    layout = Layout(_gds(tmp_path, ["TOP"]))
    layout.cell_count = 2
    assert design_is_flat(layout) is False


def test_duplicate_oasis_names_select_every_id(tmp_path):
    names = ["OTHER", "BOTH", "BOTH"]
    path = tmp_path / "names.oas"
    table = b"".join(oasis.cellname(name, i) for i, name in enumerate(names))
    records = [oasis.cell(ref=i) for i in range(len(names))]
    # The probe sees distinct reference numbers. The full index resolves the
    # compressed names, including both definitions of BOTH, after the probe.
    path.write_bytes(oasis.assemble(oasis.cblock(table) + b"".join(records)))
    ids, _, _, depths = _open_reference(path, names, [], "BOTH")
    layout = Layout(path, top_cell="BOTH")
    assert layout.cells.names == names and layout._top_ids == layout.core.chosen_top_cells == ids
    assert layout._top_ids is not layout.core.chosen_top_cells
    np.testing.assert_array_equal(layout.hier_depth, depths)
    path = tmp_path / "duplicate.oas"
    path.write_bytes(oasis.assemble(table + b"".join(records)))
    first = len(oasis.MAGIC + oasis.start() + table + records[0])
    second = first + len(records[1])
    with pytest.raises(RuntimeError) as duplicate:
        Layout(path, top_cell="unknown")
    assert str(duplicate.value) == (f"OASIS probe: {path} defines cell 'BOTH' twice (CELL records at byte "
                                    f"offsets {first} and {second}): a layout names each cell once")


def test_invalid_name_precedes_top_coercion(tmp_path):
    path = _gds(tmp_path, ["OK", "ZZ"])
    path.write_bytes(path.read_bytes().replace(b"ZZ", b"x\xff"))
    with pytest.raises(UnicodeDecodeError) as expected:
        b"x\xff".decode("utf-8")

    class Unprintable:
        def __str__(self):
            raise AssertionError("unexpected top conversion")

    with pytest.raises(UnicodeDecodeError) as actual:
        Layout(path, top_cell=Unprintable())
    assert actual.value.args == expected.value.args and str(actual.value) == str(expected.value)


def test_cells_exports_and_content_counts(tmp_path):
    rings = [[], [RECT, RECT]]
    names = ["empty", "drawn"]
    bodies = [b"".join(gds.boundary(4, 1, r) for r in rows) for rows in rings]
    path = _gds(tmp_path, names, [(0, 1)], bodies)
    layout = Layout(path)
    cells = layout.cells
    local = np.array([len(rr) for rr in rings], dtype=np.uint64)
    vertices = np.array([sum(len(r) + 1 for r in rr) for rr in rings], dtype=np.uint64)
    assert len(cells) == cells.size == len(names)
    first = cells.name(-1)
    assert cells.names == names and cells.names[-1] is cells.name(1) is first
    for actual, expected in [(cells.local_polygons, local), (cells.local_vertices, vertices)]:
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == expected.dtype
    assert cells.with_geometry(4, 1) == 0
    got = layout.read_layer(4, 1)
    assert cells.with_geometry(4, 1) == sum(bool(rows) for rows in rings)
    layout.core._forget(4, 1, "polygon")
    assert not got.valid and cells.with_geometry(4, 1) == 0
    direct = Cells(None, names, local, vertices)
    assert direct.names is names and direct.local_polygons is local and direct.local_vertices is vertices
    shallow = copy(direct)
    assert shallow.names is names and shallow.local_polygons is local and shallow.local_vertices is vertices
    for detached in (deepcopy(direct), pickle.loads(pickle.dumps(direct))):
        assert detached.names == names and detached.names is not names
        np.testing.assert_array_equal(detached.local_polygons, local)
        assert not np.shares_memory(detached.local_vertices, vertices)
    cells.names.clear()
    assert len(cells) == 0 and layout.cells.names == names


def test_transform_and_label_error_order(tmp_path):
    body = gds.boundary(4, 1, RECT) + 2 * gds.text(4, 1, -7, 3, "same")
    layout = Layout(_gds(tmp_path, ["TOP"], bodies=[body]))
    layout.global_transform(rotation=90, dy=0.003)
    with pytest.raises(NotImplementedError) as refusal:
        layout.read_labels("bad layer", "bad type")
    assert type(refusal.value) is NotImplementedError and str(refusal.value) == LABEL_ERROR
    assert layout.read_layer(6).size == 0
    transformed = layout.read_layer("4", "1")
    points = [(-y, x + 3) for x, y in RECT]
    np.testing.assert_array_equal(transformed.x, np.array(points, dtype=np.int32)[:, 0])
    np.testing.assert_array_equal(transformed.y, np.array(points, dtype=np.int32)[:, 1])
    assert transformed.x.dtype == np.int32
    with pytest.raises(RuntimeError) as duplicate:
        layout.read_layer(4, 1)
    assert str(duplicate.value) == ("layer 4/1 has already been read (1 polygons). Reading it again would hand out "
                                    "a second handle onto the same arrays, and forgetting through either would "
                                    "invalidate both. The layer the first read returned is still valid "
                                    "(forget() does not release a read): reuse it.")
    layout.global_transform()
    labels = layout.read_labels(4, 1).text_array
    assert labels.text == ["same"] * 2 and layout.cells.with_labels(4, 1) == 1
    np.testing.assert_array_equal(labels.x, np.full(2, -7, np.int32))
    assert layout.read_labels(7).size == 0
    again = layout.read_labels(4, 1).text_array
    assert again is not labels and np.shares_memory(labels.x, again.x)
    for method in (layout.read_layer, layout.read_labels):
        with pytest.raises(ValueError) as conversion:
            method("bad layer", "bad type")
        assert str(conversion.value) == "invalid literal for int() with base 10: 'bad layer'"


def test_label_read_keeps_all_cells_under_a_subtop(tmp_path):
    labels = [(-2, 3, "outside"), (5, 9, "inside")]
    bodies = [gds.text(2, 3, x, y, word) for x, y, word in labels]
    layout = Layout(_gds(tmp_path, ["A", "B"], bodies=bodies), top_cell="B")
    text = layout.read_labels(2, 3).text_array
    expected = np.array([(x, y) for x, y, _ in labels], dtype=np.int32)
    assert text.text == [word for _, _, word in labels] and text.x.dtype == text.y.dtype == expected.dtype
    np.testing.assert_array_equal(text.x, expected[:, 0])
    np.testing.assert_array_equal(text.y, expected[:, 1])


def test_open_matrix_at_open_width(tmp_path):
    path = _gds(tmp_path, ["leaf", "ROOT"], bodies=[gds.boundary(1, 0, RECT),
                gds.sref("leaf", 0, 0, mag=2, angle=45, reflect=True)])
    layout = Layout(path)
    columns = layout.core.cell_trans_columns()
    angle, mag, mirror = (columns[k] for k in ("angle", "mag", "mirror"))
    ortho = (angle % 90 == 0) & (mag == 1)
    ids = np.flatnonzero(~ortho)
    rad = np.deg2rad(angle[ids])
    sign = np.where(mirror[ids], -1, 1)
    cos, sin = mag[ids] * np.cos(rad), mag[ids] * np.sin(rad)
    expected = dict(a=cos, b=-sin * sign, c=sin, d=cos * sign, nvid=ids,
                    ortho=ortho, q=(angle // 90 % 4).astype(np.uint8), m=mirror)
    layout.read_layer(1)
    assert layout.variant_matrix is layout.variant_matrix and list(layout.variant_matrix) == list(expected)
    for key, values in expected.items():
        actual = layout.variant_matrix[key]
        assert actual.dtype == values.dtype and actual.flags.writeable
        np.testing.assert_allclose(actual, values, rtol=2e-15, atol=0)
