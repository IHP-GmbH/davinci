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
"""Differential checks for scoped polygon owners and the lazy child-by-parent CSR."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

import _gdsgen as gds
from davinci import Layout, settings

pytestmark = pytest.mark.host

RECT = [(0, 0), (0, 30), (30, 30), (30, 0)]
HOLE = RECT + [(0, 0), (10, 10), (20, 10), (20, 20), (10, 20), (10, 10)]
TRI = [(1, 1), (4, 7), (8, 1)]
HI, LO = int(np.iinfo(np.int32).max), int(np.iinfo(np.int32).min)
NAMES = ["outside", "leaf", "empty", "root"]


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def _file(tmp_path, rows, places, names=NAMES):
    bodies = [bytearray(b"".join(gds.boundary(5, 1, ring) for ring in group)) for group in rows]
    for p, c, angle, dx in places:
        bodies[p].extend(gds.sref(names[c], dx, 0, angle=angle))
    path = tmp_path / "scoped.gds"
    path.write_bytes(gds.library(b"".join(gds.structure(name, body) for name, body in zip(names, bodies))))
    return path


def _reach(names, places, top):
    live = {names.index(top)}
    while True:
        extended = live | {c for p, c, _, _ in places if p in live}
        if extended == live:
            return live
        live = extended


def _column(actual, expected):
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype


def _scope_reference(rows, decoded, reach, dtype):
    source = [(cell, ring) for cell, group in enumerate(rows) if cell in decoded for ring in group]
    selected = [(cell, ring) for cell, ring in source if cell in reach]
    sizes = [len(ring) for _, ring in selected]
    xy = np.array([v for _, ring in selected for v in ring], dtype=dtype).reshape(-1, 2)
    return dict(x=xy[:, 0], y=xy[:, 1],
                sizes=np.array(sizes, np.int64 if len(source) != len(selected) else np.uint32),
                cells=np.array([c for c, _ in selected], np.uint32),
                offsets=np.cumsum([0] + sizes, dtype=np.int64),
                ortho=np.array([all(x == xx or y == yy for (x, y), (xx, yy) in zip(r, r[1:] + r[:1]))
                                for _, r in selected], bool),
                ring=np.array([len(set(r)) != len(r) for _, r in selected], bool),
                original=len(source) == len(selected))


@pytest.mark.parametrize("override", [False, True])
@pytest.mark.parametrize("top", NAMES)
@pytest.mark.parametrize("wide", [False, True])
def test_scoped_read_columns_and_ownership(tmp_path, top, override, wide):
    rect = [(HI - 30 + x, LO + y) for x, y in RECT] if wide else RECT
    rows = [[TRI], [HOLE, HOLE], [], [rect]]
    places = [(3, 1, 0, 0), (3, 2, 0, 0)]
    layout = Layout(_file(tmp_path, rows, places), top_cell=top)
    live = _reach(NAMES, places, top)
    decoded = set(range(len(rows))) if override else live
    dtype = np.int64 if wide and 3 in decoded else np.int32
    if override:
        layout.core.set_read_scope(None)
    assert layout.coord_width == "int32"
    got = layout.read_layer(5, 1)
    expected = _scope_reference(rows, decoded, live, dtype)
    for field in ("x", "y", "sizes"):
        _column(getattr(got, field), expected[field])
    _column(got.row_vertices()[3], expected["offsets"])
    variants = got.polygon_array.cell_trans_id
    assert variants.dtype == np.uint32
    _column(layout.cell_trans_columns()["cell"][variants], expected["cells"])
    _column(got.polygon_array.vertex_count, expected["sizes"].astype(np.uint32))
    _column(got.polygon_array.ortho, expected["ortho"])
    _column(got.polygon_array.ring, expected["ring"])
    assert got.lay_type == "polygon" and not got.is_ref
    record = layout.store.base(got.lay_id)
    assert record.is_original is expected["original"] and record.deep_rows is not expected["original"]
    assert got.valid and layout.core._forget(5, 1, "polygon") and not got.valid


def test_missing_layer_and_double_error(tmp_path):
    layout = Layout(_file(tmp_path, [[], [RECT], [], []], [(3, 1, 0, 0)]), top_cell="root")
    empty = layout.read_layer(78)
    _column(empty.sizes, np.array([], np.uint32))
    layout.global_transform(dx="invalid transform")
    with pytest.raises(RuntimeError) as refusal:
        layout.read_layer(78)
    assert type(refusal.value) is RuntimeError
    assert str(refusal.value) == ("layer 78/0 has already been read (0 polygons). Reading it again would hand "
                                  "out a second handle onto the same arrays, and forgetting through either "
                                  "would invalidate both. The layer the first read returned is still valid "
                                  "(forget() does not release a read): reuse it.")


def test_forget_during_scoped_result_number_conversion(tmp_path):
    path = _file(tmp_path, [[TRI], [RECT], [], []], [(3, 1, 0, 0)])
    layout = Layout(path, top_cell="root")
    layout.core.set_read_scope(None)

    class Number:
        calls = 0

        def __int__(self):
            self.calls += 1
            if self.calls == 2:
                assert layout.core._forget(5, 1, "polygon")
            return 5

    number = Number()
    with pytest.raises(RuntimeError) as forgotten:
        layout.read_layer(number, 1)
    assert number.calls == 2
    assert str(forgotten.value) == ("layer 5/1 has been forgotten -- its arrays viewed engine memory that is "
                                    "now released. Read it again to get a live layer.")


def _graph_reference(n, places):
    # A translation gives a new placement with the same linear variant pair.
    graph = np.zeros((n, n), np.int64)
    edges = set((c, p, angle) for p, c, angle, _ in places)
    for c, p, _ in edges:
        graph[c, p] += 1
    return graph


@pytest.mark.parametrize("names,places", [
    (["one"], []),
    (["top", "leaf"], [(0, 1, angle, 0) for angle in range(256)]),
    (["vacant", "root", "leaf", "middle"], [(1, 2, 0, 1), (1, 2, 0, 7), (1, 2, 90, 7),
                                            (1, 3, 0, 0), (3, 2, 0, 0)]),
])
def test_lazy_graph_file_order_duplicates_and_lifetime(tmp_path, names, places):
    path = _file(tmp_path, [[TRI]] * len(names), places, names)
    layout = Layout(path, top_cell=names[0])
    expected = _graph_reference(len(names), places)
    layout.read_layer(5, 1)
    graph = layout.cell_graph
    assert layout.cell_graph is graph and graph.dtype == expected.dtype and graph.shape == expected.shape
    del layout
    row, col = np.nonzero(expected)
    _column(graph.indptr, np.cumsum(np.r_[0, np.count_nonzero(expected, axis=1)], dtype=np.int64))
    _column(graph.indices, col.astype(np.int64))
    _column(graph.data, expected[row, col])
    _column(graph.toarray(), expected)


def test_concurrent_first_graph_export(tmp_path):
    names = [f"C{i}" for i in range(200)]
    places = [(0, i, 0, 0) for i in range(1, len(names))]
    layout = Layout(_file(tmp_path, [[]] * len(names), places, names))
    start = Barrier(4)

    def get_graph():
        start.wait()
        return layout.cell_graph

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = [pool.submit(get_graph) for _ in range(4)]
        assert all(job.result() is layout.cell_graph for job in results)
    _column(layout.cell_graph.toarray(), _graph_reference(len(names), places))
