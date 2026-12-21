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
"""Differential CPU coverage for label matching, row groups and frame exports."""

from fnmatch import fnmatchcase
from itertools import combinations

import numpy as np
import pytest

from davinci import _kernel as core
from davinci.settings import settings
from test_py2cpp_full_cy50 import array_equal, refusal
from test_py2cpp_full_cy51 import rectangles, roots

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def name_model(n, pairs, implicit, explicit, cell):
    by_name = {}
    for words, labels in pairs:
        for word, label in zip(words, labels):
            by_name.setdefault(str(word), []).append(label)
    joins = []
    for cells, pattern in implicit:
        if cells is None or fnmatchcase(cell, cells):
            joins.extend(rows for word, rows in by_name.items() if fnmatchcase(word, pattern))
    for cells, names in explicit:
        if cells is None or fnmatchcase(cell, cells):
            joins.append([i for name in names for i in by_name.get(name, ())])
    return roots(n, joins)


@pytest.mark.parametrize("count", [0, 1, 6])
def test_text_selection_markers_and_joins(count):
    words = ["α", "B", "α", "", "C\0", "B"][:count]
    labels = np.arange(count, dtype=np.uint32)[::-1]
    source = list(range(count))[::-1] + ([0] if count else [])
    placed = core.port_p5_take_texts(words, source, own=True)
    expected = [str(words[i]) for i in source]
    assert list(placed) == expected and core.port_p5_take_texts(words, source) == expected
    ir, er = [("T*", "?"), ("other", "*")], [(None, ["B", "C\0", "unmatched"])]
    ids = np.array([labels[i] for i in source], np.int64)
    got = core.port_p5_name_remap(count, [(placed, ids)], ir, er, "TOP", threads=1)
    array_equal(got, name_model(count, [(expected, ids)], ir, er, "TOP"))
    x = (np.iinfo(np.int32).max - labels.astype(np.int64)).astype(np.int32)
    y = -x.astype(np.int64) - 1
    xx, yy, sizes = core.port_p5_text_markers(x, y, _retain=True)
    array_equal(xx.export(), (x.astype(np.int64)[:, None] + [-1, -1, 1, 1]).ravel())
    array_equal(yy.export(), (y[:, None] + [-1, 1, 1, -1]).ravel())
    array_equal(sizes.export(), np.full(count, 4, np.int64))


@pytest.mark.parametrize("n", [0, 1, 6])
def test_concatenate_select_reduce_and_stack(n):
    vals = np.array([0, 1, 17, -2**31, 17, 2**31-1], np.int32)[:n]
    extra = vals[::-2].astype(">i8")
    flat = np.concatenate((vals.astype(np.int64), extra))
    columns = [core.PortP5Column(vals), None, extra, []]
    for boolean in (True, False):
        got = core.port_p5_concat(columns, boolean, _retain=True)
        array_equal(got.export(), flat.astype(bool if boolean else np.int64))
    array_equal(core.port_p5_keep_rows(flat), np.flatnonzero(flat == 0).astype(np.int64))
    assert core.port_p5_all_equal(vals, 0) == bool(np.all(vals == 0))
    assert core.port_p5_unique_count(flat) == len(set(flat))
    remap = np.arange(n, dtype=np.int16) % 2
    totals = np.zeros(3, np.int64)
    np.add.at(totals, remap, vals)
    array_equal(core.port_p5_carry_totals(vals, remap, 3), totals)
    counts = np.array([n, 0, n])
    left = np.arange(0, n, 2, dtype=np.int32)
    right = left[::-1]
    labels, groups = core.port_p5_stack_labels(counts, [(0, 2, left, right)], threads=1)
    components = roots(2*n, zip(left, right+n))
    _, dense = np.unique(components, return_inverse=True)
    assert groups == len(set(components))
    for col, expected in zip(labels, np.split(dense, [n, n])):
        array_equal(col, expected.astype(np.int64))


def hierarchy():
    keys = ("s_parent s_child s_code s_x s_y a_parent a_child a_code "
            "a_x a_y a_cols a_rows a_cx a_cy a_rx a_ry")
    return dict(dict.fromkeys(keys.split(), []), cell_count=1, tops=[0])


def check_local_map(result, boxes, dtype):
    pairs, lattice, frames = result
    touches = [(i, j) for i, j in combinations(range(len(boxes)), 2)
               if all(max(boxes[i][axis], boxes[j][axis]) <= min(boxes[i][axis+2], boxes[j][axis+2])
                      for axis in (0, 1))]
    for col, expected in zip(pairs, ([p for p, _ in touches], [q for _, q in touches])):
        array_equal(col, np.asarray(expected, np.int64))
    for col in lattice:
        array_equal(col, np.empty(0, np.int64))
    n = len(touches)
    for key, val in dict(ptr=np.arange(n+1, dtype=np.int64), angle=np.zeros(n), mag=np.ones(n),
                         mirror=np.zeros(n, bool), dx=np.zeros(n, dtype), dy=np.zeros(n, dtype)).items():
        array_equal(frames[key], val)


@pytest.mark.parametrize("n", [0, 1, 3])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_local_interaction_map_and_merge(n, dtype):
    boxes = [(0, 0, 4, 4), (2, 1, 6, 5), (8, 0, 9, 1)][:n]
    x, y, sizes = rectangles(boxes, dtype)
    ids = np.arange(n, dtype=np.int64)
    cells = np.zeros(n, np.int64)
    rows = dict(x=x, y=y, sizes=sizes, cell=cells)
    public = core.port_p5_interaction_map(hierarchy(), rows, 0, threads=1)
    assert public[2]["angle"].flags.owndata
    check_local_map(public, boxes, dtype)
    check_local_map(core.port_p5_interaction_map(hierarchy(), rows, 0, threads=1, _native_frames=True), boxes, dtype)
    group = ids[::-1]
    output = core.port_p5_merge_groups(x, y, sizes, ids, group, cells, [37], threads=1)
    for name, col in (("x", x), ("y", y)):
        array_equal(output[name], col.reshape(n, 4)[::-1].ravel().astype(np.int64))
    array_equal(output["sizes"], sizes)
    array_equal(output["group"], ids)
    array_equal(output["cell_trans_id"], np.full(n, 37, np.int64))


def test_raise_group_frames():
    parents = [0, 0, 1, 1, 0]
    groups = [0, 1, 1]
    top = [3, 2]
    first, second, cells = [1, 1], [2, 0], [1, 4]

    def path(cell):
        nodes = [cell]
        while nodes[-1] != parents[nodes[-1]]:
            nodes.append(parents[nodes[-1]])
        return nodes

    candidates = [[node] for node in top]
    for left, right, cell in zip(first, second, cells):
        for row in (left, right):
            candidates[groups[row]].append(cell)
    expected = [next(a for a in path(nodes[0]) if all(a in path(c) for c in nodes)) for nodes in candidates]
    got = core.port_p5_raise_groups(top, groups, first, second, cells, parents, [0, 1, 2, 2, 1])
    array_equal(got, np.array(expected, np.int64))


def test_failures_and_order():
    refusal(ValueError, "texts: source out of range", core.port_p5_take_texts, ["x"], [-1])
    refusal(ValueError, "names: label column length differs", core.port_p5_name_remap, -1, [(["a"], [])], [], [], "")
    refusal(OverflowError, "texts: marker exceeds int64 coordinates", core.port_p5_text_markers, [2**63-1], [0])
    refusal(OverflowError, "totals: carried sum exceeds int64", core.port_p5_carry_totals, [2**63-1, 1], [0, 0], 1)
    refusal(ValueError, "lattice: column lengths differ", core.port_p5_raise_groups, [], [], [2], [], [], [], [])
    refusal(ValueError, "nets: pair row outside layer", core.port_p5_stack_labels, [1], [(0, 0, [2], [0])], 1)
    rows = dict(x=np.empty(0, np.int32), y=np.empty(0, np.int32), sizes=[], cell=[])
    refusal(ValueError, "interaction map: side column length differs from rows",
            core.port_p5_interaction_map, hierarchy(), rows, 0, -1, side=[3])
    refusal(ValueError, "merge interaction groups: invalid count or columns", core.port_p5_merge_groups,
            [], [], [4], [], [], [], [], selected=[9])


def test_external_name_conversion_precedes_bad_source_and_labels():
    class BadName:
        def __str__(self):
            raise LookupError("invalid name")

    refusal(LookupError, "invalid name", core.port_p5_take_texts, ["", BadName()], [[8]])
    refusal(LookupError, "invalid name", core.port_p5_name_remap, -1, [([], [[9]])], [(None, BadName())], [], "")
