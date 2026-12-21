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
"""Reference placement, scope and frame calculations for deep distance operands."""

from collections import defaultdict

import numpy as np
import pytest

from davinci import _kernel
from davinci.arrays import EdgeArray
from davinci.settings import settings

I64 = np.int64
LIMIT = np.iinfo(np.int32)
BUDGET = 1 << 30
SINGLE = "s_parent s_ref_cell s_ref_ct s_dx s_dy".split()
ARRAY = "a_parent a_ref_cell a_ref_ct a_x a_y a_cols a_rows a_csx a_csy a_rsx a_rsy".split()


@pytest.fixture(autouse=True)
def cpu_route(monkeypatch):
    """Run projection and ownership proofs on the CPU."""
    monkeypatch.setattr(settings, "device", "cpu")


def _plan():
    """One leaf per middle cell, with four mirrored, quarter-turned parent images."""
    p = {"top": 2, "n_cells": 3, "cell_of": np.array([0, 1, 2, 1], dtype=np.int32),
         "_flat_multiplicity": np.array([4, 4, 1]), "ct_angle": [0, 0, 0, 90],
         "ct_mag": np.ones(4, dtype=np.float32), "ct_mirror": np.uint8([0, 0, 0, 1])}
    for keys, scalars in ((SINGLE, (1, 0, 0, 10, -5)),
                          (ARRAY, (2, 1, 3, 17, -8, 2, 2, 3, 97, -110, 5))):
        p.update({key: np.array([value], dtype=np.int32) for key, value in zip(keys, scalars)})
    return p


def _placements(plan):
    """Model placement-column acquisition and expand each parent entry in declaration order."""
    parents = defaultdict(list)
    singles = (np.ascontiguousarray(plan[key], dtype=I64) for key in SINGLE)
    for parent, child, variant, dx, dy in zip(*singles):
        parents[child].append((parent, variant, (dx, dy)))
    arrays = (np.ascontiguousarray(plan[key], dtype=I64) for key in ARRAY)
    for parent, child, variant, dx, dy, cols, rows, cx, cy, rx, ry in zip(*arrays):
        for col in range(cols):
            for row in range(rows):
                parents[child].append((parent, variant, (dx + col*cx + row*rx, dy + col*cy + row*ry)))
    return parents


def _orientation(angle, mirror):
    """Integer matrix of a reflection followed by counterclockwise quarter turns."""
    rotate = np.array([[0, -1], [1, 0]], dtype=I64)
    return np.linalg.matrix_power(rotate, int(angle // 90) % 4) @ np.diag([1, -1 if mirror else 1])


def _images(plan, parents, cell):
    """Enumerate a cell's images in the source row's depth-first output order."""
    stack = [(cell, np.eye(2, dtype=I64), np.zeros(2, dtype=I64))]
    while stack:
        current, transform, offset = stack.pop()
        if current == plan["top"]:
            yield transform, offset
        else:
            for parent, variant, translation in parents[current]:
                rotation = _orientation(plan["ct_angle"][variant], plan["ct_mirror"][variant])
                stack.append((parent, rotation @ transform, rotation @ offset + translation))


def _edge_input(rows, dtype):
    coords = np.asarray(rows, dtype=dtype).reshape(-1, 4).T
    return EdgeArray(np.arange(coords.shape[1], dtype=I64), *coords)


def _project(plan, edges, variants, selected):
    """Project endpoints exactly, reversing the direction of each reflected edge."""
    parents = _placements(plan)
    owners = np.asarray(variants) if selected is None else np.asarray(variants)[np.asarray(selected, dtype=I64)]
    result = []
    for edge, owner in zip(zip(edges.x1, edges.y1, edges.x2, edges.y2), owners):
        points = np.asarray(edge, dtype=I64).reshape(2, 2)
        for transform, offset in _images(plan, parents, plan["cell_of"][owner]):
            placed = points @ transform.T + offset
            if round(np.linalg.det(transform)) < 0:
                placed = placed[::-1]
            result.append(placed.ravel())
    return np.asarray(result, dtype=I64).reshape(-1, 4)


def _scope(plan, owners, labels):
    """Find the resolution stride and the cell shared by all rows of each net."""
    if len(owners) != len(labels) or max(labels, default=-1) == np.iinfo(I64).max:
        return None
    seen = {}
    for variant, label in zip(owners, labels):
        if not 0 <= variant < len(plan["cell_of"]) or label < 0:
            return None
        cell = plan["cell_of"][variant]
        if cell < 0 or seen.setdefault(label, cell) != cell:
            return None
    cells = set(seen.values())
    return (next(iter(cells), -1) if len(cells) <= 1 else -2, int(max(labels, default=-1)) + 1)


def _frames(plan, owners, labels, frames):
    """Track each reused net's unique owner and climb to its frame through single placements."""
    copies, cell_of = plan["_flat_multiplicity"], plan["cell_of"]
    if len(owners) != len(labels) or len(copies) != plan["n_cells"] or not plan["n_cells"]:
        return None
    parents = _placements(plan)
    result, seen = np.array(frames, dtype=I64, copy=True), {}
    for variant, label in zip(owners, labels):
        if not (0 <= variant < len(cell_of) and 0 <= label < len(result)):
            return None
        cell, frame = cell_of[variant], frames[label]
        if not (0 <= cell < len(copies) and 0 <= frame < len(copies)):
            return None
        if copies[frame] == 1:
            continue
        if seen.setdefault(label, cell) != cell:
            return None
        result[label], visited = cell, set()
        while cell != frame:
            if cell in visited or len(parents[cell]) != 1:
                return None
            visited.add(cell)
            cell = parents[cell][0][0]
    return result


def _rings(plan, columns, labels, frames, scope, stride):
    """Place ring vertices and assign identical rank-based labels to coincident transforms."""
    x, y, sizes, owners = columns
    parents = _placements(plan)
    signs = {tuple(_orientation(q, m).ravel()): q//90 + 4*m for q in (0, 90, 180, 270) for m in (0, 1)}
    occurrences, paths = [], defaultdict(set)
    points = np.stack([x, y], axis=1).astype(I64)
    at = 0
    for count, owner, label in zip(sizes, owners, labels):
        cell = plan["cell_of"][owner]
        frame = frames[label] if stride == 0 else (cell if scope == -2 else scope)
        ring = points[at:at+count]
        for transform, offset in _images(plan, parents, cell):
            key = (signs[tuple(transform.ravel())], *offset)
            placed = ring @ transform.T + offset
            occurrences.append((placed[::-1] if key[0] >= 4 else placed, frame, label, key))
            if plan["_flat_multiplicity"][frame] != 1:
                paths[frame].add(key)
        at += count
    xx, yy, counts, nets = [], [], [], []
    for ring, frame, label, key in occurrences:
        rank = sorted(paths[frame]).index(key) if paths[frame] else 0
        xx.extend(ring[:, 0])
        yy.extend(ring[:, 1])
        counts.append(len(ring))
        nets.append(rank*(stride or len(frames)) + label)
    return tuple(np.array(col, dtype=I64) for col in (xx, yy, counts, nets))


def _array_equal(actual, expected):
    """Check ordering, dtype and shape, including zero-length dimensions."""
    observed = np.asarray(actual)
    assert observed.dtype == expected.dtype
    np.testing.assert_array_equal(observed, expected)


def _columns(owners):
    # The second ring winds oppositely within the hull. The third repeats the hull.
    hull = np.array([[0, 0], [0, 10], [10, 10], [10, 0]], dtype=np.int32)
    hole = np.array([[2, 2], [6, 2], [6, 7], [2, 7]], dtype=np.int32)
    sizes = np.full(len(owners), 4, dtype=np.uint32)
    xy = np.vstack(([hull, hole, hull] * (len(owners)//3 + 1))[:len(owners)]) if len(owners) else hull[:0]
    return xy[:, 0], xy[:, 1].astype(I64), sizes, np.array(owners, dtype=np.int32)


@pytest.mark.parametrize("dtype", (np.int32, I64))
@pytest.mark.parametrize("selected", (None, [], [2], [0, 0, 1, 2]))
def test_project_edges(dtype, selected):
    """Gather variants after edge selection; retain duplicate, point and extreme directed edges."""
    plan = _plan()
    rows = [(LIMIT.min, 2, LIMIT.max, 2), (4, 3, 4, 3), (8, 8, -9, 4)]
    owners = np.array([0, 1, 2], dtype=np.uint32)
    chosen = rows if selected is None else [rows[j] for j in selected]
    array = _edge_input(chosen, dtype)
    got = _kernel.port_p4_project_edges(plan, array, owners, selected, BUDGET)
    want = _project(plan, array, owners, selected)
    _array_equal(got, want)
    plan["a_x"][0] += 1
    _array_equal(got, want)
    _array_equal(_kernel.port_p4_project_edges(plan, array, owners, selected, BUDGET),
                 _project(plan, array, owners, selected))


@pytest.mark.parametrize("left,right,nets,extra", [
    ([], [], [], []), ([0], None, [7], None), ([0, 0], [1], [0, 0], [1]),
    ([0, 0], [1], [0, 0], [0]), ([2], [0], [0], [0]), ([-1], [], [3], []),
    ([0, 0], [], [0], [1]),
    ([1], [0], [np.iinfo(I64).max], [2]), ([0], [], [0, 1], []), ([0], [1], [-1], [0]),
])
def test_local_scope(left, right, nets, extra):
    """Cover common, mixed and conflicting owners across the two operands."""
    plan = _plan()
    other = None if right is None else _columns(right)
    got = _kernel.port_p4_local_scope(plan, _columns(left), nets, other, extra)
    assert got == _scope(plan, left + (right or []), nets + (extra or []))


@pytest.mark.parametrize("left,right,nets,extra,frames", [
    ([], [], [], [], []), ([0], None, [0], None, [1]), ([0, 0], [0], [0, 1], [0], [1, 1]),
    ([1], [0], [0], [0], [1]), ([0], [], [1], [], [1]), ([0], [], [0], [], [-1]),
    ([0, 0], [], [0], [1], [1, 1]),
    ([0], [1], [0], [0], [2]), ([0], [], [-1], [], [1]), ([0], [], [0], [], [0, -31]),
])
def test_row_net_frames(left, right, nets, extra, frames):
    """Prove the owner before projecting a reused ancestor net; unused frames pass through."""
    plan = _plan()
    other = None if right is None else _columns(right)
    actual = _kernel.port_p4_row_net_frames(plan, _columns(left), nets, frames, other, extra)
    expected = _frames(plan, left + (right or []), nets + (extra or []), frames)
    if expected is None:
        assert actual is None
    else:
        _array_equal(actual, expected)


@pytest.mark.parametrize("owners,nets,frames,scope,stride", [
    ([], [], [], -1, 0), ([0], [0], [0], -1, 0), ([0, 0, 0], [0, 0, 1], [0, 0], -1, 0),
    ([0, 0, 0], [1, 1, 0], None, 0, 2), ([0, 0, 1], [1, 1, 0], None, -2, 2),
    ([0, 0, 0], [0, 0, 0], [2], -1, 0),
])
def test_local_rings(owners, nets, frames, scope, stride):
    """Check labels, copies, holes, winding, width and lifetime of the returned columns."""
    plan, columns = _plan(), _columns(owners)
    actual = _kernel.port_p4_local_net_rings(plan, columns, nets, frames, BUDGET, True, scope, stride)
    expected = _rings(plan, columns, nets, frames, scope, stride)
    columns[0][:] = -20
    for got, want in zip(actual, expected, strict=True):
        _array_equal(got, want)


def _error(kind, text, call, *args):
    with pytest.raises(kind) as caught:
        call(*args)
    assert type(caught.value) is kind
    assert str(caught.value) == text


def test_plan_and_gather_error_order():
    """Selection admission precedes plan access, then placement keys are read in declared order."""
    plan, edges = _plan(), _edge_input([(4, 2, 0, 9)], np.int32)
    del plan["s_dx"], plan["a_ref_cell"]
    call = _kernel.port_p4_project_edges
    _error(IndexError, "selection row is out of range", call, plan, edges, [0], [-1], BUDGET)
    _error(KeyError, "'s_dx'", call, plan, edges, [0], [0], BUDGET)
    plan["s_dx"] = [0]
    _error(KeyError, "'a_ref_cell'", call, plan, edges, [0], [0], BUDGET)
    del plan["cell_of"]
    _error(KeyError, "'cell_of'", call, plan, edges, [0], None, BUDGET)


def test_paired_scope_and_frame_admission_order():
    """Validate the operand and plan columns in each command's own order."""
    plan = _plan()
    del plan["cell_of"]
    malformed = np.ones((2, 1), dtype=I64)
    message = "Buffer has wrong number of dimensions (expected 1, got 2)"
    _error(ValueError, message, _kernel.port_p4_local_scope, plan, _columns(malformed.tolist()), [], None, None)
    _error(KeyError, "'cell_of'", _kernel.port_p4_local_scope, plan, _columns([0]), malformed, None, None)
    _error(ValueError, message, _kernel.port_p4_row_net_frames, plan, _columns([0]), malformed, [0])
    _error(IndexError, "tuple index out of range", _kernel.port_p4_row_net_frames,
           plan, _columns([0]), [0], [0], (), [])


def test_readonly_width_and_gather_admission():
    """An int64 input aliases its admission buffer; a narrower input is converted before binding."""
    plan = _plan()
    owners = np.array([0], dtype=I64)
    owners.flags.writeable = False
    narrow = owners.astype(np.int32)
    narrow.flags.writeable = False
    edges = _edge_input([(1, 2, 3, 4)], np.int32)
    call = _kernel.port_p4_project_edges
    _error(ValueError, "buffer source array is read-only", call, plan, edges, owners, None, BUDGET)
    _array_equal(call(plan, edges, owners, [0], BUDGET), _project(plan, edges, owners, [0]))
    _array_equal(call(plan, edges, narrow, None, BUDGET), _project(plan, edges, narrow, None))
    plan["s_parent"] = np.array(plan["s_parent"], dtype=I64)
    plan["s_parent"].flags.writeable = False
    del plan["s_dx"]
    _error(ValueError, "buffer source array is read-only", call, plan, edges, narrow, None, BUDGET)


def test_projection_geometry_error_order():
    """An invalid owner precedes its budget check; the column alignment check precedes either."""
    plan, edges = _plan(), _edge_input([(4, 2, 0, 9)], I64)
    plan["top"] = -1
    call = _kernel.port_p4_project_edges
    _error(ValueError, "edge projection: unequal columns", call, plan, edges, [], None, 0)
    _error(ValueError, "edge projection: invalid top", call, plan, edges, [-1], None, 0)
    plan["top"] = 2
    _error(ValueError, "edge projection: invalid stored frame", call, plan, edges, [-1], None, 0)
    _error(RuntimeError, "edge projection exceeds the projection budget", call, plan, edges, [0], None, 0)


def test_net_geometry_error_order_and_narrow_width():
    """Enforce the label, frame, size, budget and coordinate checks in the original order."""
    plan, (xx, yy, _, _) = _plan(), _columns([0])
    call = _kernel.port_p4_local_net_rings
    cols = xx, yy, [-1], [0]
    _error(ValueError, "net projection: unequal columns", call, plan, cols, [], [], 0)
    _error(ValueError, "net projection: missing row identity", call, plan, cols, [-1], [], 0)
    _error(ValueError, "net projection: unsupported resolution frame", call, plan, cols, [0], [-1], 0)
    _error(ValueError, "net projection: invalid ring sizes or multiplicity", call, plan, cols, [0], [0], 0)
    _error(RuntimeError, "net projection exceeds the projection budget", call, plan, _columns([0]), [0], [0], 0)
    plan["a_x"] = [LIMIT.max + 1]
    _error(OverflowError, "net projection: coordinate outside int32", call,
           plan, _columns([0]), [0], [0], BUDGET, True)
    for actual, expected in zip(call(plan, _columns([0]), [0], [0], BUDGET),
                                _rings(plan, _columns([0]), [0], [0], -1, 0), strict=True):
        _array_equal(actual, expected)


def test_short_placement_fields_are_checked_at_use():
    """Frame proofs ignore translations; the edge command consults them after validating its top."""
    plan, edges = _plan(), _edge_input([(0, 0, 1, 0)], np.int32)
    expected = _frames(plan, [0], [0], [1])
    plan["s_dx"] = []
    _array_equal(_kernel.port_p4_row_net_frames(plan, _columns([0]), [0], [1]), expected)
    plan["top"] = -1
    _error(ValueError, "edge projection: invalid top", _kernel.port_p4_project_edges,
           plan, edges, [0], None, BUDGET)
    plan["top"] = 2
    _error(ValueError, "edge projection: unequal placement columns", _kernel.port_p4_project_edges,
           plan, edges, [0], None, BUDGET)


def test_geometry_command(tmp_path, monkeypatch):
    """Compare the projected directed edges used by a deep distance command with a placement walk."""
    from davinci import flatness
    from davinci._port_p4_cmds import distance_edges
    from davinci.placement import host_plan
    from test_wave_c_strict_net_merge import _leaf_layout

    monkeypatch.setattr(settings, "flat_ratio_force_flattening", 0.99)
    layer = _leaf_layout(tmp_path, 3).merged().to_edges()
    assert flatness._deep_edge_owner(layer)
    base = layer._refbase()
    variants = layer._edge_variants if base is None else base.edge_variants
    expected = _project(host_plan(layer._layout), layer.edge_array, variants, layer._index_ref)
    _array_equal(distance_edges(layer).rows(), expected.astype(np.int32))
