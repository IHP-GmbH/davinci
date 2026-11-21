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
"""Byte, dtype and order parity for each reached column-preparation site."""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _kernel, _cppbent, _cppcmds, _cpphier_polygons, _port_p5_cmds, cppnets
from davinci.connectivity import Connectivity
from _numpy131_oracle import oracle
from test_numpy131_rules import function_source

ROOT = Path(__file__).resolve().parents[2] / "python" / "davinci"


def equal(got, want):
    """Compare dtype, shape and bytes, including floating point signed zero."""
    if isinstance(want, (tuple, list)):
        assert len(got) == len(want)
        for a, b in zip(got, want):
            equal(a, b)
    else:
        got, want = np.asarray(got), np.asarray(want)
        assert got.dtype == want.dtype
        assert got.shape == want.shape
        assert got.tobytes() == want.tobytes()


DEFAULTS = [
    ("C41", "_native_builders", "attributed_columns"),
    ("C44", "_port_p5_cmds", "fork_owner"),
    ("C45", "_port_p5_cmds", "attributed_rows"),
    ("C47", "connectivity", "_register_text"),
    ("C49", "connectivity", "_native_totals"),
    ("C50", "connectivity", "_native_primary"),
    ("C51", "cppnets", "_rows_and_forks"),
    ("C52", "cppnets", "_relabelled"),
    ("C53", "cppnets", "_copies_record"),
]


@pytest.mark.parametrize("site,module,name", DEFAULTS, ids=[x[0] for x in DEFAULTS])
@pytest.mark.parametrize("n", [0, 1, 7])
def test_default_site_expressions(site, module, name, n):
    """Evaluate the site's original and replacement expressions with identical arguments."""
    import _numpy131_oracle as saved
    import textwrap

    old = ast.parse(function_source(Path(saved.__file__).read_text(), module + "__" + name))
    new = ast.parse(textwrap.dedent(function_source((ROOT / (module + ".py")).read_text(), name)))
    old_calls = [node for node in ast.walk(old) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                 and node.func.value.id == "np" and node.func.attr in ("full", "zeros", "ones")]
    new_calls = [node for node in ast.walk(new) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == "facade_sequence"]
    assert len(old_calls) == len(new_calls) > 0, site
    scope = dict(np=np, _kernel=_kernel, sizes=np.zeros(n), variant=5, n=n, net=np.zeros(n),
                 self=SimpleNamespace(_n_nets=n), counts=[n], old_counts=[n], k=0, n_nets=n, top=5,
                 plan={"top": 0, "ident": [5]}, top_variant=lambda plan: 5)
    for a, b in zip(old_calls, new_calls):
        equal(eval(compile(ast.Expression(b), "<native>", "eval"), scope),
              eval(compile(ast.Expression(a), "<oracle>", "eval"), scope))


@pytest.mark.parametrize("site,dtype,value", [("C69", "float64", 1), ("C70", "int64", 4), ("C72", "uint8", 1)])
@pytest.mark.parametrize("n", [0, 1, 7])
def test_binding_defaults(site, dtype, value, n):
    """The three binding defaults keep the original values and exported widths."""
    old = np.full(n, 4, dtype=np.int64) if site == "C70" else np.ones(n, dtype=dtype)
    equal(_kernel.facade_sequence(n, dtype, value), old)
    if site == "C70":
        boxes = np.tile(np.array([0, 0, 9, 4]), (n, 1))
        equal(_kernel.p7_box_rings(boxes)[2], old)
    if site == "C72":
        props = _kernel.NumericProps(n)
        values = np.arange(n, dtype=np.float64)
        props.put("answer", values)
        equal(props.column("answer"), values)


def plan_fixture(empty=False, reverse=False):
    """Duplicated parent variants, shuffled instances and asymmetric array axes."""
    plan = {
        "n_cells": 3, "cell_of": [0, 1, 2, 0, 1, 2], "ident": [0, 1, 2], "top": 0,
        "ct_angle": [0., 30.5, 135., 90., 45., 225.],
        "ct_mag": [1., 2., .5, 3., 1.5, 4.], "ct_mirror": [0, 1, 1, 1, 0, 0],
        "s_parent_ct": [3, 0, 1, 4], "s_ref_ct": [4, 1, 2, 5],
        "s_dx": [7, 8, -9, 10], "s_dy": [-20, 30, 40, 50],
        "a_parent_ct": [0, 3], "a_ref_ct": [2, 5],
        "a_cols": [2, 3], "a_rows": [3, 2], "a_x": [100, -200], "a_y": [150, 250],
        "a_csx": [17, -19], "a_csy": [23, 29], "a_rsx": [-31, 37], "a_rsy": [41, -43],
    }
    for key, value in list(plan.items()):
        if isinstance(value, list):
            dtype = np.float64 if key in ("ct_angle", "ct_mag") else np.int64
            plan[key] = np.asarray(value, dtype=dtype)
            if empty and key.startswith(("s_", "a_")):
                plan[key] = plan[key][:0]
    if reverse:
        for first, second in (("a_cols", "a_rows"), ("a_csx", "a_rsx"), ("a_csy", "a_rsy")):
            plan[first], plan[second] = plan[second], plan[first]
    plan["_tree"] = SimpleNamespace(live_rows=lambda: None)
    singles = np.array([5, 2, 1, 3], dtype=np.int64)[:len(plan["s_dx"])]
    arrays = np.array([2, 4], dtype=np.int64)[:len(plan["a_x"])]
    core = SimpleNamespace(instance_columns=lambda: {"instance_id": singles},
                           array_instance_columns=lambda: {"instance_id": arrays})
    return plan, core


@pytest.mark.parametrize("empty,reverse", [(False, False), (False, True), (True, False)])
def test_c31_c32_c33_bent_columns(empty, reverse):
    plan, core = plan_fixture(empty, reverse)
    equal(_cppbent._array_members(plan), oracle("_cppbent", "_array_members")(plan))
    equal(_cppbent._bent_placements(core, plan), oracle("_cppbent", "_bent_placements")(core, plan))


def test_c33_affine_int64_wrap():
    plan, _ = plan_fixture()
    plan["a_x"][0] = np.iinfo(np.int64).max
    plan["a_csx"][0] = np.iinfo(np.int64).max
    equal(_cppbent._array_members(plan), oracle("_cppbent", "_array_members")(plan))


@pytest.mark.parametrize("rows", [[], [0], [0, 1, 2], [2, 0, 2, 1], [2, 0], [-1], [1, -1]])
def test_c37_native_answer_normalization(rows):
    class Handle:
        def count(self):
            return 3

        def rows_of(self, other):
            return np.array(rows, dtype=np.int64)

        def select(self, selected):
            return selected.copy()

    holder, picked = Handle(), object()
    receiver = SimpleNamespace(_cpp_reference=lambda name, owner, selected, answer: (selected, answer))
    original = oracle("_cppcmds", "_cpp_selection")
    current = _cppcmds.CppCommandsMixin._cpp_selection
    if any(r < 0 for r in rows):
        for fn in (original, current):
            with pytest.raises(NotImplementedError):
                fn(receiver, "test", holder, picked)
    else:
        a = current(receiver, "test", holder, picked)
        b = original(receiver, "test", holder, picked)
        equal(a[0], b[0])
        if isinstance(a[1], np.ndarray):
            equal(a[1], b[1])
        else:
            assert a[1] is b[1]
    equal(current(receiver, "test", holder, holder)[0], np.arange(3, dtype=np.int64))


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("points,sizes", [
    ([], []), ([[0, 0]], [1]),
    ([[0, 0], [0, 4], [4, 4], [4, 0]], [4]),
    ([[0, 0], [0, 4], [4, 4], [4, 0], [1, 1], [3, 1], [3, 3], [1, 3]], [4, 4]),
    ([[0, 0], [3, 4], [4, 0], [0, 0]], [4])])
def test_c36_rectilinear_oracle(dtype, points, sizes):
    xy = np.asarray(points, dtype=dtype).reshape(-1, 2)
    sizes = np.asarray(sizes, dtype=np.int64)
    assert _cppcmds._host_rectilinear(xy[:, 0], xy[:, 1], sizes) == oracle(
        "_cppcmds", "_host_rectilinear")(xy[:, 0], xy[:, 1], sizes)


@pytest.mark.parametrize("counts,part", [([], []), ([4], []), ([4, 4], [4]), ([3, 4], []), ([4], [3])])
def test_c40_uniform_hierarchy_sizes(counts, part, monkeypatch):
    from davinci import _cpphier as hier
    from davinci.cpproute import CppLayer

    monkeypatch.setattr(hier, "_PARTIAL", [True])
    monkeypatch.setattr(hier, "_HANDLE_SLOT", SimpleNamespace(__get__=lambda *args: None))
    monkeypatch.setattr(CppLayer, "sizes", property(lambda self: np.array([3, 4], dtype=np.int64)))
    monkeypatch.setattr(_cpphier_polygons, "_refuse", lambda *args: None)
    audit = SimpleNamespace(polygon_vertex_counts=lambda present: np.asarray(counts, dtype=np.int64))
    fragment = SimpleNamespace(_cpp_region=lambda: SimpleNamespace(rings=lambda: (
        None, None, np.asarray(part, dtype=np.int64)))) if part else None
    layer = SimpleNamespace(_hier_usable=lambda: True, _hjoin=None, size=6,
                            _hier_present=lambda: None, _haudit=SimpleNamespace(impl=audit), _hpart=fragment)
    equal(_cpphier_polygons.sizes(layer), oracle("_cpphier_polygons", "sizes")(layer))


@pytest.mark.parametrize("perimeter", [False, True])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_c46_sloped_split_totals(perimeter, dtype):
    from test_component_totals_split import _stream, _box
    x, y, sizes, labels = _stream([[(5, 2), (17, 8), (9, 9)], _box(0, 0, 10, 10),
                                  _box(100, 0, 110, 10), _box(4, 4, 7, 7)], [0, 0, 0, 1])
    stream = x.astype(dtype), y.astype(dtype), sizes
    before = dict(_port_p5_cmds.SPLIT_COUNTS)
    old = oracle("_port_p5_cmds", "split_totals")(stream, labels, 2, perimeter)
    after_old = dict(_port_p5_cmds.SPLIT_COUNTS)
    got = _port_p5_cmds.split_totals(stream, labels, 2, perimeter)
    equal(got, old)
    for key in before:
        assert _port_p5_cmds.SPLIT_COUNTS[key] - after_old[key] == after_old[key] - before[key]


@pytest.mark.parametrize("verdict", [[0, 0], [1, 0], [1, 1]])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_c48_violating_rings(verdict, dtype):
    from test_component_totals_split import _stream, _box
    x, y, sizes, nets = _stream([_box(0, 0, 10, 10), _box(20, 0, 30, 10),
                                _box(2, 2, 8, 8)], [0, 1, 0])
    receiver = SimpleNamespace(
        _n_nets=2, _index_of=lambda *args: 0, _native_stream=lambda k: (x.astype(dtype), y.astype(dtype), sizes, nets))
    flags = np.asarray(verdict, dtype=np.uint8)
    equal(Connectivity._violating_metal(receiver, object(), flags),
          oracle("connectivity", "_violating_metal")(receiver, object(), flags))


def test_c51_rows_and_forks_and_c52_relabelled():
    labels = np.array([0, 1, 1, 0], dtype=np.int64)
    sources = [None, np.array([0, 0], dtype=np.int64)]
    args = labels, sources, [2, 1], [0, 2, 4]
    equal(cppnets._rows_and_forks(*args), oracle("cppnets", "_rows_and_forks")(*args))
    copies = {"cbounds": [0, 2], "bounds": np.array([0, 2]), "torn_sources": {}}
    args = ([labels[:2]], copies, np.array([1, 0]), labels, [0, 2, 4], (None, [None], [2]), set())
    got, want = cppnets._relabelled(*args), oracle("cppnets", "_relabelled")(*args)
    equal(got[:2], want[:2])
    assert got[2] == want[2]


@pytest.mark.parametrize("n", [0, 1, 5])
def test_c53_copy_record(n, monkeypatch):
    monkeypatch.setattr(_port_p5_cmds, "retain_record", lambda record: record)
    args = ({"top": 7}, None, [0, n], np.zeros(n, dtype=np.int64), [n], np.zeros(n, dtype=bool), n, {})
    got, want = cppnets._copies_record(*args), oracle("cppnets", "_copies_record")(*args)
    equal(got["net_frame"], want["net_frame"])
    equal(got["frame"], want["frame"])
    assert got["frame"].strides == want["frame"].strides


def test_split_combine_wrap_and_empty():
    for a, b, c in (([2**63 - 1], [-1], [1]), ([], [], [])):
        a, b, c = (np.asarray(x, dtype=np.int64) for x in (a, b, c))
        equal(_kernel.facade_split_combine(a, b, c), a - b + c)


def test_c69_interaction_map_unit_magnifications():
    from test_port_p5_native import _stream, _box

    hierarchy = {name: [] for name in (
        "s_parent", "s_child", "s_code", "s_x", "s_y", "a_parent", "a_child", "a_code",
        "a_x", "a_y", "a_cols", "a_rows", "a_cx", "a_cy", "a_rx", "a_ry")}
    hierarchy.update(cell_count=2, tops=[1], a_parent=[1], a_child=[0], a_code=[0],
                     a_x=[0], a_y=[0], a_cols=[3], a_rows=[1],
                     a_cx=[10], a_cy=[0], a_rx=[0], a_ry=[0])
    x, y, sizes = _stream([_box(0, 0), _box(20, 0)])
    frames = _kernel.port_p5_interaction_map(
        hierarchy, {"x": x, "y": y, "sizes": sizes, "cell": [0, 0]}, 1)[2]
    assert len(frames["angle"]) > 0
    equal(frames["mag"], np.ones(len(frames["angle"]), dtype=np.float64))


def test_c31_pruned_instance_ids():
    plan, core = plan_fixture()
    singles = np.array([3, 1], dtype=np.int64)
    arrays = np.array([1], dtype=np.int64)
    for key in tuple(plan):
        if key.startswith("s_"):
            plan[key] = plan[key][singles]
        elif key.startswith("a_"):
            plan[key] = plan[key][arrays]
    plan["_tree"] = SimpleNamespace(live_rows=lambda: (singles, arrays))
    equal(_cppbent._bent_placements(core, plan), oracle("_cppbent", "_bent_placements")(core, plan))


@pytest.mark.parametrize("counts", [(0, 3), (2, 0), (2**63 - 1, 2)])
def test_c32_empty_members_and_wrapped_count_refusal(counts):
    plan, _ = plan_fixture()
    plan["a_cols"][0], plan["a_rows"][0] = counts
    if counts[0] > 2**32:
        for fn in (_cppbent._array_members, oracle("_cppbent", "_array_members")):
            with pytest.raises(ValueError):
                fn(plan)
    else:
        equal(_cppbent._array_members(plan), oracle("_cppbent", "_array_members")(plan))
