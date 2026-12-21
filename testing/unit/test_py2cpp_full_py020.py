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
"""Differential tests for placement plans, compact matrices and flat weighting."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

import _gdsgen as gds
from davinci import _core, flatweight, placement
from davinci import _port_p8_cmds as commands
from davinci.settings import settings

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def same(actual, expected):
    if isinstance(expected, dict):
        assert list(actual) == list(expected)
        for key, value in expected.items():
            same(actual[key], value)
    elif isinstance(expected, np.ndarray):
        assert isinstance(actual, np.ndarray) and actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
    else:
        assert actual == expected


def refused(cls, message, call, *args):
    with pytest.raises(cls) as exc:
        call(*args)
    assert type(exc.value) is cls and str(exc.value) == message


def matrix_reference(ct, n):
    angle, mag, mirror, cells = (ct[k] for k in ("angle", "mag", "mirror", "cell"))
    exact = (angle % 90 == 0) & (mag == 1)
    rows = np.flatnonzero(~exact)
    values = [[], [], [], []]
    for i in rows:
        rad = float(angle[i]) * (math.pi / 180)
        a, c = math.cos(rad) * mag[i], math.sin(rad) * mag[i]
        sign = -1 if np.uint8(mirror[i]) else 1
        for column, v in zip(values, (a, -c * sign, c, a * sign)):
            column.append(v)
    ident = np.full(n, -1, dtype=np.int64)
    for i in np.flatnonzero((angle == 0) & (mag == 1) & ~mirror.astype(bool)):
        ident[cells[i]] = i
    return dict(**{key: np.asarray(v, dtype=np.float64) for key, v in zip("abcd", values)},
                nvid=rows, ortho=exact, q=(np.floor(angle / 90) % 4).astype("u1"),
                m=mirror.astype(bool)), ident


def table_reference(table, cell, live, array):
    live = slice(None) if live is None or isinstance(live, slice) else live
    ref = table["ref_cell_trans_id"][live].astype("i8")
    parent = table["parent_cell_trans_id"][live].astype("i8")
    prefix = "a_" if array else "s_"
    fields = dict(ref_ct=ref, parent_ct=parent, ref_cell=cell[ref], parent=cell[parent])
    schema = (("x", "x"), ("y", "y"), ("cols", "columns"), ("rows", "rows"), ("csx", "col_step_x"),
              ("csy", "col_step_y"), ("rsx", "row_step_x"), ("rsy", "row_step_y")) if array else (
                  ("dx", "x"), ("dy", "y"))
    for key, name in schema:
        col = table[name][live]
        fields[key] = col.astype("i8") if key in ("cols", "rows") else col
    return {prefix + key: v for key, v in fields.items()}


def design(path, x=12, copies=2):
    leaf = gds.structure("LEAF", gds.boundary(1, 0, [(0, 0), (0, 4), (6, 0)]))
    mid = gds.structure("MID", gds.sref("LEAF", x, 0, mag=.5, angle=90, reflect=True) * copies)
    top = gds.structure("TOP", gds.aref("MID", 0, 0, 3, 2, 20, 30, reflect=True))
    dead = gds.structure("DEAD", gds.sref("LEAF", 10, 0, angle=180))
    path.write_bytes(gds.library(leaf + mid + top + dead))
    core = _core.Layout(str(path))
    core.chosen_top_cells = [2]
    return core


def plan_reference(core, top):
    ct = core.cell_trans_columns()
    cell, n = ct["cell"].astype("i8"), core.cell_count
    matrix, ident = matrix_reference(ct, n)
    edges = core.variant_edges()
    parent, child = (cell[edges[k]] for k in ("parent_cell_trans_id", "ref_cell_trans_id"))
    level = np.zeros(n, dtype="i8")
    reached = {top}
    for _ in range(n):
        for p, c in zip(parent, child):
            if p in reached:
                level[c] = max(level[c], level[p] + 1)
                reached.add(c)
    live = np.isin(parent, list(reached))
    tables = []
    for array, t in enumerate((core.instance_columns(), core.array_instance_columns())):
        ids = np.flatnonzero(np.isin(cell[t["parent_cell_trans_id"]], list(reached)))
        tables.append(table_reference(t, cell, ids, array))
    mult = np.zeros(n, dtype="i8")
    mult[top] = 1
    single, arrays = tables
    for p in np.argsort(level, kind="stable"):
        for c in single["s_ref_cell"][single["s_parent"] == p]:
            mult[c] += mult[p]
        for j in np.flatnonzero(arrays["a_parent"] == p):
            mult[arrays["a_ref_cell"][j]] += mult[p] * arrays["a_rows"][j] * arrays["a_cols"][j]
    return {"cell_of": cell, "matrix": matrix, "n_cells": n, "ident": ident, "level": level, "top": top,
            "e_parent": parent[live], "e_child": child[live], "n_ct": len(cell), "_tree": placement.layout_tree(core),
            "_flat_multiplicity": mult, **{"ct_" + k: ct[k] for k in ("angle", "mag", "mirror")}, **single, **arrays}


def weights(plan):
    out = np.zeros(plan["n_cells"], dtype="f8")
    out[plan["top"]] = 1
    for lv in range(1 + max(plan["level"], default=-1)):
        for prefix in ("s_", "a_"):
            for j, p in enumerate(plan[prefix + "parent"]):
                if plan["level"][p] == lv:
                    mag = plan["ct_mag"][plan[prefix + "ref_ct"][j]]
                    sites = plan["a_cols"][j] * plan["a_rows"][j] if prefix == "a_" else 1
                    out[plan[prefix + "ref_cell"][j]] += out[p] * (mag * mag) * sites
    return out


@pytest.mark.parametrize("origin", [12, -(1 << 31), (1 << 31) - 1])
@pytest.mark.parametrize("chosen", [0, 2])
def test_plans_and_weights(tmp_path, origin, chosen):
    core = design(tmp_path / "weights.gds", origin)
    core.chosen_top_cells = [chosen]
    core.read_layer(1, 0)
    want = plan_reference(core, chosen)
    plan = commands.native_plan(core)
    same(plan, want)
    same(flatweight.flat_multiplicity(plan), want["_flat_multiplicity"])
    w = weights(want)
    same(flatweight.flat_area_weight(plan), w)
    for rows in ([], [0], [0, 2, 0, 1]):
        cells = np.asarray(rows, dtype="i4")
        areas = np.arange(1, len(rows) + 1, dtype=np.uint32)
        expected = int(want["_flat_multiplicity"][cells].sum()), round(sum(areas * w[cells]))
        assert flatweight.weighted_flat_totals(plan, cells, areas) == expected
    assert commands.native_plan(core) is not plan
    plan["ct_angle"][:] = -72
    same(commands.native_plan(core)["ct_angle"], want["ct_angle"])


@pytest.mark.parametrize("n", [0, 1, 9])
def test_matrix_and_identity(n):
    ct = dict(cell=np.zeros(n, dtype="u4"), mag=np.resize([1., .5, 1.], n),
              angle=np.resize([0., -30., 270.], n), mirror=np.resize([False, True, True], n))
    want, ident = matrix_reference(ct, 1)
    same(commands.variant_matrix(ct), want)
    layer = SimpleNamespace(layout=SimpleNamespace(cell_count=1, cell_trans_columns=lambda: ct))
    for rows in (np.arange(n, dtype="u4"), np.flatnonzero(ident[ct["cell"]] == np.arange(n))):
        assert commands.identity_frames(layer, rows) == np.array_equal(ident[ct["cell"][rows]], rows)
    if n:
        refused(IndexError, "column row outside bounds", commands.identity_frames, layer, [0, n])


def test_foreign_placement_and_top(tmp_path):
    core = design(tmp_path / "foreign.gds")
    cells = core.cell_trans_columns()["cell"].astype("i8")
    for array, t in enumerate((core.instance_columns(), core.array_instance_columns())):
        for live in (None, slice(1, 2), np.array([], dtype="i8"), [0, 0]):
            same(commands.placement_columns(t, cells, live, array), table_reference(t, cells, live, array))
    tree = placement.layout_tree(core)
    assert tree is placement.layout_tree(core)
    choices = core.chosen_top_cells
    choices[:] = [0]
    assert placement.layout_tree(core).top == 0
    choices[:] = [1, 1]
    refused(RuntimeError, "flatten: the chosen top names 2 cells, and duplicate names cannot root one flatten",
            placement.layout_tree, core)
    for chosen, expected in ((None, -1), ([], -1), (["17"], 17)):
        assert placement._chosen_top(SimpleNamespace(chosen_top_cells=chosen)) == expected
    col = np.arange(10, dtype="i4")[::-2]
    assert placement._host_column(col) is col


def test_open_time_matrix_survives_registry_growth(tmp_path, monkeypatch):
    from davinci import Layout

    path = tmp_path / "snapshot.gds"
    initial = design(path)
    expected, _ = matrix_reference(initial.cell_trans_columns(), initial.cell_count)
    snapshot = _core._read_variant_inputs
    calls = []

    def record_snapshot(core):
        calls.append(core)
        return snapshot(core)

    monkeypatch.setattr(_core, "_read_variant_inputs", record_snapshot)
    opened = Layout(str(path), top_cell="TOP")
    opened.read_layer(1, 0)
    matrix = opened.variant_matrix
    same(matrix, expected)
    assert opened.variant_matrix is matrix
    replacement = {"custom": 1}
    opened.variant_matrix = replacement
    assert opened.variant_matrix is replacement
    assert calls == [opened.core]


@pytest.mark.parametrize("kind", ["i1", "i2", "u2"])
def test_weighted_totals_from_narrow_pins(tmp_path, kind):
    from davinci import _kernel

    core = design(tmp_path / "narrow.gds")
    plan = commands.native_plan(core)
    cells = np.array([0, 2, 0], dtype="u2")
    areas = np.array([6, 15, 8], dtype=kind)
    want = plan_reference(core, 2)
    expected = int(want["_flat_multiplicity"][cells].sum()), round(sum(areas * weights(want)[cells]))
    native_cells = _kernel.facade_column(cells, _native=True)
    native_areas = _kernel.facade_column(areas, _native=True)
    assert flatweight.weighted_flat_totals(plan, native_cells, native_areas) == expected


def test_diagnostic_precedence():
    missing = "flat_multiplicity: a plan that does not carry the placement tree's multiplicity has no answer in this engine"
    refused(NotImplementedError, missing, flatweight.weighted_flat_totals, {}, [10], ["bad"])
    refused(IndexError, "cell outside multiplicity", flatweight.weighted_flat_totals, {"_flat_multiplicity": [1]}, [10], [])
    refused(ValueError, "expected an integer column", commands.variant_matrix, {"cell": np.array([.1])})
    ct = dict(cell=[-1], angle=[np.inf], mag=[1], mirror=[0])
    refused(ValueError, "nonfinite transform", commands.variant_matrix, ct)
    refused(IndexError, "column row outside bounds", commands.placement_columns, {"ref_cell_trans_id": [1]}, [], [2])


def test_fractional_weight_and_numeric_admission(tmp_path):
    core = design(tmp_path / "fraction.gds", copies=1)
    plan = commands.native_plan(core)
    w = weights(plan)
    assert w[0] == 1.5
    # The two baseline reductions convert their cell argument separately.
    assert flatweight.weighted_flat_totals(plan, [.5], [3]) == (plan["_flat_multiplicity"][0], round(3 * w[0]))
    huge = (1 << 53) + 3
    assert flatweight.weighted_flat_totals(plan, [2], [huge]) == (1, huge)
    refused(ValueError, "weighted rows differ in length", flatweight.weighted_flat_totals, plan, [0], [])
