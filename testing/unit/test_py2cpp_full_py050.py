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
"""The read gate's route modes and the placement columns' frame check."""


import numpy as np
import pytest

import _gdsgen as gds
from davinci import Layout, _cpphier_tables, _flatlog, _kernel
from test_py2cpp_full_py042 import rectangle
from test_py2cpp_full_py048 import cpu, outcome, same  # noqa: F401 - cpu is an autouse fixture

pytestmark = pytest.mark.host


# ---------------------------------------------------------------------- route modes

class Read:
    """A stand-in read the notes are attributed to."""


def state(mode, floor=250_000, reuse=3, chosen=None):
    return {"_ROUTE_MODE": mode, "F_SMALL": floor, "MIN_REUSE": reuse,
            "_select_read_route": chosen or (lambda read, stored, flat: stored < flat)}


def ref_take_flat(read, stored, flat, state):
    """The 67173255 ``_take_flat`` body, the oracle of every mode."""
    _ROUTE_MODE = state["_ROUTE_MODE"]
    F_SMALL, MIN_REUSE = state["F_SMALL"], state["MIN_REUSE"]
    if _ROUTE_MODE == "constants":
        take_flat = flat < F_SMALL or flat < MIN_REUSE * stored
    elif _ROUTE_MODE in ("force_flat", "force_hier"):
        take_flat = _ROUTE_MODE == "force_flat"
    else:
        take_flat = not state["_select_read_route"](read, stored, flat)
    if take_flat:
        if _ROUTE_MODE == "constants":
            why = "below F_SMALL" if flat < F_SMALL else "below MIN_REUSE"
        else:
            why = f"route selector {_ROUTE_MODE}: flat"
        _flatlog.note(read, why, remember=True)
    return take_flat


def gated(call, monkeypatch, *args):
    notes = []
    monkeypatch.setattr(_flatlog, "note", lambda layer, why, remember=False: notes.append((why, remember)))
    return outcome(call, Read(), *args), notes


@pytest.mark.parametrize("mode", ["constants", "force_flat", "force_hier", "probe", "fuzz:3"])
@pytest.mark.parametrize("stored,flat", [(0, 0), (1, 249_999), (100_000, 250_000), (10, 250_000), (1, 250_000),
                                         (100_000, 300_000), (7, 21), (2 ** 62, 2 ** 63 - 1)])
def test_take_flat_matches_the_stored_body(monkeypatch, mode, stored, flat):
    got = gated(_kernel.hier_take_flat, monkeypatch, stored, flat, state(mode))
    want = gated(ref_take_flat, monkeypatch, stored, flat, state(mode))
    same(got[0], want[0])
    assert got[1] == want[1]


@pytest.mark.parametrize("mode", ["force_flat", "force_hier"])
def test_forced_routes_never_read_the_counts(monkeypatch, mode):
    for stored, flat in ((2 ** 80, 2 ** 90), (-1, -1)):
        got = gated(_kernel.hier_take_flat, monkeypatch, stored, flat, state(mode))
        want = gated(ref_take_flat, monkeypatch, stored, flat, state(mode))
        same(got[0], want[0])
        assert got[1] == want[1] == ([("route selector force_flat: flat", True)] if mode == "force_flat" else [])


@pytest.mark.parametrize("floor,reuse", [(0, 0), (1, 1), (250_000, 3), (2.5, 3), (250_000, "3"), (2 ** 70, 3), (3, -(2 ** 70))])
def test_constants_with_unusual_thresholds(monkeypatch, floor, reuse):
    got = gated(_kernel.hier_take_flat, monkeypatch, 10, 100, state("constants", floor, reuse))
    want = gated(ref_take_flat, monkeypatch, 10, 100, state("constants", floor, reuse))
    same(got[0], want[0])
    assert got[1] == want[1]


def test_the_selector_decides_in_the_other_modes(monkeypatch):
    seen = []

    def chosen(read, stored, flat):
        seen.append((stored, flat))
        return stored % 2 == 0
    for mode in ("probe", "probe_neighbour_checks", "fuzz:9"):
        for stored in (2, 3):
            got = gated(_kernel.hier_take_flat, monkeypatch, stored, 100, state(mode, chosen=chosen))
            assert got[0] == ("value", stored % 2 == 1)
            assert got[1] == [(f"route selector {mode}: flat", True)] * (stored % 2)
    assert len(seen) == 6


# ----------------------------------------------------------------------- frame check

def check_old(column, rows):
    return _kernel.p7_all_equal(_kernel.p7_take(column, rows), 1)


@pytest.mark.parametrize("column", [[1], [1, 1, 1], [1, 0, 1], [0], [2, 1], []])
@pytest.mark.parametrize("rows", [[], [0], [0, 0], [2, 1, 0], [1, 5], [5, 1], [-1], [0, -1, 1], [1, 1, 1, 1]])
def test_all_through_matches_the_gather(column, rows):
    cols, idx = np.array(column, dtype=np.int64), np.array(rows, dtype=np.int64)
    same(outcome(_kernel.hier_all_through, cols, idx, 1), outcome(check_old, cols, idx))


def test_all_through_raises_even_after_a_mismatch():
    cols, idx = np.array([1, 0, 1], dtype=np.int64), np.array([1, 7], dtype=np.int64)
    got = outcome(_kernel.hier_all_through, cols, idx, 1)
    assert got[0] is IndexError
    same(got, outcome(check_old, cols, idx))


def make_core(tmp_path, name, top, middle=None):
    cells = gds.structure("UNIT", gds.boundary(1, 0, rectangle()))
    if middle is not None:
        cells += gds.structure("MID", middle)
    path = tmp_path / name
    path.write_bytes(gds.library(cells + gds.structure("TOP", top)))
    layout = Layout(str(path))
    layout.read_layer(1, 0)
    return layout.core


def reference(core, codes):
    """The placement columns of the stored body, from the layout's own tables."""
    tops = getattr(core, "chosen_top_cells", None)
    if not tops:
        return None
    cell, code, ortho, ident = codes
    out = {"cell_count": int(core.cell_count), "tops": np.ascontiguousarray(list(tops), dtype=np.int64)}
    for prefix, table in (("s", core.instance_columns()), ("a", core.array_instance_columns())):
        ref = np.ascontiguousarray(table["ref_cell_trans_id"], dtype=np.int64)
        parent = np.ascontiguousarray(table["parent_cell_trans_id"], dtype=np.int64)
        if not (_kernel.p7_all_equal(_kernel.p7_take(ortho, ref), 1)
                and _kernel.p7_all_equal(_kernel.p7_take(ident, parent), 1)):
            return None
        out[prefix + "_parent"] = _kernel.p7_take(cell, parent)
        out[prefix + "_child"] = _kernel.p7_take(cell, ref)
        out[prefix + "_code"] = _kernel.p7_take(code, ref)
        out[prefix + "_x"] = np.ascontiguousarray(table["x"], dtype=np.int64)
        out[prefix + "_y"] = np.ascontiguousarray(table["y"], dtype=np.int64)
    for key, name in (("a_cols", "columns"), ("a_rows", "rows"), ("a_cx", "col_step_x"), ("a_cy", "col_step_y"),
                      ("a_rx", "row_step_x"), ("a_ry", "row_step_y")):
        out[key] = np.ascontiguousarray(core.array_instance_columns()[name], dtype=np.int64)
    return out


def values(column):
    return column.export() if hasattr(column, "export") else np.asarray(column)


CASES = {
    "plain": (gds.sref("UNIT", 5, 7) + gds.aref("UNIT", 100, 0, 3, 2, 50, 40), None),
    "mirrored": (gds.sref("UNIT", 5, 7, reflect=True) + gds.aref("UNIT", 0, 0, 2, 2, 30, 30, angle=90.0), None),
    "magnified": (gds.sref("UNIT", 0, 0) + gds.sref("UNIT", 100, 0, mag=2.0), None),
    "slanted": (gds.sref("UNIT", 0, 0, angle=45.0), None),
    "rotated frame": (gds.sref("MID", 0, 0, angle=90.0), gds.sref("UNIT", 10, 0)),
    "nested identity": (gds.sref("MID", 0, 0) + gds.aref("MID", 500, 0, 2, 1, 200, 0), gds.sref("UNIT", 10, 0)),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_placement_columns_match_the_stored_body(tmp_path, case):
    top, middle = CASES[case]
    core = make_core(tmp_path, case.replace(" ", "_") + ".gds", top, middle)
    codes = _cpphier_tables.variant_codes(core)
    want = reference(core, codes)
    got = _cpphier_tables.placement_columns(core, codes)
    assert (got is None) == (want is None)
    if want is None:
        assert case in ("magnified", "slanted")
        return
    assert case in ("plain", "mirrored", "nested identity", "rotated frame")
    assert sorted(got) == sorted(want)
    for key in want:
        np.testing.assert_array_equal(values(got[key]), np.asarray(want[key]), err_msg=key)
