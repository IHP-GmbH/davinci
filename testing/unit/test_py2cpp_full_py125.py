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
"""The retained map, the group partition and the group merge against their 67173255 bodies (PY125).

``merge_interaction_groups`` cast the merged rings to the layer's width with NumPy astype
(wrapping silently past int32); ``frame_run_width`` now does it natively (the column
itself when already at the width; narrowed and checked otherwise). ``_retained_interaction_map``
and ``interaction_groups`` are interface (routing on the plan, one compiled call per
step); ``BufferTable`` and ``PairTable`` expose native columns as views (``np.asarray``,
``.view``: no computation) and are byte-identical to 67173255.

The maps, groups and merges of test_py2cpp_full_py124 (plus images placed off the quarter
turn, where the retained map answers) run at int32 and int64 with the three module bodies
of 67173255 patched in: equal columns, dtypes included, or errors; spies show each ran.
"""
import klayout.db as kdb
import numpy as np
import pytest

from davinci import _kernel, _port_p5_cmds as P5
from davinci._port_p5_cmds import _group_selection, host, plan_dominators, single_interaction_group, threads

import _selection_scenes as scenes
from test_py2cpp_full_py124 import CURRENT_MERGE, _calls, interaction_scene

pytestmark = pytest.mark.host


# ----------------------------------------------------- the 67173255 bodies, verbatim

def _retained_interaction_map(layer, halo, side):
    """Pass the full plan to the compiled operand-retained map adapter.

    Returns
    -------
    tuple or None
        Native columns for stored operands, including general placement frames.
    """
    from davinci.placement import host_plan

    plan = host_plan(layer._layout)
    x, y, sizes, _offsets = layer._host_row_vertices()
    return _kernel.port_p5_retained_interaction_map(
        plan, x, y, sizes, layer.polygon_array.cell_trans_id,
        halo, threads=threads(), side=host(side), original_array_ids=not halo and side is None)


def interaction_groups(layer):
    """Build and raise the complete stored-row partition in C++.

    Returns
    -------
    dict
        Native group CSR and resolution frames.
    """
    from davinci.placement import host_plan

    ia = layer.find_polygon_interactions()
    plan = host_plan(layer._layout)
    idom, depth = plan_dominators(plan)
    cells = _kernel.port_p5_gather(plan["cell_of"], layer.polygon_array.cell_trans_id)
    groups = single_interaction_group(
        host(ia.pid_1), host(ia.pid_2), layer.size, cell=cells, top=plan["top"], cell_level=plan["level"], idom=idom, depth=depth)
    lat = layer.lattice_interactions_array
    groups["top_cell"] = _kernel.port_p5_raise_groups(
        groups["top_cell"], groups["group_of"], host(lat.pid_1), host(lat.pid_2), host(lat.cell), idom, depth)
    groups["top_level"] = _kernel.port_p5_gather(plan["level"], groups["top_cell"])
    return groups


def merge_interaction_groups(layer, select=None, overlap=1):
    """Lift and merge hierarchical groups using the shared native transforms.

    Returns
    -------
    dict or None
        Compiled geometry, or None for unsupported attribution or crossing snaps.

    Notes
    -----
    Retained regular maps and ordinary singleton rings use native columns.
    Group unions use the shared exact compiled geometry engine for axial and
    sloped contours. None -- which the command refuses -- where the native
    map cannot preserve attribution or a counted union's source crossings
    are fractional.
    """
    from davinci._cppresolve import _stored
    from davinci.placement import host_plan

    if not _stored(layer):
        return None
    groups = layer.find_interaction_groups()
    plan = host_plan(layer._layout)
    selected = _group_selection(select, len(groups["group_ptr"]) - 1)
    x, y, sizes, _offsets = layer._host_row_vertices()
    x, y, sizes, pid = _kernel.port_p5_lift_groups(
        plan, x, y, sizes, layer.polygon_array.cell_trans_id,
        host(groups["group_of"]), host(groups["top_cell"]), selected, threads=threads())
    result = _kernel.port_p5_merge_groups(
        x, y, sizes, pid, host(groups["group_of"]), host(groups["top_cell"]), plan["ident"],
        selected, overlap=int(overlap), threads=threads())
    if result is None:
        return None
    result["x"] = result["x"].astype(x.dtype, copy=False)
    result["y"] = result["y"].astype(y.dtype, copy=False)
    return result


MODULE = {"_retained_interaction_map": _retained_interaction_map, "interaction_groups": interaction_groups,
          "merge_interaction_groups": merge_interaction_groups}


def rotated_scene(tmp_path, width):
    """Two overlapping images of a LEAF box, one turned by 30 degrees: a general placement."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    top, leaf = layout.create_cell("TOP"), layout.create_cell("LEAF")
    leaf.shapes(layout.layer(1, 0)).insert(kdb.Box(0, 0, 20, 10))
    for trans in (kdb.ICplxTrans(1, 30, False, 0, 0), kdb.ICplxTrans(1, 0, False, 10, 0)):  # loop-ok: two
        top.insert(kdb.CellInstArray(leaf.cell_index(), trans))
    if width == 64:
        top.shapes(layout.layer(99, 0)).insert(kdb.Box(1 << 30, 0, (1 << 30) + 10, 10))
    path = tmp_path / ("rotated.oas" if width == 64 else "rotated.gds")
    layout.write(str(path))
    return path


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("kind", ["overlap", "abutting", "apart", "rotated"])
def test_the_groups_and_merges_answer_as_the_reference(tmp_path, monkeypatch, kind, width):
    path = rotated_scene(tmp_path, width) if kind == "rotated" else interaction_scene(tmp_path, kind, width)
    with monkeypatch.context() as patch:
        counts = scenes.spy(patch, P5, tuple(MODULE))
        mine = scenes.calls_outcomes(path, lambda layout: _calls(CURRENT_MERGE, layout))
    with monkeypatch.context() as patch:
        for name, body in MODULE.items():  # loop-ok: three bodies
            patch.setattr(P5, name, body)
        theirs = scenes.calls_outcomes(path, lambda layout: _calls(CURRENT_MERGE, layout))
    assert mine == theirs
    assert counts["interaction_groups answered"] >= 1, counts
    if kind != "rotated":
        assert counts["merge_interaction_groups answered"] >= 1, counts
        run_width = np.dtype(np.int32 if width == 32 else np.int64).str
        merged = mine["merge"][1]
        assert merged["x"][0] == merged["y"][0] == run_width, merged["x"][0]
    else:
        assert counts["_retained_interaction_map answered"] >= 1, counts  # the general placement's map
