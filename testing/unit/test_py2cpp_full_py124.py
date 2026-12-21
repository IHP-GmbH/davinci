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
"""The interaction map, dominators and the group merge entry against their 67173255 bodies (PY124).

``segment_min`` / ``segment_max`` (a NumPy cast of the kernel's answer and ``np.iinfo``)
had no caller at 67173255 and have none now: removed. ``pairs_to_csr``,
``connected_labels``, ``group_csr``, ``lca2``, ``group_dominator`` and
``combine_dominators`` were uncalled thin wrappers too (one kernel call each; the kernels
are tested directly in test_py2cpp_full_cy49): removed as dead code.

``dominator_tree``, ``plan_dominators``, ``single_interaction_group``, ``interaction_map``
and ``Mixin.merge_interaction_groups`` are interface: the argument checks in the base's
words, the plan cache, routing on the layout's placement table, one compiled call each,
the answer's columns exported as views. Since 67173255 only the map's frames stay native.

The interaction maps, groups and group merges (all, one group, a coverage stratum, a
selection past the groups, a refused selection, an edge layer) run on overlapping arrays,
images apart and abutting rows, int32 and int64, then with the four module bodies of
67173255 patched in and the entry compared bare: equal columns or errors.
"""
import inspect

import klayout.db as kdb
import numpy as np
import pytest

from davinci import _kernel, _port_p5_cmds as P5
from davinci._port_p5_cmds import host
from davinci.cpproute import CppLayer

import _selection_scenes as scenes

pytestmark = pytest.mark.host


# ----------------------------------------------------- the 67173255 bodies, verbatim

def dominator_tree(par, chi, n, root, level):
    """Build a placement DAG's dominator tree in C++.

    Returns
    -------
    tuple
        Immediate dominators and tree depths.
    """
    if len(level) != n:
        raise ValueError("dominator tree: level count differs from node count")
    idom, depth = _kernel.port_p5_dominators(host(par), host(chi), host(level), root)
    return idom, depth


def plan_dominators(plan):
    """Cache the compiled tree for a layout plan.

    Returns
    -------
    tuple
        Immediate dominators and tree depths.
    """
    got = plan.get("_dominators")
    if got is None:
        got = dominator_tree(plan["e_parent"], plan["e_child"], plan["n_cells"],
                             plan["top"], plan["level"])
        plan["_dominators"] = got
    return got


def single_interaction_group(pid_1, pid_2, n, level=None, cell=None,
                             top=None, cell_level=None, device=None,
                             idom=None, depth=None):
    """Build adjacency, partition and resolution frames in one C++ call.

    Parameters
    ----------
    device : object, optional
        Accepted for the callers that still pass it; the table is always
        built on the host.

    Returns
    -------
    dict
        The complete interaction group table, NumPy columns (None where
        the call had no column to give).
    """
    del device
    result = _kernel.port_p5_interaction_groups(
        host(pid_1), host(pid_2), n, host(level), host(cell), top,
        host(cell_level), host(idom), host(depth))
    result["indices"] = host(pid_2)
    return dict(result)


def interaction_map(layer, halo, side=None):
    """Read a stored layer's native pair, lattice and relative-frame map.

    Returns
    -------
    tuple or None
        The native result, or None when the hierarchy index refuses it.
    """
    from davinci import _cpphier_tables
    from davinci._cppresolve import _stored

    if not _stored(layer):
        return None
    core = layer._layout
    try:
        codes = _cpphier_tables.variant_codes(core)
        hier = _cpphier_tables.placement_columns(core, codes)
        if hier is None:
            return P5._retained_interaction_map(layer, halo, side)
        if len(hier["tops"]) != 1:
            return P5._retained_interaction_map(layer, halo, side)
        top = int(hier["tops"][0])
        rows = _cpphier_tables.driver_rows(layer, "deep", codes, top)
        if rows is None:
            return None
        return _kernel.port_p5_interaction_map(
            hier, rows, top, halo, threads=1,
            placements=_cpphier_tables.placement_table(core, hier), side=host(side))
    except (AttributeError, ValueError):
        return None


def ref_merge_interaction_groups(self, select=None, overlap=1):
    """Run the native group lift and grouped union.

    Returns
    -------
    dict
        Merged ring columns, resolution variants and group ids.
    """
    self._check()
    self._require("polygon")
    got = P5.merge_interaction_groups(self, select, overlap)
    if got is None:
        raise NotImplementedError("interaction group merge: native map attribution or exact group union unavailable")
    from davinci.cpproute import count_route

    P5._retain_group_merge(self, got)
    count_route("merge_interaction_groups")
    return {name: P5.interface_view(value) for name, value in got.items()}  # loop-ok: columns


MODULE = {"dominator_tree": dominator_tree, "plan_dominators": plan_dominators,
          "single_interaction_group": single_interaction_group, "interaction_map": interaction_map}
CURRENT_MERGE = inspect.unwrap(vars(P5.Mixin)["merge_interaction_groups"])


# ----------------------------------------------------- scenes, data and the comparison

def interaction_scene(tmp_path, kind, width):
    """A LEAF box (or two abutting) placed so that its images overlap, abut or stand apart."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    top, leaf, mid = layout.create_cell("TOP"), layout.create_cell("LEAF"), layout.create_cell("MID")
    shapes = leaf.shapes(layout.layer(1, 0))
    shapes.insert(kdb.Box(0, 0, 20, 10))
    mid.insert(kdb.CellInstArray(leaf.cell_index(), kdb.Trans()))
    if kind == "overlap":       # pitch 10 under a 20-wide box; and one mirrored copy alone
        top.insert(kdb.CellInstArray(mid.cell_index(), kdb.Trans(), kdb.Vector(10, 0), kdb.Vector(0, 100), 3, 1))
        top.insert(kdb.CellInstArray(mid.cell_index(), kdb.Trans(0, True, 0, 500)))
    elif kind == "abutting":    # two abutting rows per image, images abutting in a 2 x 2 array
        shapes.insert(kdb.Box(20, 0, 40, 10))
        top.insert(kdb.CellInstArray(leaf.cell_index(), kdb.Trans(), kdb.Vector(40, 0), kdb.Vector(0, 10), 2, 2))
    else:                       # images apart: no interaction
        top.insert(kdb.CellInstArray(leaf.cell_index(), kdb.Trans(), kdb.Vector(100, 0), kdb.Vector(0, 100), 3, 1))
    if width == 64:
        top.shapes(layout.layer(99, 0)).insert(kdb.Box(1 << 30, 0, (1 << 30) + 10, 10))
    path = tmp_path / (f"{kind}.oas" if width == 64 else f"{kind}.gds")
    layout.write(str(path))
    return path


def data_of(value):
    """A command's answer as comparable data: tables and dicts by column, columns as (dtype, values)."""
    if isinstance(value, P5.PairTable):
        names = ("pid_1", "pid_2", "aref", "dcol", "drow", "cell") if value._lattice else ("pid_1", "pid_2")
        return {name: data_of(getattr(value, name)) for name in names}  # loop-ok: the schema
    if isinstance(value, dict):
        return {name: data_of(item) for name, item in value.items()}  # loop-ok: the columns
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    array = np.asarray(value)
    return (array.dtype.str, array.tolist())


def _calls(merge, layout):
    """This package's commands on one opened scene; the merge entry bare from ``merge``."""
    layer = layout.read_layer(1, 0)
    adopted = CppLayer.adopt(layer)

    def merged(**options):
        return lambda: data_of(merge(adopted, **options))
    return {
        "pairs": lambda: data_of(layer.find_polygon_interactions()),
        "lattice": lambda: data_of(layer.lattice_interactions_array),
        "groups": lambda: data_of(layer.find_interaction_groups()),
        "merge": merged(),
        "merge group 0": merged(select=0),
        "merge overlap 2": merged(overlap=2),
        "merge past the groups": merged(select=[99]),
        "merge a word": merged(select="x"),
        "merge edges": lambda: data_of(merge(CppLayer.adopt(layer.to_edges()))),
    }


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("kind", ["overlap", "abutting", "apart"])
def test_the_maps_and_group_merges_answer_as_the_reference(tmp_path, monkeypatch, kind, width):
    path = interaction_scene(tmp_path, kind, width)
    with monkeypatch.context() as patch:
        counts = scenes.spy(patch, P5, tuple(MODULE))
        mine = scenes.calls_outcomes(path, lambda layout: _calls(CURRENT_MERGE, layout))
    with monkeypatch.context() as patch:
        for name, body in MODULE.items():  # loop-ok: four bodies
            patch.setattr(P5, name, body)
        theirs = scenes.calls_outcomes(path, lambda layout: _calls(ref_merge_interaction_groups, layout))
    assert mine == theirs
    assert mine["merge a word"] == ("raised", "TypeError", "new(): invalid data type 'str'")
    assert mine["merge edges"][0] == "raised"
    assert mine["groups"][0] == "value" and mine["merge"][0] == "value", mine
    assert counts["single_interaction_group answered"] >= 1 and counts["plan_dominators answered"] >= 1, counts
    assert counts["interaction_map answered"] >= 1, counts
    if kind == "overlap":
        assert len(mine["pairs"][1]["pid_1"][1]) + len(mine["lattice"][1]["pid_1"][1]) > 0


def test_the_dominator_tree_refuses_a_level_column_of_another_length():
    for body in (P5.dominator_tree, dominator_tree):  # loop-ok: two bodies
        with pytest.raises(ValueError, match="level count differs from node count"):
            body([0], [1], 2, 0, [0])


def test_the_removed_helpers_are_gone():
    assert not hasattr(P5, "segment_min") and not hasattr(P5, "segment_max")
    gone = ("pairs_to_csr", "connected_labels", "group_csr", "lca2", "group_dominator", "combine_dominators")
    assert not [name for name in gone if hasattr(P5, name)]  # loop-ok: six names
