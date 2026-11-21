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
"""The deep merge under bending placements: the cluster pass (``hier/bent_merge.hpp``), fed whole-column."""
from __future__ import annotations

import numpy as np

#: Deep merges under bending placements answered by the cluster pass (``hier/bent_merge.hpp``), and the pass's
#: counts summed over them, since load (for the tests; ``stats`` holds ``_kernel.bent_merge``'s keys).
BENT_MERGES = {"cluster_pass": 0, "stats": {}}


def merges_in_clusters(layer):
    """Whether the receiver's deep merge is the cluster pass's (:func:`host_merged_in_clusters`).

    Parameters
    ----------
    layer : Layer
        A route receiver (its ``_source`` the product layer) or a product
        polygon layer.

    Returns
    -------
    bool
        True on a CPU run for a deep polygon layer whose retained plan
        bends a placement over its own rows -- the case
        ``_cppcmds._host_deep_merged`` hands to the pass.

    Notes
    -----
    WHY merged() ASKS: such a layer is merged in its cells, where a merge
    that projected it would place every image first -- the flat region a
    routed ``merged()`` keeps as its view (``_port_p2_cmds._routed_merge_view``),
    which is the whole layer flattened: 18.3 M points and 231 s on a
    photonics layer of 3,617 rows whose deep merge needs neither. The view
    is then built by a routed command that reads the merged region, when it
    asks. The plan is the one the merge reads (``_cppresolve.operand_plan``,
    a pruned copy of the placement columns; about a millisecond).
    """
    from davinci import _cppresolve, flatness
    from davinci._runcontext import device_word
    from davinci.placement import can_flatten_natively

    source = getattr(layer, "_source", None)
    if source is None:
        source = layer
    core = getattr(source, "_layout", None)
    if device_word() != "cpu" or core is None or not can_flatten_natively(core) \
            or not flatness.prefers_deep(source):
        return False
    return not _cppresolve.operand_plan(source).get("_regular", True)


def host_merged_in_clusters(layer):
    """A deep layer under bending placements merged cluster by cluster, level by level, in C++; or None.

    Parameters
    ----------
    layer : Layer
        A deep polygon layer whose plan bends a placement (off the quarter
        turn or magnified).

    Returns
    -------
    Layer or None
        A deep-generated owner: every cluster's merged polygons in the frame
        of the cell where it is a root, attributed to that cell, so a
        consumer places them. None when a row is not held in its cell's
        identity frame.

    Notes
    -----
    THE CLUSTER PASS (``_kernel.bent_merge``): each cell's rows merged in
    its frame; the children's merged clusters placed into each parent with
    one rounding per level and merged there where they meet; a cluster that
    meets nothing in any placement stays in its own cell. Touching and
    overlapping images are compiled too -- they were the preserved deep
    merge's (tag v1.2.0: ``python/davinci/_command_bodies/layer.py``
    ``_merged_deep``, ``hier/merge.py`` ``merge_groups``), which
    differs from the reference where images meet at a vertex. The
    placements go over as columns (:func:`_bent_placements`). Memory: the
    rows once more, the clusters' polygons at each level, the answer.
    """
    from davinci import _kernel, flatness
    from davinci._native_builders import host_deep_generated
    from davinci.cpproute import _key
    from davinci.placement import host_plan

    core = layer._layout                             # noqa: SLF001
    plan = host_plan(core)
    variants = flatness.host_variant_per_row(layer)
    if variants is None:
        return None
    variants = np.asarray(variants, dtype=np.int64)
    cells = _kernel.facade_column(plan["cell_of"], "int64", rows=variants)
    if not _kernel.facade_equal(_kernel.facade_column(plan["ident"], "int64", rows=cells), variants):
        return None
    x, y, sizes, _offsets = layer._host_row_vertices()  # noqa: SLF001
    columns, instance = _bent_placements(core, plan)
    stream, ring_cell, stats = _kernel.bent_merge(
        _key(layer), x, y, np.asarray(sizes, dtype=np.int64), cells, *columns, int(plan["n_cells"]),
        instance=instance)
    BENT_MERGES["cluster_pass"] += 1
    for name, value in stats.items():  # loop-ok: the pass's few counts
        BENT_MERGES["stats"][name] = BENT_MERGES["stats"].get(name, 0) + value
    stream = (stream[0].astype(x.dtype), stream[1].astype(x.dtype), stream[2])
    return host_deep_generated(layer, plan, stream, ring_cell)


def _bent_placements(core, plan):
    """The plan's placements as the cluster pass reads them: one row each, in the order they were read.

    Parameters
    ----------
    core : davinci._core.Layout
        The opened layout.
    plan : dict
        Its host plan (:func:`davinci.placement.host_plan`).

    Returns
    -------
    tuple
        ``((parent, child, angle, magnification, mirror, dx, dy), instance)``
        columns, ``instance`` the placement each row comes from (the read
        instance's id: every member of one array shares it): the parent and
        child cells, the placement's own linear part (the child variant's
        taken relative to the parent variant's), and the displacement in the
        parent's frame. One parent variant per parent cell (every variant of
        a cell places the same children). An array's members are expanded,
        member by member in member order; rows are sorted by the instance's
        read order (``instance_id``), then member. All whole-column.
    """
    from davinci import _kernel

    live = plan["_tree"].live_rows()
    s_live, a_live = (None, None) if live is None else live
    ins, arr = core.instance_columns(), core.array_instance_columns()
    return _kernel.facade_bent_placements(
        plan, _kernel.p7_take(ins["instance_id"], s_live),
        _kernel.p7_take(arr["instance_id"], a_live))


def _array_members(plan):
    """The plan's arrays expanded member by member (member m: column m // rows, row m % rows), whole-column.

    Parameters
    ----------
    plan : dict
        A host plan.

    Returns
    -------
    tuple
        ``(which, member, dx, dy)``: per member its array row, its index in
        the array, and its displacement in the parent's frame (int64).
    """
    from davinci import _kernel

    return _kernel.facade_array_members(plan)
