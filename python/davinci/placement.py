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
"""The layout's placement tree, and the flatten that walks it, in C++.

WHAT MOVED. The cell-graph half of a flatten -- longest-path levels, the
settled top, which cells the top reaches, how often each cell appears
flat, which subtrees carry a layer -- and the expansion of a layer's
rings into its flat projection run in the core
(``src/core/hierarchy/placement_tree.cpp``): one walk over the open's
own tables. The tree views the placement rows rather than copying them,
and the flatten writes each flat vertex once, straight into the numpy
column it is returned in, with the ring already clockwise.

WHAT STAYS. The plan dict every deep consumer reads keeps its keys and
values; it is assembled from the tree (:func:`host_plan`), once per
LAYOUT instead of once per layer.

THE TREE IS HOST MEMORY, and so is everything handed to it and answered
by it: numpy columns, read in place through raw pointers.

ONE TREE PER LAYOUT, kept on the core object (``_tree_cache``) and rebuilt
only when the run's coordinate width or the chosen top changes. The plan is
rebuilt when the variant registry grows (a layer read adds the identity
variants of the cells it finds content in), carrying over the layout-level
caches consumers hang on it.
"""
from __future__ import annotations

import numpy as np

__all__ = ["layout_tree", "native_flatten", "can_flatten_natively",
           "route_projection"]


def _chosen_top(core) -> int:
    """The top the open settled on, as the tree takes it.

    Parameters
    ----------
    core : davinci._core.Layout
        The opened layout.

    Returns
    -------
    int
        The chosen cell, or -1 when the graph decides.

    Raises
    ------
    RuntimeError
        If the choice names several cells: duplicate names cannot root
        one flatten.
    """
    chosen = getattr(core, "chosen_top_cells", None)
    if not chosen:
        return -1
    if len(chosen) != 1:
        raise RuntimeError(
            f"flatten: the chosen top names {len(chosen)} cells, "
            "and duplicate names cannot root one flatten")
    return int(chosen[0])


def _host_column(col):
    """One layer column as a contiguous host numpy array, for the core.

    Parameters
    ----------
    col : array
        A layer column: a numpy view of the store or an owned column.

    Returns
    -------
    numpy.ndarray
        The same values, uncopied where they already are a numpy array.
    """
    return np.asarray(col)


def layout_tree(core):
    """The layout's placement tree, built once and kept on the core.

    Parameters
    ----------
    core : davinci._core.Layout
        The opened layout.

    Returns
    -------
    davinci._core.PlacementTree
        The tree for the layout's current top and coordinate width.

    Notes
    -----
    The tree is rebuilt only when the top or the store's width changes.
    Its non-orthogonal matrix entries are the core's own
    (``davinci._core.linear_entries``), the same numbers every variant
    matrix of the run is built from, so nothing is computed here.
    """
    from davinci._core import PlacementTree

    top = _chosen_top(core)
    cache = core._tree_cache
    if cache is not None and cache["top"] == top \
            and cache["tree"].matches_store:
        return cache["tree"]
    tree = PlacementTree(core, top)
    core._tree_cache = {"tree": tree, "top": top}
    return tree


def host_cell_counts(core, variants):
    """Each variant's cell and each cell's flat multiplicity, in numpy.

    Parameters
    ----------
    core : davinci._core.Layout
        The opened layout (:func:`can_flatten_natively`).
    variants : numpy.ndarray
        int64 variant ids the caller will look up (to know the column covers them).

    Returns
    -------
    cell_of : numpy.ndarray
        int64 cell per variant id.
    multiplicity : numpy.ndarray
        int64 count per cell in the flat projection; the top cell is one.

    Notes
    -----
    THE PLAN'S ``cell_of`` AND ``_flat_multiplicity``, read where they come
    from, with no plan built: the variant table (``cell_trans_columns``) and the placement tree
    (``PlacementTree.multiplicity``). The tree is the one :func:`layout_tree`
    keeps. The cell column is kept on the layout's cache and re-read only
    when a variant id runs past it (the registry grows as layers are read,
    and never renumbers). Memory: 8 B per variant and per cell.
    """
    layout_tree(core)
    cache = core._tree_cache
    cell_of = cache.get("host_cell_of")
    need = int(core.cell_trans_columns()["cell"].shape[0])
    if cell_of is None or cell_of.shape[0] < need:
        cell_of = np.asarray(core.cell_trans_columns()["cell"]).astype(np.int64)
        cache["host_cell_of"] = cell_of
    mult = cache.get("host_multiplicity")
    if mult is None:
        mult = np.asarray(cache["tree"].multiplicity()).astype(np.int64, copy=False)
        cache["host_multiplicity"] = mult
    return cell_of, mult


def can_flatten_natively(core) -> bool:
    """Whether ``core`` is an open layout the tree can be built over.

    Parameters
    ----------
    core : object
        What a layer holds as its layout.

    Returns
    -------
    bool
        True for the core's own Layout; False for anything else (the
        stand-ins some tests hand the plan builder), which the tree's
        walk cannot read.
    """
    from davinci._core import Layout as CoreLayout

    return isinstance(core, CoreLayout)


def host_plan(core):
    """The flatten plan, assembled from the tree, as numpy columns.

    Parameters
    ----------
    core : davinci._core.Layout
        The opened layout (:func:`can_flatten_natively`).

    Returns
    -------
    dict
        The plan's per-variant columns (``cell_of``, ``matrix`` from
        ``_port_p7_cmds.variant_matrix``, ``ident``, ``ct_*``), its
        placement columns (``s_*``, ``a_*``, ``e_*``), ``level``, ``top``,
        ``n_cells`` and ``n_ct`` as numpy arrays (scalars as ints); plus
        ``_flat_multiplicity`` and ``_tree``, the tree itself.

    Notes
    -----
    WHAT THE HOST DEEP MACHINERY READS: the placement half comes from the
    core's tables and the tree (levels, live edges and rows, multiplicity),
    the variant half from the registry; nothing here is computed per row or
    per image. The tree is the one :func:`layout_tree` keeps. Cached on the
    layout's tree cache, keyed by the variant count (the registry grows as
    layers are read and never renumbers). Memory: a few columns per variant
    and per placement.
    """
    from davinci._port_p7_cmds import variant_matrix

    tree = layout_tree(core)
    cache = core._tree_cache
    ct = core.cell_trans_columns()
    key = int(ct["cell"].shape[0])
    if cache.get("host_plan") is not None and cache.get("host_plan_key") == key:
        return cache["host_plan"]
    n_cells = int(core.cell_count)
    info, matrix = variant_matrix(ct, n_cells)
    parent, child = tree.live_edges()
    plan = {"cell_of": info["cell"], "matrix": matrix, "n_cells": n_cells,
            "ident": info["ident"], "level": np.asarray(tree.levels()), "top": tree.top,
            "ct_angle": np.array(ct["angle"], copy=True), "ct_mag": np.array(ct["mag"], copy=True),
            "ct_mirror": np.array(ct["mirror"], copy=True),
            "e_parent": np.asarray(parent), "e_child": np.asarray(child), "n_ct": key,
            **_host_placements(core, info["cell"], tree.live_rows()),
            "_flat_multiplicity": np.asarray(tree.multiplicity()), "_tree": tree}
    cache["host_plan"], cache["host_plan_key"] = plan, key
    return plan


def _host_placements(core, cell_of, rows):
    """The plan's live placement columns (``s_*`` and ``a_*``) in numpy.

    Parameters
    ----------
    core : davinci._core.Layout
        The opened layout.
    cell_of : numpy.ndarray
        Each variant's cell.
    rows : tuple or None
        The tree's live single and array rows; None keeps every row.

    Returns
    -------
    dict
        The plan's single (``s_*``) and array (``a_*``) placement columns.
    """
    from davinci import _kernel

    s_live, a_live = (None, None) if rows is None else rows
    ins, arr = core.instance_columns(), core.array_instance_columns()
    ref = _kernel.p7_take(ins["ref_cell_trans_id"], s_live)
    parent = _kernel.p7_take(ins["parent_cell_trans_id"], s_live)
    a_ref = _kernel.p7_take(arr["ref_cell_trans_id"], a_live)
    a_parent = _kernel.p7_take(arr["parent_cell_trans_id"], a_live)
    out = {"s_ref_ct": ref, "s_ref_cell": _kernel.p7_take(cell_of, ref),
           "s_parent": _kernel.p7_take(cell_of, parent), "s_parent_ct": parent,
           "a_ref_ct": a_ref, "a_ref_cell": _kernel.p7_take(cell_of, a_ref),
           "a_parent": _kernel.p7_take(cell_of, a_parent), "a_parent_ct": a_parent}
    for key, name in (("s_dx", "x"), ("s_dy", "y")):  # loop-ok: fixed columns
        out[key] = _kernel.p7_take(ins[name], s_live).astype(ins[name].dtype, copy=False)
    for key, name in (("a_x", "x"), ("a_y", "y"), ("a_cols", "columns"), ("a_rows", "rows"),
                      ("a_csx", "col_step_x"), ("a_csy", "col_step_y"),
                      ("a_rsx", "row_step_x"), ("a_rsy", "row_step_y")):  # loop-ok: fixed columns
        column = _kernel.p7_take(arr[name], a_live)
        out[key] = column if key in ("a_cols", "a_rows") else column.astype(arr[name].dtype, copy=False)
    return out


def native_flatten(layer, with_source=False, window=None, host=True):
    """A polygon layer's flat projection, by the core's walk.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer whose rows carry their variant and whose layout is
        an open core layout.
    with_source : bool, optional
        Also return the stored row each flat row came from.
    window : tuple of int, optional
        ``(x0, y0, x1, y1)`` in dbu, a closed box: only the flat rows whose
        box touches it, in the same order as the full projection.
    host : bool, optional
        Kept for the callers that name it: every answer is numpy arrays,
        whatever is passed.

    Returns
    -------
    tuple of numpy.ndarray
        ``(sizes, x, y)`` -- int64 vertices per flat ring and the vertices
        at the run's width, every ring clockwise -- and the int64 source
        row with ``with_source``.

    Raises
    ------
    OverflowError
        When a flat coordinate could leave the run's width or the size
        does not fit 63 bits.
    MemoryError
        When the answer alone is bigger than the process's memory box.

    Notes
    -----
    THE PROJECTION IN THE STORE'S WINDING: every placed ring clockwise,
    a mirrored image included, in the walk's order
    (testing/unit/test_placement_tree.py, and a check over the design
    corpus). The core is given the layer's own columns as zero-copy views
    (:func:`_host_column`) and allocates nothing but the answer.
    """
    from davinci._runcontext import resolve_threads

    del host  # every answer is numpy; the keyword stays for its callers
    layer._at_run_width()
    tree = layout_tree(layer._layout)
    sizes = _host_column(layer._sizes).astype(np.int64, copy=False)
    starts = _host_column(layer._offsets)[:-1]
    owner = _host_column(layer._polygon_array.cell_trans_id)
    # The memory box (_memory_box_bytes): an answer bigger than the process
    # can ever hold is refused before it is allocated, not killed half way.
    return tree.expand(_host_column(layer._x), _host_column(layer._y),
                       starts, sizes, owner, with_source=with_source,
                       threads=resolve_threads(), window=window,
                       budget=_memory_box_bytes(), host=True)


def _memory_box_bytes():
    """The most memory this process can ever hold, in bytes.

    Returns
    -------
    int
        The tightest of the machine's physical memory, the cgroup's
        ``memory.max`` and ``settings.max_memory_gb``.

    Notes
    -----
    THE BOX, NOT WHAT IS FREE NOW: free memory on a busy host is mostly
    page cache the kernel gives back on demand, so sizing against it
    would refuse projections that fit. A projection bigger than the box
    itself can never fit -- it would end in the kernel's OOM kill (the
    server has no swap) -- and that is the one case refused here.
    """
    import os

    box = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    try:
        with open("/proc/self/cgroup", encoding="utf-8") as fh:
            path = fh.read().rsplit(":", 1)[-1].strip()
        with open(f"/sys/fs/cgroup{path}/memory.max", encoding="utf-8") as fh:
            limit = fh.read().strip()
        if limit != "max":
            box = min(box, int(limit))
    except (OSError, ValueError):
        pass
    from davinci._runcontext import memory_ceiling

    ceiling = memory_ceiling()
    if ceiling is not None:
        box = min(box, int(ceiling * (1 << 30)))
    return int(box)


#: Empty dbu left between two cells' bands in the one merge of
#: :func:`_merged_in_own_frames`: their boxes never touch, so no ring of one
#: meets a ring of another.
_BAND_GAP = 64

#: The widest span the bands of :func:`_merged_in_own_frames` may cover; past
#: it (never on a real layout) the rings are left to the top-frame merge.
_BAND_LIMIT = 1 << 58


def _exclusive_sum(counts):
    """Where each run starts when runs of ``counts`` lie back to back.

    Parameters
    ----------
    counts : numpy.ndarray
        int64 lengths.

    Returns
    -------
    numpy.ndarray
        int64, ``out[i] = counts[:i].sum()``.
    """
    from davinci import _kernel

    return _kernel.p7_starts(counts)


def _merged_in_own_frames(x, y, starts, sizes, owner, picked, cells):
    """The picked rings merged per cell, each in its cell's own frame.

    Parameters
    ----------
    x, y : numpy.ndarray
        The layer's stored vertex columns (in the frames of their cells).
    starts, sizes, owner : numpy.ndarray
        The layer's ring columns: int64 start and size, uint32 variant.
    picked : numpy.ndarray
        int64 indices of the rings to merge, every one with vertices.
    cells : numpy.ndarray
        The cell of each picked ring.

    Returns
    -------
    tuple of numpy.ndarray or None
        ``(x, y, sizes, owner, hole)`` of the merged rings -- int64
        vertices in their cells' frames, each hull clockwise followed by
        its holes as rings of their own counter-clockwise, one variant of
        the ring's cell each, and a uint8 per ring marking the holes -- or
        None when the merge's answer cannot be written as rings (a hole it
        cannot place) or the bands would be too wide: the rings then stay
        as they are.

    Notes
    -----
    ONE MERGE FOR ALL THE CELLS. Each cell's rings are moved by a whole
    number of dbu along x into a band of their own, the bands
    ``_BAND_GAP`` apart, so no two cells' rings come near each other; one
    exact merge then answers every cell at once, and each answer ring is
    moved back by its band's offset. This is each cell's own merge exactly:
    the merge rounds every crossing from integer differences of its edges'
    end points, so moving a cell by an integer moves its rounded points by
    the same integer, and clusters in different bands never meet.

    All band selection, gathering, shifts and output attribution run in
    one compiled call over the ring columns. Transient storage holds the
    picked vertices, per-ring and per-band planning columns, the merge's
    working set and its answer; there is no Python per-vertex index.

    HOLES ARE NOT STITCHED: a keyhole cut that lands on a sloped edge lands
    on the nearest grid point, and merged again in the top's frame that
    bend stays in the edge (half a dbu at most). Each hole is a ring of its
    own, marked so the projection writes it counter-clockwise.
    """
    from davinci import _kernel

    return _kernel.p7_merge_frames(x, y, starts, sizes, owner, picked, cells,
                                   _BAND_GAP, _BAND_LIMIT)


def _counter_clockwise(x, y, firsts, sizes):
    """Which rings of a stream run counter-clockwise (a hull-and-hole stream's holes).

    Parameters
    ----------
    x, y : numpy.ndarray
        int64 vertices.
    firsts, sizes : numpy.ndarray
        int64 first vertex and vertex count of each ring (every ring has
        at least three).

    Returns
    -------
    numpy.ndarray
        uint8 per ring: 1 where twice the ring's signed area is positive.

    Notes
    -----
    The area is summed in float64 about each ring's first vertex: only its
    sign is read, and a merged ring's area is never within rounding of
    zero. The native reduction preserves subtraction at the input width,
    runs over whole rings and allocates only the per-ring result.
    """
    from davinci import _kernel

    return _kernel.p7_counter_clockwise(x, y, firsts, sizes)


def _resolved_in_own_frames(tree, layer, x, y, starts, sizes, owner):
    """A layer's ring stream with its placed sloped cells merged in place.

    Parameters
    ----------
    tree : davinci._core.PlacementTree
        The layout's tree.
    layer : davinci.layer.Layer
        The layer the columns are of.
    x, y, starts, sizes, owner : numpy.ndarray
        Its stored ring columns, as :func:`route_projection` reads them.

    Returns
    -------
    tuple
        ``(x, y, starts, sizes, owner, hole)``: the same columns and None
        when no cell qualifies (no copy); otherwise every ring of a
        qualifying cell replaced by that cell's merge in its own frame
        (:func:`_merged_in_own_frames`), the rest kept, and a uint8 per ring
        marking the merge's holes (rings of their own, counter-clockwise).

    Notes
    -----
    WHY. A crossing of two sloped edges is rounded to the grid, a tie
    going down. Under a rotation or mirror "down" points another way, so a
    self-crossing ring merged in the top's frame lands its crossings on
    other grid points than the same ring merged in its cell's frame and
    then placed -- and the reference merges a placed cell's shapes in the
    cell first: it decides the crossings in the cell's frame in all eight
    orientations, even when a shape of the parent overlaps the ring, and a
    parent's edge running exactly through a crossing meets the merged
    vertex there, not the crossing (so a cell placed without a turn is
    merged first too). Merging such a cell's rings once in its own frame
    (once per CELL, not per placement) leaves the top-frame merge only
    grid points where the cell's crossings were. The cells: every cell but
    the top holding a ring with a sloped edge
    (``PlacementTree.own_frame_cells``); one placed under another angle or
    a magnification is projected vertex by vertex as before. A cell of
    rectangles and right-angle rings needs nothing: its merge rounds
    nothing.

    ONLY FOR A MERGED READ: the rows of a cell are replaced by its merged
    polygons, which is what a command over merged polygons reads anyway; a
    command over the raw rows never comes here.

    The native call selects the qualifying rows, merges their bands and
    assembles the kept row columns with the merged rings appended. It
    leaves the original vertex addressing intact for unchosen rows. With
    no qualifying nonempty row, the facade returns the original buffers.
    """
    from davinci import _kernel

    chosen = tree.own_frame_cells(x, y, starts, sizes, owner)
    got = _kernel.p7_resolve_frames(x, y, starts, sizes, owner, chosen,
                                    layer._layout.cell_trans_columns()["cell"],
                                    _BAND_GAP, _BAND_LIMIT)
    return (x, y, starts, sizes, owner, None) if got is None else got


def _stored_rings(layer):
    """The stored ring columns of a polygon layer or of a reference into one.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon owner whose rows carry their variant, or a polygon
        reference naming rows of such an owner.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y, starts, sizes, owner)`` on the host: the owner's vertex
        columns, and per ring of ``layer`` the first vertex in them, the
        vertex count (int64) and the variant (uint32).

    Notes
    -----
    A REFERENCE READS ITS OWNER'S VERTICES WHERE THEY LIE. Its rings are
    scattered through the owner's stream, and the tree reads every ring
    from its own start, so only the per-ring columns are gathered at the
    reference's index -- 20 bytes per referenced ring, no vertex copied.
    """
    base = layer._refbase()
    if base is None:
        return (_host_column(layer._x), _host_column(layer._y),
                _host_column(layer._offsets)[:-1],
                _host_column(layer._sizes).astype(np.int64, copy=False),
                _host_column(layer._polygon_array.cell_trans_id))
    from davinci import _kernel

    picked = _host_column(layer._index_ref).astype(np.int64, copy=False)
    starts = _kernel.port_p3_gather(base.offsets, picked)
    sizes = _kernel.port_p3_gather(base.sizes, picked)
    return (_host_column(base.x), _host_column(base.y),
            _host_column(starts).astype(np.int64, copy=False),
            _host_column(sizes).astype(np.int64, copy=False),
            _kernel.port_p3_gather(_host_column(base.polygon_array.cell_trans_id), picked))


def route_projection(layer, own_frame=False, windows=None):
    """A polygon layer's flat projection as the C++ route reads it.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer whose rows carry their variant and whose layout is
        an open core layout (``flatness._flattens_natively``), or a
        reference naming rows of one (:func:`_stored_rings`).
    own_frame : bool, optional
        The caller merges the projection: the rings of a placed cell
        holding sloped edges are merged in the cell's own frame first
        (:func:`_resolved_in_own_frames`).
    windows : numpy.ndarray, optional
        ``(k, 4)`` int64 closed boxes in the top's frame: only the flat
        rings whose box touches one of them are written -- a hole of an
        own-frame merge exactly when its hull is -- in the same order
        (``PlacementTree.project``'s windowed form).

    Returns
    -------
    tuple
        ``(sizes, x, y, merged_cells)``: int64 vertices per flat ring and
        the vertices at the run's width, every ring clockwise -- the rings
        :func:`native_flatten` writes, in its order, as plain numpy arrays
        (``PlacementTree.project``). With ``own_frame`` the rings of the
        resolved cells come as their merged polygons, after the others --
        each hull clockwise, then its holes as rings of their own,
        counter-clockwise (a merge or a split by reach with ``clockwise``
        reads them so) -- and ``merged_cells`` is True when some cell was
        so merged. With ``windows``, ``(sizes, x, y, merged_cells,
        rings)``: the kept rings, and how many the whole projection holds.

    Raises
    ------
    OverflowError
        When a flat coordinate could leave the run's width, or the
        projection's size does not fit 63 bits.
    MemoryError
        When the projection alone is bigger than the memory box the
        process runs in (:func:`_memory_box_bytes`).

    Notes
    -----
    THE SPAN FORM OF THE FLATTEN: the
    route's merge reads these buffers where they lie
    (``_kernel.Region.from_spans``), so between the store and the
    merged region the flat geometry exists once, at its final width.
    """
    from davinci._runcontext import resolve_threads

    layer._at_run_width()
    tree = layout_tree(layer._layout)
    x, y, starts, sizes, owner = _stored_rings(layer)
    hole = None
    if own_frame:
        x, y, starts, sizes, owner, hole = _resolved_in_own_frames(
            tree, layer, x, y, np.asarray(starts, dtype=np.int64), sizes,
            np.asarray(owner, dtype=np.uint32))
    got = tree.project(
        x, y, starts, sizes, owner, threads=resolve_threads(),
        budget=_memory_box_bytes(), hole=hole, windows=windows)
    return got[:3] + (hole is not None,) + got[3:]
