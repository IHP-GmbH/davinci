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
"""Preserved pre-port NumPy implementations for differential tests only."""
import importlib
import types
import numpy as np

# Rebound from the original module by oracle(); never used as standalone globals.
BENT_MERGES = None
CppLayer = None
SPLIT_COUNTS = None
_NEAR_BREAK_EVEN = None
_array_members = None
_bent_placements = None
_column = None
_columns = None
_host = None
_host_rectilinear = None
_kernel = None
_refuse = None
_rows_and_forks = None
_torn_sources = None
fits_int32 = None
hier = None
host = None
interface_view = None
top_variant = None
totals_batch_vertices = None


def oracle(module, name):
    """Bind the preserved body to the original module interface."""
    source = globals()[module + '__' + name]
    scope = dict(vars(importlib.import_module('davinci.' + module)))
    scope['np'] = np
    if module == '_cppbent':
        scope['_array_members'] = _cppbent___array_members
    return types.FunctionType(source.__code__, scope, name, source.__defaults__)


def _cppbent__host_merged_in_clusters(layer):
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
    core = layer._layout
    plan = host_plan(core)
    variants = flatness.host_variant_per_row(layer)
    if variants is None:
        return None
    variants = np.asarray(variants, dtype=np.int64)
    cells = np.asarray(plan['cell_of'], dtype=np.int64)[variants]
    if not np.array_equal(np.asarray(plan['ident'], dtype=np.int64)[cells], variants):
        return None
    x, y, sizes, _offsets = layer._host_row_vertices()
    columns, instance = _bent_placements(core, plan)
    stream, ring_cell, stats = _kernel.bent_merge(_key(layer), x, y, np.asarray(sizes, dtype=np.int64), cells, *columns, int(plan['n_cells']), instance=instance)
    BENT_MERGES['cluster_pass'] += 1
    for name, value in stats.items():
        BENT_MERGES['stats'][name] = BENT_MERGES['stats'].get(name, 0) + value
    stream = (stream[0].astype(x.dtype), stream[1].astype(x.dtype), stream[2])
    return host_deep_generated(layer, plan, stream, ring_cell)


def _cppbent___bent_placements(core, plan):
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
    live = plan['_tree'].live_rows()
    s_live, a_live = (None, None) if live is None else live
    ins, arr = (core.instance_columns(), core.array_instance_columns())
    i64 = np.int64
    s_pct = np.asarray(plan['s_parent_ct'], dtype=i64)
    s_rct = np.asarray(plan['s_ref_ct'], dtype=i64)
    s_id = np.asarray(_kernel.p7_take(ins['instance_id'], s_live), dtype=i64)
    s_dx = np.asarray(plan['s_dx'], dtype=i64)
    s_dy = np.asarray(plan['s_dy'], dtype=i64)
    which, member, m_dx, m_dy = _array_members(plan)
    a_id = np.asarray(_kernel.p7_take(arr['instance_id'], a_live), dtype=i64)
    pct = np.concatenate((s_pct, np.asarray(plan['a_parent_ct'], dtype=i64)[which]))
    rct = np.concatenate((s_rct, np.asarray(plan['a_ref_ct'], dtype=i64)[which]))
    order_id = np.concatenate((s_id, a_id[which]))
    order_member = np.concatenate((np.zeros(s_pct.shape[0], dtype=i64), member))
    dx = np.concatenate((s_dx, m_dx))
    dy = np.concatenate((s_dy, m_dy))
    cell_of = np.asarray(plan['cell_of'], dtype=i64)
    parent = cell_of[pct]
    lowest = np.full(int(plan['n_cells']), np.iinfo(i64).max, dtype=i64)
    np.minimum.at(lowest, parent, pct)
    keep = pct == lowest[parent]
    pct, rct, order_id, order_member, dx, dy = (col_[keep] for col_ in (pct, rct, order_id, order_member, dx, dy))
    order = np.lexsort((order_member, order_id))
    pct, rct, dx, dy, order_id = (pct[order], rct[order], dx[order], dy[order], order_id[order])
    angle = np.asarray(plan['ct_angle'], dtype=np.float64)
    mag = np.asarray(plan['ct_mag'], dtype=np.float64)
    mirror = np.asarray(plan['ct_mirror']).astype(bool)
    flip = mirror[pct]
    rel_angle = np.mod(np.where(flip, angle[pct] - angle[rct], angle[rct] - angle[pct]), 360.0)
    return ((cell_of[pct], cell_of[rct], rel_angle, mag[rct] / mag[pct], mirror[rct] != flip, dx, dy), order_id)


def _cppbent___array_members(plan):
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
    i64 = np.int64
    cols = np.asarray(plan['a_cols'], dtype=i64)
    rows = np.asarray(plan['a_rows'], dtype=i64)
    count = cols * rows
    which = np.repeat(np.arange(cols.shape[0], dtype=i64), count)
    member = np.arange(int(count.sum()), dtype=i64) - np.repeat(np.cumsum(count) - count, count)
    col, row = (member // rows[which], member % rows[which])

    def along(origin, col_step, row_step):
        """One coordinate of every member: the array's origin plus its column and row steps.

        Parameters
        ----------
        origin, col_step, row_step : str
            The plan's columns for that coordinate.

        Returns
        -------
        numpy.ndarray
            int64, one per member.
        """
        return np.asarray(plan[origin], dtype=i64)[which] + col * np.asarray(plan[col_step], dtype=i64)[which] + row * np.asarray(plan[row_step], dtype=i64)[which]
    return (which, member, along('a_x', 'a_csx', 'a_rsx'), along('a_y', 'a_csy', 'a_rsy'))


def _cppcmds___host_deep_merged(layers, rectilinear):
    """The layers' polygons merged together, deep, in C++ on a CPU run; or None.

    Parameters
    ----------
    layers : tuple of Layer
        One or two product polygon operands of one layout, one of them deep.
    rectilinear : bool
        Decline when a ring has a sloped edge (the union's contract with
        the preserved deep boolean it stands in for).

    Returns
    -------
    Layer or None
        As :func:`_host_deep_union` / :func:`_host_deep_merge` say.

    Notes
    -----
    The operands' retained plan decides (``_cppresolve.operand_plan``: the
    branches holding none of their rows dropped, every retained placement
    inspected), so a bending placement elsewhere in the layout does not
    decline. Every operand's attributed rows as one owner, resolved at halo
    zero on the exact contact map (``_cppresolve.resolved``), each resolution
    frame merged by ``_kernel.sized_per_frame`` at offset zero, the rings
    returned to the run's width and tidied by ``host_deep_generated``.
    Memory: the operands' rows once more, then the merged answer.
    """
    from davinci import _cppresolve, _kernel, flatness
    from davinci.arrays.polygon import PolygonArray
    from davinci._runcontext import device_word
    from davinci.cpproute import _key
    from davinci._native_builders import host_attributed_rows, host_deep_generated
    from davinci.layer import Layer
    from davinci.placement import can_flatten_natively
    mine = layers[0]
    core = mine._layout
    if device_word() != 'cpu' or core is None or any((other._layout is not core for other in layers)) or (not can_flatten_natively(core)) or (not any((flatness.prefers_deep(other) for other in layers))):
        return None
    plan = _cppresolve.operand_plan(*layers)
    if not plan.get('_regular', True):
        from davinci._cppbent import host_merged_in_clusters
        return None if len(layers) != 1 or rectilinear else host_merged_in_clusters(mine)
    rows = [host_attributed_rows(other, plan) for other in layers]
    if any((got is None for got in rows)) or {got[0].dtype for got in rows} != {plan['s_dx'].dtype} or (rectilinear and (not all((_host_rectilinear(*got[:3]) for got in rows)))):
        return None
    x, y, sizes, ctid = (np.concatenate(cols) for cols in zip(*rows))
    comb = Layer.from_vertices(mine.layer, mine.datatype, x, y, sizes, layout=core, polygon_array=PolygonArray(ctid.astype(np.uint32), sizes.astype(np.uint32)))
    got = _cppresolve.resolved(comb, 0)
    if got is None:
        return None
    rx, ry, rs, frame, _pid = got
    answer, out_frame, _why = _kernel.sized_per_frame(_key(mine), rx, ry, rs.astype(np.int64, copy=False), frame.astype(np.int64, copy=False), 0, 0, 0)
    if answer is None:
        return None
    stream = (answer[0].astype(rx.dtype), answer[1].astype(rx.dtype), answer[2])
    return host_deep_generated(mine, plan, stream, out_frame)


def _cppcmds___host_rectilinear(x, y, sizes):
    """Whether every edge of a host ring stream is axis-parallel.

    Parameters
    ----------
    x, y : numpy.ndarray
        The vertices.
    sizes : numpy.ndarray
        int64 vertices per ring.

    Returns
    -------
    bool
        True when each vertex shares x or y with the next one of its ring.
    """
    if not x.size:
        return True
    starts = np.zeros(sizes.shape[0] + 1, dtype=np.int64)
    np.cumsum(sizes, out=starts[1:])
    nxt = np.arange(1, x.shape[0] + 1, dtype=np.int64)
    nxt[starts[1:] - 1] = starts[:-1]
    return bool(((x == x[nxt]) | (y == y[nxt])).all())


def _cppcmds___cpp_selection(self, name, rows_handle, picked):
    """Answer a selector's handle as a reference into its receiver.

        Parameters
        ----------
        name : str
            The command.
        rows_handle : davinci._kernel.Region or davinci._kernel.Edges
            What the selector read.
        picked : same type
            What it kept: copies of some of ``rows_handle``'s rows.

        Returns
        -------
        CppLayer
            See :meth:`_cpp_reference`.

        Raises
        ------
        NotImplementedError
            When a kept row is not found in ``rows_handle``: the call then
            goes to the command's interface (:func:`_spoken_as_routed`).

        Notes
        -----
        THE ROWS ARE FOUND IN C++ (``rows_of``: one hash per receiver
        polygon, or one forward walk over the edges). A selector that
        answered its rows out of order is re-selected in order, so the
        handle's row i is always the reference's row i.
        """
    if picked is rows_handle:
        rows = np.arange(rows_handle.count(), dtype=np.int64)
    else:
        rows = rows_handle.rows_of(picked)
    if rows.size and int(rows.min()) < 0:
        raise NotImplementedError(f"{name}: a kept row is not one of the receiver's")
    if rows.size > 1 and (not bool(np.all(rows[1:] > rows[:-1]))):
        rows = np.unique(rows)
        picked = rows_handle.select(rows)
    if picked is not rows_handle and rows.size == rows_handle.count():
        picked = rows_handle
    return self._cpp_reference(name, rows_handle, rows, picked)


def _cppfilters___ring_boundary_edges(layer, region):
    """The boundary edges of a merged region, read off its rings, as an edge layer.

    Parameters
    ----------
    layer : Layer
        The polygon receiver whose merged region this is.
    region : davinci._kernel.Region
        Its merged region.

    Returns
    -------
    Layer
        One edge per vertex of every hull and every hole
        (``Region.hull_and_hole_rings``: hulls clockwise, holes wound
        against them, so the material lies on the same side of every edge
        as in ``Region.to_edges``), edge ``j`` ending at the ring's vertex
        ``j``; no keyhole cut line. The receiver's coordinate width (int64
        past int32); ``poly_id`` counts the edges, as a route edge layer's
        does.

    Raises
    ------
    OverflowError
        When the region lies past int32 and the run's coordinates are
        32-bit: no edge can hold it.

    Notes
    -----
    THE PATH THAT NEEDS NO C++ EDGE SET: those are 32-bit and each is held
    in an in-memory cache, so past int32 -- or with no room for another
    cache -- the boundary is read off the polygons' rings. A later edge
    command that needs the C++ edge set refuses a layer past int32.
    Memory: the ring stream, then five int64 columns per edge.
    """
    import numpy as np
    from davinci.arrays import EdgeArray
    from davinci.cpproute import count_route
    from davinci.layer import Layer
    source = layer.as_flat()
    width = np.dtype(source.coord_dtype)
    if width == np.int32 and (not fits_int32(region)):
        raise OverflowError(f'to_edges: layer {layer._layer}/{layer._datatype} reaches past the 32-bit coordinate range of this run (bbox {region.bbox()})')
    x, y, sizes = region.hull_and_hole_rings()
    x, y = (np.asarray(x).astype(width, copy=False), np.asarray(y).astype(width, copy=False))
    sizes = np.asarray(sizes, dtype=np.int64)
    ends = np.cumsum(sizes)
    live = sizes > 0
    prev = np.arange(x.shape[0], dtype=np.int64) - 1
    prev[(ends - sizes)[live]] = ends[live] - 1
    edges = EdgeArray(np.arange(x.shape[0], dtype=np.int64), x[prev], y[prev], x.copy(), y.copy())
    answer = Layer.from_edge_array(source, edges)
    count_route('to_edges')
    return answer


def _cpphier_polygons__sizes(layer):
    """Expose uniform vertex counts without changing any polygon row numbering.

    Returns
    -------
    numpy.ndarray
        Counts in flat row order; uniform counts are independent of order.
    """
    if not (layer._hier_usable() and hier._PARTIAL[0]) or layer._hjoin is not None or hier._HANDLE_SLOT.__get__(layer, CppLayer) is not None:
        return CppLayer.sizes.fget(layer)
    counts = layer._haudit.impl.polygon_vertex_counts(layer._hier_present())
    if layer._hpart is not None:
        counts = np.concatenate((counts, layer._hpart._cpp_region().rings()[2]))
    unique = np.unique(counts)
    if unique.size > 1:
        _refuse('sizes', 'mixed vertex counts require route row order', layer)
        return CppLayer.sizes.fget(layer)
    hier._ANSWERED['sizes'] += 1
    return np.full(layer.size, unique[0] if unique.size else 0, dtype=np.int64)


def _native_builders__attributed_columns(layer, plan):
    """A polygon receiver's rows, each with the variant whose frame it is in, or None.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon receiver -- stored owner, reference, deep-generated or
        flat-generated -- on a layout that carries hierarchy.
    plan : dict
        ``placement.host_plan``'s columns.

    Returns
    -------
    tuple or None
        ``(x, y, sizes, ctid)`` as numpy, sizes and variants int64: the
        row's own stored attribution, or the top's identity for rows that
        ARE the flat projection (``flatness._generated``, the router's own
        classifier). None when the layer has no layout or its rows carry
        no attribution.
    """
    from davinci import flatness
    if layer._layout is None:
        return None
    x, y, sizes, _offsets = layer._host_row_vertices()
    sizes = np.asarray(sizes).astype(np.int64, copy=False)
    if flatness._generated(layer):
        return (x, y, sizes, np.full(sizes.shape[0], top_variant(plan), dtype=np.int64))
    ctid = flatness.host_variant_per_row(layer)
    if ctid is None or ctid.shape[0] != sizes.shape[0]:
        return None
    return (x, y, sizes, np.asarray(ctid).astype(np.int64, copy=False))


def _port_p2_cmds___rows_near_subject(source, edges):
    """A deep argument's rows whose images touch a subject edge's box, for a small subject; or None.

    Parameters
    ----------
    source : Layer
        The argument's polygon rows.
    edges : Edges
        The subject edges.

    Returns
    -------
    tuple or None
        ``(x, y, sizes)`` of the kept images, as drawn (``route_projection``
        with ``own_frame=False`` and the edges' boxes as windows: the walk
        drops every placement no box reaches). None when the subject's edges
        pass the argument's placed rows over :data:`_NEAR_BREAK_EVEN` (the
        whole projection is then the cheaper walk), when the rows cannot be
        counted, or for an argument whose rows are its own flat columns
        (nothing to project).

    Notes
    -----
    EXACT: a raw row cuts a subject edge only at one of its vertices on the
    edge or where one of its edges crosses it, both inside the edge's box,
    so a row whose box misses every edge's box cuts nothing; the clip's
    material is the argument's whole merge, as before. WHY: GF180 PL.7_LV's
    ``nom_gate.to_edges().inside_part(comp)`` projected all of comp for a
    few gate edges (+200 MiB, 1.6 s, where 1.2.0 projected nothing).
    Memory: 32 B per subject edge for the windows, then the kept rows.
    """
    import numpy as np
    from davinci._cppcmds import _flat_row_count, projected_deep
    from davinci.placement import route_projection
    if source._lay_type != 'polygon' or not projected_deep(source):
        return None
    count, placed = (int(edges.count()), _flat_row_count(source))
    if placed is None or count * _NEAR_BREAK_EVEN > placed:
        return None
    rows = np.asarray(edges.rows(), dtype=np.int64).reshape(-1, 4)
    windows = np.column_stack((np.minimum(rows[:, 0], rows[:, 2]), np.minimum(rows[:, 1], rows[:, 3]), np.maximum(rows[:, 0], rows[:, 2]), np.maximum(rows[:, 1], rows[:, 3])))
    try:
        sizes, x, y = route_projection(source, own_frame=False, windows=windows)[:3]
    except (OverflowError, MemoryError, TypeError, ValueError) as exc:
        raise NotImplementedError(f'the flat projection is refused: {exc}') from exc
    return (x, y, sizes)


def _port_p5_cmds__fork_owner(layer, copies, k, net):
    """Wrap a torn layer's native copies in their top-cell frame.

    Returns
    -------
    Layer
        A registered deep owner carrying one net per placed ring.
    """
    import numpy as np
    from davinci.arrays.polygon import PolygonArray
    from davinci.layer import Layer
    x, y, sizes = copies['streams'][k]
    plan = copies['plan']
    variant = int(plan['ident'][int(plan['top'])])
    columns = PolygonArray(np.full(len(sizes), variant, dtype=np.uint32), np.asarray(sizes, dtype=np.uint32))
    out = Layer.from_vertices(layer.layer, layer.datatype, x, y, sizes, polygon_array=columns, layout=layer._layout)
    out._deep_rows = out._in_cells = True
    out._register(layer._layout.store, is_original=False)
    out._net, out._raw = (interface_view(net), layer._raw)
    return out


def _port_p5_cmds__attributed_rows(layer):
    """Marshal host polygon rows with their native variant attribution.

    Returns
    -------
    tuple or None
        Vertex, size and variant columns; None without host attribution.
    """
    import numpy as np
    from davinci import flatness
    from davinci.placement import host_plan
    if layer._layout is None:
        return None
    x, y, sizes, _offsets = layer._host_row_vertices()
    if flatness._generated(layer):
        plan = host_plan(layer._layout)
        variant = np.full(len(sizes), int(plan['ident'][int(plan['top'])]), dtype=np.int64)
    else:
        holder, stored = flatness._holder(layer)
        column = flatness._variant_column(holder, 'polygon', stored)
        if column is None:
            return None
        rows = layer._index_ref
        variant = np.asarray(column, dtype=np.int64) if rows is None else _kernel.port_p5_gather(host(column), host(rows))
    return (x, y, np.asarray(sizes, dtype=np.int64), variant)


def _port_p5_cmds__split_totals(stream, labels, n_comp, perimeter):
    """1.2.0's split totals of a layer the sweep refused for its sloped copies, or None.

    Parameters
    ----------
    stream : tuple
        ``(x, y, sizes)`` of the layer's copies (int32 columns read in place).
    labels : numpy.ndarray
        int64 component per copy.
    n_comp : int
        Component count.
    perimeter : bool
        Whether the boundary length is wanted.

    Returns
    -------
    tuple of numpy.ndarray or None
        int64 area and boundary length per component -- ``|M| - |S| + |B u S|``
        -- or None when the layer has no sloped copy (the sweep refused it for
        another reason) or a part refuses; the caller then merges it whole.

    Notes
    -----
    1.2.0's split of the C++ component totals: with M a component's
    Manhattan copies, B its sloped ones and S the Manhattan copies near B
    (``_kernel.component_ring_split``, 1.2.0's ``sloped_copies`` /
    ``copies_near_sloped``), its merged area is ``|M| + |B u S| - |S|`` and its
    boundary length splits the same way. The sweep answers M and S over the
    same stream (``take``), in 1.2.0's batches; the rings of B u S alone are
    merged per component (``_kernel.component_merged_totals``, read in
    place), in batches of whole components at the same budget, as 1.2.0
    batched its per-component merge. The port had
    handed the WHOLE layer to that merge once one copy was sloped: on IHP
    FMD_QNC_OpenTestChip_R1 the antenna's Ant.a rose 1.8 and 1.2 GB there
    (1.2.0: 0.1 and 0.3 GB).
    """
    import numpy as np
    x, y, sizes = stream
    sloped, near = _kernel.component_ring_split(x, y, sizes, labels)
    if not sloped.any():
        return None
    budget = totals_batch_vertices(len(x))
    zeros = np.zeros(n_comp, dtype=np.int64)
    try:
        manhattan = (sloped == 0).view(np.uint8)
        swept = _kernel.component_totals(x, y, sizes, labels, n_comp, perimeter, batch_vertices=budget, take=manhattan)
        shared = _kernel.component_totals(x, y, sizes, labels, n_comp, perimeter, batch_vertices=budget, take=near) if near.any() else (zeros, zeros)
        if isinstance(swept, str):
            swept = _kernel.component_merged_totals(x, y, sizes, labels, n_comp, perimeter, take=manhattan, batch_vertices=budget)
        if isinstance(shared, str):
            shared = _kernel.component_merged_totals(x, y, sizes, labels, n_comp, perimeter, take=near, batch_vertices=budget)
    except (ValueError, TypeError, ArithmeticError, RuntimeError, MemoryError):
        return None
    rest = sloped | near != 0
    merged = _kernel.component_merged_totals(x, y, sizes, labels, n_comp, perimeter, take=rest.view(np.uint8), batch_vertices=budget)
    SPLIT_COUNTS['calls'] += 1
    SPLIT_COUNTS['swept_rings'] += int(manhattan.sum()) + int(near.sum())
    SPLIT_COUNTS['merged_rings'] += int(rest.sum())
    area = np.asarray(swept[0]) - np.asarray(shared[0]) + np.asarray(merged[0])
    if not perimeter:
        return (area, zeros)
    return (area, np.asarray(swept[1]) - np.asarray(shared[1]) + np.asarray(merged[1]))


def connectivity___register_text(self, layer, where):
    """Place label points and build their marker rings in C++.

        Returns
        -------
        int
            Text layer registration index.
        """
    from davinci.placement import layout_tree, _memory_box_bytes
    from davinci.cpproute import _polygon_layer
    known = self._index.get(id(layer))
    if known is not None:
        return known
    labels = layer.text_array
    n = len(labels.x)
    indices = _kernel.port_p5_components([], [], n)[0]
    _sizes, x, y, source = layout_tree(layer._layout).expand(labels.x, labels.y, indices, np.ones(n, dtype=np.int64), labels.cell_trans_id, with_source=True, host=True, threads=1, budget=_memory_box_bytes())
    boxes = _polygon_layer(layer, *_kernel.port_p5_text_markers(x, y), clean=False)
    k = len(self._layers)
    self._layers.append(boxes)
    self._index[id(layer)] = self._index[id(boxes)] = k
    self._texts[k] = _kernel.port_p5_take_texts(labels.text, source, own=True)
    return k


def connectivity___violating_metal(self, layer, verdict):
    """Merge, per net, only the rows of a layer whose net the verdict marks.

        Parameters
        ----------
        layer : Layer
            The registered metal layer.
        verdict : numpy.ndarray
            One flag per net.

        Returns
        -------
        tuple
            ``((x, y, sizes), ring_net)``: the violating nets' merged rings in
            net order (the order :meth:`_native_geometry` gives them) and each
            ring's net.

        Notes
        -----
        One compiled call: the layer's per-net merge with the verdict as its
        net mask (``port/p5/geometry.cpp`` ``net_geometry_of``), so an
        unmarked net's rows are grouped but never merged; 1.2.0's deep route
        likewise merged only the violating components' metal.

        THE VIOLATING NETS' RINGS ARE TAKEN FIRST, at the stream's own width
        (one flag per ring, one byte per vertex), and only they are handed to
        the merge -- as 1.2.0's deep antenna took the violating components'
        rows before merging. The merge's binding widens every column it is given to an
        int64 copy, twice: handed the whole stream, GF180 caravel_1800c979's
        ANT.8 (13.7 M contacts) rose 1.2 GB for a few violating nets. The
        answer is the same: the merge skips an unflagged net's rings.
        """
    x, y, sizes, net = self._native_stream(self._index_of(layer, 'antenna_check'))
    sizes, net = (np.asarray(host(sizes)), np.asarray(host(net)))
    flags = np.asarray(host(verdict))
    keep = flags[net] != 0 if len(net) else np.zeros(0, dtype=bool)
    if not keep.all():
        on_vertex = np.repeat(keep, sizes)
        x, y = (np.asarray(host(x))[on_vertex], np.asarray(host(y))[on_vertex])
        sizes, net = (sizes[keep], net[keep])
    got = _kernel.port_p5_net_geometry(x, y, sizes, net, self._n_nets, False, own=True, wanted=verdict)
    return (got[0], got[1])


def connectivity___native_totals(self, layer, perimeter):
    """Measure and retain per-net totals through the compiled interface.

        Returns
        -------
        tuple
            Exact integer area and boundary length per net.

        Notes
        -----
        A deep stack measures the layer's copies per component
        (:func:`davinci._port_p5_cmds.component_totals`); a flat one sweeps
        its rows per net (:func:`davinci._port_p5_cmds.swept_totals`) and
        merges them per net only where the sweep declines or no perimeter
        is wanted.
        """
    from davinci._port_p5_cmds import component_totals, swept_totals
    k = self._index_of(layer, 'evaluate_nets')
    key = ('totals', k, perimeter)
    got = self._merged.get(key)
    if got is not None:
        return got
    kept = self._copies.setdefault('kept_totals', {}) if self._deep else {}
    previous = kept.get(k)
    if previous is not None and (previous[2] or not perimeter):
        got = (host(previous[0]), np.zeros(self._n_nets, dtype=np.int64) if previous[1] is None else host(previous[1]))
    elif self._deep:
        got = component_totals(self._copies, k, self._n_nets, self._copies['comp'], perimeter=perimeter)
        got = (host(got[0]), host(got[1]))
        kept[k] = (_column(got[0]), _column(got[1]) if perimeter else None, perimeter)
    else:
        x, y, sizes, net = self._native_stream(k)
        got = swept_totals(x, y, sizes, net, self._n_nets, True) if perimeter else None
        if got is None:
            got = self._native_geometry(layer, perimeter)[2:]
    self._merged[key] = _columns(got)
    return got


def connectivity___native_primary(self, layer, perimeter=False):
    """Keep primary rings in stable geometric order across extractions.

        Returns
        -------
        tuple
            Merged rings, their net ids, and per-net totals.
        """
    from davinci._port_p5_cmds import _HOLD_PRIMARY
    k = self._index_of(layer, 'evaluate_nets')
    held = self._copies.get('primary_rings', {}).get(k) if self._deep and _HOLD_PRIMARY[0] else None
    if held is None:
        stream, net, _area, _boundary = self._native_geometry(layer, False)
        order = _kernel.port_p5_ring_order(*stream, np.zeros(len(net), dtype=np.int64))
        stream = _kernel.port_p5_take_rings(*stream, order)
        net = _kernel.port_p5_gather(net, order)
        held = {'stream': _columns(stream), 'net': _column(net), 'area': _column(_kernel.port_p5_ring_areas(*stream))}
        if self._deep:
            plan = self._copies['plan']
            held['ctid'] = _column(np.full(len(net), int(plan['ident'][int(plan['top'])]), dtype=np.int64))
            if _HOLD_PRIMARY[0]:
                self._copies.setdefault('primary_rings', {})[k] = held
    totals = self._native_totals(layer, perimeter)
    if self._deep:
        self._copies.setdefault('carried_layers', set()).add(k)
    return (held['stream'], host(held['net']), *totals)


def cppnets___rows_and_forks(dense, sources, counts, cbounds, per_copy=()):
    """Per layer: a net per stored row, or per copy where a row is torn.

    Parameters
    ----------
    dense : numpy.ndarray
        int64 net per copy, all layers' copies in registration order.
    sources : list
        Per layer: int64 stored row per copy, or None when the copies are
        the rows themselves.
    counts : list of int
        Stored rows per layer.
    cbounds : list of int
        First copy of each layer, the total last.
    per_copy : collection of int, optional
        Layers answered per copy whatever their rows' nets: every row is
        marked torn (a cover, whose stored rows are not its product rows).

    Returns
    -------
    list of numpy.ndarray
        Per layer: int64 net per stored row (0 for a row with no copy),
        or -- for a layer with a torn row -- int64 net per copy.
    numpy.ndarray
        Bool per stored row of the stack: its copies are in more than one
        net.

    Notes
    -----
    No sort: each row takes the net of one of its copies (a scatter), and
    a row is torn when some copy disagrees with it. O(copies).
    """
    from davinci import _kernel
    labels, torn = ([], [])
    for k, src in enumerate(sources):
        mine = dense[cbounds[k]:cbounds[k + 1]]
        if src is None:
            labels.append(mine)
            torn.append(np.zeros(counts[k], dtype=bool))
            continue
        row_net, split = _kernel.port_p5_rows_and_forks(mine, src, counts[k], k in per_copy)
        torn.append(split)
        labels.append(row_net if _kernel.port_p5_all_equal(split, 0) else mine)
    return (labels, _kernel.port_p5_concat(torn, boolean=True))


def cppnets___relabelled(old_labels, old_copies, net_of_old, dense, cbounds, new, covers=()):
    """Every layer's labels and torn rows after an extension.

    Parameters
    ----------
    old_labels : list of numpy.ndarray
        The earlier labels per layer (per row, or per copy where torn).
    old_copies : dict
        The earlier ``copies`` (``bounds``, ``cbounds``,
        ``torn_sources``).
    net_of_old : numpy.ndarray
        int64 new net of each earlier net.
    dense : numpy.ndarray
        int64 new net per copy of the whole stack.
    cbounds : list of int
        The new copy bounds.
    new : tuple of list
        ``(streams, sources, counts, inputs)`` of the new layers.
    covers : collection of int, optional
        The registration indices of the covers in the whole stack
        (:func:`_covers_of`).

    Returns
    -------
    tuple
        Labels per layer (as :func:`_rows_and_forks`), bool torn per row of
        the stack, and the torn layers' sources (:func:`_torn_sources`).

    Notes
    -----
    A ROW STAYS WHOLE WHEN NETS MERGE, so an earlier untorn layer's labels
    are only renamed; a torn layer's copies are read again, since its rows
    may have become whole (their nets merged into one). A COVER is answered
    per copy here too, earlier or new, exactly as :func:`stack_nets` answers
    it: its stored rows are not the rows its product readers see, so none
    of them is ever whole.
    """
    old_cb, old_sources = (old_copies['cbounds'], old_copies['torn_sources'])
    from davinci import _kernel
    old_bounds = _host(old_copies['bounds'])
    old_counts = [int(b) - int(a) for a, b in zip(old_bounds[:-1], old_bounds[1:])]
    labels, torn, sources = ([], [], {})
    for k, lab in enumerate(old_labels):
        if k not in old_sources:
            labels.append(_kernel.port_p5_gather(net_of_old, _host(lab)))
            torn.append(np.zeros(old_counts[k], dtype=bool))
            continue
        got, split = _rows_and_forks(dense[old_cb[k]:old_cb[k + 1]], [old_sources[k]], [old_counts[k]], [0, old_cb[k + 1] - old_cb[k]], (0,) if k in covers else ())
        labels += got
        torn.append(split)
        if not _kernel.port_p5_all_equal(split, 0):
            sources[k] = old_sources[k]
    n_prev = len(old_labels)
    new_labels, new_torn = _rows_and_forks(dense[cbounds[n_prev]:], new[1], new[2], [c - cbounds[n_prev] for c in cbounds[n_prev:]], {k - n_prev for k in covers if k >= n_prev})
    sources.update({n_prev + j: s for j, s in _torn_sources(new[1], new_torn, new[2]).items()})
    return (labels + new_labels, _kernel.port_p5_concat(torn + [new_torn], boolean=True), sources)


def cppnets___copies_record(plan, streams, cbounds, dense, counts, torn, n_nets, torn_sources):
    """The ``copies`` dict of a C++ extraction, in the deep form.

    Parameters
    ----------
    plan : dict
        The layout's flatten plan.
    streams : CopyStreams
        The layers' copies.
    cbounds : list of int
        First copy of each layer, the total last.
    dense : numpy.ndarray
        int64 net per copy.
    counts : list of int
        Stored rows per layer.
    torn : numpy.ndarray
        Bool per stored row of the stack.
    n_nets : int
        The net count.
    torn_sources : dict
        As :func:`_torn_sources` answers it.

    Returns
    -------
    dict
        What :func:`stack_nets` documents; every net resolved in the top
        cell (the frame columns are broadcast views of one value).
    """
    top = int(plan['top'])
    from davinci import _kernel
    from davinci._port_p5_cmds import retain_record
    bounds = _kernel.port_p5_ring_starts(counts)
    record = {'torn_sources': torn_sources, 'streams': streams, 'cbounds': cbounds, 'comp': dense, 'frame': np.broadcast_to(np.int64(top), (cbounds[-1],)), 'bounds': bounds, 'plan': plan, 'torn': torn, 'net_frame': np.full(n_nets, top, dtype=np.int64)}
    return retain_record(record)
