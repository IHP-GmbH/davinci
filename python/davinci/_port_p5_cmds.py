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
"""Connectivity column interfaces to the compiled p5 kernels."""

import math
from fractions import Fraction

from davinci import _kernel

COMMANDS = ("nets", "merge_interaction_groups")
KEYWORD_COMMANDS = COMMANDS

#: VERTICES ONE BATCH OF A PER-COMPONENT TOTALS MERGE MAY HOLD, AT MOST
#: (1.2.0's figure). The union's transient per vertex was measured on the IHP
#: SRAM test design (see ``_TOTALS_VERTEX_BYTES``); at this many vertices a
#: batch's column passes are long past the size where they amortise, and the
#: transient stays near a gigabyte whatever the host has free.
_TOTALS_BATCH_VERTICES = 1 << 22

#: MEASURED transient bytes per input vertex of that merge, peak RSS over
#: RSS at entry (the union plus the perimeter split that follows it).
_TOTALS_VERTEX_BYTES = 512

#: VERTICES ONE BATCH OF THE C++ PER-COMPONENT MERGE MAY HOLD, AT MOST.
#: Smaller than the union's: a C++ batch's freed buffers stay resident and
#: the next batch does not fully reuse them, so the process climbs with the
#: batch size. Measured on the IHP design asicone_202508 (antenna deck, the
#: Ant.c contact stage, 4 batches at 2**22): the stage's peak RSS fell from
#: 1,585 to 1,350 MiB at 2**20 and stayed there at 2**18, which only adds
#: batches.
_CPP_TOTALS_BATCH_VERTICES = 1 << 20

#: Whether ``evaluate_nets`` keeps its primary's merged rings with the
#: extraction (``Connectivity._native_primary``). A test switch: off, every
#: call merges the primary afresh, which is what the held rings are checked
#: against.
_HOLD_PRIMARY = [True]


def _set_held_primary(enabled):
    """Turn the held primary rings on or off (tests).

    Parameters
    ----------
    enabled : bool
        False makes every ``evaluate_nets`` merge its primary afresh and
        hold nothing.

    Returns
    -------
    bool
        The previous setting.
    """
    previous = _HOLD_PRIMARY[0]
    _HOLD_PRIMARY[0] = bool(enabled)
    return previous


def host(column):
    """Expose an input buffer on the host without doing array work.

    Parameters
    ----------
    column : array-like
        A NumPy array, a compiled column (``_kernel.PortP5Column``) or
        anything else the compiled calls take as it is.

    Returns
    -------
    array-like
        A host buffer: a compiled column as its NumPy view, anything else
        unchanged.
    """
    if isinstance(column, _kernel.PortP5Column):
        import numpy as np

        return np.asarray(column)
    return column


def pairs_to_csr(pid_1, pid_2, n):
    """Validate and cast sorted pairs in C++.

    Returns
    -------
    tuple
        CSR offsets and the original second endpoint buffer.
    """
    return _kernel.port_p5_pairs_ptr(host(pid_1), host(pid_2), n), pid_2


def connected_labels(pid_1, pid_2, n, device=None):
    """Run the net join's union-find over a complete edge list.

    Parameters
    ----------
    pid_1, pid_2 : numpy.ndarray
        The edges' endpoints.
    n : int
        The node count.
    device : object, optional
        Accepted for the callers that still pass it; the labels are always
        built on the host.

    Returns
    -------
    numpy.ndarray
        Dense component labels.
    """
    del device
    labels, _count = _kernel.port_p5_components(host(pid_1), host(pid_2), n)
    return labels


def group_csr(labels, groups):
    """Stable compiled counting sort of nodes by group.

    Returns
    -------
    tuple
        Group offsets and members, NumPy columns.
    """
    ptr, members = _kernel.port_p5_group_csr(host(labels), groups)
    return ptr, members


def segment_min(ptr, values):
    """Reduce each CSR segment to its minimum in C++.

    Returns
    -------
    numpy.ndarray
        One value per segment, preserving the input dtype.
    """
    import numpy as np

    dtype = host(values).dtype
    result = _kernel.port_p5_segment(host(ptr), host(values), False, int(np.iinfo(dtype).max))
    return result.astype(dtype, copy=False)


def segment_max(ptr, values):
    """Reduce each CSR segment to its maximum in C++.

    Returns
    -------
    numpy.ndarray
        One value per segment, preserving the input dtype.
    """
    import numpy as np

    dtype = host(values).dtype
    result = _kernel.port_p5_segment(host(ptr), host(values), True, int(np.iinfo(dtype).min))
    return result.astype(dtype, copy=False)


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


def lca2(a, b, idom, depth):
    """Find common dominators for complete columns of cell pairs.

    Returns
    -------
    numpy.ndarray
        One common dominator per pair.
    """
    return _kernel.port_p5_lca(host(a), host(b), host(idom), host(depth))


def group_dominator(group_ptr, cells, idom, depth):
    """Reduce member cells to one common dominator per group.

    Returns
    -------
    numpy.ndarray
        One cell per group.
    """
    return _kernel.port_p5_group_dominators(host(group_ptr), host(cells), host(idom), host(depth))


def combine_dominators(gid, cells, groups, idom, depth):
    """Combine additional group constraints in C++.

    Returns
    -------
    numpy.ndarray
        One cell per group.
    """
    return _kernel.port_p5_combine_dominators(host(gid), host(cells), groups, host(idom), host(depth))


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


class Mixin:
    """Layer entry points for connectivity."""

    __slots__ = ()

    def nets(self, connectivity=None):
        """Return this layer's net labels from its connectivity.

        Returns
        -------
        Layer
            A layer carrying the extraction's net column.
        """
        from davinci.connectivity import default_for

        netter = default_for(self.layout) if connectivity is None else connectivity
        return netter.nets(self)

    def merged(self, *overlap, **keywords):
        """Merge an extracted net region from the rings its extraction holds.

        Returns
        -------
        Layer
            Merged native rings and their original extraction's net labels.
        """
        from davinci import cppnets
        from davinci.cpproute import CppLayer, _key

        registered = cppnets.net_region(self)
        if registered is None or keywords or len(overlap) > 1 or \
                (overlap and overlap[0] != 1) or self._props is not None:
            return super().merged(*overlap, **keywords)
        got = registered.merged(_key(self))
        if got is None:
            return super().merged(*overlap, **keywords)
        region, labels = got
        out = CppLayer.born("polygon", self, region)
        out._net, out._net_frame = interface_view(labels), self._net_frame
        labels = column(labels)

        def rings():
            """Expose the merged region to subsequent native net checks.

            Returns
            -------
            tuple
                Ring stream and labels.
            """
            return *region.rings(), host(labels)

        cppnets.register_answer(out, rings, registered.origin)
        return out

    def merge_interaction_groups(self, select=None, overlap=1):
        """Run the native group lift and grouped union.

        Returns
        -------
        dict
            Merged ring columns, resolution variants and group ids.
        """
        self._check()
        self._require("polygon")
        got = merge_interaction_groups(self, select, overlap)
        if got is None:
            raise NotImplementedError("interaction group merge: native map attribution or exact group union unavailable")
        from davinci.cpproute import count_route

        _retain_group_merge(self, got)
        count_route("merge_interaction_groups")
        return {name: interface_view(value) for name, value in got.items()}  # loop-ok: columns


def host_ring_areas(x, y, sizes):
    """Measure a whole ring column with exact compiled products.

    Returns
    -------
    array
        Integer area per ring.
    """
    return _kernel.port_p5_ring_areas(host(x), host(y), host(sizes))


def host_antenna_verdict(ratio, gate, metal, diodes, dbu):
    """Decide exact antenna comparisons in C++.

    Returns
    -------
    array
        Boolean per net.
    """
    return _kernel.port_p5_antenna_verdict(
        ratio, (host(gate[0]), host(gate[1]), *gate[2:]),
        (host(metal[0]), host(metal[1]), *metal[2:]),
        [(host(area), factor) for area, factor in diodes], dbu)  # loop-ok: args


def antenna_values(ratio, gate, metal, diodes, dbu, selected=None):
    """Compute report values from per-net totals in C++.

    Returns
    -------
    dict
        Value and presence columns, keyed by property name.
    """
    return _kernel.port_p5_antenna_values(
        ratio, (host(gate[0]), host(gate[1]), *gate[2:]),
        (host(metal[0]), host(metal[1]), *metal[2:]),
        [(host(area), factor) for area, factor in diodes], dbu, host(selected))  # loop-ok: args


def fork_owner(layer, copies, k, net):
    """Wrap a torn layer's native copies in their top-cell frame.

    Returns
    -------
    Layer
        A registered deep owner carrying one net per placed ring.
    """
    import numpy as np
    from davinci.arrays.polygon import PolygonArray
    from davinci.layer import Layer

    x, y, sizes = copies["streams"][k]
    plan = copies["plan"]
    variant = int(plan["ident"][int(plan["top"])])
    columns = PolygonArray(_kernel.facade_sequence(len(sizes), "uint32", variant),
                           np.asarray(sizes, dtype=np.uint32))
    out = Layer.from_vertices(layer.layer, layer.datatype, x, y, sizes,
                              polygon_array=columns, layout=layer._layout)
    out._deep_rows = out._in_cells = True
    out._register(layer._layout.store, is_original=False)
    out._net, out._raw = interface_view(net), layer._raw
    return out


def exact_fraction(value, where):
    """A deck's number as the exact rational it wrote.

    Parameters
    ----------
    value : int, float or Fraction
        The literal.
    where : str
        Named in the refusal.

    Returns
    -------
    Fraction
        ``0.54`` becomes ``27/50``, not the double nearest to it.

    Raises
    ------
    TypeError
        For a bool, or anything that is not a number.

    Notes
    -----
    THE DECIMAL THE DECK WROTE, read back through ``repr``: a float
    literal's shortest repr is the literal, so the rational is the
    number the author meant rather than the binary double the
    reference multiplies with. The two differ by one part in 2**53,
    which cannot move a verdict except at an exact tie, and a tie is
    where the decimal reading is the defensible one.

    A COMPUTED FLOAT IS NOT A LITERAL, and reading its repr as a
    decimal is where that rule stops working. The decks' density tables
    transcribe the reference's own ``slt_i_inverse = 1.0 /
    slt_i_val``; at ``Slt_i = 0.06`` the quotient's shortest repr is
    ``16.666666666666668``, whose exact decimal is
    ``4166666666666667/250000000000000`` -- 52 numerator bits that
    leave the ``2**62`` window as soon as ``antenna_check`` clears the
    ratio by ``dbu**2``. The number the deck means is ``50/3``.

    So the answer is REDUCED TO THE SIMPLEST RATIONAL NAMING THE SAME
    DOUBLE, which leaves every literal exactly where it was -- ``0.54``
    stays ``27/50``, ``0.06`` stays ``3/50``, an int stays itself --
    and turns a quotient back into the ratio it came from. The
    reduction is only ever accepted when it round-trips to the SAME
    double, so it moves no value at all: it renames one.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
        raise TypeError(f"{where}: expected a number, got {value!r}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TypeError(f"{where}: {value!r} is not a finite number")
        return _simplest(Fraction(repr(value)))
    return _simplest(Fraction(value))


def _simplest(exact):
    """The simplest rational that names ``exact``'s double.

    Parameters
    ----------
    exact : Fraction
        The rational read off the literal.

    Returns
    -------
    Fraction
        ``exact`` itself when nothing simpler rounds to the same
        double -- which is every literal a deck writes -- and the
        smaller rational when one does.

    Notes
    -----
    THE ROUND TRIP IS THE TEST, not a tolerance: a candidate is taken
    only when ``float`` maps it to the double ``exact`` maps to, so the
    two are the same number to every consumer that ever sees a float.
    The reference compares the ratio in ``double`` with ``db::epsilon``
    added, so a rename below one ULP cannot move a verdict.

    THE SEARCH IS BOUNDED BY THE WIDTH OF A DOUBLE. Seventeen
    significant digits name every double uniquely, so a denominator
    past ``10**17`` cannot be reached by any repr, and the loop stops
    there and returns the input.

    AN INTEGER IS ALREADY SIMPLEST and leaves before the round trip --
    which is not only the shortcut it looks like: an integer literal
    may be wider than a double can name, and ``float`` would raise on
    it rather than answer.
    """
    if exact.denominator == 1:
        return exact
    target = float(exact)
    for digits in range(1, 18):
        candidate = exact.limit_denominator(10 ** digits)
        if float(candidate) == target:
            return candidate
    return exact


def antenna_props(values, net, keys=None):
    """Wrap native per-net properties on their result rings.

    Returns
    -------
    Props
        Final output columns, gathered and blanked by the binding.
    """
    from davinci.props import Props

    out = Props(len(net))
    for name, (column, present) in values.items():  # loop-ok: properties
        # absent entries come back blanked (NaN / None), which put() keeps absent
        out.put(name, _kernel.port_p5_property_rows(column, present, host(net), host(keys)))
    return out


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
            return _retained_interaction_map(layer, halo, side)
        if len(hier["tops"]) != 1:
            return _retained_interaction_map(layer, halo, side)
        top = int(hier["tops"][0])
        rows = _cpphier_tables.driver_rows(layer, "deep", codes, top)
        if rows is None:
            return None
        return _kernel.port_p5_interaction_map(
            hier, rows, top, halo, threads=1,
            placements=_cpphier_tables.placement_table(core, hier), side=host(side))
    except (AttributeError, ValueError):
        return None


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


def swept_totals(xs, ys, ss, cs, n_comp, perimeter):
    """Expose the existing compiled component sweep to native callers.

    Returns
    -------
    tuple or None
        Totals, or None when the sweep requests the general merge.
    """
    try:
        # IN BATCHES OF WHOLE COMPONENTS at 1.2.0's budget (the sweep holds
        # one batch's tasks at a time; the answer does not depend on it)
        got = _kernel.component_totals(xs, ys, ss, cs, int(n_comp), bool(perimeter),
                                       batch_vertices=totals_batch_vertices(len(xs)))
    except (ValueError, TypeError, ArithmeticError, RuntimeError, MemoryError):
        return None
    return None if isinstance(got, str) else got


def totals_batch_vertices(vertices):
    """The vertices one batch of the component totals may hold, or 0 for one batch.

    Parameters
    ----------
    vertices : int
        The layer's vertices.

    Returns
    -------
    int
        1.2.0's rule for the antenna totals' C++ merge (batches capped at
        ``_CPP_TOTALS_BATCH_VERTICES``), on the native route's memory
        figure: the smallest of ``_TOTALS_BATCH_VERTICES``,
        ``_CPP_TOTALS_BATCH_VERTICES`` and what the process's memory box
        (``placement._memory_box_bytes``, the figure every ported kernel
        budgets with) affords at ``_TOTALS_VERTEX_BYTES`` a vertex and the
        batch reserve (``davinci.host.BUDGET_RESERVE``), never below
        ``1 << 16`` -- 0 when the whole layer fits that budget, as 1.2.0 then
        merged it unbatched. 1.2.0 read the free memory instead of the box;
        for any box above 1 GiB the box term is past
        ``_CPP_TOTALS_BATCH_VERTICES`` and the budget is that cap, as on a
        1.2.0 run with that much free.
    """
    from davinci.host import BUDGET_RESERVE
    from davinci.placement import _memory_box_bytes

    afford = max(1 << 16, int(_memory_box_bytes()) // (BUDGET_RESERVE * _TOTALS_VERTEX_BYTES))
    budget = min(_TOTALS_BATCH_VERTICES, _CPP_TOTALS_BATCH_VERTICES, afford)
    return 0 if int(vertices) <= budget else int(budget)


def stack_labels(counts, edges):
    """Label host stack columns through the shared native forest.

    Returns
    -------
    tuple
        One label column per layer and the net count.
    """
    return _kernel.port_p5_stack_labels(counts, tuple(edges))


def ring_areas(x, y, sizes):
    """Measure host rings natively.

    Returns
    -------
    numpy.ndarray
        Integer area per ring.
    """
    return _kernel.port_p5_ring_areas(x, y, sizes)


def net_areas(areas, net, n_nets):
    """Sum host ring areas into exact native net totals.

    Returns
    -------
    numpy.ndarray
        Integer area per net.
    """
    return _kernel.port_p5_carry_totals(areas, net, n_nets)


def net_totals(x, y, sizes, net, n_nets, where, perimeter=True):
    """Measure host net geometry through the compiled merge.

    Parameters
    ----------
    where : str
        The command; kept for the callers' signature (the compiled merge
        names its own refusals).

    Returns
    -------
    tuple
        Exact integer area and rounded contour length per net.
    """
    del where
    return _kernel.port_p5_net_geometry(
        x, y, sizes, net, n_nets, bool(perimeter), geometry=False)[2:]


def antenna_verdict(ratio, gate, metal, diodes, dbu, where="antenna_check"):
    """Compare host net columns natively.

    Parameters
    ----------
    where : str, optional
        The command; kept for the callers' signature.

    Returns
    -------
    numpy.ndarray
        Boolean violation per net.
    """
    del where
    return host_antenna_verdict(ratio, gate, metal, diodes, dbu)


def threads():
    """Read the current native team size and the caller's thread ceiling.

    Returns
    -------
    int
        The configured team size, without resizing another backend's pool.
    """
    from davinci._runcontext import resolve_threads

    return resolve_threads()


def attributed_rows(layer):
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
        variant = _kernel.facade_sequence(len(sizes), value=int(plan["ident"][int(plan["top"])]))
    else:
        holder, stored = flatness._holder(layer)
        column = flatness._variant_column(holder, "polygon", stored)
        if column is None:
            return None
        rows = layer._index_ref
        variant = (np.asarray(column, dtype=np.int64) if rows is None else
                   _kernel.port_p5_gather(host(column), host(rows)))
    return x, y, np.asarray(sizes, dtype=np.int64), variant


def component_totals(copies, k, n_comp, comp, perimeter=True):
    """Measure one registered layer's whole native component columns.

    Parameters
    ----------
    copies : dict
        A deep extraction's record (:func:`davinci.cppnets.stack_nets`).
    k : int
        The layer's registration index.
    n_comp : int
        The component count.
    comp : object
        The record's component column; kept for the callers' signature (the
        labels are read from ``copies``).
    perimeter : bool, optional
        Whether the boundary length is wanted.

    Returns
    -------
    tuple
        Area and rounded contour length per component, NumPy columns: the
        sweep's, the split's (:func:`split_totals`) where the sweep declines
        for sloped copies, else the per-component merge's.
    """
    del comp
    lo, hi = copies["cbounds"][k:k + 2]
    stream = copies["streams"][k]
    labels = host(copies["comp"])[lo:hi]
    rename = copies.get("_native_remap")
    if rename is not None:
        labels = _kernel.port_p5_gather(rename, labels)
    got = swept_totals(*stream, labels, n_comp, bool(perimeter))
    if got is None:
        got = split_totals(stream, labels, n_comp, bool(perimeter))
    if got is None:
        got = _kernel.port_p5_net_geometry(*stream, labels, n_comp,
                                           bool(perimeter), geometry=False)[2:]
    return got[0], got[1]


#: The split's work (:func:`split_totals`), for tests: calls, rings swept (the
#: Manhattan copies M and the near copies S, each counted per sweep) and rings
#: handed to the merge (B u S).
SPLIT_COUNTS = {"calls": 0, "swept_rings": 0, "merged_rings": 0}


def split_totals(stream, labels, n_comp, perimeter):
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
    x, y, sizes = stream
    sloped, near = _kernel.component_ring_split(x, y, sizes, labels)
    manhattan, rest, counts = _kernel.facade_split_masks(sloped, near)
    if not counts[0]:
        return None
    budget = totals_batch_vertices(len(x))
    zeros = _kernel.facade_sequence(n_comp)
    try:
        swept = _kernel.component_totals(x, y, sizes, labels, n_comp, perimeter,
                                         batch_vertices=budget, take=manhattan)
        shared = (_kernel.component_totals(x, y, sizes, labels, n_comp, perimeter,
                                           batch_vertices=budget, take=near)
                  if counts[1] else (zeros, zeros))
        # A SWEEP THAT DECLINES (a ring crossing itself, a winding below zero) leaves M or S to the C++ MERGE, as
        # 1.2.0 did (the sweep, then an oversized component's strips and the banded merge):
        # component_merged_totals in batches of whole components, a Manhattan component above the batch strip by
        # strip. Declined here, the
        # caller merged the WHOLE layer per net: on IHP FMD_QNC_LNA_2_45 the antenna's metal1 (7.8 M vertices,
        # one component of 780,836 Manhattan copies; both sweeps declined, a ring crossing itself) took the check
        # from 158 to 2,070 MiB.
        if isinstance(swept, str):
            swept = _kernel.component_merged_totals(x, y, sizes, labels, n_comp, perimeter,
                                                    take=manhattan, batch_vertices=budget)
        if isinstance(shared, str):
            shared = _kernel.component_merged_totals(x, y, sizes, labels, n_comp, perimeter,
                                                     take=near, batch_vertices=budget)
    except (ValueError, TypeError, ArithmeticError, RuntimeError, MemoryError):
        return None
    merged = _kernel.component_merged_totals(x, y, sizes, labels, n_comp, perimeter,
                                             take=rest, batch_vertices=budget)
    SPLIT_COUNTS["calls"] += 1
    SPLIT_COUNTS["swept_rings"] += int(counts[2])
    SPLIT_COUNTS["merged_rings"] += int(counts[3])
    area = _kernel.facade_split_combine(swept[0], shared[0], merged[0])
    if not perimeter:
        return area, zeros
    return area, _kernel.facade_split_combine(swept[1], shared[1], merged[1])


def column(values):
    """Keep one engine column in compiled storage.

    Returns
    -------
    object
        An owning C++ buffer handle, or None for absent metadata.
    """
    if values is None or isinstance(values, _kernel.PortP5Column):
        return values
    return _kernel.PortP5Column(host(values))


def columns(values):
    """Keep a small collection of engine buffers behind one interface.

    Returns
    -------
    object
        Compiled buffer handles.
    """
    return values if isinstance(values, _kernel.PortP5Columns) else _kernel.PortP5Columns(values)


def retain_record(record):
    """Own the extraction's long-lived numerical columns in C++.

    Returns
    -------
    dict
        Buffer handles plus the layout and layer metadata.
    """
    for name in ("comp", "frame", "bounds", "torn", "net_frame"):  # loop-ok: fixed columns
        record[name] = column(record[name])
    record["torn_sources"] = {k: column(value)  # loop-ok: layers
                              for k, value in record["torn_sources"].items()}
    return record


class BufferTable(dict):
    """A named interface table retaining native buffers between commands.

    Parameters
    ----------
    columns : dict
        Numerical columns and optional None sentinels.
    """

    def __init__(self, values):
        """Own the supplied columns.

        Returns
        -------
        None
            The table retains compiled buffers.
        """
        super().__init__()
        for name, value in values.items():  # loop-ok: columns
            self[name] = value

    def __setitem__(self, name, value):
        """Replace one named column.

        Returns
        -------
        None
            The new native buffer is retained.
        """
        import numpy as np

        if value is None:
            return super().__setitem__(name, None)
        array = np.asarray(value)
        dtype = array.dtype
        if dtype.kind == "f" and dtype.itemsize in (4, 8):
            native = column(array.view(np.int64 if dtype.itemsize == 8 else np.int32))
        else:
            native = column(array)
            dtype = native.dtype
        return super().__setitem__(name, (native, dtype))

    def __getitem__(self, name):
        """Expose one buffer as an interface view.

        Returns
        -------
        array or None
            The requested column.
        """
        entry = super().__getitem__(name)
        return None if entry is None else interface_view(host(entry[0]).view(entry[1]))

    def get(self, name, default=None):
        """Read an optional column.

        Returns
        -------
        object
            The interface view or the default.
        """
        return self[name] if name in self else default

    def items(self):
        """Iterate named interface views.

        Returns
        -------
        iterator
            Names and transient column views.
        """
        return ((name, self[name]) for name in self)  # loop-ok: columns

    def values(self):
        """Iterate interface views.

        Returns
        -------
        iterator
            Transient column views.
        """
        return (self[name] for name in self)  # loop-ok: columns


class PairTable:
    """Named pair columns whose native buffers outlive interface views.

    Parameters
    ----------
    values : iterable
        Pair columns in the public schema order.
    lattice : bool
        Whether this is a six-column lattice table.
    """

    __slots__ = ("_buffers", "_lattice")

    def __init__(self, values, lattice=False):
        """Bind columns to the pair schema.

        Returns
        -------
        None
            The table retains compiled buffers.
        """
        names = ("pid_1", "pid_2", "aref", "dcol", "drow", "cell") if lattice else ("pid_1", "pid_2")
        self._buffers = BufferTable(dict(zip(names, values)))
        self._lattice = lattice

    def __getattr__(self, name):
        """Expose a public pair column.

        Returns
        -------
        array
            A view of the requested native buffer.
        """
        if name not in self._buffers:
            raise AttributeError(name)
        return self._buffers[name]

    @property
    def size(self):
        """Pair count.

        Returns
        -------
        int
            Number of pair rows.
        """
        return len(self._buffers["pid_1"])

    def __len__(self):
        """Read the pair count.

        Returns
        -------
        int
            Number of pairs.
        """
        return self.size

    def __repr__(self):
        """Describe the pair schema and count.

        Returns
        -------
        str
            One line describing this table.
        """
        if self._lattice:
            arrays = _kernel.port_p5_unique_count(self.aref) if self.size else 0
            return f"<LatticeInteractionArray rows={self.size} arrays={arrays}>"
        return f"<InteractionArray pairs={self.size}>"


def _retain_group_merge(layer, result):
    """Keep grouped geometry behind owning compiled buffers.

    Returns
    -------
    None
        The layer retains the result through its existing cache slot.
    """
    layer._merged = BufferTable(result)  # noqa: SLF001


_COLUMN_VIEW_TYPE = None
_COLUMN_VIEWS = {}


def _buffer_numel(view):
    """Read the legacy element-count spelling on a NumPy interface.

    Returns
    -------
    int
        The buffer's scalar element count.
    """
    return view.size


def interface_view(values):
    """Expose an array view with the existing element-count spelling.

    Returns
    -------
    array
        NumPy view sharing the owner's buffer, with numel() metadata.
    """
    import numpy as np
    import weakref

    global _COLUMN_VIEW_TYPE
    if _COLUMN_VIEW_TYPE is None:
        _COLUMN_VIEW_TYPE = type("ColumnView", (np.ndarray,), {"__slots__": (), "numel": _buffer_numel})
    if isinstance(values, _COLUMN_VIEW_TYPE):
        return values
    array = np.asarray(values)
    key = id(array)
    reference = _COLUMN_VIEWS.get(key)
    cached = reference() if reference is not None else None
    if cached is None:
        cached = array.view(_COLUMN_VIEW_TYPE)
        _COLUMN_VIEWS[key] = weakref.ref(cached, lambda _ref: _COLUMN_VIEWS.pop(key, None))
    return cached


def _group_selection(selected, groups):
    """Validate and normalize group-index arguments at the interface.

    Returns
    -------
    array or None
        A contiguous integer selection, flattened as the reference does.
    """
    import numpy as np

    if selected is None:
        return None
    if isinstance(selected, (str, bytes)):
        raise TypeError(f"new(): invalid data type '{type(selected).__name__}'")
    values = np.asarray(host(selected))
    if values.dtype.kind == "O":
        raise TypeError(f"'{type(selected).__name__}' object cannot be interpreted as an integer")
    values = np.ascontiguousarray(values, dtype=np.int64).reshape(-1)
    if len(values):
        ptr = [0, len(values)]
        low = int(_kernel.port_p5_segment(ptr, values, False, 2**63 - 1)[0])
        high = int(_kernel.port_p5_segment(ptr, values, True, -(2**63))[0])
        if low < 0 or high >= groups:
            raise IndexError(f"merge_groups: select names group {low if low < 0 else high}, "
                             f"and this layer has {groups} interaction groups (0..{groups - 1})")
    return values
