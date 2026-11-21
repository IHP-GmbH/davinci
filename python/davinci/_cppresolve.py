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
"""The deep resolve's pieces in C++.

A deep command resolves a stored layer by grouping the rows that come close
somewhere in the projection and lifting each group into one frame (release
1.2.0 did it in Python, ``hier/resolve.py`` ``resolved_operand``, with
whole-column array work over hierarchy levels); this module answers each piece
with the geometry core's hierarchy index (``src/kernel/hier``), one compiled
call per piece, on host columns.

The first piece is the HALO MAP (:func:`halo_pairs`): the stored-row pairs and
the array (lattice) rows a resolve groups on. It is held to a brute force over
the flat images as sets, and the resolve built on it row for row to the 1.2.0
answers, frozen (``testing/unit/test_cppresolve_halo.py``).
"""

from __future__ import annotations

import numpy as np

__all__ = ["LIFT_MIN_COPIES", "REFUSED", "halo_pairs", "lifted", "resolved"]

# BELOW THIS MANY PLACED COPIES -- subject and intruder together -- the
# flat route answers sooner: expanding a small projection costs less than
# the placement tables, the descent and the context regions the lift
# builds. Measured 2026-09-22: the gf180 SRAM macro (94 k copies) answers
# `not` in 0.16 s per copy against 0.44 s lifted, while the IHP SRAM, LNA
# and SoC (0.6-1.0 M copies) lift 1.1-3.6x faster than they copy.
LIFT_MIN_COPIES = 250_000

#: What :func:`lifted` answers for a pair no lift takes -- a placement off
#: the quarter turn or magnified, or fewer placed copies than
#: :data:`LIFT_MIN_COPIES` -- so the caller answers it another way (the
#: flat route) at once rather than reading None as "try elsewhere".
REFUSED = object()


def _stored(layer):
    """Whether a layer is a stored polygon owner the index can read as it is.

    Returns
    -------
    bool
        An owner on a core layout, not a reference, not flat-generated.
    """
    from davinci import flatness

    return (layer._layout is not None and not layer.is_ref
            and layer.lay_type == "polygon" and layer._polygon_array is not None
            and not flatness._generated(layer))


def lifted(op, layer, other):
    """``layer op other`` for a deep pair, by the C++ lift, or None.

    Parameters
    ----------
    op : {"and", "not"}
        Which boolean.
    layer, other : davinci.layer.Layer
        Stored polygon owners of one hierarchical layout.

    Returns
    -------
    Layer, REFUSED or None
        A registered DEEP-GENERATED owner, every ring in its cell's frame and
        attributed to that cell's identity variant, written in its cell
        (``in_cells``), raw (``_clean`` off) -- the layer release 1.2.0's
        Python lift built (``hier/clip.py`` ``lifted_clip``), its rings cut by
        the geometry core's exact boolean. :data:`REFUSED` for a pair no lift
        takes (a placement off the quarter turn or magnified, too few placed
        copies).
        None when the pair is not one this takes (an operand that is not a
        stored owner, two layouts, rows the index refuses): the caller's other
        routes answer.

    Notes
    -----
    ``and``'s subject is the side whose median stored row is the smaller box,
    then the side with fewer placed copies (as 1.2.0's ``hier/clip.py``
    ``_and_sides`` chose). Memory: the index over both operands, the
    contexts, the pieces, the answer.
    """
    from davinci import _kernel, _cpphier_tables
    from davinci.placement import host_plan
    from davinci.settings import settings

    if op not in ("and", "not") or not (_stored(layer) and _stored(other)):
        return None
    core = layer._layout
    if other._layout is not core:
        return None
    if _turns(core, layer, other) is None:
        return REFUSED
    try:
        codes = _cpphier_tables.variant_codes(core)
        hier = _cpphier_tables.placement_columns(core, codes)
    except (AttributeError, TypeError, ValueError):
        return None
    if hier is None or len(hier["tops"]) != 1:
        return None
    top = int(hier["tops"][0])
    mine = _cpphier_tables.driver_rows(layer, "deep", codes, top)
    theirs = _cpphier_tables.driver_rows(other, "deep", codes, top)
    if mine is None or theirs is None:
        return None
    plan = host_plan(core)
    sides = _lift_sides(op, (layer, mine), (other, theirs), plan)
    if sides is None:
        return REFUSED
    subj, intr = sides
    threads = int(settings.threads) if settings.threads is not None else 0
    try:
        got_and, got_not = _kernel.lift_clip(
            hier, subj, intr, top, want_and=op == "and", want_not=op == "not",
            layer_key=(layer.layer << 16) | layer.datatype, threads=threads,
            placements=_cpphier_tables.placement_table(core, hier),
            narrow=np.asarray(mine["x"]).dtype == np.int32)
    except ValueError:
        return None
    (x, y, sizes), cell = got_and if op == "and" else got_not
    if x is None or y is None:
        return None                                  # past the int32 run's width
    return _cell_owner(layer, plan, (x, y, sizes), cell)


def _lift_sides(op, mine, theirs, plan):
    """The lift's subject and intruder rows, or None when the pair is too small to lift.

    Parameters
    ----------
    op : {"and", "not"}
        Which boolean.
    mine, theirs : tuple
        ``(layer, rows)`` of each operand, ``rows`` its deep row columns.
    plan : dict
        The host flatten plan (``_flat_multiplicity`` per cell).

    Returns
    -------
    tuple or None
        ``(subject rows, intruder rows)``; None below ``LIFT_MIN_COPIES``
        placed copies in all.

    Notes
    -----
    ``and``'s subject is the side whose median stored row is the smaller box,
    then the side with fewer placed copies (1.2.0's ``hier/clip.py``
    ``_and_sides``).
    """
    from davinci import _kernel

    mult = plan["_flat_multiplicity"]
    copies = [_kernel.p7_row_count(mult, rows["cell"])
              for _layer, rows in (mine, theirs)]
    if copies[0] + copies[1] < LIFT_MIN_COPIES:
        return None
    subj, intr = mine[1], theirs[1]
    if op == "and":
        ma, mb = _median_area(mine[0]), _median_area(theirs[0])
        if ma != mb:
            return (subj, intr) if ma < mb else (intr, subj)
        if copies[1] < copies[0]:
            return intr, subj
    return subj, intr


def _median_area(layer):
    """The median stored row's box area, dbu squared (0 without rows).

    Returns
    -------
    int
        As 1.2.0's ``hier/clip.py`` ``_median_area`` answered it.
    """
    from davinci import _kernel

    x, y, sizes, offsets = layer._host_row_vertices()
    return _kernel.p7_median_box_area(x, y, offsets[:-1], sizes)


def _cell_owner(layer, plan, stream, cell):
    """The lift's answer as a deep-generated owner (1.2.0's ``hier/clip.py`` ``_cell_owner``), on host columns.

    Returns
    -------
    Layer
        Registered, ``deep_rows`` and ``in_cells`` set, rings as given (no
        compression, no winding pass), each attributed to its cell's
        identity variant; ``_clean`` off.
    """
    from davinci.arrays.polygon import PolygonArray
    from davinci.layer import Layer

    x, y, sizes = stream
    from davinci import _kernel

    ctid = _kernel.p7_take(plan["ident"], cell)
    made = Layer.from_vertices(layer.layer, layer.datatype, x, y, sizes,
                               polygon_array=PolygonArray(ctid.astype(np.uint32),
                                                          sizes.astype(np.uint32)),
                               layout=layer._layout)
    made._deep_rows = True
    made._in_cells = True
    made._register(layer._layout.store, is_original=False)
    made._clean = False
    return made


def _turns(core, layer=None, other=None):
    """Per retained variant: its quarter turn and mirror, or None for a bend.

    Parameters
    ----------
    core : Layout
        The opened layout.
    layer, other : Layer, optional
        Operand attribution for native pruning; omitted for a global query.

    Returns
    -------
    tuple or None
        ``(vq, vm)`` uint8 per variant; None when a variant is magnified or
        turned off the quarter (no compiled lift or resolve takes those).
    """
    if layer is not None:
        plan = operand_plan(layer, other)
        if not plan.get("_regular", True):
            return None
        if "vq" in plan:
            return plan["vq"], plan["vm"]
    from davinci import _kernel

    info = _kernel.p7_variants(core.cell_trans_columns(), int(core.cell_count))
    if not _kernel.p7_all_equal(info["exact"], 1):
        return None
    return info["q"], info["m"].view(np.uint8)


def resolved(layer, d):
    """The layer resolved at halo ``d`` (1.2.0's ``resolved_operand``), in C++, or None.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A stored polygon owner on a hierarchical layout.
    d : int
        The halo in dbu; zero resolves on the exact contact map.

    Returns
    -------
    tuple or None
        ``(x, y, sizes, frame, pid)`` -- x / y numpy at the layer's width,
        the rest int64 -- row for row release 1.2.0's answer (frozen in
        ``testing/unit/test_cppresolve_halo.py``); None when a piece is not
        taken here (a negative halo, a placement off the quarter turn or
        magnified, a layer the index refuses, a frame no member can climb to,
        or an answer past an int32 run's width): the caller then answers
        another way (the flat projection) or declines in turn.

    Notes
    -----
    The halo map (:func:`halo_pairs`), then ``_kernel.resolve_rows`` over
    the plan's host columns (``placement.host_plan``). Memory: the index,
    the pairs, the copies during the lift, then the answer.
    """
    from davinci import _kernel
    from davinci.settings import settings

    if int(d) < 0 or layer._layout is None:
        return None
    core = layer._layout
    plan = operand_plan(layer)
    if not plan.get("_regular", True):
        return None
    turns = (plan["vq"], plan["vm"]) if "vq" in plan else _turns(core)
    if turns is None:
        return None
    got = halo_pairs(layer, d, exact=int(d) == 0)
    if got is None:
        return None
    first, second, lattice = got
    plan = dict(plan)
    plan["vq"], plan["vm"] = turns
    x, y, sizes, offsets = layer._host_row_vertices()
    variant = np.asarray(layer.polygon_array.cell_trans_id).astype(np.int64)
    rows = {"x": x, "y": y, "sizes": sizes, "starts": offsets[:-1],
            "cell": _kernel.p7_take(plan["cell_of"], variant)}
    threads = int(settings.threads) if settings.threads is not None else 0
    try:
        ox, oy, osizes, frame, pid = _kernel.resolve_rows(
            plan, rows, first, second, lattice, threads=threads)
    except RuntimeError:
        return None
    width = np.asarray(x).dtype
    if width != np.int64 and ox.shape[0]:
        info = np.iinfo(width)
        if not _kernel.p7_coordinates_fit(ox, oy, int(info.min), int(info.max)):
            return None
    return ox.astype(width), oy.astype(width), osizes, frame, pid


def halo_pairs(layer, halo, exact=False):
    """The halo map of a stored polygon layer, by the C++ search.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer read from a hierarchical layout (rows in their
        cells' identity frames).
    halo : int
        The distance in dbu; above zero the map is box-precise, as 1.2.0's
        halo map was.
    exact : bool, optional
        At a zero halo, the exact contact map (closed polygons sharing a
        point) -- 1.2.0's map at zero -- instead of touching boxes.

    Returns
    -------
    tuple or None
        ``(first, second, lattice)`` as :func:`davinci._kernel.halo_map`
        answers them; None when the layer or its layout is not one the
        hierarchy index takes (a magnified or non-orthogonal placement, a row
        in a variant frame, no single top) or the search gave up -- the
        caller then answers another way or declines in turn.

    Notes
    -----
    Memory: the index over the layer's rows (row boxes, 32 B a row, and the
    shared placement table), then the answer.
    """
    from davinci import _kernel, _cpphier_tables
    from davinci._port_p7_cmds import frame_columns as frame_row_columns
    from davinci.settings import settings

    plan = operand_plan(layer)
    if "_regular" in plan:
        if not plan["_regular"]:
            return None
        return _kernel.retained_halo(plan, *frame_row_columns(layer), int(halo), bool(exact))
    core = layer._layout
    try:
        codes = _cpphier_tables.variant_codes(core)
        hier = _cpphier_tables.placement_columns(core, codes)
    except (AttributeError, TypeError, ValueError):
        return None
    if hier is None or len(hier["tops"]) != 1:
        return None
    top = int(hier["tops"][0])
    rows = _cpphier_tables.driver_rows(layer, "deep", codes, top)
    if rows is None:
        return None
    threads = int(settings.threads) if settings.threads is not None else 0
    try:
        return _kernel.halo_map(hier, rows, top, int(halo), threads=threads,
                                placements=_cpphier_tables.placement_table(core, hier),
                                exact=bool(exact))
    except ValueError:
        return None


def operand_plan(layer, other=None):
    """Return the operands' C++-pruned plan, with its regularity scalar.

    Parameters
    ----------
    layer, other : Layer
        Attributed operands on one layout; other may be absent.

    Returns
    -------
    dict
        The unchanged plan on unit designs, otherwise retained columns.
    """
    from davinci import _kernel
    from davinci._port_p7_cmds import frame_columns as frame_row_columns
    from davinci.placement import host_plan, layout_tree

    # A LAYOUT WITHOUT A BENDING PART takes the layout's plan as it is.
    if not len(layout_tree(layer._layout).nonorthogonal_parts()["angle"]):  # noqa: SLF001
        return host_plan(layer._layout)              # noqa: SLF001
    host = host_plan(layer._layout)                  # noqa: SLF001
    first = frame_row_columns(layer)[4]
    second = None if other is None else frame_row_columns(other)[4]
    return _kernel.retained_plan(host, first, second)


def check_source(layer):
    """Read a check's source rows without settling a deferred C++ owner.

    Parameters
    ----------
    layer : Layer or None
        A product operand.

    Returns
    -------
    Layer or None
        Attributed source; None when no stored source is available, and for
        an operand that is not a layer at all (a number, a tuple, a marker
        object): the command body then refuses it in its own words.
    """
    from davinci import flatness
    from davinci.cpproute import CppLayer
    from davinci.layer import Layer

    if isinstance(layer, CppLayer):
        layer = object.__getattribute__(layer, "_source")
    if not isinstance(layer, Layer) or isinstance(layer, CppLayer) \
            or flatness._generated(layer):  # noqa: SLF001
        return None
    if (layer._layout is None or layer.lay_type not in ("polygon", "polygon_ref")  # noqa: SLF001
            or layer.is_raw() or layer._props is not None or layer._net is not None):  # noqa: SLF001
        return None
    return layer


def check_partition(layer, other, distance, metric):
    """Ask the native tree for the affected patch of both check operands.

    Parameters
    ----------
    layer, other : Layer
        Source operands, other may be absent.
    distance : int
        Check distance in dbu.
    metric : str
        The parsed metric.

    Returns
    -------
    tuple or None
        Sources and two native partitions; None on ordinary unit designs
        or an unsupported own variant, preserving the existing route.
    """
    from davinci._port_p7_cmds import frame_columns as frame_row_columns
    from davinci.placement import can_flatten_natively, layout_tree

    first, second = check_source(layer), check_source(other)
    if first is None or (other is not None and second is None):
        return None
    if second is not None and second._layout is not first._layout:  # noqa: SLF001
        return None
    if not can_flatten_natively(first._layout):       # noqa: SLF001
        return None
    tree = layout_tree(first._layout)                 # noqa: SLF001
    if not len(tree.nonorthogonal_parts()["angle"]):
        return None
    a = frame_row_columns(first)
    b = None if second is None else frame_row_columns(second)
    got = tree.check_partition(a, b, distance, metric == "square")
    return None if got is None else (first, second, *got)


def regular_remainder(layer, patch):
    """Keep the native partition's regular stored positions as an owner.

    Parameters
    ----------
    layer : Layer
        Original attributed operand.
    patch : dict
        Native projected patch and remaining positions.

    Returns
    -------
    Layer
        Attributed remainder, or the original when no patch was needed.
    """
    from davinci._native_builders import attributed_owner, deep_owner, host_attributed_rows
    from davinci.placement import host_plan

    if not patch["generated"]:
        return layer
    selected = layer.select(patch["positions"])
    columns = host_attributed_rows(selected, host_plan(layer._layout))  # noqa: SLF001
    if columns is None:
        return attributed_owner(selected, "distance")
    x, y, sizes, owners = columns
    return deep_owner(layer, owners, (x, y, sizes), compress=False, orient=False)
