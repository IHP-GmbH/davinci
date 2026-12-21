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
"""Thin adapters for compiled distance and attributed-row builders."""

import numpy as np

from davinci import _kernel


def length_dbu(value, dbu, where):
    """Validate a distance and convert its decimal spelling in C++.

    Returns
    -------
    int
        Database units, rounded half away from zero.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError(f"{where} needs a distance in microns, got "
                        f"{type(value).__name__}")
    return int(_kernel.facade_length_dbu(str(value), str(dbu)))


def host_attributed_rows(layer, plan):
    """Bind polygon columns and build native row attribution.

    Returns
    -------
    tuple or None
        Coordinates, counts and variants; None when attribution is unavailable.
    """
    from davinci import flatness

    if layer._layout is None:
        return None
    x, y, sizes, _offsets = layer._host_row_vertices()
    if not all(isinstance(c, np.ndarray) for c in (x, y, sizes)):  # loop-ok: three columns
        return None
    generated = flatness._generated(layer)
    variant = None if generated else flatness.host_variant_per_row(layer)
    if not generated and variant is None:
        return None
    got = _kernel.generate_attributed(sizes, variant, plan["ident"], int(plan["top"]))
    if got is None:
        return None
    counts, owners = got
    return x, y, counts, owners


def host_deep_generated(layer, plan, stream, frame, coordinate_dtype=None):
    """Wrap native tidied rings and resolution-frame attribution.

    Returns
    -------
    Layer
        Registered owner with coordinates in its resolution cells.
    """
    from davinci.arrays.polygon import PolygonArray
    from davinci.layer import Layer
    from davinci._runcontext import resolve_threads

    if coordinate_dtype is None:
        x, y, sizes, counts, ctid = _kernel.facade_generated_rows(
            *stream, plan["ident"], frame, resolve_threads(), _native=layer._layout is not None)
        made = Layer.from_vertices(layer.layer, layer.datatype, x, y, sizes,
                                   polygon_array=PolygonArray(ctid, counts), layout=layer._layout)
    else:
        x, y, sizes, counts, ctid, offsets = _kernel._p2_generated_columns(
            *stream, plan["ident"], frame, coordinate_dtype == np.int32, resolve_threads())
        made = Layer("polygon", layer.layer, layer.datatype, polygon_array=PolygonArray(ctid, counts),
                     layout=layer._layout)
        made._x, made._y, made._sizes = x, y, sizes
        made._build_polygon_facts(offsets)
    made._deep_rows = True
    made._in_cells = False
    if layer._layout is not None:
        try:
            kept = object.__getattribute__(layer, "_plan")
        except AttributeError:
            kept = None
        if kept is not None and kept.get("n_ct") == made._nct():
            from davinci.layer import keep_plan

            keep_plan(made, kept)
        made._register(layer._layout.store, is_original=False)
    return made


def top_variant(plan) -> int:
    """The identity variant of the settled top cell.

    Parameters
    ----------
    plan : dict
        The flatten plan (``placement.host_plan``).

    Returns
    -------
    int
        The ``cell_trans_id`` a row of the FLAT projection belongs to.

    Notes
    -----
    A generated layer's variant column is written zero; on a hierarchical
    layout that zero names whichever cell happens to be numbered 0. The
    rows are in the top's frame, placed exactly once, so this is what
    they are worth.
    """
    return int(_kernel.generate_top_variant(plan["ident"], int(plan["top"])))


def attributed_columns(layer, plan):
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
    generated = flatness._generated(layer)
    ctid = None if generated else flatness.host_variant_per_row(layer)
    if not generated and ctid is None:
        return None
    got = _kernel.generate_attributed(np.asarray(sizes), ctid, plan["ident"], int(plan["top"]))
    if got is None:
        return None
    return x, y, got[0], got[1]


def attributed_owner(layer, where):
    """A polygon receiver as an OWNER the hierarchical walks can place.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon receiver on a layout that carries hierarchy.
    where : str
        The command's name, for the refusal.

    Returns
    -------
    davinci.layer.Layer
        ``layer`` itself when it already owns stored or deep-generated
        rows with an honest variant column; otherwise a transient
        hand-built owner over :func:`attributed_columns` (its registry id
        not carried: every consumer reads its answer back through
        positions in the receiver's own row order, which the gather keeps).

    Raises
    ------
    NotImplementedError
        When the receiver has no layout, or its rows carry no per-row
        cell attribution while the layout carries hierarchy.
    """
    from davinci import flatness
    from davinci.arrays.polygon import PolygonArray
    from davinci.layer import Layer
    from davinci.placement import host_plan

    if (not layer.is_ref and layer._polygon_array is not None
            and not flatness._generated(layer)):
        return layer
    if layer._layout is None:
        raise NotImplementedError(
            f"{where}: this operand owns its rows outside any layout, so "
            f"they name no cell the deep answer could place them in -- "
            f"combine layers of one layout, or flatten the design")
    got = attributed_columns(layer, host_plan(layer._layout))
    if got is None:
        raise NotImplementedError(
            f"{where}: layer {layer.layer}/{layer.datatype} carries no "
            f"per-row cell attribution while its layout carries "
            f"hierarchy, so its rows cannot be placed -- flatten the "
            f"design")
    x, y, sizes, ctid = got
    column, counts = _kernel.generate_owner_columns(sizes, ctid)
    made = Layer.from_vertices(layer.layer, layer.datatype, x, y, sizes,
                               polygon_array=PolygonArray(column, counts),
                               layout=layer._layout)
    made._deep_rows = True
    made._raw = layer._raw
    # THE NET COLUMN TRAVELS WITH THE ROWS: a `nets()` reference's ids are
    # per row, and the gather keeps the row order.
    made._net = layer._net
    made._net_frame = layer._net_frame
    return made


def deep_owner(layer, ctid, stream, compress=True, orient=True, in_cells=False):
    """A ring stream with per-row variants as a registered DEEP-GENERATED owner.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The receiver the result descends from: its layer numbers, its layout.
    ctid : numpy.ndarray
        Integer ``cell_trans_id`` per ring: the variant whose frame the
        ring's coordinates are expressed in.
    stream : tuple of numpy.ndarray
        ``(x, y, sizes)`` in those frames.
    compress : bool, optional
        Drop collinear joints first -- what every ring a kernel built gets,
        and what a command that only moves existing rows must not do.
    orient : bool, optional
        Turn every ring to the store's winding; off for a stream already in it.
    in_cells : bool, optional
        A report writes these rows in their cells rather than projecting
        them flat first -- for rows each in its own cell's identity frame.

    Returns
    -------
    Layer
        The registered owner, ``deep_rows`` set, rings in the store's winding.

    Notes
    -----
    The compress and orient passes are one compiled call
    (``_kernel.tidy_rings``). The layout's plan goes with the answer while
    it still fits the layout (the variant registry has not grown since it
    was built), so writing the answer to a report does not build it again.
    """
    from davinci.arrays.polygon import PolygonArray
    from davinci.layer import Layer, keep_plan
    from davinci.settings import settings

    x, y, sizes = (np.asarray(c) for c in stream)  # loop-ok: three columns
    if compress or orient:
        threads = int(settings.threads) if settings.threads is not None else 0
        x, y, sizes = _kernel.tidy_rings(x, y, sizes, compress=compress, orient=orient,
                                         threads=threads)
    column, counts = _kernel.generate_owner_columns(sizes, ctid)
    made = Layer.from_vertices(layer.layer, layer.datatype, x, y, sizes,
                               polygon_array=PolygonArray(column, counts),
                               layout=layer._layout)
    made._deep_rows = True
    made._in_cells = bool(in_cells)
    if layer._layout is not None:
        # read as a slot: a C++ route layer whose columns are not built holds
        # no plan, and asking would build them
        try:
            plan = object.__getattribute__(layer, "_plan")
        except AttributeError:
            plan = None
        if plan is not None and plan.get("n_ct") == made._nct():
            keep_plan(made, plan)
        made._register(layer._layout.store, is_original=False)
    return made


def drawn_edges(layer, flat=None):
    """The edges of a polygon layer's flat rows as drawn, as columns.

    Parameters
    ----------
    layer : Layer
        A polygon layer or polygon reference.
    flat : Layer, optional
        Its flat rows, when the caller has them already; else
        ``layer.as_flat()``.

    Returns
    -------
    tuple of numpy.ndarray
        ``(owner, x1, y1, x2, y2)``: one edge per stored vertex of the flat
        rows (``flat``), edge ``j`` ENDING at vertex ``j`` and
        starting at the ring's previous vertex (its last, for its first);
        cut lines and zero-length edges kept. ``owner`` is the ultimate
        owning row (int64); the coordinates keep the run's width.

    Notes
    -----
    Index arithmetic only, no geometry. Memory: the flat rows (once, if
    the layer is not flat already), then four coordinate columns and one
    id column per vertex.
    """
    flat = layer.as_flat() if flat is None else flat
    x, y, sizes, _offsets = flat._host_row_vertices()
    return _kernel.generate_drawn_edges(x, y, sizes, flat.index_ref if flat.is_ref else None)
