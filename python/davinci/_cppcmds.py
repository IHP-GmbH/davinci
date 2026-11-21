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
"""The C++ route's command bodies -- see :mod:`davinci._cppops`."""
from __future__ import annotations

# ``self`` is a ``cpproute.CppLayer``, whose slots (``_handle``, ``_mhandle``,
# ``_rings``, ``_source``) a mixin cannot declare: two bases with slots of
# their own cannot share one instance layout.
# pylint: disable=assigning-non-slot

import functools
import inspect

import numpy as np

from davinci.cmdscope import enter as enter_command
from davinci.cmdscope import leave as leave_command
from davinci._cppops import KEYWORD_COMMANDS, ROUTED_COMMANDS, _kind, _raw
from davinci._cppchecks import CppChecksMixin
from davinci._cppheld import (lent_region, read_forgotten, region_built,
                              region_read, release_forgotten, take_lent_region)
from davinci._cppfilters import CppFiltersMixin, deep_clean_owner, product_of
from davinci._flatlog import routed_command

__all__ = ["CppCommandsMixin"]


def _flat_rows(layer, own_frame=False):
    """A product polygon layer's rows, flat and unmerged.

    Parameters
    ----------
    layer : Layer
        A product polygon layer, or a reference into one -- flat, or
        deep on an open core layout.
    own_frame : bool, optional
        The caller merges the rows (:func:`_bridged_region`): a deep
        layer's placed cells that hold sloped edges come merged in their
        own frame (``placement.route_projection``), as the reference
        decides their crossings. A raw read (a join's rows) leaves it
        False.

    Returns
    -------
    tuple
        ``(x, y, sizes, clockwise, merged_cells)``: numpy columns in the
        top cell's frame, the vertices at the run's width, whether every
        ring is already clockwise (but the holes of a cell merged in its
        own frame, rings of their own after their hull, counter-clockwise),
        and whether some cell's rings come so merged (``own_frame``).

    Raises
    ------
    NotImplementedError
        For a reference into deep rows on a stand-in layout, for
        anything that is not polygons, and for a projection the placement
        tree refuses (a coordinate past the run's width, a size past 63
        bits, more than the memory box): none can be bridged, and the
        call goes to the command's interface
        (:meth:`CppCommandsMixin._cpp_refused`), which refuses it in the
        command's words or else lets this error stand.

    Notes
    -----
    THE BRIDGE IS THE SPAN FORM for a
    layer whose rows are not flat: the placement tree writes the flat
    rings straight from the store, once, at the run's width, clockwise
    (``placement.route_projection``) -- no intermediate flat layer, no
    int64 copy, no orientation pass. A layer whose rows ARE the projection
    (flat, or all in the top) hands over its own columns, whose rings run
    either way: the merge turns those (``clockwise`` False).

    It replaced composing the flat layer first (release 1.2.0's Python
    composition, an int64 widening and a ``Paths64`` copy before the
    merge), which held the flat geometry about four times.
    """
    from davinci import flatness
    from davinci.cpproute import _host

    kind = object.__getattribute__(layer, "_lay_type")
    flat = flatness._is_flat_already(layer)
    if (kind == "polygon" and (flat or flatness._all_in_top(layer))) \
            or (kind == "polygon_ref" and flat):
        x, y, sizes, _off = layer._host_row_vertices()
        return x, y, sizes, False, False
    if kind not in ("polygon", "polygon_ref"):
        raise NotImplementedError(f"no C++ bridge for a {kind!r} layer here")
    from davinci.placement import can_flatten_natively, route_projection

    try:
        if kind == "polygon_ref":
            # A REFERENCE INTO ROWS IN THEIR CELLS' FRAMES -- a selection of
            # a deep read (``with_area`` ...): the tree projects the rows it
            # names straight from its owner's stream. Only the core's walk
            # reads scattered rows, so a stand-in layout is refused.
            if not can_flatten_natively(layer._layout):
                raise NotImplementedError(
                    "no C++ bridge for a 'polygon_ref' layer here")
        elif not flatness._flattens_natively(layer):
            # A layer that names no variants, or a stand-in layout: the
            # layer's own composition (`_flatten_compose`, the placement
            # tree's expand) is the only flatten it has.
            sizes, x, y = layer._flatten_compose(layer._flatten_plan())[:3]
            return _host(x), _host(y), _host(sizes), False, False
        sizes, x, y, merged_cells = route_projection(layer, own_frame=own_frame)
    except (OverflowError, MemoryError, TypeError, ValueError) as exc:
        raise NotImplementedError(f"the flat projection is refused: {exc}") \
            from exc
    return x, y, sizes, True, merged_cells


def _flat_rows_near(layer, partner):
    """The flat rows of a deep polygon layer that can meet a small merged partner, or None.

    Parameters
    ----------
    layer : Layer
        A product polygon layer (an adopted read's source).
    partner : davinci._kernel.Region
        The other operand of ``&``, merged, not empty.

    Returns
    -------
    tuple or None
        ``(x, y, sizes, clockwise, merged_cells, rows)``: what
        :func:`_flat_rows` (``own_frame=True``) answers, but only its rows
        whose box touches a box of the partner's cover -- in the same order,
        an own-frame hole with its hull -- and ``rows``, how many rows the
        whole projection holds. None when this does not apply and the caller
        reads :func:`_flat_rows`: switched off (``_SPLIT_NEAR_COVER``, or
        the split not placing by outline), a layer whose rows are its own
        flat columns (nothing is projected for those), one the placement
        tree does not write, a layer of fewer than ``_SPLIT_MIN_ROWS`` flat
        rows, or a partner past ``_COVER_MOST_POLYGONS`` polygons or
        ``_COVER_MOST_VERTICES`` vertices.

    Raises
    ------
    NotImplementedError
        As :func:`_flat_rows`.

    Notes
    -----
    THE COVER, NOT THE BOX: the partner's polygons cut in slabs at every
    vertex height (``davinci._cppboxes._cover_boxes``, on the hulls and holes
    as rings of their own, never keyholed), each box grown by a dbu. A
    frame -- a seal ring, whose box is the whole die -- becomes its bars,
    so the walk drops every placement inside the die. A row the split would
    reach (its box meets a partner edge) or find inside the partner has its
    box on the partner, so on one of these boxes: every such row is here,
    and the split, which places each row by itself, answers as over the
    whole stream. Memory: 32 B per cover box; the kept rows.
    """
    from davinci._cppboxes import _cover_boxes

    if not (_SPLIT_NEAR_COVER and _SPLIT_BY_OUTLINE) or not projected_deep(layer):
        return None
    flat = _flat_row_count(layer)
    if flat is None or flat < _SPLIT_MIN_ROWS \
            or int(partner.count()) > _COVER_MOST_POLYGONS \
            or int(partner.vertex_count()) > _COVER_MOST_VERTICES:
        return None
    px, py, psizes = partner.hull_and_hole_rings()
    cover = _cover_boxes(px, py, psizes)
    cover[:, :2] -= 1
    cover[:, 2:] += 1
    return flat_rows_within(layer, cover)


def projected_deep(layer):
    """Whether :func:`_flat_rows` reads a layer through the placement tree's projection.

    Parameters
    ----------
    layer : Layer
        A product polygon layer or reference.

    Returns
    -------
    bool
        True for a deep owner the tree writes natively and a reference into
        rows of one on an open core layout; False for rows that are their
        own flat columns (flat, or all in the top), a stand-in layout and
        anything not polygons. O(1) beyond the flatness tests.
    """
    from davinci import flatness
    from davinci.placement import can_flatten_natively

    kind = object.__getattribute__(layer, "_lay_type")
    if kind not in ("polygon", "polygon_ref") or flatness._is_flat_already(layer) \
            or (kind == "polygon" and flatness._all_in_top(layer)):
        return False
    if kind == "polygon_ref":
        return bool(can_flatten_natively(layer._layout))
    return bool(flatness._flattens_natively(layer))


def flat_rows_within(layer, windows):
    """:func:`_flat_rows` (``own_frame=True``) of a deep layer, only the rows whose box touches a window.

    Parameters
    ----------
    layer : Layer
        A layer :func:`projected_deep` takes.
    windows : numpy.ndarray
        ``(k, 4)`` int64 closed boxes ``x0, y0, x1, y1`` in the top's frame.

    Returns
    -------
    tuple
        ``(x, y, sizes, clockwise, merged_cells, rows)``: the kept rows as
        :func:`_flat_rows` writes them, in its order -- an own-frame hole
        exactly when its hull is kept -- clockwise True, and ``rows``, how
        many rows the whole projection holds.

    Raises
    ------
    NotImplementedError
        As :func:`_flat_rows`.
    """
    from davinci.placement import route_projection

    try:
        sizes, x, y, merged_cells, rows = route_projection(
            layer, own_frame=True, windows=windows)
    except (OverflowError, MemoryError, TypeError, ValueError) as exc:
        raise NotImplementedError(f"the flat projection is refused: {exc}") \
            from exc
    return x, y, sizes, True, merged_cells, int(rows)


def _holds_no_rows(layer):
    """Whether a live product layer or reference holds no rows at all.

    Parameters
    ----------
    layer : Layer
        A product layer (the source of an adopted C++ layer).

    Returns
    -------
    bool
        True for a polygon or edge owner with no rows, and for a polygon
        or edge reference whose index is empty -- whatever its owner is,
        flat or deep: a reference names rows of its owner, so naming none
        it holds nothing. False for a forgotten layer, which every body
        refuses in its own words.

    Notes
    -----
    READ FROM THE SLOTS, NOT THE ROWS: an empty reference into a deep
    owner cannot be bridged (its rows are not flat), so the route used to
    hand every command over it to release 1.2.0's Python body -- which
    lifted and clipped the OTHER operand's rows to answer what the empty
    one already says. Measured on an IHP design (Lumos): ``... - svaricap``, svaricap
    an empty reference, 1.1 s and +645 MB per contact rule. O(1).
    """
    get = functools.partial(object.__getattribute__, layer)
    if not get("_valid"):
        return False
    kind = get("_lay_type")
    if kind in ("polygon_ref", "edge_ref"):
        index = get("_index_ref")
        return index is not None and int(index.shape[0]) == 0
    if kind == "polygon":
        sizes = get("_sizes")
        return sizes is not None and len(sizes) == 0
    return False


def _host_column(column):
    """A carrier column as a host numpy array, without a copy, or None.

    Parameters
    ----------
    column : numpy.ndarray or sequence
        One column of a polygon layer. An object with ``detach`` and
        ``device`` (a foreign array a caller built) is copied to the
        host.

    Returns
    -------
    numpy.ndarray or None
        The column itself (numpy), the foreign array on the host, or the
        sequence as an array; None for one numpy cannot read --
        :func:`_checked_carrier` then refuses the carrier (``TypeError``).
    """
    if isinstance(column, np.ndarray):
        return column
    device = getattr(column, "device", None)
    try:
        if device is not None and hasattr(column, "detach"):
            return column.detach().cpu().numpy()
        return np.asarray(column)
    except (TypeError, ValueError, RuntimeError):
        return None


def _check_ring_windows(x, y, sizes, starts):
    """Validate native ring-buffer windows before geometry is read.

    Parameters
    ----------
    x, y : numpy.ndarray
        Caller coordinate buffers.
    sizes, starts : numpy.ndarray
        Ring counts and offsets.

    Raises
    ------
    TypeError, ValueError
        For malformed buffer types or windows.
    """
    from davinci._kernel import port_p2_check_windows

    port_p2_check_windows(x, y, sizes, starts)


def _checked_carrier(layer):
    """Refuse a malformed carrier before the bridge reads it.

    Parameters
    ----------
    layer : Layer
        A product polygon layer.

    Raises
    ------
    TypeError, ValueError, OverflowError
        For columns of two lengths or widths, floats, two dimensions,
        windows that are negative, overlap or overrun the vertices: the
        command's refusal, in the words release 1.2.0's commands used. The
        route never reads such a carrier.

    Notes
    -----
    On the host, in numpy (:func:`_check_ring_windows`). The ring stream
    itself is checked again where C++ walks it.
    """
    from davinci._kernel import port_p3_gather

    starts = (port_p3_gather(layer.offsets, layer.index_ref)
              if layer.is_ref and isinstance(layer.index_ref, np.ndarray)
              else layer.starts)
    columns = [_host_column(c)  # loop-ok: four columns
               for c in (layer.x, layer.y, layer.sizes, starts)]
    if any(c is None for c in columns):  # loop-ok: four buffers
        raise TypeError("native ring admission requires host buffers")
    _check_ring_windows(*columns)


def _bridged_rows(layer):
    """:func:`_flat_rows` as a checked int64 ring stream (``join``'s rows).

    Parameters
    ----------
    layer : Layer
        A product polygon layer.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y, sizes)``, int64, a consistent ring stream.

    Raises
    ------
    NotImplementedError
        As :func:`_flat_rows` and :func:`_checked_carrier`.
    """
    from davinci._kernel import check_stream

    _checked_carrier(layer)
    x, y, sizes, _clockwise, _apart = _flat_rows(layer)
    return check_stream(x, y, sizes)


def _bridged_region(layer, key):
    """A product polygon layer, read MERGED into a flat-engine region.

    Parameters
    ----------
    layer : Layer
        A product polygon layer.
    key : int
        Its flat-engine layer key.

    Returns
    -------
    davinci._kernel.Region
        The merged region.

    Raises
    ------
    NotImplementedError
        As :func:`_flat_rows`.
    TypeError, ValueError, OverflowError
        As :func:`_checked_carrier`, and for a ring stream the merge refuses
        (sizes that do not tile the columns, a coordinate past +-2**60).

    Notes
    -----
    THE ROUTE'S READ. The merge reads :func:`_flat_rows`' columns where
    they lie (``Region.from_spans``): between the store and the merged
    region the flat geometry exists once, at the run's width.

    A LARGE MERGE'S TRANSIENTS ARE HANDED BACK AT ONCE, as a product
    flatten's are (``davinci.heap``): the merge frees them in its OpenMP
    threads' arenas, where the command's next step -- the boolean that
    asked for this region -- does not reuse them, and the command's own
    end comes too late. On basilisk's density table GatPoly's read left
    2.3 GB free in the arenas (RSS 9.5 GB) as ``drawn | filler`` went on
    to its union, which passed a 12 GiB cap. Only from
    :data:`_TRIM_AFTER_MERGE` vertices read: the trim walks every free
    chunk.

    THE HIERARCHICAL READ MERGE, behind its switch (``davinci._cpphmerge``,
    off by default): a deep read is merged per cell, the touching pieces
    resolved where they meet, and the region held from that answer's flat
    view -- the same polygons, except that a crossing of two placements'
    sloped edges between grid points is rounded in the frame of the cell
    where they meet and may lie 1 dbu from the flat merge's (as KLayout's
    deep merge rounds it; ``davinci._cpphmerge``). A layer it does not take
    is merged flat as above.
    """
    from davinci import _cpphmerge
    from davinci._kernel import Region

    from davinci import _flatlog

    _checked_carrier(layer)
    ticket = _flatlog.start(layer)
    if _cpphmerge.enabled():
        region = _cpphmerge.merged_region(layer, key)
        if region is not None:
            _flatlog.finish(ticket, region)
            return region
    x, y, sizes, clockwise, _apart = _flat_rows(layer, own_frame=True)
    region = Region.from_spans(key, x, y, sizes, clockwise=clockwise)
    _flatlog.finish(ticket, region)
    if int(x.shape[0]) >= _TRIM_AFTER_MERGE:
        from davinci.heap import release_freed_heap

        del x, y, sizes
        release_freed_heap(floor=0)
    return region


def _edge_rows(layer):
    """A product edge layer's edges as ``(n, 4)`` int64 rows.

    Parameters
    ----------
    layer : Layer
        A flat edge owner, or a reference naming rows of one (a
        selection's answer: ``with_length``, ``interacting`` ...).

    Returns
    -------
    numpy.ndarray
        x1, y1, x2, y2 per edge; a reference's own rows, in its order.

    Raises
    ------
    NotImplementedError
        For anything but a flat edge owner or a reference into one.
    """
    from davinci import flatness
    from davinci.cpproute import _host

    kind = object.__getattribute__(layer, "_lay_type")
    if kind not in ("edge", "edge_ref") or not flatness._is_flat_already(layer) \
            or flatness._deep_edge_owner(layer):
        raise NotImplementedError(f"no C++ bridge for a {kind!r} layer here")
    from davinci._kernel import port_p2_edge_columns

    ea = layer.edge_array
    return port_p2_edge_columns(*(_host(c) for c in
                                  (ea.x1, ea.y1, ea.x2, ea.y2)))  # loop-ok: four buffers


#: A join reads its operands' held regions united only when one holds at
#: most this fraction of the other's polygons (``_joined_view``).
_JOIN_UNION_SHARE = 1 / 64

#: ``A - B`` / ``A & B`` merge only the rows of A that B reaches
#: (``CppCommandsMixin._cpp_boolean_by_reach``) when A has at least this
#: many flat rows -- below it the whole merge is cheap and the answer stays
#: the merged one --
_SPLIT_MIN_ROWS = 1 << 16
#: and B reaches at most 1 / this share of A's rows. Basilisk's resistor
#: markers -- 945 k and 1.87 M flat polygons on Metal3 / Metal2 -- reach 17 %
#: of the metal's rows; a partner reaching most rows leaves little to spare.
_SPLIT_REACHED_SHARE = 2
#: The split places a row whose box meets a box of B by B's outline (inside
#: B, apart, or across it), so a B that frames the design -- a chip
#: boundary, a seal ring -- reaches only the rows across its outline. A
#: switch for tests and A/B runs; False is the split by boxes alone.
_SPLIT_BY_OUTLINE = True
#: ``A & B`` of a deep A projects only A's rows near a box of B's cover
#: (:func:`_flat_rows_near`), when B holds at most this many polygons and
#: vertices (the cover is built in numpy, O(vertices^2)). A switch for tests
#: and A/B runs; False projects the whole layer, as before.
_SPLIT_NEAR_COVER = True
_COVER_MOST_POLYGONS = 4_096
_COVER_MOST_VERTICES = 4_096
#: The other way round: ``A - B`` / ``A & B`` with a SMALL A and a large
#: read B that holds no region merge only the rows of B that A's polygons
#: reach (``CppCommandsMixin._cpp_boolean_near``), and a two-layer check of
#: A against B merges only B's rows within the check's reach -- when A's
#: flat projection holds at most this many rows (or A holds its region): a
#: bound on the merge made of A here, which B's share below keeps a
#: sixty-fourth of B's at most --
_NEAR_MOST_ROWS = 1 << 22
#: and B's holds at least this many times A's (and at least
#: ``_SPLIT_MIN_ROWS``). A switch for tests and A/B runs.
_NEAR_SHARE = 64
_NEAR_PARTNER = True
#: ``area()`` of a layer whose merged region the route holds is summed in
#: C++ (:meth:`CppCommandsMixin.area`). A switch for tests and A/B runs.
_AREA_FROM_REGION = True
#: A read merged from at least this many flat vertices hands the merge's
#: freed transients back to the system at once (:func:`_bridged_region`).
_TRIM_AFTER_MERGE = 1 << 24
#: ``with_density`` / ``without_density`` of such a layer measure every
#: window from that region in C++ (:class:`_RegionMeasure`). A switch for
#: tests and A/B runs.
_DENSITY_FROM_REGION = True


class _NoWindowAreas(Exception):
    """The region could not measure the grid (no topology, a grid too large)."""


class _RegionMeasure:
    """The density scan's readings of a route layer, from its merged region.

    Parameters
    ----------
    layer : CppLayer
        The receiver, whose layer, datatype and layout the windows take.
    region : davinci._kernel.Region
        Its merged region.

    Notes
    -----
    THREE READINGS -- the box, twice the area inside every window, the
    layer of windows -- with no row of the receiver read: each window's
    area is summed from the region in place (``Region.window_areas``): 48 B
    per window per thread, nothing per polygon. (Pairing every merged edge
    with the windows it spans instead took more than 12 GiB on basilisk's
    Activ density.)
    """

    __slots__ = ("layer", "region")

    def __init__(self, layer, region):
        """Hold the receiver and its region.

        Parameters
        ----------
        layer : CppLayer
            The receiver.
        region : davinci._kernel.Region
            Its merged region.
        """
        self.layer = layer
        self.region = region

    def box(self):
        """The region's box.

        Returns
        -------
        tuple or None
            ``(lo_x, lo_y, hi_x, hi_y)`` in dbu, or None when empty.
        """
        return self.region.bbox()

    def covered(self, origin, count, size, step):
        """Twice the region's area inside every window.

        Parameters
        ----------
        origin, count, size, step : tuple
            The grid in dbu: the first window's corner, ``(nx, ny)``, the
            window and the pitch.

        Returns
        -------
        numpy.ndarray
            int64, shape ``(nx, ny)``.

        Raises
        ------
        _NoWindowAreas
            When the region cannot answer (no topology, a grid too large).
        """
        got = self.region.window_areas(origin, count, size, step)
        if got is None:
            raise _NoWindowAreas()
        return got

    def windows(self, corners, size):
        """The windows that passed, as a registered polygon layer.

        Parameters
        ----------
        corners : tuple or None
            ``(x0, y0)`` int64 columns; None for no window at all.
        size : tuple
            ``(sw, sh)`` in dbu.

        Returns
        -------
        Layer
            One clockwise box per window, unmerged.
        """
        from davinci import _kernel
        from davinci.cpproute import _polygon_layer
        if corners is None:
            empty = _kernel.facade_sequence(0)
            return _polygon_layer(self.layer, empty, empty, empty, clean=False)
        x0, y0 = (np.asarray(c, dtype=np.int64) for c in corners)  # loop-ok: two interface columns
        x, y, sizes = _kernel.facade_point_boxes(x0, y0, 0, 0, *size)
        x, y, sizes = _kernel.tidy_rings(x, y, sizes)
        return _polygon_layer(self.layer, x, y, sizes, clean=False)


def _flat_row_count(layer):
    """How many rows a product polygon layer's flat projection would hold.

    Parameters
    ----------
    layer : Layer
        A product polygon owner or reference (an adopted layer's source).

    Returns
    -------
    int or None
        Each stored row's cell occurrences, summed (``flatness._flat_size``:
        no projection, O(stored rows)); None when it cannot be counted.
    """
    from davinci import flatness

    try:
        if object.__getattribute__(layer, "_lay_type") not in ("polygon", "polygon_ref"):
            return None
        return int(flatness._flat_size(layer))
    except (AttributeError, KeyError, IndexError, TypeError, ValueError, RuntimeError):
        return None


def _held_region(layer):
    """The merged region a layer of this route already holds, or None.

    Parameters
    ----------
    layer : Layer
        Any layer.

    Returns
    -------
    davinci._kernel.Region or None
        The region its commands read, when it exists already -- nothing is
        merged here; None for a product layer or one not merged yet.
    """
    from davinci.cpproute import CppLayer

    if not isinstance(layer, CppLayer) or layer._mhandle is False:
        return None
    if layer._mhandle is not None:
        return layer._mhandle
    return layer._handle


def _joined_view(mine, theirs):
    """A join's merged view, from its operands' held regions, or False.

    Parameters
    ----------
    mine : CppLayer
        The join's receiver.
    theirs : Layer
        Its argument, as the caller passed it.

    Returns
    -------
    davinci._kernel.Region or bool
        The union of both operands' merged regions -- the merged view of
        the join's rows -- or False: the view is merged from the rows when
        a command first reads it.

    Notes
    -----
    A SMALL LAYER JOINED TO A LARGE ONE WHOSE MERGE IS HELD: the union of
    two merged regions is the merge of all their rows, and when both are
    held already and one is small, the union is a boolean over the few
    clusters the small one meets instead of a merge of every row. On
    OpenTestChip (deep) Cnt.c's ``activ.join(activ_mask) - digibnd`` merged
    every flat row of the activ read again (28 s; Cnt.c.digibnd the same)
    while the read's merged region was held.

    ONLY THEN. A region is never made here for the join: two LARGE
    operands' union cost more than the rows' merge -- the six-layer
    GatPoly:filler chain took 552 s instead of 11 s on OpenTestChip when
    every operand was merged and united step by step -- and a region made
    for a filler read would be held for the run.

    THE LARGE OPERAND FIRST: the union answers each polygon of its first
    operand whose box meets no polygon of the second as it stands, with no
    cluster made for it, so its work and transient memory are those of the
    small operand and the part of the large one it comes near (with the
    small one first, only the small one's far polygons would be spared).
    Before the union answered far polygons outright, every polygon of both
    was a cluster of its own: on Arlet6502 (deep) the Activ:filler table's
    ``cont_drw.join(gatpoly_drw)`` -- 2,053,531 merged contacts, 11,486
    merged GatPoly polygons -- took 49.5 s and +2.7 GB, against well under
    a second for the rows' merge.

    Memory: the view's polygons, which the rows' merge would hold as well;
    transient, 2 B per polygon of the large operand and a box grid over the
    small one's polygons, plus the clusters of the pieces they meet.
    """
    held = _held_region(mine), _held_region(theirs)
    if held[0] is None or held[1] is None:
        return False
    small, large = sorted(held, key=lambda region: int(region.count()))
    if int(small.count()) > int(large.count()) * _JOIN_UNION_SHARE:
        return False
    pieces, merged = _boolean_of(large, small, "or")
    return pieces if merged is None else merged


#: Flat rows below which the flat merge of an operand costs too little to
#: matter: a pair whose larger operand projects to fewer stays on the flat
#: route (:func:`_deep_pair_wanted`).
_DEEP_PAIR_FLAT_FLOOR = 1 << 16


def _deep_source(layer, built_ok=False):
    """The product layer behind a boolean operand, when it can be deep, or None.

    Parameters
    ----------
    layer : Layer
        A polygon operand, as the route holds it.
    built_ok : bool, optional
        True: an ADOPTED layer (:meth:`davinci.cpproute.CppLayer.adopt`)
        answers its product layer even after the route built its flat
        region. False (the default): a route layer holding a handle is
        flat.

    Returns
    -------
    Layer or None
        The layer itself, or the product layer a route layer was adopted
        from while it holds no handle (with ``built_ok``, an adopted
        layer's product layer whatever it holds). None for a layer a C++
        command made (its rows are a flat region).

    Notes
    -----
    BUILT_OK. An adopted layer's rows are its product layer's rows, in
    their cells; its handle is only the flat region a routed command asked
    of them, so the pair is as deep as a fresh read's. A deck that shares
    its reads with a deck run before it in one process (the IHP antenna
    deck after the main deck's setup, in one process or in a table worker
    forked after it) receives them with the regions that setup built; the
    callers that read them deep are :func:`_answered_in_cells` (only where
    the cover route would take the pair) and :func:`_kept_deep`. Any other
    route layer -- an answer born over a handle, a merged view (whose rows
    are its receiver's MERGED), a join's rows -- is deep only while it
    holds no handle.

    THE SLOTS ARE READ AS SET, never through the attribute: a lazy route
    layer (``HierCppLayer``, ``HierCoverLayer``, ``PartedUnion``) makes
    ``_handle`` / ``_mhandle`` properties that BUILD its merged region on
    first read -- which ``object.__getattribute__`` still runs, so asking
    whether an operand could be deep built the whole merged region of
    every such operand of an ``&`` / ``-``. Such a layer holds no
    ``_source``, so it answers None either way.
    """
    from davinci.cpproute import CppLayer, JoinedRows

    if not isinstance(layer, CppLayer):
        return layer
    if isinstance(layer, JoinedRows):
        # a route join's answer: flat rows, and reading its handle slot
        # would concatenate them
        return None
    slots = CppLayer.__dict__
    try:
        source = slots["_source"].__get__(layer, CppLayer)
    except AttributeError:
        source = None
    if built_ok and type(layer) is CppLayer and source is not None \
            and not isinstance(source, CppLayer):
        return source
    if slots["_handle"].__get__(layer, CppLayer) is not None \
            or slots["_mhandle"].__get__(layer, CppLayer) is not None:
        return None
    return source


def _empty_source(layer, built_ok=False):
    """Whether an operand is a product layer (or adopted from one) holding no rows.

    Parameters
    ----------
    layer : Layer
        A polygon operand, as the route holds it.
    built_ok : bool, optional
        As :func:`_deep_source`.

    Returns
    -------
    bool
        :func:`_holds_no_rows` of :func:`_deep_source`; False for a layer a
        C++ command made, whose rows only its handle knows.
    """
    source = _deep_source(layer, built_ok)
    return source is not None and _holds_no_rows(source)


def _deep_operand(layer, built_ok=False):
    """Whether a boolean operand is a deep layer the flatness test keeps deep.

    Parameters
    ----------
    layer : Layer
        A polygon operand of ``&``, ``-`` or ``join``, as the route holds it.
    built_ok : bool, optional
        As :func:`_deep_source`.

    Returns
    -------
    bool
        True for a product layer -- or a route layer adopted from one,
        holding no handle yet -- whose rows the flatness test sends deep
        (:func:`davinci.flatness.prefers_deep`: its flat projection is
        well past its stored rows). False for a layer a C++ command made
        (its rows are flat already) and for anything flat.
    """
    from davinci import flatness

    source = _deep_source(layer, built_ok)
    if source is None:
        return False
    try:
        return bool(flatness.prefers_deep(source))
    except (AttributeError, NotImplementedError, TypeError, ValueError):
        return False


def _deep_pair_wanted(mine, theirs, empty_ok=False, built_ok=False):
    """Whether ``&`` / ``-`` / ``join`` of two operands should take the deep form.

    Parameters
    ----------
    mine, theirs : Layer
        The operands, as the route holds them.
    empty_ok : bool, optional
        ``join``: an operand that holds no rows counts as deep (joining it
        changes nothing), so a deep read joined to an empty layer stays deep.
    built_ok : bool, optional
        As :func:`_deep_source`: a read whose flat region was built counts.

    Returns
    -------
    bool
        True when both operands are deep (:func:`_deep_operand`; with
        ``empty_ok`` one of them may be empty instead) and the larger one's
        flat projection holds at least :data:`_DEEP_PAIR_FLAT_FLOOR` rows.

    Notes
    -----
    WHY. The route answers ``a & b`` and ``a - b`` from both operands'
    FLAT merged regions. When both are deep reads that every row of the
    other cuts -- GatPoly against Activ, every transistor's gate -- the
    stored-row answers (``davinci._cpphier.hier_boolean``) refuse and the
    flat merge of both is the whole cost: on FMD_QNC_09_greyhound_ihp_top
    (677 stored Activ polygons, 544 GatPoly, 111.9 M occurrence paths)
    ``gatpoly & activ`` took 137 s and 5.8 GB on 8 threads, and the IHP
    antenna deck's ten such booleans 46.6 min, against 0.2 s for release
    1.2.0's deep boolean of the same pair on the same machine. The deep
    form (the compiled lift, :func:`_deep_lifted`) answers per cell and
    placement; its answer is a deep product layer, so the next boolean
    over it and another deep read is deep too.

    THE FLOOR keeps small layouts on the flat route, whose merged answer
    (one row per merged piece) later commands and their tests read; below
    it the flat merge takes milliseconds.

    Cost: a stored-to-flat row count per operand (the layout's
    multiplicity table, cached per layout); nothing is projected.
    """
    from davinci import flatness

    deep = [_deep_operand(mine, built_ok), _deep_operand(theirs, built_ok)]
    if not any(deep):
        return False
    if empty_ok:
        deep = [d or _empty_source(lay, built_ok) for d, lay in zip(deep, (mine, theirs))]  # loop-ok: two
    if not all(deep):
        return False
    try:
        flat = max(flatness._flat_size(_deep_source(lay, built_ok))  # loop-ok: two operands
                   for lay in (mine, theirs) if _deep_operand(lay, built_ok))
    except (AttributeError, NotImplementedError, TypeError, ValueError):
        return False
    return flat >= _DEEP_PAIR_FLAT_FLOOR


def deep_pair(a, b):
    """Whether a polygon command over ``a`` and ``b`` runs deep.

    Parameters
    ----------
    a, b : davinci.layer.Layer
        The two polygon operands.

    Returns
    -------
    bool
        True when BOTH view one layout -- as stored owners, references,
        deep-generated or flat-generated layers -- and EITHER routes deep
        (``flatness.prefers_deep``). False keeps the flat route.

    Notes
    -----
    EITHER SIDE'S DEPTH SENDS THE PAIR DEEP: the walk does not care which
    operand brought the hierarchy, and flattening the deep one to suit the
    shallow one is what the deep route exists to avoid. An edge-pair
    receiver never routes here: its rows are the flat projection by
    construction.
    """
    from davinci import flatness

    for lay in (a, b):                               # loop-ok: args
        if lay._layout is None or lay.lay_type not in ("polygon", "polygon_ref"):
            return False
    if a._layout is not b._layout:
        return False
    return flatness.prefers_deep(a) or flatness.prefers_deep(b)


def _deep_lifted(mine, theirs, op, built_ok=False, native_only=False):
    """``mine & theirs`` / ``mine - theirs`` answered in the cells, or None.

    Parameters
    ----------
    mine, theirs : Layer
        Polygon operands :func:`_deep_pair_wanted` sends deep, as the route
        holds them.
    op : {"and", "not"}
        Which boolean.
    built_ok : bool, optional
        As :func:`_deep_source`.
    native_only : bool, optional
        Decline a pair the compiled lift cannot answer.

    Returns
    -------
    Layer or None
        The compiled lift's answer (``_cppresolve.lifted``) of the two
        product layers: a deep owner, each piece in its own cell's frame,
        read merged by every later reader, its rings the geometry core's
        exact booleans. None when the lift does not take the pair (not a
        deep pair, a placement off the quarter turn, a row of a
        non-identity variant, too few placed copies) -- the caller's flat
        route answers then.

    Notes
    -----
    NEVER THE PER-COPY ROUTE: placing every copy of both operands' rows in
    the top frame where the lift refuses is the flat projection under
    another name, so the flat route answers instead.

    ``native_only`` is kept for the callers' one spelling: the lift is
    compiled in every case.

    Cost: what the lift costs -- every stored row answered against its own
    subtree once, and only the pieces an outside intruder reaches lifted,
    one copy per placement of their cell.
    """
    del native_only
    from davinci import _cppresolve

    left, right = _deep_source(mine, built_ok), _deep_source(theirs, built_ok)
    if left is None or right is None or not deep_pair(left, right):
        return None
    got = _cppresolve.lifted(op, left, right)
    return None if got is _cppresolve.REFUSED else got


def _answered_in_cells(layer, other, op, native_only=False):
    """A polygon boolean answered without either operand's flat region, or None.

    Parameters
    ----------
    layer, other : Layer
        Polygon operands, neither raw, as the route holds them.
    op : {"and", "not", "or", "xor"}
        Which boolean.
    native_only : bool, optional
        Keep the lift on compiled execution only.

    Returns
    -------
    Layer or None
        :func:`_kept_deep`'s answer, else ``davinci._cpphier.hier_boolean``'s:
        an isolated read's stored rows (A CUT LAYER STAYS AT STORED SIZE
        where the other operand is empty or overlaps none of its rows, and
        the partial answer), then -- ``&`` / ``-`` of TWO DEEP LAYERS
        (:func:`_deep_pair_wanted`) -- the lift's answer in their cells
        (:func:`_deep_lifted`), then the cover route over an abutting read.
        None when none of them takes the pair: the caller's flat route
        answers then.

    Notes
    -----
    THE LIFT AFTER THE STORED ROWS, BEFORE THE COVER ROUTE. All three answer
    a deep pair exactly. The cover route's answer is not a deep owner, so
    every boolean after it is a flat one: on FMD_QNC_09_greyhound_ihp_top,
    with the cover route first, ``gatpoly & activ`` peaked at 2.4 GB (0.9 GB
    lifted) and the antenna deck's ``nactiv_con.join(pactiv_con)`` passed
    5.8 GB, against 1.47 GB for the whole derivation block lifted (8
    threads).

    The view's stored-row answer leaves a different layer for the commands
    after it: the read's stored rows, which a later selection decides one
    by one (``davinci._cppmeets.hier_meet``) and a later boolean answers the
    same way; the lift's answer is a generated owner in the cells, which
    neither of those takes, so a selection over it projects and merges it
    flat. On a GF180 caravel core (caravel_180014fb), ``ncomp = comp &
    nplus`` lifted made PP.6's and NP.6's ``ncomp.interacting(pplus)``
    project and merge the whole lifted owner, about 10x the rule's time over
    comp's view.

    A READ WHOSE FLAT REGION WAS BUILT (by an earlier command; ``built_ok``
    in :func:`_deep_source`) is offered the lift ONLY WHERE THE COVER ROUTE
    WOULD TAKE THE PAIR (:func:`davinci._cpphier_cover.cover_takes`), in
    the cover route's place; elsewhere the flat route answers it from the
    region it holds, as before. Measured both ways: on
    FMD_QNC_09_greyhound_ihp_top the IHP antenna deck, run after the main
    deck's setup on the same reads, took 400-421 s on its derivation block
    through the cover route and 11 s lifted (a standalone run 10-12 s);
    on the GF180 caravel_180014fb core, where the flat route answered such
    pairs (``via1 - metal1``, up to 1.2 M flat rows each), lifting them
    instead took its main deck from 358 s to 435 s (PL.6, V1.2b and V1.3a
    the most).
    """
    from davinci._cpphier import hier_boolean
    from davinci._cpphier_cover import cover_takes

    kept = _kept_deep(layer, other, op)
    if kept is not None:
        return kept
    lift = None
    if op in ("and", "not"):
        if _deep_pair_wanted(layer, other):
            lift = functools.partial(_deep_lifted, layer, other, op, native_only=native_only)
        elif cover_takes(layer, other) \
                and _deep_pair_wanted(layer, other, built_ok=True):
            lift = functools.partial(_deep_lifted, layer, other, op, built_ok=True, native_only=native_only)
    return hier_boolean(layer, other, op, lift=lift)


def _joined_to_empty(mine, theirs):
    """``mine.join(theirs)`` when one operand holds no rows: the other, as it is.

    Parameters
    ----------
    mine, theirs : Layer
        Polygon operands of ``join``, neither raw, as the route holds them.

    Returns
    -------
    CppLayer or None
        A new route layer over the non-empty operand's product layer
        (:func:`_deep_source`) -- the same rows in the same cells, no
        handle yet -- when that layer is a READ, the other operand is a
        product layer (or adopted from one) holding no rows and neither
        carries properties. None otherwise: for a non-empty operand a C++
        command made (its rows are a handle's, answered by the joins
        below), and for a generated one -- the answer would view its
        columns, which ``forget()`` releases, so forgetting the operand
        would kill the join (a read's ``forget()`` keeps them).

    Notes
    -----
    WHY. A join concatenates, so joining nothing hands the rows back
    unchanged -- exact by construction. The route instead built the flat
    region of the non-empty side: on FMD_QNC_09_greyhound_ihp_top the IHP
    antenna deck's ``psd.join(nsd_block)`` and ``nwell.join(pwell_block)``,
    both blocks empty, made flat regions of 2.16 M and 1.39 M polygons
    from 312 and 227 stored ones, and every later boolean over them was a
    flat boolean at that size.

    A READ WHOSE FLAT REGION WAS BUILT COUNTS (``built_ok``): the answer is
    the read re-adopted, no handle, nothing computed -- the IHP antenna
    deck's ``psd.join(nsd_block)`` on reads the main deck's setup used.

    ONLY FOR A PAIR THE DEEP FORM TAKES (:func:`_deep_pair_wanted` with
    ``empty_ok``: the kept side deep and past the flat-size floor). Below
    the floor the join stays the route's own derived layer, as before:
    the hierarchical checks that read a derived operand differently from
    a read keep their routes on small layouts.

    Cost: O(1); the answer shares the operand's columns.
    """
    # the slots as set (_set_slot), never the route layer's materialising
    # lookup
    from davinci.cpproute import CppLayer, _set_slot

    if not _deep_pair_wanted(mine, theirs, empty_ok=True, built_ok=True):
        return None
    for empty, kept in ((theirs, mine), (mine, theirs)):  # loop-ok: two sides
        if not _empty_source(empty, built_ok=True):
            continue
        source = _deep_source(kept, built_ok=True)
        if source is None or not _set_slot(source, "_valid") \
                or not source._is_read() \
                or _set_slot(_deep_source(empty, built_ok=True), "_props") is not None \
                or _set_slot(source, "_props") is not None:
            return None
        return CppLayer.adopt(source)
    return None


def _stitchable(name, handle):
    """A polygon answer whose rings the export can stitch, or a refusal.

    Parameters
    ----------
    name : str
        The command, for the refusal's message.
    handle : davinci._kernel.Region
        The answer.

    Returns
    -------
    davinci._kernel.Region
        ``handle``, or the same polygons with a stranded hole corner
        placed (``Region.with_stranded_holes_placed``).

    Raises
    ------
    NotImplementedError
        When a hole is still not inside its hull after that.
    """
    if handle.exportable():
        return handle
    placed = handle.with_stranded_holes_placed()
    if placed is None or not placed.exportable():
        raise NotImplementedError(
            f"{name}: a hole of the answer is not inside its hull, "
            "so its rings cannot be stitched")
    return placed


def _boolean_of(mine, theirs, op):
    """A boolean of two merged regions, an empty operand answered outright.

    Parameters
    ----------
    mine, theirs : davinci._kernel.Region
        The operands, merged.
    op : {"and", "not", "or", "xor"}
        The boolean.

    Returns
    -------
    tuple
        ``(pieces, merged)``: the answer's polygons -- an operand itself
        where one is empty, which is safe because a handle is never
        changed after it is made -- and their merged view, or None when
        the pieces are their own (``Region.boolean_split``).

    Notes
    -----
    THE EMPTY-OPERAND FAST PATHS. The IHP deck's
    sealring rule subtracts the boundary from all 286 polygon layers and
    its angle table subtracts each layer's circles, and most of either
    operand is empty on most designs: profiled on trident, 481
    subtractions took 5.5 of the slice's 15.8 s. An operand is merged, so
    it is its own merged view.
    """
    if mine.is_empty():
        return (mine if op in ("and", "not") else theirs), None
    if theirs.is_empty():
        return (theirs if op == "and" else mine), None
    return mine.boolean_split(theirs, op)


def _kept_deep(layer, other, op):
    """A boolean whose answer stays in the cells, or None.

    Parameters
    ----------
    layer, other : Layer
        The operands, polygons, not raw.
    op : str
        The route's boolean word.

    Returns
    -------
    Layer or None
        For ``"not"``: a clean deep layer (``deep_clean_owner``) less a layer
        holding no rows is that layer itself -- its rows are already its
        merged polygons, kept in their cells rather than projected. For
        ``"or"``: the union of two deep operands kept in the cells
        (:func:`_deep_union`). None otherwise.
    """
    if op == "not":
        owner = deep_clean_owner(layer)
        argument = product_of(other)
        if owner is not None and argument is not None and _holds_no_rows(argument):
            return owner
        return None
    if op == "or":
        return _deep_union(layer, other)
    return None


def _rectilinear_rows(layer):
    """Whether every stored row of a polygon layer has only axis-parallel edges.

    Parameters
    ----------
    layer : Layer
        A product polygon layer or reference.

    Returns
    -------
    bool
        True when each edge of each stored ring, the closing edge included,
        keeps x or y; True for a layer with no rows.

    Notes
    -----
    Reads the stored rows (``row_vertices``: the owner's own columns, a
    reference's rows gathered for the call), never the flat projection.
    Cost: one pass over the stored vertices and a bool column of their
    length.
    """
    from davinci._kernel import facade_polygon_facts, facade_reduce

    x, y, sizes, _offsets = layer._host_row_vertices()
    ortho, _ring = facade_polygon_facts(x, y, sizes)
    return facade_reduce(ortho) == ortho.size


def _deep_union(layer, other):
    """``layer | other`` kept in the cells, for two deep operands; or None.

    Parameters
    ----------
    layer, other : Layer
        The operands: route layers or product layers, polygons, not raw.

    Returns
    -------
    Layer or None
        The deep route's union (:func:`_host_deep_union`, in C++): a
        deep-generated owner whose rows are the merged polygons, each in
        the frame of the cell its interaction group resolves in, so its
        flat projection is the flat union, already merged. None -- the
        flat union answers -- unless both operands are product layers of
        one layout that the deep route takes (:func:`deep_pair`), at least one
        of them generated deep (``_deep_rows``: its rows sit in their
        cells), neither carrying properties, every stored row of both
        rectilinear, and every retained placement an unmagnified quarter turn or
        mirror.

    Notes
    -----
    WHY. The flat union projects both operands and merges them: on a GF180
    caravel (caravel_180014fb) the PL.6 rule's two corner layers -- 31,070
    and 61,395 stored boxes -- projected to 4.3 M flat boxes, and their
    union set the rule's memory peak (4.8 GB of process high-water mark,
    against 1.3 GB before it). Resolved where the boxes interact, the
    union is 85,414 stored polygons and adds nothing to the peak; the 4.0 M
    flat polygons are projected only when a later command reads them flat.

    EXACT BY CONSTRUCTION ON THIS DOMAIN. Every vertex of a union of
    rectilinear polygons is an input vertex or the crossing of two
    axis-parallel edges, both integers in any frame an unmagnified quarter
    turn or mirror maps to the top cell; nothing is rounded, so resolving
    in a cell's frame and projecting gives the flat union's vertices. A
    sloped edge (a crossing rounded in the cell's frame rather than the
    top's) or a magnified placement keeps the flat union.

    Memory: the stored rows' rectilinearity pass (one bool a vertex), then
    the deep route's own: the operands' rows resolved per interaction
    group, and the answer's stored rows.
    """
    from davinci.cpproute import CppLayer

    get = object.__getattribute__
    sides = []
    for side in (layer, other):                      # loop-ok: two operands
        source = get(side, "_source") if isinstance(side, CppLayer) else side
        if source is None or get(source, "_lay_type") not in ("polygon", "polygon_ref") \
                or getattr(source, "_props", None) is not None:
            return None
        sides.append(source)
    mine, theirs = sides
    if not (getattr(mine, "_deep_rows", False) or getattr(theirs, "_deep_rows", False)):
        return None
    host = _host_deep_union(mine, theirs)
    if host is not None:
        host._clean = True                           # noqa: SLF001
        return host
    return None


def _host_deep_union(mine, theirs):
    """``_deep_union`` on a CPU run, in C++: resolve, merge per frame, tidy; or None.

    Parameters
    ----------
    mine, theirs : Layer
        The two product polygon operands, one of them deep-generated.

    Returns
    -------
    Layer or None
        A deep-generated owner of the merged polygons, each in the frame its
        group resolved in -- the region release 1.2.0's deep
        ``deep_boolean("or")`` built: both operands' attributed rows as one
        owner resolved at halo zero in C++ (``_cppresolve.resolved``, the
        exact contact map), each frame merged by the geometry core
        (``_kernel.sized_per_frame`` at offset zero), the rings tidied as
        ``host_deep_generated`` does. None off a CPU run, for the cases no
        deep union takes (neither operand deep, a placement magnified or off
        the quarter turn, a sloped edge) and for what the C++ resolve does not
        take: the flat union answers then.
    """
    return _host_deep_merged((mine, theirs), rectilinear=True)


def _host_deep_merge(layer):
    """``merged()`` of one deep polygon layer on a CPU run, in C++; or None.

    Parameters
    ----------
    layer : Layer
        A deep polygon layer (an owner or a reference) of an open layout.

    Returns
    -------
    Layer or None
        A deep-generated owner of the merged polygons in the frames their
        groups resolve in, as :func:`_host_deep_union` builds for two
        operands (one here). Sloped edges are taken: each frame's union is
        the geometry core's, the one every flat merge of the route uses.
        None for what it declines (off a CPU run, a bending placement on the
        layer's retained plan, what the C++ resolve does not take); the
        preserved deep merge answers then.
    """
    return _host_deep_merged((layer,), rectilinear=False)


def _host_deep_merged(layers, rectilinear):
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
    core = mine._layout                              # noqa: SLF001
    if (device_word() != "cpu" or core is None
            or any(other._layout is not core for other in layers)  # noqa: SLF001  # loop-ok: operands
            or not can_flatten_natively(core)
            or not any(flatness.prefers_deep(other) for other in layers)):  # loop-ok: operands
        return None
    plan = _cppresolve.operand_plan(*layers)
    if not plan.get("_regular", True):
        from davinci._cppbent import host_merged_in_clusters

        return None if len(layers) != 1 or rectilinear else host_merged_in_clusters(mine)
    rows = [host_attributed_rows(other, plan) for other in layers]  # loop-ok: operands
    if any(got is None for got in rows) or {got[0].dtype for got in rows} != {plan["s_dx"].dtype} \
            or (rectilinear and not all(_host_rectilinear(*got[:3]) for got in rows)):  # loop-ok: operands
        return None
    x, y, sizes, ctid = (_kernel.p7_concat(cols).astype(cols[0].dtype, copy=False) for cols in zip(*rows))  # loop-ok: four
    comb = Layer.from_vertices(mine.layer, mine.datatype, x, y, sizes, layout=core,
                               polygon_array=PolygonArray(ctid.astype(np.uint32), sizes.astype(np.uint32)))
    got = _cppresolve.resolved(comb, 0)
    if got is None:
        return None
    rx, ry, rs, frame, _pid = got
    answer, out_frame, _why = _kernel.sized_per_frame(
        _key(mine), rx, ry, rs.astype(np.int64, copy=False), frame.astype(np.int64, copy=False), 0, 0, 0)
    if answer is None:
        return None
    stream = (answer[0].astype(rx.dtype), answer[1].astype(rx.dtype), answer[2])
    return host_deep_generated(mine, plan, stream, out_frame)


def _host_rectilinear(x, y, sizes):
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
    from davinci import _kernel

    return not x.size or not _kernel.port_p2_rows_sloped(x, y, sizes)


def _deep_edge_rows(layer):
    """Whether an edge layer's rows are a deep owner's (cell frames, one variant each), building nothing.

    Parameters
    ----------
    layer : Layer
        An edge owner or reference.

    Returns
    -------
    bool
        True for an owner carrying its variants (its own slot) and for a
        reference whose owner does; an owner that is only reserved is no deep
        edge owner (those are built when they are made), so it is not asked
        and stays unbuilt.
    """
    from davinci.cpproute import _set_slot

    if _set_slot(layer, "_edge_variants") is not None:
        return True
    base_id = _set_slot(layer, "_ref_base_id")
    if base_id is None or layer._layout is None:
        return False
    store = layer._layout.store
    if store.is_reserved(base_id):
        return False
    return getattr(store.base(base_id), "edge_variants", None) is not None


class CppCommandsMixin(CppChecksMixin, CppFiltersMixin):
    """The routed commands, mixed into :class:`~davinci.cpproute.CppLayer`."""

    __slots__ = ()

    # ------------------------------------------------------------ handles

    def _cpp_hollow(self):
        """Whether this layer still holds only its handle.

        Returns
        -------
        bool
            True for a layer a C++ command produced.
        """
        return self._source is None and self._handle is not None

    def _cpp_rows_handle(self):
        """The handle whose rows are this layer's rows.

        Returns
        -------
        davinci._kernel.Region or davinci._kernel.Edges
            The handle itself; for a split ``-`` answer (``_split``) its
            merged view, made on this first read.

        Notes
        -----
        A SPLIT ANSWER'S HANDLE HOLDS PARTS: the rows its partner never
        reached, then the pieces of the reached ones, which may overlap and
        repeat. Every reader of rows -- the columns, ``output``, ``size`` /
        ``sizes``, a row-index ``select`` -- reads what the whole-merge
        route answers, the merged polygons: a deck's ``(read -
        small).output(...)`` written from the parts listed one fragment of
        one violation per row (302 items for 47 polygons on a scene of
        overlapping and repeated rows).
        """
        from davinci.cpproute import _set_slot

        if _set_slot(self, "_split"):
            return self._cpp_region()
        return self._handle

    def _cpp_rows_merged(self):
        """Whether this layer's rows are its merged view.

        Returns
        -------
        bool
            True when its commands read its rows as they are: no separate
            merged view, or a split answer, whose rows are that view.
        """
        from davinci.cpproute import _set_slot

        return self._mhandle is None or bool(_set_slot(self, "_split"))

    def _cpp_region(self):
        """The merged flat-engine region this layer's commands read.

        Returns
        -------
        davinci._kernel.Region
            The merged geometry.

        Raises
        ------
        NotImplementedError
            When the layer cannot be bridged.
        """
        from davinci import _kernel
        from davinci.cpproute import _key, _sync_threads

        if _kind(self) != "polygon":
            raise NotImplementedError("a C++ region needs polygons")
        # EVERY ROUTED COMMAND READS ITS OPERANDS HERE FIRST, so this is where
        # the run's thread setting reaches the geometry core's OpenMP.
        _sync_threads()
        if self._mhandle is False:
            from davinci import _flatlog

            ticket = _flatlog.start(self, "derived / flat result")
            # A SPLIT ANSWER'S PARTS OR A JOIN'S ROWS: a whole layer's rows --
            # a power mesh's chip-wide cluster among them -- so the view is
            # the span merge's, which cuts a giant cluster in strips merged
            # across the threads (merged_exact unions a cluster at once, on
            # one thread). On caravel_180014fb (GF180) the join metal1 =
            # metal1_drawn + metal1_dummy, 1.71 M flat rings, merged in
            # 48.1 s that way and in 4.8 s here, the same polygons. A split
            # answer's parts are read rows and the few pieces cut where the
            # partner reached, and a piece -- or a joined polygon -- may have
            # holes: each goes as a ring of its own wound against its hull,
            # never stitched in -- a stitched hole whose corners touch other
            # holes is filled by the re-merge (10,000 dbu^2 on a lattice of
            # squares kissing at corners). Memory: the ring stream, 16 B per
            # vertex and 8 B per ring, while the merge runs.
            self._mhandle = _kernel.Region.from_spans(
                _key(self), *self._handle.hull_and_hole_rings(),
                clockwise=True)
            _flatlog.finish(ticket, self._mhandle)
        if self._mhandle is not None:
            return self._mhandle
        if self._handle is None:
            # AN EMPTY READ IS AN EMPTY REGION, with no flatten: the deck
            # names 286 polygon layers and a design carries a few dozen,
            # and every absent one costs a plan and a composition. So is an
            # empty reference, whatever it refers into (_holds_no_rows).
            if _holds_no_rows(self._source):
                self._handle = _kernel.Region.empty(_key(self))
                return self._handle
            # a forgotten read's region an answer held until now goes
            # before this merge, not after it (davinci._cppheld)
            release_forgotten()
            # A REGION LENT TO THIS READ'S ARGUMENT READERS is the same
            # merge of the same rows: taken, not built a second time
            lent = take_lent_region(self)
            self._handle = _bridged_region(self._source, _key(self)) if lent is None else lent
            if self._is_read():
                # a deck keeps its reads for the run: a region no command
                # reads again is released past a budget (davinci._cppheld)
                region_built(self)
        else:
            region_read(self)
        return self._handle

    def _cpp_edges(self):
        """The flat-engine edge set of this edge layer.

        Returns
        -------
        davinci._kernel.Edges
            The edges.

        Raises
        ------
        NotImplementedError
            When the layer is not a flat edge layer, its rows are
            malformed, or an edge lies past int32, which the geometry
            core's 32-bit edges cannot hold.
        """
        from davinci import _kernel
        from davinci.cpproute import _key, _sync_threads

        _sync_threads()
        if self._handle is None:
            if _holds_no_rows(self._source):
                # an empty reference: no rows to read, flat or not
                self._handle = _kernel.Edges.from_rows(
                    _key(self), np.zeros((0, 4), dtype=np.int64))
                return self._handle
            try:
                self._handle = _kernel.Edges.from_rows(
                    _key(self), _edge_rows(self._source))
            except (OverflowError, TypeError, ValueError) as exc:
                raise NotImplementedError(str(exc)) from exc
        return self._handle

    def _cpp_stream(self):
        """This layer's rows, flat and unmerged, as int64 columns.

        Returns
        -------
        tuple of numpy.ndarray
            ``(x, y, sizes)``.
        """
        if self._cpp_hollow():
            return self._cpp_rings()
        if _kind(self) == "polygon" and _holds_no_rows(self._source):
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty, empty
        return _bridged_rows(self._source)

    def _cpp_rows_region(self):
        """This polygon layer's rows as a flat-engine region, unmerged.

        Returns
        -------
        davinci._kernel.Region
            A layer a command produced: its rows' handle
            (:meth:`_cpp_rows_handle`) as it is -- each polygon with its
            holes as paths of their own, nothing copied; for a split ``-``
            answer that is its merged view, never the parts. Any other
            layer: its rows (:meth:`_cpp_stream`), each ring its own
            polygon.

        Raises
        ------
        NotImplementedError
            When the rows cannot be bridged.

        Notes
        -----
        A JOIN READS ITS OPERANDS HERE so that no polygon with holes is
        exported as one stitched ring and merged again (see :meth:`join`).
        The handle is never changed once made, so sharing it is safe.
        Memory: none for a produced layer; a read's rows once, as
        :meth:`_cpp_stream` holds them.
        """
        from davinci import _kernel
        from davinci.cpproute import _key

        if self._cpp_hollow():
            return self._cpp_rows_handle()
        return _kernel.Region.from_rings(_key(self), *self._cpp_stream(),
                                         merge=False)

    def _cpp_fallback(self, name, *args, **kwargs):
        """Hand a call this route cannot take to the command's interface, counted.

        Parameters
        ----------
        name : str
            The command.
        *args : object
            Its arguments.
        **kwargs : object
            Its keywords.

        Returns
        -------
        object
            Nothing in practice: the interface (the command's Layer method)
            checks the call and refuses it in the command's own words, or,
            for a well-formed call no C++ method answers, raises
            ``NotImplementedError`` naming the command.

        Notes
        -----
        Counted in ``route_counts()["fallback"]``, so a test can say that a
        command it holds answered without one.
        """
        from davinci.cpproute import _FALLEN

        _FALLEN[name] += 1
        return self._cpp_interface(name, *args, **kwargs)

    def _cpp_interface(self, name, *args, **kwargs):
        """Run a command's interface method (its Layer method) on this layer, uncounted.

        Parameters
        ----------
        name : str
            The command.
        *args : object
            Its arguments.
        **kwargs : object
            Its keywords.

        Returns
        -------
        object
            What the interface returns: an answer it composes from other
            commands, or nothing, when it refuses the call.
        """
        from davinci.cpproute import _ORIGINAL
        from davinci.layer import Layer

        if name == "__xor__":
            name = "xor"
        return _ORIGINAL.get(name, getattr(Layer, name))(self, *args, **kwargs)

    def _cpp_refused(self, name, error, args, kwargs):
        """The interface's refusal of a call the route's method refused; else that error.

        Parameters
        ----------
        name : str
            The command.
        error : Exception
            What the route's method raised.
        args, kwargs : tuple, dict
            The call.

        Returns
        -------
        object
            What the interface answers -- a command it composes from others.

        Raises
        ------
        Exception
            The interface's refusal in the command's own words; ``error``
            itself when the interface finds the call well formed and has no
            answer for it.
        """
        from davinci._command_bodies import Unanswered

        try:
            return self._cpp_fallback(name, *args, **kwargs)
        except Unanswered:
            raise error from None

    def _cpp_answer(self, name, handle, kind="polygon", merged=None):
        """Count one routed call and wrap its handle as a layer.

        Parameters
        ----------
        name : str
            The command.
        handle : object
            What the geometry core answered.
        kind : str, optional
            ``"polygon"`` or ``"edge"``.
        merged : object, optional
            The merged view, when ``handle`` is not merged.

        Returns
        -------
        CppLayer
            The hollow answer.

        Raises
        ------
        NotImplementedError
            For polygons the export could not stitch: the call then goes
            to the command's interface (:func:`_spoken_as_routed`), which
            refuses it.

        Notes
        -----
        A HANDLE THE EXPORT CANNOT STITCH IS NEVER BORN. Its rings are
        read later -- by ``output``, a fallback, ``sizes`` -- and a refusal
        there, inside an attribute read and long after the operands are
        gone, took the whole report with it on rings_doublebus PH.SZ3.
        Asked here, while the command's operands are at hand, the
        refusal is a fallback like any other.

        A HOLE CORNER A PIXEL OUTSIDE ITS HULL is placed first: where
        several sloped edges cross within one pixel, the hull edge the
        reference's snapping bends through that corner was left straight
        (``Region.with_stranded_holes_placed``); a hole still not placed
        after that has its polygon, and every polygon whose box touches it,
        merged again under the positive fill rule. Only an answer that is
        still not exportable after that is refused.
        """
        from davinci.cpproute import CppLayer, count_route

        if kind == "polygon":
            handle = _stitchable(name, handle)
        count_route(name)
        return CppLayer.born(kind, self, handle, merged)

    # --------------------------------------------------------- references

    def _cpp_view_owner(self, rows_handle):
        """The layer whose rows are ``rows_handle``'s, for a reference.

        Parameters
        ----------
        rows_handle : davinci._kernel.Region or davinci._kernel.Edges
            The rows a selection picked from: this layer's own handle, or
            the merged view its commands read.

        Returns
        -------
        CppLayer
            This layer when the handle is its own rows; otherwise its
            merged-view owner, born once over the merged handle and kept
            as this layer's ``_mview`` -- which is what ``merged()`` and
            every merged view the interface reads hand back, so a reference
            made here and one a fallback makes name the same owner.

        Notes
        -----
        A ``merged()`` VIEW ALREADY KEPT STAYS KEPT: its rows are that
        view's own merge, which a reference into this handle's rows must not
        name, so the owner is the VIEW's own (kept as the view's
        ``_mview``, where a selection of the view finds it too). Replacing
        the receiver's ``_mview`` with the owner made a later ``merged()``
        a different object, holding different rows, from the earlier one.

        A KEPT VIEW OVER ANOTHER HANDLE (``_mview`` a ``MergedView`` whose
        handle is not ``rows_handle``) is left in place too, and the owner
        born over ``rows_handle`` is then kept nowhere: each call returns a
        new one, so two selections made in that state name two owners of
        the same rows -- each reference still reads the right rows, but
        they do not share one owner (a consumer that pairs them builds the
        rows twice). No caller reaches it today: a route command passes
        the merged region this layer holds, which is the handle its kept
        view reads.
        """
        from davinci.cpproute import CppLayer, MergedView, _set_slot

        # a split answer's rows are its merged view (`_cpp_rows_handle`)
        own_rows = self._mhandle if _set_slot(self, "_split") else self._handle
        if self._cpp_hollow() and own_rows is rows_handle:
            return self
        owner = _set_slot(self, "_mview")
        if isinstance(owner, MergedView) and owner._handle is rows_handle:
            return owner._cpp_view_owner(rows_handle)
        if isinstance(owner, CppLayer) and not isinstance(owner, MergedView) \
                and owner._handle is rows_handle:
            return owner
        born = CppLayer.born(_kind(self), self, rows_handle)
        object.__setattr__(born, "_kept_as_view", True)
        if not isinstance(owner, MergedView):
            object.__setattr__(self, "_mview", born)
        return born

    def _cpp_owner_id(self, rows_handle):
        """The registry ids a reference into ``rows_handle`` carries.

        Parameters
        ----------
        rows_handle : davinci._kernel.Region or davinci._kernel.Edges
            As :meth:`_cpp_view_owner`.

        Returns
        -------
        tuple
            ``(base_id, edge_owner_id)``: the owner the reference names
            rows of, and for edges the layer their ``poly_id`` counts
            (the owner itself, as a route edge layer is its own owner).

        Raises
        ------
        NotImplementedError
            For an edge layer read without a registry id: there is
            nothing for a reference to name, and the command's interface
            refuses it in its own words.

        Notes
        -----
        AN ADOPTED EDGE LAYER IS ITS OWN OWNER: its handle holds the
        source's rows in the source's order, and the reference must name
        the SOURCE's stored rows, because a relation excludes a row from
        being its own partner by that identity (``Layer._row_identity``).
        A polygon receiver's rows are its merged view, as release 1.2.0's
        selections named them. So are a DEEP edge owner's (rows in cell frames, each with
        its variant): its handle is the projected edge set, whose positions
        are not its stored rows, so the reference names that view; likewise
        a reference over one (:func:`_deep_edge_rows`).
        """
        from davinci.cpproute import _set_slot, reserve_owner

        if _kind(self) == "edge" and not self._cpp_hollow() and not _deep_edge_rows(self):
            base = _set_slot(self, "_lay_id")
            if base is None:
                raise NotImplementedError(
                    "an unregistered edge layer has no rows to reference")
            return base, _set_slot(self, "_edge_owner_id")
        base = reserve_owner(self._cpp_view_owner(rows_handle))
        return base, (base if _kind(self) == "edge" else None)

    def _cpp_reference(self, name, rows_handle, rows, picked, merged=None):
        """Count one routed selection and answer it as a reference.

        Parameters
        ----------
        name : str
            The command.
        rows_handle : davinci._kernel.Region or davinci._kernel.Edges
            The rows the selection was taken from.
        rows : numpy.ndarray
            The kept rows' positions in ``rows_handle``, int64, strictly
            ascending.
        picked : davinci._kernel.Region or davinci._kernel.Edges
            Those rows, in that order, as a handle.
        merged : object, optional
            ``False`` when ``picked`` is not merged (a ``select`` of a
            ``join``'s rows); None when it is.

        Returns
        -------
        CppLayer
            A ``polygon_ref`` / ``edge_ref`` over the owner's rows, as
            ``Layer.select`` answers, that also keeps ``picked``: a routed
            command reads the handle, and only the interface or an
            accessor resolves the reference.

        Notes
        -----
        A SELECTION OF A REFERENCE IS ONE HOP: the positions are composed
        with the receiver's own index, so the answer names the ultimate
        owner -- when they are positions in the reference's OWN rows, which
        holds for a reference this route made (its handle is the rows it
        picked) and for an adopted edge reference (read in its own order).
        A polygon reference made off this route (an adopted one) is read as
        its merged flat region, whose rows are not its own: the answer names that view's
        rows. A
        reference whose rows are not merged (a ``select`` of a ``join``)
        is read through its merged view, as any such layer is, and the
        answer names that view's rows. Memory: 8 bytes per kept row for
        the index; no geometry.

        A LAYER WITHOUT A LAYOUT HAS NO REGISTRY for a reference to name
        rows in: the call goes to the command's interface, which refuses it
        in its own words (``NotImplementedError`` raised here makes it so).
        """
        from davinci.cpproute import _copy_slots
        from davinci.layer import Layer, edges_known_merged, mark_edges_merged

        if self._layout is None:
            raise NotImplementedError(
                f"{name}: a layer without a layout has no registry")
        kind = _kind(self)
        # THE INDEX IS NUMPY, as the rows the C++ answer named, and every
        # reader indexes it as an int64 array
        within = np.ascontiguousarray(rows, dtype=np.int64)
        # ONE HOP ONLY WHERE THE HANDLE'S ROWS ARE THE INDEX'S: a reference
        # this route made holds just its handle, the picked rows, and an
        # adopted EDGE reference reads its own rows in its order
        # (``_edge_rows``), so handle row i is index entry i. An adopted
        # POLYGON reference's handle is its source read merged and flat
        # (``_bridged_region``): its rows are not the index's -- a deep
        # reference's 164 stored rows read as 1,476 placed vias on
        # caravel_180014fb (GF180 MIMTM.2) -- so the answer names that merged
        # view's rows, as for any polygon layer the route adopts
        # A deep edge owner's handle is its PROJECTED edges, not its rows.
        aligned = self._cpp_hollow() or (kind == "edge" and not _deep_edge_rows(self))
        if self.is_ref and aligned and rows_handle is self._handle:
            parent = self._index_ref
            base = self._ref_base_id
            # one hop: the parent's positions at the kept rows (refs.flatten_chain)
            from davinci._kernel import facade_column

            index = facade_column(parent, "int64", rows=within)
            edge_owner, clean = self._edge_owner_id, self._clean
        else:
            (base, edge_owner), index = self._cpp_owner_id(rows_handle), within
            clean = merged is None
        ref = Layer(kind + "_ref", self._layer, self._datatype,
                    layout=self._layout)
        ref._ref_base_id, ref._index_ref = base, index
        ref._clean, ref._edge_owner_id = clean, edge_owner
        out = self._cpp_answer(name, picked, kind=kind, merged=merged)
        _copy_slots(ref, out)
        if kind == "edge" and edges_known_merged(self):
            # a subset of merged edges is merged edges (Layer.select's rule)
            mark_edges_merged(out)
        return out

    def _cpp_selection(self, name, rows_handle, picked):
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
        from davinci import _kernel

        if picked is rows_handle:
            rows = _kernel.facade_sequence(rows_handle.count(), increment=True)
        else:
            rows = rows_handle.rows_of(picked)
        try:
            rows, changed = _kernel.facade_selection_rows(rows)
        except ValueError as exc:
            raise NotImplementedError(
                f"{name}: a kept row is not one of the receiver's") from exc
        if changed:
            picked = rows_handle.select(rows)
        if picked is not rows_handle and rows.size == rows_handle.count():
            # EVERY ROW KEPT (ascending, distinct, in range: 0..n-1): the
            # receiver's own handle answers, and the selector's copy of all
            # of its polygons goes now instead of living as long as the answer
            picked = rows_handle
        return self._cpp_reference(name, rows_handle, rows, picked)

    # ------------------------------------------------------------- counts

    @property
    def size(self):
        """Rows: the handle's polygons or edges, or the product's count.

        Returns
        -------
        int
            The row count.
        """
        from davinci.layer import Layer

        if not self._cpp_hollow():
            return Layer.size.fget(self)
        return int(self._cpp_rows_handle().count())

    def __len__(self):
        """Rows, as :attr:`size`.

        Returns
        -------
        int
            The row count.
        """
        return self.size

    def _cpp_density(self, inverse, args, kwargs):
        """Run a density scan through the native whole-column implementation.

        Parameters
        ----------
        inverse : bool
            Select windows outside the density bounds.
        args, kwargs : tuple, dict
            Scalar scan bounds and grid options.

        Returns
        -------
        Layer
            Native windows with exact area and density properties.
        """
        from davinci._port_p6_cmds import density_scan
        return density_scan(self, args, kwargs, inverse)

    @property
    def sizes(self):
        """Vertices per row, from the ring stream the rows export to.

        Returns
        -------
        numpy.ndarray
            Native-backed int64 counts for a hollow polygon owner or
            reference; the product's own column otherwise.

        Notes
        -----
        A HOLLOW REFERENCE COUNTS ITS OWN HANDLE: the handle's row i is the
        reference's row i (``_cpp_selection``), and a polygon exports to the
        same ring whichever set holds it. Resolved through the owner instead,
        the vertex counts of a selection cost the owner's whole record -- a
        deck's ``area_ratio(...).select(<rows by vertex count>)`` on a read
        of 4.4 M vias built a 233-242 MB record of the read's merged view to
        count the vertices of an empty selection. The answer is the native
        column a reference answers (``Layer.sizes``); the ring stream it is
        read from is not cached (an owner's is): it would hold 16 B per
        vertex for a count read once.
        """
        from davinci.layer import Layer

        if not self._cpp_hollow() or self._lay_type not in ("polygon",
                                                            "polygon_ref"):
            return Layer.sizes.fget(self)
        if self._lay_type == "polygon_ref":
            return self._handle.rings()[2]
        return self._cpp_rings()[2]

    @property
    def edge_array(self):
        """The edge columns; a hollow reference's from its own handle.

        Returns
        -------
        EdgeArray
            For a hollow ``edge_ref`` whose owner's columns are not built
            yet: the reference's edges, ``poly_id`` the owner rows they
            are -- exactly what resolving the owner and gathering the
            rows answers (``derive.edge_rows``). Otherwise the product's
            accessor.

        Notes
        -----
        A ROUTE EDGE OWNER'S ``poly_id`` COUNTS ITS OWN ROWS
        (``cpproute._owner_over``), and the reference's handle holds the
        owner's rows ``index_ref`` names, in that order
        (``_cpp_reference``), so both columns are at hand. Resolving the
        owner instead built every one of its edges as columns to gather a
        few: a report write of ``contact.to_edges().without_length(0.22)``
        on 13.8 M flat contacts copied 55 M edges -- 24 B each, held as
        long as the owner -- to write none. Memory here: 24 B per edge of
        the reference, for the length of the call.
        """
        from davinci.arrays import EdgeArray
        from davinci._kernel import facade_column
        from davinci.cpproute import _checked_width, _width
        from davinci.layer import Layer

        get = functools.partial(object.__getattribute__, self)
        if not self._cpp_hollow() or get("_lay_type") != "edge_ref" \
                or self._layout is None \
                or not self._layout.store.is_reserved(get("_ref_base_id")):
            return Layer.edge_array.fget(self)
        index = get("_index_ref")
        rows = self._handle.rows()
        if rows.shape[0] != int(index.shape[0]):
            return Layer.edge_array.fget(self)
        width = _checked_width(_width(self._layout), *(rows[:, i] for i in range(4)))
        cols = [facade_column(rows[:, i], width)
                for i in range(4)]  # loop-ok: four columns
        poly_id = facade_column(index, "int64")
        return EdgeArray(poly_id, *cols)

    def forget(self):
        """Release this layer: a reference, or a generated owner.

        Returns
        -------
        bool or None
            As the product's ``forget`` answers: False for a reference and
            True for a generated owner, each released with its handles;
            None for an adopted read or a view another layer keeps, which
            stay usable.

        Notes
        -----
        AN ADOPTED READ STAYS USABLE: its merged-view owner is kept, as
        ``Layer.forget`` keeps a read's, so every selection taken from it before or after
        names the same merged-view rows (``Layer._row_identity``), and so
        is its flat region while anything holds it or names its rows. A
        region nothing else holds goes now -- a deck forgets a read when
        it is done with it -- and is built again, alike, if the read is
        used again (``davinci._cppheld.read_forgotten``); one held
        elsewhere goes once its holder does. The cached ring stream goes.

        A VIEW ANOTHER LAYER KEEPS stays, as with ``Layer.forget``; one
        kept only while a join answer reads it is
        forgotten when the last such answer goes
        (``davinci._cpphier.defer_forget``).
        """
        from davinci._cpphier import defer_forget
        from davinci.cpproute import _set_slot
        from davinci.layer import Layer, _kept_view

        self._check()
        if _kept_view(self):
            defer_forget(self)
            return None
        self._rings = None
        if self._source is not None and self._is_read():
            read_forgotten(self)
            return None
        if self._cpp_hollow():
            # A HOLLOW ANSWER has no product slots to read: `Layer.forget`
            # would materialise it only to drop it.
            released = _set_slot(self, "_index_ref") is None
            self._invalidate()
        else:
            released = Layer.forget(self)
        # an answer that held a forgotten read's region may have been its
        # last holder
        release_forgotten()
        return released

    # ----------------------------------------------------------- booleans

    def _cpp_answer_split(self, name, theirs, op):
        """``self & theirs`` / ``self - theirs`` by :meth:`_cpp_boolean_by_reach`, or None.

        Parameters
        ----------
        name : str
            The command.
        theirs : davinci._kernel.Region
            The other operand, merged.
        op : {"and", "not"}
            The boolean.

        Returns
        -------
        Layer or None
            ``&``: merged pieces and their view, or (view False) the rows
            inside B and the pieces, as ``-``'s; ``-``: the answer's parts,
            its merged view made on first read (False) and read by every
            reader of rows (``_split``). None when the split does not apply.

        Raises
        ------
        NotImplementedError
            When this layer cannot be bridged.
        """
        split = self._cpp_boolean_by_reach(theirs, op)
        if split is None:
            return None
        rows, view = split
        if op == "and" and view is not False:
            return self._cpp_answer(name, rows, merged=view)
        answer = self._cpp_answer(name, rows, merged=False)
        object.__setattr__(answer, "_split", True)
        return answer

    def _cpp_boolean_near(self, other):
        """The operands of ``self & other`` / ``self - other`` with ``other`` cut to this layer's reach.

        Parameters
        ----------
        other : Layer
            The second operand.

        Returns
        -------
        tuple or None
            ``(mine, theirs)``: this layer's merged region and the merge of
            only those flat rows of ``other`` whose boxes meet the box of
            one of its polygons -- or of all of them, from the same rows,
            when this layer reaches more than a ``_SPLIT_REACHED_SHARE``-th
            of them. None -- the boolean is answered as before -- unless
            this layer is small beside ``other``
            (:meth:`_cpp_small_beside`).

        Raises
        ------
        NotImplementedError
            When ``other``'s rows cannot be bridged (the call goes to the
            command's interface, as it would for the whole region).

        Notes
        -----
        WHY. ``A - B`` and ``A & B`` read B merged, and the merge is the
        cost of the whole of B however little of it A meets. This path
        takes an A that is small FLAT -- top-level pins or markers, as on
        OpenTestChip's pin table. A small in stored rows but placed millions
        of times is not taken: greyhound_09's Metal1.pin, 603 rows in the
        standard cells, places 3.08 M images beside Metal1's 13.6 M; its
        hierarchical view relates its rows to B's placed images instead
        (``davinci._cpphier_cover.placed_partner_bits``).

        THE SAME ANSWER. A row of B whose box meets no box of a polygon
        of A shares no point with A, so ``A & B`` and ``A - B`` are
        ``A & B'`` and ``A - B'`` as point sets, B' the union of the
        reached rows; and B' agrees with B on a neighbourhood of every
        point of A's boxes (a row coming arbitrarily near such a point
        holds it, being closed), so the outline the boolean cuts along
        is B's own. The pieces come from the same exact boolean.

        Work and memory: B's flat rows projected once (16 B per vertex
        while it runs -- they are not kept), one box test per row against
        A's boxes, the reached rows' merge; nothing of B is kept.
        """
        mine = self._cpp_small_beside(other)
        if mine is None:
            return None
        if mine.is_empty():
            # nothing of A: both answers are empty, B unread
            return mine, mine
        return mine, self._cpp_reached_part(other, mine)

    def _cpp_small_beside(self, other):
        """This layer's merged region when it is small beside a large read ``other``, or None.

        Parameters
        ----------
        other : Layer
            The other operand of a boolean or a two-layer check.

        Returns
        -------
        davinci._kernel.Region or None
            This layer's merged region (held, or merged now from at most
            ``_NEAR_MOST_ROWS`` flat rows) when ``other`` is an adopted read
            of the same layout, holding no region (nor one lent to it), whose flat rows number at
            least ``_NEAR_SHARE`` times its polygons (and rows) and
            ``_SPLIT_MIN_ROWS``; None otherwise, or with ``_NEAR_PARTNER``
            off. Flat rows are counted from the placements
            (:func:`_flat_row_count`), so a decline costs no projection or
            merge of either layer.
        """
        from davinci.cpproute import CppLayer

        if not _NEAR_PARTNER or type(self) is not CppLayer \
                or type(other) is not CppLayer or _kind(self) != "polygon" \
                or _kind(other) != "polygon" or _raw(self) or _raw(other):
            return None
        get = functools.partial(object.__getattribute__, other)
        source = get("_source")
        if source is None or not get("_valid") or get("_layout") is not self._layout \
                or _held_region(other) is not None or lent_region(other, touch=False) is not None \
                or _holds_no_rows(source):
            return None  # a held or lent merge of B costs nothing more to read
        theirs_rows = _flat_row_count(source)
        if theirs_rows is None or theirs_rows < _SPLIT_MIN_ROWS:
            return None
        mine = _held_region(self)
        if mine is None:
            # counted before it is merged: a layer of few stored rows placed
            # millions of times is not small, and its merge is not made here
            if self._source is None:
                return None
            mine_rows = _flat_row_count(self._source)
            if mine_rows is None or mine_rows > _NEAR_MOST_ROWS \
                    or mine_rows * _NEAR_SHARE > theirs_rows:
                return None
            mine = self._cpp_region()
        if int(mine.count()) * _NEAR_SHARE > theirs_rows:
            return None
        return mine

    def _cpp_reached_part(self, other, reach_of):
        """The merge of the flat rows of a large read that a small region's boxes meet.

        Parameters
        ----------
        other : CppLayer
            An adopted polygon read holding no region
            (:meth:`_cpp_small_beside` said so).
        reach_of : davinci._kernel.Region
            The region whose polygons' boxes decide the reach: this layer's
            merged region for a boolean, or boxes grown by a check's
            distance.

        Returns
        -------
        davinci._kernel.Region
            The merge of the reached rows -- of every row, from the same
            projection, when more than a ``_SPLIT_REACHED_SHARE``-th of
            them are reached. Not kept on ``other``.

        Raises
        ------
        NotImplementedError
            When ``other``'s rows cannot be bridged.
        """
        from davinci import _cpphier
        from davinci._kernel import Region
        from davinci.cpproute import _key, _sync_threads

        from davinci import _flatlog

        source = object.__getattribute__(other, "_source")
        _sync_threads()
        _checked_carrier(source)
        ticket = _flatlog.start(source, "rows reached by partner")
        x, y, sizes, clockwise, _merged_cells = _flat_rows(source, own_frame=True)
        rows = int(sizes.shape[0])
        theirs = Region.split_spans_by_reach(
            _key(other), x, y, sizes, reach_of, rows // _SPLIT_REACHED_SHARE,
            clockwise=clockwise, op="near")
        if theirs is None:
            theirs = Region.from_spans(_key(other), x, y, sizes, clockwise=clockwise)
        _flatlog.finish(ticket, theirs)
        _cpphier._ANSWERED["large operand cut to a small one's reach"] += 1
        return theirs

    def _cpp_boolean_by_reach(self, theirs, op):
        """``self & theirs`` / ``self - theirs`` merging only the rows ``theirs`` reaches.

        Parameters
        ----------
        theirs : davinci._kernel.Region
            The other operand, merged.
        op : {"and", "not"}
            Which boolean.

        Returns
        -------
        tuple or None
            ``(rows, view)`` (``Region.split_spans_by_reach``): for ``and``
            the pieces of the reached rows' merge ``& theirs`` and their
            merged view (None when the pieces are their own) -- or, view
            False, the rows wholly inside ``theirs`` as they stand, then
            those pieces, unmerged; for ``not`` the rows apart from
            ``theirs``, as they stand, then the pieces of the reached rows'
            merge ``- theirs`` -- unmerged rows -- and None. A row is
            reached only when it lies across the outline of ``theirs``
            (a row whose box meets a polygon box but no edge of ``theirs``
            is apart from it or inside it). None -- the whole merge is read as
            before -- for a layer that is not an unread polygon read of at
            least ``_SPLIT_MIN_ROWS`` flat rows, an empty partner, a
            partner of more polygons than A has rows, or one that reaches
            more than a ``_SPLIT_REACHED_SHARE``-th of the rows; the rows
            read for the test are then merged into this layer's region, so
            nothing is read twice.

        Notes
        -----
        WHY. ``A - B`` and ``A & B`` read A merged, and a merge is the cost
        of the whole layer: on basilisk (deep, the C++ route) the
        connectivity's ``metal1_drw - metal1_res`` merged 36.6 M flat rows,
        a power mesh's clusters among them, to subtract one resistor marker
        placed 444 times (3,015 s of the run); Metal2 and Metal3 less their
        1.87 M and 945 k markers took 973 s and 368 s, the markers reaching
        17 % of the rows. A row whose box meets no polygon of B shares no
        point with B, so only the rows B reaches need the merge.

        THE SAME POINT SET. A merged polygon is the union of its rows, so
        the far rows and the reached rows' merge cover what the layer's
        merge covers, and a far row has no point in B. Readers of a ``-``
        answer: a command with merged semantics -- the checks, selections,
        sizing, the filters -- reads the merged view, made from these
        parts on its first read, as a ``join``'s is; so does every reader
        of rows (``output``, the columns, ``size``, a row-index
        ``select``), which the parts are not (the answer is marked
        ``_split``, :meth:`_cpp_rows_handle`); only the connectivity reads
        the parts (``cpproute.rows_for_nets``): two rows that share a
        point conduct, so they make the same nets, and a mesh's merge is
        never built for them.

        ``&`` OF A DEEP LAYER READS ONLY THE ROWS THAT CAN MEET B
        (:func:`_flat_rows_near`): ``&`` keeps nothing of a far row, and a
        row across B's outline or inside B has its box on B, so on a box
        of any cover of B. The placement tree writes only those rows, in the
        projection's order, and the split classifies each as it would in
        the whole stream -- the same rows reached, the same rows inside,
        the same answer. On basilisk the sealring table's ``metal1_drw &
        edgeseal_drw`` projected all 36.6 M rows of Metal1 to find the few
        along the seal ring. Should the split not be taken after all, the
        whole layer is projected and merged as before.

        Memory: the far rows' paths (16 B per vertex, about the merged
        layer's own) in place of the merged layer; 33 B per row while the
        split runs, and the reached rows' sub-stream.
        """
        from davinci._kernel import Region
        from davinci.cpproute import _key, _sync_threads

        if _kind(self) != "polygon" or self._handle is not None \
                or self._mhandle is not None or self._source is None \
                or theirs.is_empty() or _holds_no_rows(self._source):
            return None
        _sync_threads()
        _checked_carrier(self._source)
        from davinci import _flatlog

        ticket = _flatlog.start(self._source)
        # an own-frame cell's merged polygons come as hulls and their holes
        # as rings of their own; the split keeps a far hull's holes with it
        near = _flat_rows_near(self._source, theirs) if op == "and" else None
        if near is not None:
            # only the rows that can meet B, and how many the layer holds
            x, y, sizes, clockwise, _merged_cells, rows = near
        else:
            x, y, sizes, clockwise, _merged_cells = _flat_rows(self._source, own_frame=True)
            rows = int(sizes.shape[0])
        if rows < _SPLIT_MIN_ROWS or int(theirs.count()) > rows:
            split = None
        else:
            split = Region.split_spans_by_reach(
                _key(self), x, y, sizes, theirs,
                rows // _SPLIT_REACHED_SHARE, clockwise=clockwise, op=op,
                by_outline=_SPLIT_BY_OUTLINE)
        if split is None:
            if near is not None:
                # the rows in hand are only those near B: the whole layer
                del x, y, sizes
                x, y, sizes, clockwise, _merged_cells = _flat_rows(self._source, own_frame=True)
            # the rows are in hand: this layer's merged region, as
            # _bridged_region would read it again
            self._handle = Region.from_spans(_key(self), x, y, sizes,
                                             clockwise=clockwise)
            _flatlog.finish(ticket, self._handle)
        return split


def _route_join(layer, other, native_only=False):
    """The route's join of two polygon layers: both layers' rows, unmerged.

    Parameters
    ----------
    layer : CppLayer
        The receiver.
    other : Layer
        The second operand, a polygon layer.
    native_only : bool, optional
        Propagate a native admission refusal without calling a preserved body.

    Returns
    -------
    Layer
        A :class:`~davinci.cpproute.JoinedRows` whose rows are built when
        first read, when every operand is a read or such an answer not yet
        read (:func:`_pending_rows`); otherwise the rows joined now; when
        the rows cannot be bridged, what the command's interface answers
        (``_cpp_fallback``), which refuses the call.

    Notes
    -----
    THE ROWS JOINED AS REGIONS, NOT AS RINGS: each polygon keeps its holes
    as paths of their own. Concatenating the operands' exported rings
    instead handed the later merge a hole stitched into its hull, and a
    merge of such a ring could fill a hole whose corners touch other holes
    (a diagonal lattice of squares kissing at their corners: 100,000 dbu^2
    where KLayout 0.30.9 answers 90,000).

    DEFERRED ONLY OVER READS: a read's rows are its file polygons, each a
    ring of its own, so they always bridge and always export -- nothing the
    join would refuse now can fail when the rows are built later.
    """
    from davinci._cpphier import note_join
    from davinci.cpproute import _DEFER_JOIN, CppLayer, JoinedRows, count_route

    theirs = CppLayer.adopt(other)
    pending = (_pending_rows(layer), _pending_rows(theirs)) if _DEFER_JOIN[0] else (None, None)
    if pending[0] is not None and pending[1] is not None:
        answer = JoinedRows.over(layer, pending[0] + pending[1], _joined_view(layer, other))
        count_route("join")
    else:
        try:
            rows = _rows_joined(layer, theirs)
        except NotImplementedError:
            if native_only:
                raise
            return layer._cpp_fallback("join", other)
        answer = layer._cpp_answer("join", rows, merged=_joined_view(layer, other))
    # a later join with a cut layer relates it to each operand
    note_join(answer, layer, other)
    return answer


def _rows_joined(layer, theirs):
    """Both operands' rows as one flat-engine region, unmerged (the join now).

    Parameters
    ----------
    layer, theirs : CppLayer
        The join's operands.

    Returns
    -------
    davinci._kernel.Region
        ``layer``'s rows, then ``theirs``': what
        ``layer._cpp_rows_region().boolean(theirs._cpp_rows_region(), "join")``
        answers, polygon for polygon and in that order.

    Raises
    ------
    NotImplementedError
        When either operand's rows cannot be bridged.

    Notes
    -----
    WHEN BOTH REGIONS ARE MADE HERE -- neither operand holds its rows as a
    handle (``_cpp_hollow``), so each region is a flat projection read for
    this join alone -- they are moved into the answer
    (``Region.join_consumed``) instead of copied: the flat geometry is held
    once, not twice. On FMD_QNC_OpenTestChip_R123 the IHP antenna deck's
    ``diode = nactiv_con.join(pactiv_con)`` joins two deep lift answers
    this way, and the copying join rose +1.08 GB over the working set. A
    held handle is shared with its layer and is never consumed.
    """
    mine_made, theirs_made = not layer._cpp_hollow(), not theirs._cpp_hollow()
    mine, other = layer._cpp_rows_region(), theirs._cpp_rows_region()
    if mine_made and theirs_made:
        return mine.join_consumed(other)
    return mine.boolean(other, "join")


def _pending_rows(layer):
    """The operands whose rows a deferred join may read later for ``layer``, or None.

    Parameters
    ----------
    layer : CppLayer
        A join operand.

    Returns
    -------
    tuple of CppLayer or None
        ``(layer,)`` for a valid adopted read of a layout whose carrier is
        well formed; a :class:`~davinci.cpproute.JoinedRows` not yet read,
        its own operands; None for anything else (its rows are joined now).
    """
    from davinci.cpproute import CppLayer, JoinedRows

    if isinstance(layer, JoinedRows):
        return layer.pending_operands()
    get = object.__getattribute__
    if type(layer) is not CppLayer or not get(layer, "_valid"):
        return None
    source = get(layer, "_source")
    if source is None or not source._is_read() or _kind(source) != "polygon" or _raw(source):
        return None
    try:
        _checked_carrier(source)
    except NotImplementedError:
        return None
    return (layer,)


def _run_routed_method(name, method, receiver, args, kwargs):
    """Execute one native method on the host.

    Parameters
    ----------
    name : str
        The command, unused here and kept for the callers' one spelling.
    method : callable
        The route's method.
    receiver : Layer
        The layer it runs on.
    args, kwargs : tuple, dict
        Its arguments.

    Returns
    -------
    object
        The native command's answer.
    """
    del name
    from davinci.cpproute import _on_route_host

    return _on_route_host(method, (receiver, *args), kwargs)


def _native_command_interface(name, method):
    """Give native selections the public command's interface identity.

    Returns
    -------
    bool
        Whether this method supplies the selection command's refusals.
    """
    native = method.__module__ == "davinci._port_p3_cmds"
    if native:
        from davinci.layer import Layer
        method.__qualname__ = getattr(Layer, name).__qualname__
    return native


def _facade_command(layer, name, args, kwargs):
    """Call the public facade and count the native answer.

    Returns
    -------
    Layer
        The facade's raw or flat view.
    """
    from davinci.cpproute import _ORIGINAL, count_route
    from davinci.layer import Layer

    answer = _ORIGINAL.get(name, getattr(Layer, name))(layer, *args, **kwargs)
    count_route(name)
    return answer


def _spoken_as_routed(name, method):
    """A routed method that hands any call it cannot read to the command's interface.

    Parameters
    ----------
    name : str
        The command.
    method : callable
        The C++ route's method, positional arguments only.

    Returns
    -------
    callable
        The method, taking ``(*args, **kwargs)``: a keyword, arguments
        its signature cannot bind, or a form the method refuses go to the
        command's interface (counted as a fallback), which refuses the
        call in the command's own words.

    Notes
    -----
    A REFUSAL IS THE INTERFACE'S. A routed method takes the deck's
    positional spellings only, so a keyword or a wrong arity would reach
    Python's own TypeError -- naming this mixin, not the command -- where
    the interface refuses in the command's own words (``test_refusals``).
    Where the interface finds nothing wrong with the call -- a well-formed
    call this method cannot answer, or a cache the geometry core could not
    make -- the method's own error is raised. A route method reached from
    inside a device block runs on the host (``cpproute._on_route_host``).
    """
    native_interface = _native_command_interface(name, method)
    signature = inspect.signature(method)
    takes_keywords = name in KEYWORD_COMMANDS
    # The facade area's methods (davinci._port_p8_cmds) are the Layer
    # interface itself; the selections area's (davinci._port_p3_cmds) carry
    # the command's own name and refusals (native_interface above); the
    # generators area's (davinci._port_p1_cmds) fall back on a malformed form.
    facade_interface = method.__module__ == "davinci._port_p8_cmds"
    port_form = method.__module__ == "davinci._port_p1_cmds"

    @functools.wraps(method)
    def call(self, *args, **kwargs):
        """Route the call, or fall back for one this method cannot read.

        Returns
        -------
        object
            The command's answer.
        """
        from davinci.cpproute import _FALLEN

        if kwargs and not takes_keywords:
            return self._cpp_fallback(name, *args, **kwargs)
        try:
            signature.bind(self, *args, **kwargs)
        except TypeError:
            if native_interface:
                return method(self, *args, **kwargs)
            if facade_interface:
                # Binding failed before execution. Let the public interface
                # produce its own arity/keyword error, without a fallback.
                return self._cpp_interface(name, *args, **kwargs)
            return self._cpp_fallback(name, *args, **kwargs)
        if facade_interface and name in ("raw", "as_flat"):
            # The Layer facade answers these natively (davinci._port_p8_cmds);
            # it is the interface, not a legacy body.
            return _facade_command(self, name, args, kwargs)
        fallen = sum(_FALLEN.values())
        # THE COMMAND'S SCOPE (davinci.cmdscope): one free-memory reading
        # for its length, and the geometry core's transients handed back
        # when the scope of a long routed command closes.
        scope = enter_command()
        try:
            return _run_routed_method(name, method, self, args, kwargs)
        except (TypeError, ValueError, OverflowError) as exc:
            if not port_form or sum(_FALLEN.values()) != fallen:
                raise
            return self._cpp_refused(name, exc, args, kwargs)
        except (OSError, NotImplementedError) as exc:
            # A CACHE THE GEOMETRY CORE COULD NOT MAKE -- past its share of
            # the descriptor table, or refused by the system -- or an answer
            # the route cannot export (``_cpp_answer``): the interface checks
            # the call first, so a malformed one is refused in the command's
            # words; a well-formed one raises this error.
            if facade_interface or sum(_FALLEN.values()) != fallen:
                raise
            if native_interface and isinstance(exc, NotImplementedError) \
                    and "cache" not in str(exc) and "open" not in str(exc):
                raise
            return self._cpp_refused(name, exc, args, kwargs)
        finally:
            leave_command(scope)

    return routed_command(name, call)


# `is_empty` IS NOT ROUTED BUT OVERRIDDEN (a hollow layer counts its
# handle), so it answers a bad call as its body does too; so is `area` (the
# total of the region a route layer holds) -- a plain product layer keeps
# its body outright, never adopted for it.
# `strange_polygon_check` is also overridden: every route shares its
# native check, and malformed calls must keep the command body's refusal.
from davinci import _port_routes  # noqa: E402 -- command classes are defined above

_PORT_MIXINS = tuple(_port_routes.mixins())
for _name in dict.fromkeys(
        ROUTED_COMMANDS + ("__xor__", "is_empty", "area", "strange_polygon_check")):  # loop-ok: names
    _owner = next((k for k in (*_PORT_MIXINS, CppCommandsMixin,
                               CppChecksMixin, CppFiltersMixin)
                   if _name in vars(k)), None)
    if _owner is None or (_owner in _PORT_MIXINS and hasattr(vars(_owner)[_name], "__wrapped__")):
        continue  # a port mixin that wraps its own command methods
    setattr(_owner, _name, _spoken_as_routed(_name, vars(_owner)[_name]))
del _name, _owner, _PORT_MIXINS
