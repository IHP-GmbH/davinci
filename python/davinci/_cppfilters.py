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
"""The C++ route's selectors and edge commands -- see :mod:`davinci._cppops`."""
from __future__ import annotations


from collections import Counter

from davinci._cppops import _INT64_MAX, _kind, _raw, edge_angle, fits_int32

__all__ = ["CppFiltersMixin", "SIZE_REFUSALS"]

#: Why the route's sizer did not answer a call, by reason: the sizer's own
#: refusals (``bridge/sizer.hpp``), ``"arguments"`` for a receiver or
#: spelling the route does not translate, and the ``deep_*`` reasons a deep
#: receiver is not sized frame by frame (the native placement guard, a raw
#: receiver, an untranslated spelling).
SIZE_REFUSALS = Counter()
_REFUSAL_NAMES = {1: "mixed_signs", 2: "coordinate_range",
                  3: "shrink_without_owners"}
#: A SHRINK of a deep receiver whose merged region the route already holds
#: is sized from that region (:func:`_shrunk_from_held`) instead of frame by
#: frame. A switch for tests and A/B runs.
_SHRINK_FROM_HELD = True
#: A SHRINK of a deep READ whose merged region is not held yet merges the
#: read first and is sized from that region (:func:`_shrunk_from_held`). A
#: switch for tests and A/B runs.
_SHRINK_MERGES_READ = True


def hier_filter(layer, method, args):
    """A shape filter answered per stored row when ``layer`` is an audited cut read.

    Parameters
    ----------
    layer : CppLayer
        The receiver.
    method : str
        The route helper asked.
    args : tuple
        Its arguments.

    Returns
    -------
    Layer or None
        ``davinci._cpphier.hier_filter``'s answer; None: the route answers.
    """
    from davinci._cpphier import hier_filter as stored_answer

    return stored_answer(layer, method, args)


def product_of(layer):
    """The product layer a layer stands for as a whole, or None.

    Parameters
    ----------
    layer : Layer
        A product layer or a route layer.

    Returns
    -------
    Layer or None
        ``layer`` itself for a product layer; the layer a plain route layer
        adopted; the read a hierarchical route layer views when it keeps
        every stored row (no subset, not a join's answer); None for a route
        layer a C++ command made, or a subset.
    """
    from davinci._cpphier import HierCppLayer
    from davinci.cpproute import CppLayer

    get = object.__getattribute__
    if not isinstance(layer, CppLayer):
        return layer
    if isinstance(layer, HierCppLayer):
        if get(layer, "_hbase") is None or get(layer, "_hrows") is not None \
                or get(layer, "_hjoin") is not None:
            return None
        return get(layer, "_hbase")
    return get(layer, "_source")


def deep_clean_owner(layer):
    """The deep-generated product layer behind a layer, when its rows are its merged polygons.

    Parameters
    ----------
    layer : Layer
        A product layer or a route layer.

    Returns
    -------
    Layer or None
        The product layer (:func:`product_of`) when it is a polygon owner
        generated deep (``_deep_rows``: its rows sit in their cells) and
        marked clean (``_clean``: its rows are the merged polygons, as the
        C++ route's deep union answers); None otherwise.
    """
    source = product_of(layer)
    if source is None:
        return None
    get = object.__getattribute__
    if get(source, "_lay_type") != "polygon" or _raw(source):
        return None
    if not getattr(source, "_deep_rows", False) or not getattr(source, "_clean", False):
        return None
    return source


#: The most rows a raw receiver's ``inside`` tests one by one on the route.


def square_rows(x, y, sizes):
    """Which rings of a ring stream are four-point axis-parallel squares.

    Parameters
    ----------
    x, y : numpy.ndarray
        int64 vertex coordinates, ring after ring (``Region.rings``).
    sizes : numpy.ndarray
        int64 vertex count of each ring.

    Returns
    -------
    numpy.ndarray
        bool, one per ring: four vertices, its sides alternately vertical
        and horizontal (a ring may start on either kind of side), and its
        width equal to its height.

    Notes
    -----
    Release 1.2.0's square test on the same vertices: a ring with a
    collinear fifth vertex is not a square, and a degenerate four-point
    box is (0 == 0). A hole is stitched into its ring by a keyhole cut, so
    a polygon with holes has more than four vertices and is never a
    square. Cost: O(rings); two int64 columns of the four-vertex rings'
    starts and a few boolean columns.
    """
    from davinci import _kernel

    return _kernel.port_p3_square_rings(x, y, sizes)


def length_window(layer, bounds):
    """The dbu window a length filter's bounds name, as the route reads them.

    Parameters
    ----------
    layer : Layer
        The receiver: its layout's dbu converts the bounds.
    bounds : tuple
        The deck's bounds as written (``Layer.with_length``).

    Returns
    -------
    tuple or None
        ``(lo, hi, exact)``: each bound in dbu (None drops it, every value
        in ``[0, 2**63)``) and whether the window is the one length ``lo``
        (``length <= hi``); None for a spelling the route does not
        translate -- a ``both`` word, a negative or unbounded bound -- which
        the command's interface then refuses in its own words.

    Notes
    -----
    The bounds are converted exactly (``_port_p3_cmds.window``: the
    decimal value times the dbu, rounded half away from zero), as release
    1.2.0 converted them, so the route and its hierarchical answer keep
    the same edges.
    """
    from davinci._port_p3_cmds import window

    if bounds and isinstance(bounds[-1], str) and bounds[-1] == "both":
        return None
    try:
        lo, hi, exact = window(bounds, layer._dbu(), 1)
        lo, hi = (None if v is None else int(v) for v in (lo, hi))  # loop-ok: two bounds
    except (TypeError, ValueError, ArithmeticError):
        return None
    if any(v is not None and not 0 <= v <= _INT64_MAX for v in (lo, hi)):  # loop-ok: two bounds
        return None
    return lo, hi, exact


def _deep(layer):
    """Whether the product would size a layer on its deep route.

    Parameters
    ----------
    layer : Layer
        A product layer (a CppLayer's ``_source``).

    Returns
    -------
    bool
        True for deep rows, or rows the product's dispatch sends deep.
    """
    from davinci import flatness

    try:
        if object.__getattribute__(layer, "_deep_rows"):
            return True
    except AttributeError:
        pass
    return object.__getattribute__(layer, "_lay_type") == "polygon" \
        and flatness.prefers_deep(layer)


def _shrunk_from_held(layer, dx, dy, mode):
    """A deep receiver's SHRINK sized from the merged region the route holds.

    Parameters
    ----------
    layer : CppLayer
        The receiver, a deep layer of this route.
    dx, dy, mode : int
        As :func:`davinci._cppops.size_args` answers them.

    Returns
    -------
    davinci._kernel.Region or None
        The shrunk merged polygons, in the top cell's frame; None when the
        offsets do not shrink, the switch is off, no region is held and the
        receiver is not a read (a read's region is merged here, see below),
        or the sizer refuses -- the per-frame route then answers.

    Notes
    -----
    WHY. The per-frame route first groups the receiver's stored rows into
    frames (``resolved_operand``: the pairs of touching rows across cells
    and placements, then every row lifted into its group's frame). A
    standard-cell Metal1 abuts across nearly every placement, so the groups
    are the flat layer and the grouping costs more than the flat merge it
    replaces: on basilisk the density table's ``metal1.sized(-17.5)``
    (36.6 M flat rows) grew from 8.6 to 11.9 GB in the grouping and never
    reached the sizer, while the route already held Metal1's merged region
    (10.3 M polygons) from the table's ``(drawn | filler) - slit``; its
    shrink from that region takes 0.4 s. On OpenTestChip the same
    opening took 15.3 s and +390 MiB per frame, 3.5 s and +33 MiB from the
    held region, with the same 692 polygons (laptop, 12 threads).

    THE SAME POLYGONS. A shrink keeps each merged polygon's answer inside
    that polygon, and a frame of the per-frame route holds whole merged
    polygons (its groups are the touching rows), so the two answers are the
    same polygons, here unsplit by frames and in the top cell's
    coordinates. A growth is left to the per-frame route: its answers reach
    between frames and its hierarchy is what later deep commands read.

    A READ NOT MERGED YET IS MERGED HERE (``_SHRINK_MERGES_READ``). When a
    deck runs a rule in a worker of its own, nothing before the rule has
    merged its read, and the commands after the shrink merge it anyway: the
    route's separation reads the receiver's merged region. So the per-frame
    route's grouping, shrink and growth were spent on top of that merge. On
    greyhound_09's Metal1 (4.5 M merged polygons) the 0.15 um wide-line rule
    took 40 s per-frame shrink + 34 s per-frame growth + 105 s separation
    (its merge inside) from a cold read, against 84 s merge + 11 s shrink +
    7 s growth + 3.5 s separation merged first, at the same peak (6.9 vs
    7.1 GB); OpenTestChip 7.7 s against 1.8 s (laptop, 12 threads). Only a
    READ: a generated deep layer is often a small part of a layout that a
    flat merge would expand, and its region would not be held for later
    commands.

    Memory: the answer only; the held region is read in place. A read
    merged here is held as its other commands would hold it (released past
    the route's byte budget when no command reads it again).
    """
    from davinci._cppcmds import _held_region

    if not _SHRINK_FROM_HELD or min(dx, dy) >= 0 or max(dx, dy) > 0:
        return None
    region = _held_region(layer)
    if region is None and _SHRINK_MERGES_READ and layer._is_read():  # noqa: SLF001
        try:
            region = layer._cpp_region()             # noqa: SLF001
        except NotImplementedError:
            return None
    if region is None:
        return None
    out, refusal = region.sized(dx, dy, mode)
    if out is None:
        SIZE_REFUSALS[_REFUSAL_NAMES.get(refusal, "unknown")] += 1
    return out


class CppFiltersMixin:
    """Selectors, sizing and edges, on the C++ route.

    Notes
    -----
    Every method here falls back through ``self._cpp_fallback`` for a receiver
    or an argument form it does not translate, so a deck sees the command's
    interface -- its refusal in the command's own words, or an answer it
    composes from other commands -- whenever this route cannot speak.
    """

    __slots__ = ()

    def _cpp_polygons(self, name, edges=False):
        """The merged region of a non-raw polygon receiver, or None.

        Parameters
        ----------
        name : str
            The command asking.
        edges : bool, optional
            The command makes flat-engine edges, which are 32-bit: a
            region past int32 falls back (:func:`~davinci._cppops.fits_int32`).

        Returns
        -------
        davinci._kernel.Region or None
            None when the command must fall back.
        """
        if _kind(self) != "polygon" or _raw(self):
            return None
        try:
            region = self._cpp_region()
        except NotImplementedError:
            return None
        return None if edges and not fits_int32(region) else region

    # -------------------------------------------------------------- sizing

    # ------------------------------------------------------------- holes

    def _cpp_holes(self, name, bounds, negate):
        """Polygons by hole count.

        Parameters
        ----------
        name : str
            The command.
        bounds : tuple
            Its count arguments.
        negate : bool
            The ``without_holes`` form.

        Returns
        -------
        Layer
            The selection.
        """
        return self._p3_filter(name, "holes", bounds or (1, None), negate, hier=False)

    # ------------------------------------------------------------- ratios

    def _cpp_ratio(self, name, bounds, negate, which):
        """Polygons by area ratio or bbox aspect ratio.

        Parameters
        ----------
        name : str
            The command.
        bounds : tuple
            Its bounds.
        negate : bool
            The ``without_`` form.
        which : {"area", "aspect"}
            Which ratio.

        Returns
        -------
        Layer
            The selection.
        """
        measure = "area_ratio" if which == "area" else "aspect"
        return self._p3_filter(name, measure, bounds, negate, inclusive=True, hier=False)

    # ----------------------------------------------------------- extents

    # -------------------------------------------------------------- rows

    # -------------------------------------------------------------- grid

    # ------------------------------------------------------------- angles

    def _cpp_angle(self, name, args, negate):
        """``with_angle`` / ``without_angle`` on either receiver kind.

        Parameters
        ----------
        name : str
            The command.
        args : tuple
            Its arguments.
        negate : bool
            The ``without_angle`` form.

        Returns
        -------
        Layer
            Corners as edge pairs (polygons), or edges (edges).
        """
        if _kind(self) == "edge" and not _raw(self):
            if len(args) == 1 and isinstance(args[0], str) \
                    and args[0] in ("ortho", "diagonal", "diagonal_only"):
                edges = self._cpp_edges()
                return self._cpp_selection(
                    name, edges, edges.with_angle_family(args[0], negate))
            selector = edge_angle(args)
            try:
                edges = None if selector is None else self._cpp_edges()
            except NotImplementedError:
                edges = None
            if edges is None:
                return self._cpp_fallback(name, *args)
            return self._cpp_selection(name, edges,
                                       edges.with_angle(*selector, negate))
        hier = hier_filter(self, "_cpp_angle", (name, args, negate))
        if hier is not None:
            return hier
        return self._p3_corners(args, negate)

    def _cpp_length(self, name, bounds, negate):
        """Edges by length, as a reference: the C++ route of the length filters.

        Parameters
        ----------
        name : str
            The command, for the route counts and the fallback.
        bounds : tuple
            The deck's bounds as written (``Layer.with_length``).
        negate : bool
            The ``without_length`` form.

        Returns
        -------
        Layer
            An ``edge_ref`` over the edges kept, which also holds them as
            its handle. An edge-pair or polygon receiver, a ``both`` word,
            a negative or unbounded bound, or a set with a coordinate
            outside the +-2**29 window goes to the command's interface,
            which answers or refuses it in the command's own words.

        Notes
        -----
        RELEASE 1.2.0'S FILTER, in C++ (``bridge/edge_length.hpp``): the
        same rounded length, the same window, the bounds converted as
        :func:`length_window` converts them, on the receiver READ MERGED
        (:meth:`_cpp_read_merged`; nothing new when it is marked or
        nothing merges, else 16 B per edge read and 25 B per edge
        transient). A zero-length edge of that reading is a lone point no
        merged edge holds, and it is measured at length 0
        (``points_live``), as 1.2.0 measured it. The kept positions come
        out of the filter itself, so the rows are never copied out: the
        answer keeps 8 B per kept edge (its positions) and 16 B per kept
        edge (its own edge set, none when every edge is kept), plus 1 B
        per receiver edge while the kept edges are copied. Release 1.2.0's
        Python body read every edge into columns first -- 56 B per edge at
        the peak, 24 B per edge kept for the run -- before its masks.
        """
        if _kind(self) != "edge" or _raw(self):
            return self._cpp_fallback(name, *bounds)
        window = length_window(self, bounds)
        if window is None:
            return self._cpp_fallback(name, *bounds)
        exact = window[2]
        try:
            # THE RECEIVER READ MERGED, as release 1.2.0 read it: abutting
            # collinear edges are measured joined, an edge and its reverse
            # cancel, a repeat counts once
            receiver = self._cpp_read_merged()
            edges = receiver._cpp_edges()
        except (NotImplementedError, RuntimeError):
            return self._cpp_fallback(name, *bounds)
        # A MERGED READING'S POINTS ARE LONE POINTS, measured at length 0
        # (``points_live``, as in release 1.2.0); the route never reads raw
        rows = edges.length_rows(window[0], window[1], exact, negate,
                                 points_live=True)
        if rows is None:
            return self._cpp_fallback(name, *bounds)
        picked = edges if rows.size == edges.count() else edges.select(rows)
        return receiver._cpp_reference(name, edges, rows, picked)

    # -------------------------------------------------------------- edges

    def to_edges(self):
        """Every edge of every merged polygon.

        Returns
        -------
        Layer
            An edge layer, clockwise.
        """
        if _kind(self) == "edge_pair":
            from davinci.cpproute import count_route

            out = self._both_edges()
            count_route("to_edges")
            return out
        hier = hier_filter(self, "to_edges", ())
        if hier is not None:
            # Deferred rectangle edges; a generator that reads an edge's
            # direction takes the cell-frame edges of their source itself
            # (``_port_p1_cmds._framed_receiver``).
            return hier
        from davinci._port_p1_cmds import cell_frame_edges

        framed = cell_frame_edges(self)
        if framed is not None:
            return framed
        region = self._cpp_polygons("to_edges", edges=True)
        if region is None:
            return self._to_edges_unbridged()
        try:
            edges = region.to_edges()
        except OSError:
            # NO ROOM FOR ANOTHER IN-MEMORY EDGE CACHE: the boundary is
            # read off the polygons' rings instead, which needs none
            return _ring_boundary_edges(self, region)
        answer = self._cpp_answer("to_edges", edges, kind="edge")
        # the edges of the MERGED region (_cpp_polygons): its provenance, for the parts clip
        try:
            object.__setattr__(answer, "_outline", True)
        except AttributeError:  # an answer that is no route layer keeps none
            pass
        return answer

    def _to_edges_unbridged(self):
        """``to_edges`` of a receiver the route's merged region does not carry.

        Returns
        -------
        Layer
            For a ``raw()`` polygon receiver, its rows AS DRAWN: one edge per
            vertex of the flat rows, edge ``j`` running from the ring's
            previous vertex (the last, for its first) to vertex ``j`` -- cut
            lines and zero-length edges kept, as the reference's
            ``raw.edges`` keeps every edge a ring writes -- with ``poly_id``
            the ultimate owning row. The run's coordinate width is kept, so
            this form has no 32-bit limit.

            A merged receiver whose region lies past the 32-bit range (the
            edge sets the C++ kernels make are 32-bit): the boundary edges
            of its merged polygons at 64 bits
            (:func:`_ring_boundary_edges`).

        Raises
        ------
        TypeError
            For a receiver that is not a polygon layer (the interface's
            refusal).
        """
        if _kind(self) != "polygon":
            return self._cpp_fallback("to_edges")
        if _raw(self):
            return _drawn_edges(self)
        try:
            region = self._cpp_region()
        except NotImplementedError:
            return self._cpp_fallback("to_edges")
        if not fits_int32(region):
            return _ring_boundary_edges(self, region)
        return self._cpp_fallback("to_edges")

    def _cpp_clip(self, name, other, keep):
        """This edge layer cut at a polygon layer, the pieces ``keep`` names.

        Parameters
        ----------
        name : str
            The command, for the route counts and the fallback.
        other : Layer
            The polygon argument, read MERGED.
        keep : {"inside_part", "outside_part", "and", "not"}
            Which pieces stay (``Region.clip_edges``).

        Returns
        -------
        Layer
            An edge layer of the pieces; the command's interface answers
            (or refuses) when the route cannot read either operand.

        Notes
        -----
        RELEASE 1.2.0'S CUT AND SORT, in C++ (``bridge/edge_clip.hpp``):
        the same cut points -- region vertices inside an edge, transversal
        crossings rounded to the same integer -- the same unjoined pieces
        and the same boundary rule, so the four clips answer here what
        they answered in that release's Python body. The work is bounded by the region rings whose
        box meets each edge's: nothing is expanded per (edge, region edge)
        candidate. Memory: 16 B per subject edge read, 16 B per kept piece,
        the region's ring index (32 B per ring, 40 B per edge of a ring of
        more than 64 edges).
        """
        from davinci.cpproute import region_of

        if _kind(self) != "edge" or _raw(self) or _kind(other) != "polygon" \
                or _raw(other):
            return self._cpp_fallback(name, other)
        try:
            edges = self._cpp_edges()
            region = region_of(other)
        except NotImplementedError:
            return self._cpp_fallback(name, other)
        try:
            pieces = region.clip_edges(edges, keep)
        except (RuntimeError, MemoryError):
            # a region past one box index's capacity (RuntimeError), or an
            # allocation that failed inside the clip (MemoryError): the
            # command's interface takes the whole command
            return self._cpp_fallback(name, other)
        return self._cpp_answer(name, pieces, kind="edge")

    # ------------------------------------------------------- interactions

    def _cpp_edge_meet(self, name, other, counts, negate):
        """An EDGE receiver's edges sharing a point with an edge layer, or none.

        Parameters
        ----------
        name : str
            ``interacting`` or ``not_interacting``.
        other : Layer
            The argument.
        counts : tuple
            The count window; only the un-counted form is routed.
        negate : bool
            The ``not_interacting`` form.

        Returns
        -------
        Layer
            A reference naming the receiver's kept rows, in its order.
            A count, a raw or property-carrying operand, an argument past
            one box grid or a region past int32 goes to the command's
            interface, which answers or refuses it in its own words.

        Notes
        -----
        RELEASE 1.2.0'S RELATION over the receiver READ MERGED (:meth:`_cpp_read_merged`) and the argument as
        it is: an edge meets its own copy, a shared point of any kind
        counts. In C++ (``bridge/edge_meet.hpp``): the argument's boxes
        indexed once, each merged receiver edge tested exactly against the
        argument edges its box meets. Memory: the merge's (see
        :meth:`_cpp_read_merged`), then 16 B per edge of either side, 32 B
        per argument edge for the index, 1 B per receiver edge.

        A POLYGON ARGUMENT is its merged region, outline and material both:
        an edge meets it when it meets a ring's edge or, failing that, when
        its first end lies in the material (``bridge::edges_meeting_region``).
        Memory: 16 B + 1 B per receiver edge, 32 B per ring box, 40 B per
        edge of a ring of more than 64 edges.
        """
        from davinci._cppmeets import owned_edges, settled_copy

        if counts:
            return self._cpp_fallback(name, other, *counts)
        # DEFERRED RECTANGLE EDGES are related over a copy settled for this
        # call alone, so their flat set is never kept (davinci._cppmeets)
        copy = settled_copy(self)
        got = (self if copy is None else copy)._cpp_edge_meet_rows(other, negate)
        if got is None:
            return self._cpp_fallback(name, other, *counts)
        if copy is not None:
            return owned_edges(self, got[2])
        return got[0]._cpp_selection(name, got[1], got[2])

    def _cpp_edge_meet_rows(self, other, negate):
        """The edges :meth:`_cpp_edge_meet` keeps, before they become an answer.

        Parameters
        ----------
        other : Layer
            The argument.
        negate : bool
            The ``not_interacting`` form.

        Returns
        -------
        tuple or None
            ``(receiver, mine, picked)``: the receiver read merged, its edge
            set and the kept edges (a new set, in that set's order); None
            when the route does not answer (the caller's fallback).
        """
        from davinci.cpproute import edges_of, region_of

        kind = _kind(other)
        if kind not in ("edge", "polygon") or _raw(self) or _raw(other):
            return None
        try:
            # THE RECEIVER READ MERGED, as release 1.2.0 read it: the
            # answer names the merged edges
            receiver = self._cpp_read_merged()
            mine = receiver._cpp_edges()
            if kind == "edge":
                return receiver, mine, mine.meeting(edges_of(other), not negate)
            region = region_of(other)
            if not fits_int32(region):
                return None
            return receiver, mine, mine.meeting_region(region, not negate)
        except (NotImplementedError, RuntimeError):
            return None

    def _cpp_edge_cover(self, name, other, relation, keep):
        """An EDGE receiver's edges by how they lie along an edge argument.

        Parameters
        ----------
        name : str
            ``inside``, ``not_inside``, ``outside`` or ``not_outside``.
        other : Layer
            The argument.
        relation : {"covered", "sharing"}
            ``"covered"``: lying wholly on one argument edge; ``"sharing"``:
            sharing a positive length with one, or crossed properly by one.
        keep : bool
            Keep the edges the relation holds for (``inside``,
            ``not_outside``), or the others (``not_inside``, ``outside``).

        Returns
        -------
        Layer
            A reference naming the merged receiver's kept rows, in its
            order. A polygon argument, a raw or property-carrying operand
            or an argument past one box grid goes to the command's
            interface, which answers or refuses it in its own words.

        Notes
        -----
        BOTH SIDES READ MERGED, as release 1.2.0 read them and as the
        reference does (measured on KLayout 0.30.9): the receiver through
        :meth:`_cpp_read_merged`, the argument through the same merge -- so
        an argument edge and its reverse cancel, and two abutting argument
        edges of one direction are one edge that covers what spans both.
        In C++ (``bridge::edges_by_cover``): the merged argument's boxes
        indexed once, each merged receiver edge tested exactly against the
        argument edges its box meets, stopping at the first that decides.
        Memory: the two merges' (see :meth:`_cpp_read_merged`), then 16 B
        per edge of either side, 32 B per argument edge for the index, 1 B
        per receiver edge.
        """
        from davinci._cppmeets import owned_edges, settled_copy

        # DEFERRED RECTANGLE EDGES are related over a copy settled for this
        # call alone, so their flat set is never kept (davinci._cppmeets)
        copy = settled_copy(self)
        got = (self if copy is None else copy)._cpp_edge_cover_rows(other, relation, keep)
        if got is None:
            return self._cpp_fallback(name, other)
        if copy is not None:
            return owned_edges(self, got[2])
        return got[0]._cpp_selection(name, got[1], got[2])

    def _cpp_edge_cover_rows(self, other, relation, keep):
        """The edges :meth:`_cpp_edge_cover` keeps, before they become an answer.

        Parameters
        ----------
        other : Layer
            The argument.
        relation : {"covered", "sharing"}
            As :meth:`_cpp_edge_cover`.
        keep : bool
            Keep the related edges, or the others.

        Returns
        -------
        tuple or None
            ``(receiver, mine, picked)``: the receiver read merged, its edge
            set and the kept edges (a new set, in that set's order); None
            when the route does not answer (the caller's fallback).
        """
        from davinci.cpproute import edges_of

        if _kind(other) != "edge" or _raw(self) or _raw(other):
            return None
        try:
            receiver = self._cpp_read_merged()
            mine, theirs = receiver._cpp_edges(), edges_of(other)
            merged = theirs.merged()
            return receiver, mine, mine.covered(theirs if merged is None else merged,
                                                relation, keep)
        except (NotImplementedError, RuntimeError):
            return None

    def _cpp_read_merged(self):
        """This edge layer read with merged semantics, through the geometry core.

        Returns
        -------
        CppLayer
            This layer when its rows are merged edges already -- marked so
            (``davinci.layer.edges_known_merged``), or found so by the merge,
            which then marks it -- and otherwise a new hollow edge layer over
            the merged edges, marked.

        Raises
        ------
        NotImplementedError
            When the layer cannot be bridged (``_cpp_edges``).
        RuntimeError
            Past 2^32 - 1 edges: the caller answers otherwise.

        Notes
        -----
        THE GEOMETRY CORE'S MERGE (``bridge::merged_edge_set``), the same
        signed cover of each line release 1.2.0's merge computed: collinear edges
        of one direction that touch or overlap joined, duplicates dropped, an
        edge and its reverse cancelled where they overlap. Rows where nothing
        merged keep their order. Cost: O(n log n). The first step asks
        whether anything merges over the edges read in place (no copy), one
        partition of lines at a time (64 MiB of probes), so nothing is held
        per edge when nothing merges; when some lines merge, only their
        edges are gathered and merged (20 B each plus the merge's 25 B),
        unless they are most of the set (then 16 B per edge read and 25 B
        per edge transient); the new set holds 16 B per merged edge.
        """
        from davinci.layer import edges_known_merged, mark_edges_merged

        if edges_known_merged(self):
            return self
        merged = self._cpp_edges().merged()
        if merged is None:
            return mark_edges_merged(self)
        return mark_edges_merged(
            self._cpp_answer("merged", merged, kind="edge"))

    # ------------------------------------------------------------ area meets

    def _cpp_area_meet(self, name, other, negate):
        """Polygons by whether they share AREA with ``other``.

        Parameters
        ----------
        name : str
            The command: ``not_outside`` or ``overlapping``, ``outside`` or
            ``not_overlapping`` (each pair one set).
        other : Layer
            The argument: polygons.
        negate : bool
            The ``outside`` / ``not_overlapping`` form: the polygons sharing
            no area.

        Returns
        -------
        Layer
            The selection, a reference into this layer's merged view.

        Notes
        -----
        BOTH SIDES MERGED, as release 1.2.0 read them: the receiver's rows
        are its merged region, and the argument's merged region is what
        the area test reads. A touch along an edge or at a point shares no
        area, so such a neighbour is ``outside`` and not ``not_outside``.
        An edge receiver or argument, a raw side, or a region past int32
        goes to the command's interface.

        WHY IT IS ROUTED: release 1.2.0's Python body merged a deep
        receiver in its cells even when this route already held the
        receiver's merged region. On OpenTestChip (deep) the SVaricap
        derivation's ``activ.not_outside(gate)`` spent 51 s of 61 s in that
        merge and pSD.c1's ``activ.not_outside(psd)`` +3.7 GB in the merge
        of ``psd``, where the flat projection's regions were already held
        by the earlier booleans. Memory added: the answer's polygons and
        8 bytes per kept row for the reference's index.
        """
        from davinci._cppmeets import hier_meet
        from davinci.cpproute import region_of

        # AN AUDITED CUT LAYER decides its stored rows one by one
        # (davinci._cpphier), never building its flat region
        hier = hier_meet(self, name, other, negate, False)
        if hier is not None:
            return hier
        region = self._cpp_polygons(name, edges=True)
        if region is None or _kind(other) != "polygon" or _raw(other):
            return self._cpp_fallback(name, other)
        try:
            theirs = region_of(other)
        except NotImplementedError:
            return self._cpp_fallback(name, other)
        if not fits_int32(theirs):
            return self._cpp_fallback(name, other)
        # THE ROWS COME STRAIGHT FROM THE TEST (``Region.rows_sharing_area``),
        # so no kept polygon is looked up again by its hull; the geometry
        # core's relation answers only where that test decides nothing.
        rows = region.rows_sharing_area(theirs, negate)
        if rows is None:
            return self._cpp_selection(name, region,
                                       region.sharing_area(theirs, negate))
        return self._cpp_reference(name, region, rows, region.select(rows))

    # ---------------------------------------------------------------- merge


def _drawn_edges(layer):
    """The edges of a polygon layer's flat rows as drawn, as an edge layer.

    Parameters
    ----------
    layer : Layer
        A ``raw()`` polygon layer or polygon reference.

    Returns
    -------
    Layer
        :func:`davinci._native_builders.drawn_edges` of its flat projection
        as an owning edge layer, ``poly_id`` the ultimate owning row. A DEEP
        layer (one ``as_flat`` refuses) is projected explicitly first
        (``flatten``; a reference through its attributed owner), as the
        reference's ``raw.edges`` answers the flat projection's edges.
    """
    from davinci._native_builders import attributed_owner, drawn_edges
    from davinci.arrays import EdgeArray
    from davinci.cpproute import count_route
    from davinci.layer import Layer

    try:
        flat = layer.as_flat()
    except NotImplementedError:
        owner = attributed_owner(layer, "to_edges") if layer.is_ref else layer
        flat = owner.flatten()
    answer = Layer.from_edge_array(flat, EdgeArray(*drawn_edges(flat, flat)))
    count_route("to_edges")
    return answer


def _ring_boundary_edges(layer, region):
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
    if width == np.int32 and not fits_int32(region):
        raise OverflowError(
            f"to_edges: layer {layer._layer}/{layer._datatype} reaches past the "
            f"32-bit coordinate range of this run (bbox {region.bbox()})")
    x, y, sizes = region.hull_and_hole_rings()
    x, y = np.asarray(x).astype(width, copy=False), np.asarray(y).astype(width, copy=False)
    sizes = np.asarray(sizes, dtype=np.int64)
    from davinci import _kernel

    ids = _kernel.facade_sequence(x.shape[0], increment=True)
    columns = _kernel.facade_implicit_edges(x, y, _kernel.facade_offsets(sizes), ids)
    edges = EdgeArray(ids, *columns[1:])
    answer = Layer.from_edge_array(source, edges)
    count_route("to_edges")
    return answer
