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
"""Distance-check interfaces over the compiled geometry kernels.

Polygon width, space, notch, isolated, separation, overlap, enclosing and
enclosed share one native scanner, including metrics, projection windows,
zero-distance modes, rectangle filters and negative output. Edge width
and space, and the two-layer edge forms, use merged edge handles.
The p4 command interface adds comparisons and edge-pair distance filters.

Net-aware forms use native extraction records, flat row labels, or deep
labels whose resolution cells occur once, including copied marker nets.
Matching checks also project reused local labels when their rows are owned
by the resolution cell, or one owner per label has a single placement path
into that cell, and both operands share its frame table.
Missing or different frame tables use the preserved full-path identity rule
when a compiled proof finds one row-owning cell per label across both operands.
Raw semantics and invalid
receiver/option combinations are refused at the interface.

Large supported positive self checks may use the existing device lane;
unsupported forms and uncertain subjects stay on the CPU. All geometry
work in this module is delegated through compiled whole-column calls.
"""
from __future__ import annotations

import math

__all__ = ["CppChecksMixin", "DISTANCE_COMMANDS", "plan_distance_check"]

#: The routed distance commands, the kernels' reading of each: across which
#: side the receiver's edge and its partner's edge face each other
#: ("material" or "empty"), where the partners come from (the pool), whether
#: they must be different polygons, and whether the pairs are symmetric.
_CHECKS = {
    "width": ("material", "material", "intra", False, True),
    "notch": ("empty", "empty", "intra", False, True),
    "space": ("empty", "empty", "self", False, True),
    "isolated": ("empty", "empty", "self", True, True),
    "separation": ("empty", "empty", "two_layer", True, False),
    "overlap": ("material", "material", "two_layer", True, False),
    "enclosing": ("material", "empty", "two_layer", True, False),
    "enclosed": ("empty", "material", "two_layer", True, False),
}

#: The checks the route answers under ``props_eq`` / ``props_ne`` between
#: ``nets`` answers, and the kernels' word for each constraint.
_NET_CHECKS = tuple(_CHECKS)
_NET_MATCH = {"eq": "same", "ne": "different"}

#: The commands this mixin answers; ``sep`` is ``separation``'s alias.
DISTANCE_COMMANDS = ("width", "space", "notch", "isolated", "separation",
                     "sep", "overlap", "enclosing", "enclosed")

#: A two-layer check merges only the receiver rows its partner can reach
#: when the partner has at most one polygon per this many receiver rows
#: (``CppChecksMixin._cpp_receiver``); a larger partner reaches most rows.
_FEW_PARTNERS = 16

#: A two-layer check whose partner is known empty answers no pairs before
#: anything is read (:meth:`CppChecksMixin._cpp_empty_partner`; False: the
#: check runs its path -- the A/B switch).
_EMPTY_PARTNER = [True]

_METRIC_WORDS = ("euclidian", "square", "projection")
_ZERO_DISTANCE_WORDS = ("never", "touching", "collinear_touching",
                        "overlapping", "always")


# Interface: a record of the parsed call that every caller reads by attribute.
class _Plan:
    """One distance call the kernels can answer exactly, in their terms.

    Attributes
    ----------
    subject_faces, partner_faces, pool : str
        The kernels' facing and pool words.
    different_polygons, symmetric : bool
        The command's scope and the answer's pair flag.
    d : int
        The rule value in dbu.
    metric, zero_distance : str
        The parsed metric and zero-distance mode.
    angle : float
        The angle limit in degrees.
    min_projection, max_projection : int
        The projection window in dbu; ``max_projection`` -1 when open.
    shielded, whole_edges : bool
        The two flags.
    shielding_asked : bool
        Whether the call named shielding at all (``transparent`` or its
        opposite), which an edge receiver refuses.
    rect_modes : int
        Public rectangle mode bitset; zero disables filtering.
    negative : bool
        Complement subject edges before applying the rectangle filter.
    net_match : str
        The kernels' net constraint: ``"any"``, or ``"same"`` /
        ``"different"`` for ``props_eq`` / ``props_ne``.
    copy_props : bool
        Copy the subject net to each positive marker.
    """

    __slots__ = ("subject_faces", "partner_faces", "pool",
                 "different_polygons", "symmetric", "d",
                 "metric", "zero_distance", "angle", "min_projection",
                 "max_projection", "shielded", "whole_edges",
                 "shielding_asked", "net_match", "rect_modes", "negative", "copy_props")


def _raw(layer):
    """Whether distance checks must refuse unmerged semantics.

    Parameters
    ----------
    layer : Layer
        Receiver or partner. Plain checks discard input property columns.

    Returns
    -------
    bool
        Only the explicit raw flag; properties do not change geometry.
    """
    return bool(object.__getattribute__(layer, "_raw"))


def _net_match(props, nets):
    """The kernels' net constraint for a parsed property constraint.

    Parameters
    ----------
    props : PropertyConstraint or None
        The call's ``props_*`` marker, as the body's parser read it.
    nets : bool
        Whether the operands are ``nets`` answers the route holds nets for.

    Returns
    -------
    str or None
        ``"any"`` without a constraint or for copy alone, ``"same"`` /
        ``"different"`` for ``props_eq`` / ``props_ne`` on net carriers;
        None for a constraint on other operands.
    """
    if props is None:
        return "any"
    if not nets:
        return None
    return "any" if props.mode is None else _NET_MATCH.get(props.mode)


def _projection_window(proj, dbu):
    """The kernels' projection window of a parsed ``projection_limits``.

    Parameters
    ----------
    proj : ProjectionLimits or None
        The call's window, as the body's parser read it.
    dbu : int
        Database units per micron.

    Returns
    -------
    tuple or None
        ``(lo, hi)`` in dbu, ``hi`` -1 when open, ``(0, -1)`` without a
        window. Negative projection bounds are clipped to zero because
        projection lengths are non-negative.
    """
    if proj is None:
        return 0, -1
    try:
        lo, hi = proj.limits_dbu(dbu)
    except (TypeError, ValueError):
        return None
    return max(0, lo), -1 if hi is None else max(0, hi)


# Interface: parses and validates the caller's option objects (the shared public parser).
def plan_distance_check(layer, where, args, kwargs, nets=False):
    """The kernels' reading of one distance call, or None to fall back.

    Parameters
    ----------
    layer : Layer
        The receiver, for its dbu.
    where : str
        The command, ``sep`` already read as ``separation``.
    args : tuple
        The arguments after the layers: the value and option markers.
    kwargs : dict
        The keyword spellings of the same options.
    nets : bool, optional
        Whether the operands are ``nets`` answers the route holds merged
        nets for; property constraints and copied marker nets then use
        those aligned labels.

    Returns
    -------
    _Plan or None
        The call in the kernels' terms; None when any part of it is one
        the kernels do not answer exactly, or the command's parser refuses
        it (the command's interface then refuses it in its own words when
        the call falls back).

    Notes
    -----
    THE SHARED PUBLIC PARSER. ``_parse_options`` turns both
    spellings -- bare markers and keywords -- into one options record, so
    the route can only disagree with the body about what it computes,
    never about what was asked.
    """
    from davinci.checks import _parse_options, _refuse
    from davinci.checks import length_threshold

    if "filtering_option" in kwargs:
        return None
    try:
        value, opts = _parse_options(where, args, kwargs)
        _refuse(where, opts, is_edges=False, on_edges=True)
    except (TypeError, ValueError):
        return None
    net_match = _net_match(opts.props, nets)
    if (net_match is None
            or opts.metric not in _METRIC_WORDS
            or opts.zd_mode not in _ZERO_DISTANCE_WORDS
            or not 0.0 <= opts.angle <= 180.0):
        return None
    dbu = layer._dbu()
    try:
        d = length_threshold(value, dbu)
    except (TypeError, ValueError):
        return None
    window = _projection_window(opts.proj, dbu)
    if d < 0 or d > (1 << 30) or window is None:
        return None
    lo, hi = window
    plan = _Plan()
    (plan.subject_faces, plan.partner_faces, plan.pool,
     plan.different_polygons, plan.symmetric) = _CHECKS[where]
    plan.d, plan.metric, plan.zero_distance = int(d), opts.metric, opts.zd_mode
    plan.angle = float(opts.angle)
    plan.min_projection, plan.max_projection = int(lo), int(hi)
    plan.shielded = True if opts.shielded is None else bool(opts.shielded)
    plan.shielding_asked = opts.shielded is not None
    plan.whole_edges = bool(opts.whole_edges)
    plan.net_match = net_match
    plan.copy_props = opts.props is not None and opts.props.copy
    from davinci.checks import RECT_MODES

    plan.rect_modes = sum(1 << k for k, mode in enumerate(RECT_MODES) if mode in opts.rect)
    plan.negative = bool(opts.negative)
    plan.symmetric = plan.symmetric and not plan.negative
    return plan


# Interface: reads the layer objects' own slots, which are Python state.
def _known_empty(layer):
    """Whether a route polygon layer is empty, decided without building its region.

    Parameters
    ----------
    layer : CppLayer
        A valid polygon layer of the route.

    Returns
    -------
    bool
        True when the region (or rows) already in its slots is empty; when
        a hierarchical answer's rows place no image and its flat part is
        empty (their own ``is_empty``, which reads the rows); or, for a
        plain route layer holding nothing yet, when its product read holds
        no rows (``_holds_no_rows``). False when emptiness would need a
        merge. The slots are read raw: a hierarchical layer's ``_handle``
        builds its region. O(stored rows) at most.
    """
    from davinci._cppcmds import _holds_no_rows
    from davinci._cpphier import _PARTIAL, HierCppLayer
    from davinci._cpphier_cover import HierCoverLayer
    from davinci.cpproute import _HANDLE_SLOT, CppLayer, _set_slot

    held = _set_slot(layer, "_mhandle")
    if held is None or held is False:
        held = _HANDLE_SLOT.__get__(layer, CppLayer)  # a split's rows: no row, no polygon
    if held is not None:
        return held.is_empty()
    if isinstance(layer, HierCoverLayer):
        return _set_slot(layer, "_ctable") is not None and layer.is_empty()
    if isinstance(layer, HierCppLayer):
        return layer._hier_usable() and _PARTIAL[0] and _set_slot(layer, "_hjoin") is None \
            and layer.is_empty()
    source = _set_slot(layer, "_source")
    return type(layer) is CppLayer and source is not None and _holds_no_rows(source)


# Interface: builds and registers the answer layer object around the native columns.
def _pair_layer(like, columns, symmetric):
    """A registered edge-pair owner viewing the kernels' marker columns.

    Parameters
    ----------
    like : Layer
        The receiver: layer, datatype, layout.
    columns : numpy.ndarray
        ``(8, rows)`` at the run's width, owned by the C++ block.
    symmetric : bool
        The flag every pair carries.

    Returns
    -------
    Layer
        The edge-pair layer; its columns share the block.
    """
    from davinci import _kernel
    from davinci.arrays import EdgePairArray
    from davinci.layer import Layer

    if isinstance(columns, _kernel.PairRows):
        array = EdgePairArray._from_native(columns)
    else:
        cols = [columns[c] for c in range(8)]  # loop-ok: eight endpoint columns
        sym = _kernel.port_p4_symmetry(int(columns.shape[1]), bool(symmetric), _native=True)
        array = EdgePairArray(*cols, symmetric=sym)
    out = Layer("edge_pair", like._layer, like._datatype, edge_pair_array=array, layout=like._layout)
    out._register(like._layout.store, is_original=False)
    return out


def _near_partner(region, partner, reach, sloped_reach):
    """The polygons of a merged receiver a two-layer check can pair, or the receiver.

    Parameters
    ----------
    region : davinci._kernel.Region
        The receiver, merged (the layer's merged view).
    partner : davinci._kernel.Region
        The other layer, merged, not empty.
    reach, sloped_reach : int
        dbu: how far a partner edge's box is grown (a sloped edge's by
        ``sloped_reach``), as :meth:`CppChecksMixin._cpp_receiver` reaches.

    Returns
    -------
    davinci._kernel.Region
        The receiver's polygons whose box meets a grown partner edge box,
        copied whole (``Region.near_partner_edges``); the receiver itself
        when the partner has more than one edge per ``_FEW_PARTNERS`` of
        its edges, or the polygons reached hold more than a quarter of its
        vertices.

    Notes
    -----
    EXACT BY SELECTION: the polygons are the merged view's own, whole, so
    every edge kept is the edge the whole receiver holds, uncut; and a pair
    needs its receiver edge within the check's reach of a partner edge, as
    does every edge that shields it, so the polygons left out answer no pair
    and shield none. WHY: the kernels read every edge of their receiver
    (20 B an edge while they run) however few the partner reaches -- on
    basilisk's sealring table each of nine checks of all of ``activ_drw``
    (22.7 M polygons) against one seal-ring polygon took +1.8 GB to answer
    from the polygons along the ring. The test reads the edge boxes, never
    the partner's box: a seal ring's box is the whole die. Memory: 1 B per
    receiver path and 40 B per partner edge, transient; the kept copy, at
    most a quarter of the receiver. One native call decides and selects
    (``commands::near_partner``); the receiver itself comes back unchanged
    when it decides nothing.
    """
    from davinci import _kernel

    return _kernel.distance_near_partner(region, partner, reach, sloped_reach, _FEW_PARTNERS)


#: A two-layer check of a whole read's deferred rectangle edges against a small
#: edge partner reads only the rectangles near it
#: (:meth:`CppChecksMixin._cpp_near_rectangle_edges`). The A/B switch; False
#: settles every edge, as before.
_NEAR_RECTANGLES = [True]

#: A two-layer check of a deep read that holds no merged region merges only
#: the clusters of its rows a partner edge can reach (:func:`_read_near_clusters`).
#: A switch for tests and A/B runs; False merges the whole read, as before.
_NEAR_CLUSTERS = True
#: The most rounds that grow that selection to whole clusters (a chain of n
#: touching rows away from the partner takes n), and the share of the read's
#: rows past which the whole merge is read instead (1 / this).
_CLUSTER_ROUNDS = 32
_CLUSTER_MOST_SHARE = 4


# Interface: reads the edge layer object's slots, which are Python state.
def _whole_rectangle_read(edges):
    """The polygon view of an edge layer that is a whole read's deferred rectangle edges, or None.

    Parameters
    ----------
    edges : Layer
        An edge layer.

    Returns
    -------
    davinci._cpphier.HierCppLayer or None
        The view whose rectangles' edges ``edges`` defers, when it is the
        ``to_edges()`` of every row of an audited read that projects through
        the placement tree, with no flat part, no join, no recorded edge
        filter and both edge classes in; None otherwise.
    """
    from davinci import _cpphier
    from davinci._cppcmds import projected_deep

    if type(edges) is not _cpphier.HierCppEdges:
        return None
    source = object.__getattribute__(edges, "_esrc")
    if source is None or object.__getattribute__(edges, "_esteps") \
            or set(object.__getattribute__(edges, "_eaxes")) != {"h", "v"}:
        return None
    if any(object.__getattribute__(source, slot) is not None  # loop-ok: three slots
           for slot in ("_hrows", "_hjoin", "_hpart_held")):
        return None
    return source if projected_deep(object.__getattribute__(source, "_hbase")) else None


# Binding: one native call.
def _grown_edge_windows(edges, reach):
    """Every edge's closed box, grown by ``reach``, as projection windows.

    Parameters
    ----------
    edges : davinci._kernel.Edges
        The edges.
    reach : int
        dbu.

    Returns
    -------
    _PinnedColumn
        Four consecutive int64 coordinates per closed box in edge order.
    """
    from davinci import _kernel

    return _kernel.port_p4_edge_windows_rows(edges, reach, _native=True)


# Binding: one native call.
def _grown_edge_boxes(partner, reach, sloped_reach):
    """Every edge's box of a merged region, grown by the reach of a check.

    Parameters
    ----------
    partner : davinci._kernel.Region
        The partner, merged.
    reach, sloped_reach : int
        dbu: how far an axis-parallel edge's box is grown, and a sloped one's.

    Returns
    -------
    _PinnedColumn
        Four consecutive int64 coordinates per closed box. Hole rings
        contribute their own edges in the region's stored order.
    """
    from davinci import _kernel

    return _kernel.port_p4_edge_windows(partner, reach, sloped_reach, _native=True)


# Interface: the round driver of a fixpoint. Each round is one whole-column native call (the windowed
# projection of the placement hook, then ``port_p4_ring_boxes``); only three count comparisons lie between.
def _read_near_clusters(layer, partner, reach, sloped_reach):
    """The merge of only those clusters of a deep read's rows that a partner edge can reach, or None.

    Parameters
    ----------
    layer : CppLayer
        An adopted read holding no merged region.
    partner : davinci._kernel.Region
        The check's other layer, merged, not empty.
    reach, sloped_reach : int
        dbu, as :meth:`CppChecksMixin._cpp_receiver` reaches.

    Returns
    -------
    davinci._kernel.Region or None
        The merged polygons of every cluster of touching row boxes that
        holds a row whose box meets a grown partner edge box -- each such
        polygon edge for edge the whole merge's. None when this does not
        apply and the whole read is merged: switched off
        (``_NEAR_CLUSTERS``), a read whose rows are not projected by the
        placement tree or of fewer than ``_SPLIT_MIN_ROWS`` flat rows, a
        partner past ``_COVER_MOST_VERTICES`` vertices, clusters that do
        not close in ``_CLUSTER_ROUNDS`` rounds, or that hold more than a
        ``_CLUSTER_MOST_SHARE``-th of the rows.

    Raises
    ------
    NotImplementedError
        When the read cannot be projected (as ``_cppcmds._flat_rows``).

    Notes
    -----
    EXACT BY WHOLE CLUSTERS: the span merge unions each cluster of touching
    ring boxes by itself, from its own rings in stream order, so a stream
    made of whole clusters merges each of them exactly as the whole read's
    merge does -- the crossings a union rounds come from that cluster's
    rings alone. (A merge of only the rows near the partner is not exact:
    the rows a cluster leaves out move sloped crossings by up to a dbu.)
    The selection grows round by round: the rows whose box meets a grown
    partner edge box, then every row whose box touches a box of those, and
    so on until a round adds none -- each round one windowed projection
    (``flat_rows_within``), the windows the rows' own boxes. A polygon of
    the whole merge left out has no row within the reach, so no edge there:
    it answers no pair and shields none, as ``_near_partner`` leaves it
    out. WHY: on basilisk's sealring table the first of nine
    ``activ_drw.separation(lay & edgeseal_drw)`` merged all of activ
    (22.7 M polygons, the table's longest phase, 7.5 GB) for the polygons
    along the seal ring. Memory per round: the kept rows (16 B per vertex
    at int64, 8 at int32), their boxes as windows (32 B each, plus the
    window index), the projection's per stored ring and per cell boxes.
    """
    from davinci import _kernel
    from davinci._cppcmds import (_COVER_MOST_VERTICES, _SPLIT_MIN_ROWS, _flat_row_count,
                                  flat_rows_within, projected_deep)
    from davinci.cpproute import _key

    source = layer._source
    if not _NEAR_CLUSTERS or source is None or not projected_deep(source) \
            or int(partner.vertex_count()) > _COVER_MOST_VERTICES:
        return None
    flat = _flat_row_count(source)
    if flat is None or flat < _SPLIT_MIN_ROWS:
        return None
    windows = _grown_edge_boxes(partner, reach, sloped_reach)
    kept = -1
    for _ in range(_CLUSTER_ROUNDS):  # loop-ok: rounds
        x, y, sizes, _clockwise, _merged, rows = flat_rows_within(source, windows)
        count = int(sizes.shape[0])
        if count * _CLUSTER_MOST_SHARE > rows:
            return None
        if count == kept:
            # closed: every row touching a kept row's box is kept
            return _kernel.Region.from_spans(_key(layer), x, y, sizes, clockwise=True)
        kept = count
        windows = _kernel.port_p4_ring_boxes(x, y, sizes, _native=True)
    return None


class CppChecksMixin:
    """The routed distance commands of :class:`~davinci.cpproute.CppLayer`."""

    __slots__ = ()

    #: Receiver rows per partner polygon below which a two-layer check
    #: merges the whole receiver without asking which rows the partner
    #: reaches (``_FEW_PARTNERS``; 0: always ask).
    _few_partners = _FEW_PARTNERS

    # Interface: routes on the layers' Python state (kinds, nets, flags, counters) and builds the answer layer.
    def _cpp_empty_partner(self, name, other, args, kwargs):
        """A check's answer for a known empty operand, or None.

        Parameters
        ----------
        name : str
            The check (``sep`` read as ``separation``).
        other : Layer or None
            Its other layer.
        args, kwargs : tuple, dict
            The value and the options, as the deck wrote them.

        Returns
        -------
        Layer or None
            An empty edge-pair answer for a two-layer check with an empty
            partner, or a positive property-constrained check with an empty
            operand whose native net records cannot be bound. Both require
            polygon operands and a plan that reads the call. Existing net
            records keep their path. None otherwise, or with the switch off.

        Notes
        -----
        EXACT: every pair of a two-layer check joins a receiver edge to a
        partner edge, and an empty partner has none. WHY: the hierarchical
        pass gathers and keys every placement of the receiver before it
        finds no partner. On greyhound_09 (deep), Cnt.c.SRAM
        (``cont.enclosed(activ & sram)``, no SRAM drawn) took 21 s and
        answered nothing. An empty net receiver likewise has no edge for
        a pair, in a self check as in a two-layer check. Net constraints,
        copying properties and positive pair filters cannot add edges.
        """
        from davinci import _cpphier
        from davinci._cppops import _kind
        from davinci._port_p4_cmds import net_records
        from davinci.cpproute import CppLayer, _set_slot, _width, count_route

        if not _EMPTY_PARTNER[0] or name not in _CHECKS or _kind(self) != "polygon" or _raw(self):
            return None
        two_layer = _CHECKS[name][2] == "two_layer"
        if two_layer and not isinstance(other, CppLayer) and self._net is not None \
                and getattr(other, "_net", None) is not None:
            other = CppLayer.adopt(other)
        if two_layer and (not isinstance(other, CppLayer) or _kind(other) != "polygon"
                          or _raw(other) or not _set_slot(other, "_valid")):
            return None
        partner_empty = two_layer and _known_empty(other)
        if not partner_empty and (self._net is None or not _known_empty(self)):
            return None
        plan = plan_distance_check(self, name, args, kwargs, nets=self._net is not None)
        if plan is None:
            return None
        if plan.net_match != "any" or plan.copy_props:
            if plan.negative or self._net is None or (two_layer and other._net is None):
                return None
            mine, theirs = net_records(self, other if two_layer else None, plan.copy_props)
            if mine is not None and (not two_layer or theirs is not None):
                return None
        elif not partner_empty:
            return None
        import numpy as np

        _cpphier._ANSWERED[f"{name}: empty partner"] += 1
        count_route(name)
        result = _pair_layer(self, np.zeros((8, 0), dtype=_width(self._layout)), plan.symmetric)
        if plan.copy_props:
            result._net = np.zeros(0, dtype=np.int64)
        return result

    def _cpp_receiver(self, partner, d, near_edges_only=False, square=False):
        """The merged receiver a distance check reads.

        Parameters
        ----------
        partner : davinci._kernel.Region or None
            The merged other layer of a two-layer check; None for a
            single-layer one.
        d : int
            The rule value in dbu.
        near_edges_only : bool, optional
            Whether the check reads the receiver's edges only within ``d``
            of a partner edge -- no ``whole_edges``, no projection window,
            which read an edge's whole length. Then the rows merged are
            only those a partner edge reaches and those that can cross
            their sloped edges there, without the rest the merge would
            join to them.
        square : bool, optional
            Whether the check measures with the square metric, whose
            region around a sloped partner edge reaches ``d * sqrt(2)``
            along an axis rather than ``d``.

        Returns
        -------
        davinci._kernel.Region
            This layer's merged region -- for a two-layer check, only its
            polygons a partner edge can reach, copied whole
            (:func:`_near_partner`), and of a deep read holding no merged
            region, taken from the merge of only the clusters of rows the
            partner reaches (:func:`_read_near_clusters`) -- or, for a two-layer check whose
            receiver is not merged yet (a ``join``'s rows), only the
            polygons the partner can reach, merged; with
            ``near_edges_only``, the merge of the reached rows alone.

        Raises
        ------
        NotImplementedError
            When the layer cannot be bridged.

        Notes
        -----
        A PAIR NEEDS A PARTNER EDGE WITHIN ``d``: an empty partner answers
        no pair, so the receiver is not read at all; and a receiver polygon
        no partner edge reaches answers none and shields none, so a
        receiver of many rows checked against a few partner polygons need
        not merge the rows no partner comes near. ``rows_in_reach`` keeps
        the rows whose box meets
        a partner edge's box grown by ``d + 1`` dbu and every row the merge
        joins to them, so the polygons merged here are, edge for edge, the
        ones the whole merge makes there (``bridge::rows_within_reach``).
        The euclidean and projection regions of a partner edge lie in its
        box grown by ``d``. The square metric's region around a SLOPED
        edge is the edge stretched by ``d`` along itself and across it,
        whose corners lie up to ``d * sqrt(2)`` from the box along an
        axis: a sloped partner edge's box is grown by ``ceil(d * sqrt(2))
        + 1`` there (in integers: ``isqrt(2 d^2) + 2``, as ``d * sqrt(2)``
        is never whole for ``d > 0``). With ``d + 1`` a receiver edge
        running from the box out to such a corner was cut short where the
        rows the zone left out begin (a 45-degree partner edge, ``d`` 1.5
        um: a marker ended at x 2,100 instead of KLayout's 2,121).
        Taken when the partner has at most one polygon per
        ``_FEW_PARTNERS`` rows and reaches at most half the rows, WHATEVER
        ITS BOX: a few fill polygons spread over the whole chip still reach
        only the rows beside them (on the IHP designs aes, asicone and
        Arlet6502, 30,752-52,825 placed activ fill polygons, their box over
        the whole join's, reach 8 of the 2.1-3.8 M rows of
        ``cont_drw.join(gatpoly_drw)``; the whole merge was 694-814 B per
        row at its peak). The question asked is only "at most half?"
        (``most``): a partner past half stops the pass after the box test,
        before any clustering, and the whole merge follows. The partial
        merge is not kept, as it is not the layer's merged view. Memory:
        the pass's 38 B per row (box, cluster, flags) and 40 B per partner
        edge, transient; 8 B per kept row for the index, plus the kept
        rows' rings. (On Lumos the partner is a fill cell placed 21,645
        times across the chip and reaches 92 % of the rows: there the cost
        is the merge itself, which drops the contacts lying inside other
        rows -- ``bridge::rectangles_inside_other_rows``.)

        THE CLUSTERS CAN BE MOST OF THE LAYER: clusters of touching boxes
        chain through every large row, so a partner whose own rows reach
        few rows can still pull in most of them -- on the IHP design ASCON,
        31,736 placed gate-poly filler rectangles reach 3,409,457 of the
        4,795,592 rows of ``activ.join(gatpoly).join(cont).join(psd)...``
        through the implant boxes, and the whole merge that follows was
        one single-threaded union, 940 s on a laptop. With
        ``near_edges_only`` the clusters are not taken: a point of a grown
        partner edge box that any row covers lies in that row's box, which
        then meets the grown box, so the reached rows' merge covers there
        exactly what the whole merge covers. A merge rounds every crossing
        to the grid, so a sloped edge crossed far away still moves near the
        partner: the rows whose box meets such an edge's box come with it,
        and its vertices are the whole merge's. Its edges near the partner
        are then the whole merge's edges -- up to a dbu: the union clamps a
        crossing into its scanbeam, and the beams come from every vertex
        of the union call, so rows far away can move a crossing on a
        sloped edge by a dbu in the whole merge and not in this one. On
        random scenes built for it the pairs differed by a dbu in 224
        placements, and on the 12 run against KLayout 0.30.9 KLayout's
        were this merge's every time. Where the two merges differ
        otherwise (a boundary the rows left out would have covered) it is
        outside every grown partner edge box, where no pair and no shield
        of a pair lies.
        """
        from davinci import _kernel
        from davinci._cppheld import lent_region
        from davinci.cpproute import _key, _sync_threads

        if partner is None:
            return self._cpp_region()
        if partner.is_empty():
            return _kernel.Region.empty(_key(self))
        reach = d + 1
        sloped_reach = math.isqrt(2 * d * d) + 2 if square else reach
        if self._mhandle is not False:
            if self._mhandle is None and self._handle is None \
                    and lent_region(self, touch=False) is None:
                # a read with no merged region: the clusters near the partner
                near = _read_near_clusters(self, partner, reach, sloped_reach)
                if near is not None:
                    return _near_partner(near, partner, reach, sloped_reach)
            return _near_partner(self._cpp_region(), partner, reach, sloped_reach)
        _sync_threads()
        handle = self._handle
        # one native call: many partners, most rows reached, or the reached rows
        state, reached = _kernel.distance_reached_rows(
            handle, partner, self._few_partners, reach, sloped_reach, not near_edges_only)
        if state == 0:
            # many partners: they reach most rows
            return self._cpp_region()
        if state == 1:
            # most rows are reached: the whole merge, kept for later commands
            return _near_partner(self._cpp_region(), partner, reach, sloped_reach)
        # the reached rows merged as they are held, holes as paths of their
        # own: a merge of their stitched rings could fill a hole whose
        # corners touch other holes
        return handle.select(reached).merged()

    # Interface: routes between two calls on the plan's attributes.
    def _cpp_partner_of(self, other, plan, near_edges_only):
        """The merged partner a two-layer check reads.

        Parameters
        ----------
        other : Layer
            The check's other layer.
        plan : object
            The check's plan (:func:`plan_distance_check`).
        near_edges_only : bool
            Whether the check reads edges only near its partner.

        Returns
        -------
        davinci._kernel.Region
            Only the part within this layer's reach (:meth:`_cpp_partner_in_reach`)
            when that applies; otherwise the whole merged partner.

        Raises
        ------
        NotImplementedError
            When ``other`` cannot be bridged.
        """
        from davinci.cpproute import region_of

        if near_edges_only:
            theirs = self._cpp_partner_in_reach(other, plan.d, plan.metric == "square")
            if theirs is not None:
                return theirs
        return region_of(other)

    # Interface: routes on this layer's small-beside and reached-part calls; the grown boxes are one native call.
    def _cpp_partner_in_reach(self, other, d, square):
        """A large partner of a two-layer check, merged only where this small layer can pair with it.

        Parameters
        ----------
        other : Layer
            The check's other layer.
        d : int
            The rule value in dbu.
        square : bool
            Whether the check measures with the square metric.

        Returns
        -------
        davinci._kernel.Region or None
            The merge of the flat rows of ``other`` whose boxes meet the box
            of one of this layer's merged polygons grown by the check's
            reach (``d + 1``; with the square metric ``isqrt(2 d^2) + 2``,
            the reach of a sloped edge's zone, as :meth:`_cpp_receiver`
            grows a partner's) -- this layer's own empty region when it has
            no polygon, so no pair and no read of ``other``; None when this
            layer is not small beside a large read
            (:meth:`_cpp_small_beside`): the whole merge is read.

        Raises
        ------
        NotImplementedError
            When ``other``'s rows cannot be bridged.

        Notes
        -----
        ONLY FOR A CHECK THAT READS EDGES NEAR ITS PARTNER (no
        ``whole_edges``, no projection window -- the caller's
        ``near_edges_only``). A pair, and any edge shielding it, lies
        within the reach of a subject edge, so inside the grown boxes;
        there the reached rows' merge covers exactly what the whole merge
        covers, and its outline is the whole merge's -- the argument
        :meth:`_cpp_receiver` makes for the receiver, here for the
        partner. On greyhound_09 (deep) CntB.h1 (``contbar`` enclosed by
        ``metal1_drw``) merged the 16.6 M metal1 polygons for it. Memory:
        32 B per box of this layer, and :meth:`_cpp_reached_part`'s.
        """
        from davinci import _kernel

        mine = self._cpp_small_beside(other)
        if mine is None or mine.is_empty():
            return mine
        reach = d + 1
        if square:
            reach = max(reach, math.isqrt(2 * d * d) + 2)
        boxes = _kernel.port_p4_grown_boxes(mine, reach)
        return self._cpp_reached_part(other, boxes)

    # Interface: routes on layer kinds and the plan, then one native call (``distance_pairs``) and the answer layer.
    def _cpp_distance(self, where, other, args, kwargs):
        """One distance command on the C++ route, or its interface's refusal.

        Parameters
        ----------
        where : str
            The command as called (``sep`` included).
        other : Layer or None
            The second layer of a two-layer check.
        args, kwargs : tuple, dict
            The value and the options, as the deck wrote them.

        Returns
        -------
        Layer
            The edge-pair answer.
        """
        from davinci._cppops import _kind
        from davinci.cpproute import _width, count_route

        name = "separation" if where == "sep" else where
        two_layer = _CHECKS[name][2] == "two_layer"
        lead = (other,) if two_layer else ()
        answer = self._cpp_routed_apart(name, where, other, args, kwargs)
        if answer is not None:
            return answer
        if _kind(self) != "polygon" or _raw(self) or (two_layer and (
                _kind(other) != "polygon" or _raw(other))):
            return self._cpp_fallback(where, *lead, *args, **kwargs)
        plan = plan_distance_check(self, name, args, kwargs)
        if plan is None:
            return self._cpp_fallback(where, *lead, *args, **kwargs)
        try:
            near_edges_only = (not plan.rect_modes and not plan.negative
                               and not plan.whole_edges and plan.min_projection == 0
                               and plan.max_projection < 0)
            theirs = self._cpp_partner_of(other, plan, near_edges_only) if two_layer else None
            mine = self._cpp_receiver(theirs, plan.d, near_edges_only,
                                      plan.metric == "square")
        except NotImplementedError:
            return self._cpp_fallback(where, *lead, *args, **kwargs)
        import numpy as np

        from davinci._cppgpu import _route_device_pairs, wants_device

        wide = _width(self._layout) == np.int64
        if not plan.negative and wants_device(mine, theirs, plan.pool):
            # A GPU RUN'S LARGE CHECK: the same operands, offered to the C++
            # kernels' device lane (davinci._cppgpu); None when the check is
            # not one the lane takes, and the C++ kernels answer below
            columns = _route_device_pairs(name, plan, mine, theirs, wide)
            if columns is not None:
                count_route(where)
                return _pair_layer(self, columns, plan.symmetric)
        columns = mine.distance_pairs(
            theirs, plan.subject_faces, plan.partner_faces, plan.pool, plan.d,
            False,
            plan.different_polygons, plan.metric, plan.angle,
            plan.zero_distance, plan.min_projection, plan.max_projection,
            plan.shielded, plan.whole_edges, wide,
            rect_modes=plan.rect_modes, negative=plan.negative)
        count_route(where)
        return _pair_layer(self, columns, plan.symmetric)

    # Interface: routes on net records and the plan, then one native call (``port_p4_net_pairs``) and the answer layer.
    def _cpp_net_distance(self, where, name, other, args, kwargs):
        """A property-constrained self or two-layer check of net answers, or None.

        Parameters
        ----------
        where : str
            The command as called.
        name : str
            The command, ``sep`` read as ``separation``.
        other : Layer or None
            The second ``nets`` answer of a two-layer check.
        args, kwargs : tuple, dict
            The value and the options, as the deck wrote them.

        Returns
        -------
        Layer or None
            The edge-pair answer; None when the call is not one this path
            takes -- no net constraint, an operand the route did not
            extract as a ``nets`` answer, an option the kernels do not
            answer, a merge whose nets cannot be read -- and the caller
            goes on as for any other call (a net-carrying layer the route
            cannot read then falls back, and its interface refuses it).

        Notes
        -----
        THE ANSWER IS THE ONE OVER MERGED POLYGONS, each with its net
        (:class:`davinci.cppnets.NetRegion`): a subject polygon meets only
        the polygons its constraint admits -- as partners AND as shields,
        so a polygon of an excluded net stands between nothing -- and
        under ``props_ne`` its own intra-polygon pairs are pairs of one net
        and are not asked. Its own edges still shield. Under ``props_ne`` a
        single-layer pair is seen from both of its polygons, each seeing
        every net but its own, and is dropped only when shielded in both
        views: a shield of the partner's net hides nothing. Memory: the merged
        region and 8 bytes per merged polygon, kept with the answer for its
        later checks; per check, 8 bytes per polygon of each side for the
        kernels' net table.
        """
        from davinci._port_p4_cmds import net_records
        from davinci.cpproute import _key, _width, count_route

        plan = plan_distance_check(self, name, args, kwargs, nets=True)
        if plan is None or (plan.net_match == "any" and not plan.copy_props):
            return None
        two_layer = _CHECKS[name][2] == "two_layer"
        mine_rec, theirs_rec = net_records(self, other if two_layer else None, plan.copy_props)
        if mine_rec is None or (two_layer and theirs_rec is None):
            # A carrier without a native merged-net record needs the oracle.
            return None
        operands = (self, other) if two_layer else (self,)
        if any(object.__getattribute__(layer, "_raw") for layer in operands):  # loop-ok: two
            # Raw distance semantics are refused by the public interface.
            return None
        # None: a merge whose nets could not be read (NetRegion.merged)
        mine_side = mine_rec.merged(_key(self), owned=True)
        if mine_side is None:
            return None
        theirs_side = theirs_rec.merged(_key(other), owned=True) if two_layer else (None, None)
        if theirs_side is None:
            return None
        (mine, mine_nets), (theirs, theirs_nets) = mine_side, theirs_side
        import numpy as np

        wide = _width(self._layout) == np.int64
        from davinci import _kernel
        from davinci._cppgpu import net_check_budget

        # a GPU run's large check is offered to the device lane, under its net constraint
        # (the rows are the C++ kernels' either way)
        budget = net_check_budget(mine, theirs, plan) if plan.net_match != "any" else 0
        pairs, nets = _kernel.port_p4_net_pairs(mine, theirs, plan, mine_nets, theirs_nets, wide, owned=True,
                                                lane_budget=budget)
        count_route(where)
        result = _pair_layer(self, pairs, plan.symmetric)
        result._net = nets
        return result

    # Interface: routes on the plan, then one native call (``self_pairs``) and the answer layer.
    def _cpp_edge_width(self, where, args, kwargs):
        """``width`` or ``space`` of an edge receiver through compiled kernels.

        Parameters
        ----------
        where : str
            The command as called.
        args, kwargs : tuple, dict
            The value and the options, as the deck wrote them.

        Returns
        -------
        Layer
            The edge-pair answer: one pair per two edges whose material
            sides face each other closer than the value, never symmetric
            (the reference's reading of an edge collection).

        Notes
        -----
        EVERY EDGE IS A BODY OF ITS OWN (``Edges.self_pairs``): an edge
        collection has no polygons, so any two of its edges pair, and
        nothing shields -- a call that names shielding is the body's
        refusal, and so is every option the plan does not translate.
        The edges are read as MERGED edges, as the reference reads an edge
        collection -- a signed cover of each line: collinear edges of one
        direction that touch or overlap become one (an edge cut at a region
        vertex pairs as one), an edge and its reverse cancel where they
        overlap. Lone points survive; points covered by a stretch disappear
        in the line merge. The native pair rules measure points directly.
        Memory: 25 B per edge
        while merging, 20 B per edge while the kernels run, then the
        markers.
        """
        from davinci.cpproute import _width, count_route
        from davinci._port_p4_cmds import distance_edges

        plan = plan_distance_check(self, where, args, kwargs)
        if plan is None or plan.shielding_asked or plan.rect_modes or plan.negative:
            return self._cpp_fallback(where, *args, **kwargs)
        try:
            edges = distance_edges(self)
        except NotImplementedError:
            return self._cpp_fallback(where, *args, **kwargs)
        import numpy as np

        wide = _width(self._layout) == np.int64
        columns = edges.self_pairs(
            plan.subject_faces, plan.d, False, plan.metric, plan.angle,
            plan.zero_distance, plan.min_projection, plan.max_projection,
            plan.whole_edges, wide)
        count_route(where)
        return _pair_layer(self, columns, False)

    # Interface: the ordered chain of the special answers, each on layer state; no data of its own.
    def _cpp_routed_apart(self, name, where, other, args, kwargs):
        """The answer of a check routed by its own method, or None.

        Parameters
        ----------
        name : str
            The check (``sep`` read as ``separation``).
        where : str
            The command as called.
        other : Layer or None
            The second layer of a two-layer check.
        args, kwargs : tuple, dict
            The value and the options, as the deck wrote them.

        Returns
        -------
        Layer or None
            No pairs when a two-layer check's partner is known empty
            (:meth:`_cpp_empty_partner`); the hierarchical context pass's
            answer for an audited read checked as it was read (``via.enclosed(metal)``, as its subsets
            are; ``davinci._cpphier.hier_distance``), the net-aware check's
            answer (:meth:`_cpp_net_distance`), deferred rectangle edges'
            answer over a copy settled for the call
            (``davinci._cppmeets.settled_copy``), an
            edge receiver's ``width`` (:meth:`_cpp_edge_width`) or its
            two-layer check against an edge partner
            (:meth:`_cpp_edge_two_layer`) -- each of which answers its own
            fallback -- or None: the polygon path of :meth:`_cpp_distance`
            decides.
        """
        from davinci._cpphier import hier_distance
        from davinci._cppmeets import settled_copy
        from davinci._cppops import _kind

        from davinci._port_p4_cmds import special_check

        answer = special_check(self, where, other, args, kwargs)
        if answer is not None:
            return answer
        answer = self._cpp_empty_partner(name, other, args, kwargs)
        if answer is not None:
            return answer
        answer = _frame_distance(self, name, other, args, kwargs)
        if answer is not None:
            return answer
        answer = hier_distance(self, name, other, args, kwargs)
        if answer is not None:
            return answer
        if name in _NET_CHECKS:
            answer = self._cpp_net_distance(where, name, other, args, kwargs)
            if answer is not None:
                return answer
        if _kind(self) != "edge" or _raw(self):
            return None
        near = self._cpp_near_rectangle_edges(name, where, other, args, kwargs)
        if near is not None:
            return near
        # DEFERRED RECTANGLE EDGES are checked as a copy settled for this call
        # alone, so their flat set is never kept (the pairs do not read it
        # again). A layer checked against ITSELF passes the one copy as both
        # sides: they stay one set (row identity), and the copy still goes
        # with the call instead of the layer settling and keeping its own
        copy = settled_copy(self)
        if copy is not None:
            return copy._cpp_distance(where, copy if other is self else other, args, kwargs)
        if name in ("width", "space"):
            return self._cpp_edge_width(where, args, kwargs)
        if _CHECKS[name][2] == "two_layer" and _kind(other) == "edge" \
                and not _raw(other):
            return self._cpp_edge_two_layer(name, where, other, args, kwargs)
        return None

    # Interface: routes on the deferred read's slots and one share test, between native windows, projection and check calls.
    def _cpp_near_rectangle_edges(self, name, where, other, args, kwargs):
        """A two-layer check of a whole read's deferred rectangle edges, over the rectangles near the partner, or None.

        Parameters
        ----------
        name : str
            The check (``sep`` read as ``separation``).
        where : str
            The command as called.
        other : Layer
            The partner, an edge layer.
        args, kwargs : tuple, dict
            The value and the options, as the deck wrote them.

        Returns
        -------
        Layer or None
            The edge-pair answer computed on the edges of only those
            rectangle images whose box touches a partner edge's box grown by
            the check's distance; None when the call is not this case (the
            caller settles the whole edge set as before): switched off
            (``_NEAR_RECTANGLES``), not the deferred ``to_edges()`` of a
            whole audited read with no flat part, a recorded edge filter, a
            check that reads whole edges or a projection window, a partner
            of more than one edge per ``_FEW_PARTNERS`` rows of the read,
            or a projection the placement tree refuses.

        Notes
        -----
        EXACT BY SELECTION: such a read's rectangle images touch neither each
        other (but an identical twin, which lies in the same windows) nor
        anything else (``davinci._cpphier.HierCppEdges``), so each image's
        four edges are merged edges of their own, and an image whose box is
        farther than the check's distance from every partner edge answers
        no pair. WHY: on caravel_18100004 (GF180) V3.3c's
        ``via3.to_edges().enclosed(eol, 0.06, projection)`` settled all
        59,149,900 Via3 edges (cgroup +2.4 GiB) and the edge kernel then
        held ~64 B per edge, a 6.45 GiB peak, against 147,033 end-of-line
        edges -- for no pair. Memory: the partner's rows and grown boxes
        (64 B per partner edge), the projected images near it and their
        edges.
        """
        from davinci import _cpphier, _kernel
        from davinci._cppcmds import _flat_row_count, flat_rows_within
        from davinci._cppmeets import settled_copy
        from davinci._cppops import _kind
        from davinci.cpproute import CppLayer, _key, edges_of

        if not _NEAR_RECTANGLES[0] or other is self or _CHECKS[name][2] != "two_layer" \
                or _kind(other) != "edge" or _raw(other):
            return None
        source = _whole_rectangle_read(self)
        plan = None if source is None else plan_distance_check(self, name, args, kwargs)
        if plan is None or plan.whole_edges or plan.min_projection > 0 or plan.max_projection >= 0:
            return None
        read = object.__getattribute__(source, "_hbase")
        # A DEFERRED PARTNER is read as a copy settled for this call, so it
        # stays deferred (and keeps no set), as the receiver would be
        partner = settled_copy(other) if isinstance(other, _cpphier.HierCppEdges) else None
        partner = other if partner is None else partner
        rows = _flat_row_count(read)
        try:
            theirs = edges_of(partner)
            if rows is None or int(theirs.count()) * _FEW_PARTNERS > int(rows):
                return None
            x, y, sizes, _clockwise, _merged, _all = flat_rows_within(
                read, _grown_edge_windows(theirs, int(plan.d) + 1))
        except NotImplementedError:
            return None
        region = _kernel.Region.from_spans(_key(self), x, y, sizes, clockwise=True)
        near = CppLayer.to_edges(CppLayer.born("polygon", source, region))
        _cpphier._ANSWERED[f"{name}: rectangle edges near the partner"] += 1
        return CppLayer.adopt(near)._cpp_distance(where, partner, args, kwargs)

    # Interface: routes on the plan, then one native call (``two_layer_pairs``) and the answer layer.
    def _cpp_edge_two_layer(self, name, where, other, args, kwargs):
        """A two-layer check of an EDGE receiver against an EDGE partner.

        Parameters
        ----------
        name : str
            ``separation``, ``overlap``, ``enclosing`` or ``enclosed``.
        where : str
            The command as called (``sep`` included).
        other : Layer
            The partner edge layer.
        args, kwargs : tuple, dict
            The value and the options, as the deck wrote them.

        Returns
        -------
        Layer
            The edge-pair answer, the receiver's edge first, never
            symmetric -- or the interface's answer, when the call falls back.

        Notes
        -----
        BOTH SIDES ARE READ AS MERGED EDGES (each line's signed cover,
        as :meth:`_cpp_edge_width` reads its one side), as the reference
        reads both sides of this check, and nothing shields: a call that
        names shielding is the body's refusal, as is every option the
        plan does not translate. A polygon partner is not routed here --
        the body refuses an edge receiver against polygons. Memory: about
        64 B per edge of either side while the kernels run (20 B row and
        body, 32 B kernel row, a shared body box), 25 B per edge while
        merging, then the markers (``bridge::edge_sets_two_layer_pairs``).
        """
        from davinci.cpproute import _width, count_route
        from davinci._port_p4_cmds import distance_edges

        plan = plan_distance_check(self, name, args, kwargs)
        if plan is None or plan.shielding_asked or plan.rect_modes or plan.negative:
            return self._cpp_fallback(where, other, *args, **kwargs)
        try:
            mine = distance_edges(self)
            theirs = distance_edges(other)
        except NotImplementedError:
            return self._cpp_fallback(where, other, *args, **kwargs)
        import numpy as np

        wide = _width(self._layout) == np.int64
        columns = mine.two_layer_pairs(
            theirs, plan.subject_faces, plan.partner_faces, plan.d, False,
            plan.metric, plan.angle, plan.zero_distance, plan.min_projection,
            plan.max_projection, plan.whole_edges, wide)
        count_route(where)
        return _pair_layer(self, columns, False)

    def width(self, *args, **kwargs):
        """``width`` on the C++ route; see :mod:`davinci._cppchecks`.

        Returns
        -------
        Layer
            The edge-pair answer.
        """
        return self._cpp_distance("width", None, args, kwargs)

    def space(self, *args, **kwargs):
        """``space`` on the C++ route.

        Returns
        -------
        Layer
            The edge-pair answer.
        """
        return self._cpp_distance("space", None, args, kwargs)

    def notch(self, *args, **kwargs):
        """``notch`` on the C++ route.

        Returns
        -------
        Layer
            The edge-pair answer.
        """
        return self._cpp_distance("notch", None, args, kwargs)

    def isolated(self, *args, **kwargs):
        """``isolated`` on the C++ route.

        Returns
        -------
        Layer
            The edge-pair answer.
        """
        return self._cpp_distance("isolated", None, args, kwargs)

    def separation(self, other, *args, **kwargs):
        """``separation`` on the C++ route.

        Returns
        -------
        Layer
            The edge-pair answer.
        """
        return self._cpp_distance("separation", other, args, kwargs)

    def sep(self, other, *args, **kwargs):
        """``sep``, the alias of ``separation``, on the C++ route.

        Returns
        -------
        Layer
            The edge-pair answer.
        """
        return self._cpp_distance("sep", other, args, kwargs)

    def overlap(self, other, *args, **kwargs):
        """``overlap`` on the C++ route.

        Returns
        -------
        Layer
            The edge-pair answer.
        """
        return self._cpp_distance("overlap", other, args, kwargs)

    def enclosing(self, other, *args, **kwargs):
        """``enclosing`` on the C++ route.

        Returns
        -------
        Layer
            The edge-pair answer.
        """
        return self._cpp_distance("enclosing", other, args, kwargs)

    def enclosed(self, other, *args, **kwargs):
        """``enclosed`` on the C++ route.

        Returns
        -------
        Layer
            The edge-pair answer.
        """
        return self._cpp_distance("enclosed", other, args, kwargs)

    # Interface: routes on the layer kind and raw state, converts the enlargement, and calls one native batch
    # (``port_p4_pair_polygons``); the fallback and the answer layer are other bodies.
    def polygons(self, e=0):
        """Each edge pair as the polygon between its two edges, on the C++ route.

        Parameters
        ----------
        e : int or float or str, optional
            The enlargement in microns.

        Returns
        -------
        Layer
            The merged polygons, as ``EdgePairConversionMixin.polygons``
            answers them.

        Notes
        -----
        The native pair batch applies the reference's normalisation, exact
        rounding and hull walks. The geometry core merges the surviving rings.
        Raw receivers, other layer kinds, and values outside the kernel or
        output width use ``EdgePairConversionMixin.polygons``.

        WHY IT IS ROUTED: the GF180 decks write ``.polygons(0.001)`` after
        every enclosure check. The batch widens narrow inputs to int64 and
        emits at most four raw vertices per pair.
        """
        from davinci import _kernel

        if self.lay_type.removesuffix("_ref") != "edge_pair" or self.is_raw():
            return self._cpp_fallback("polygons", e)
        array = self.edge_pair_array
        from davinci._native_builders import length_dbu

        dist = length_dbu(e, self._dbu(), "polygons")
        got = _kernel.port_p4_pair_polygons(array, dist, self)
        if got is None:
            return self._cpp_fallback("polygons", e)
        region, raw_rows = got
        out = self._cpp_answer("polygons", region)
        object.__setattr__(out, "_raw_rows", raw_rows)
        return out


# Interface: builds the two regions from the patch dicts and passes the parsed options to the one native call
# (``distance_pairs``); no column work lies between the calls.
def _frame_flat_pairs(layer, other, options, key):
    """Run the route's flat kernel on the native affected patch.

    Parameters
    ----------
    layer, other : dict
        Projected local patches; other is absent for a single-layer check.
    options, key
        Parsed route options and layer key.

    Returns
    -------
    numpy.ndarray
        Eight flat marker columns.
    """
    from davinci._kernel import Region

    mine = Region.from_rings(key, layer["x"], layer["y"], layer["sizes"])
    theirs = None if other is None else Region.from_rings(key, other["x"], other["y"], other["sizes"])
    return mine.distance_pairs(theirs, options.subject_faces, options.partner_faces,
                               options.pool, options.d, False, options.different_polygons,
                               options.metric, options.angle, options.zero_distance,
                               options.min_projection, options.max_projection,
                               options.shielded, options.whole_edges, layer["x"].dtype.itemsize == 8)


# Interface: chains other packages' native calls (remainder, plan, frame columns, regular distance) around two
# scalar reach values from the parsed options, and builds the answer layer.
def _frame_regular_pairs(first, second, a, b, options):
    """Check remaining rows deep on their native retained regular plan.

    Parameters
    ----------
    first, second, a, b, options
        Sources, native partitions and parsed route options.

    Returns
    -------
    Layer
        Expanded, deduplicated regular edge pairs, without a global flat copy.
    """
    from davinci import _cppresolve, _kernel

    mine = _cppresolve.regular_remainder(first, a)
    theirs = None if second is None else _cppresolve.regular_remainder(second, b)
    plan = _cppresolve.operand_plan(mine, theirs, owned=True)
    if not plan.get("_regular", True):
        raise NotImplementedError("regular check: a retained placement bends its frame")
    other = None if theirs is None else _kernel.frame_columns(theirs)
    reach = options.d + 2
    if options.metric == "square":
        reach = math.isqrt(2 * options.d * options.d) + 3
    columns = _kernel.regular_distance(plan, _kernel.frame_columns(mine), other,
                                       options, (first.layer << 16) | first.datatype, reach, _native=True)
    return _pair_layer(first, columns, options.symmetric)


# Interface: routes the partition's answers (regular rows, generated patch) and joins the two pair layers with one
# native call (``join_check_pairs``); the order of the links is the contract.
def _frame_distance(layer, name, other, args, kwargs):
    """Route a check on an irregular layout through a local flat patch.

    Parameters
    ----------
    layer, name, other, args, kwargs
        As the route's distance dispatcher takes them.

    Returns
    -------
    Layer or None
        Joined flat/deep markers, or None for unchanged or unsupported routes.
    """
    from davinci import _cppresolve, _kernel
    from davinci.cpproute import count_route

    options = plan_distance_check(layer, name, args, kwargs)
    if options is None or options.net_match != "any":
        return None
    two = options.pool == "two_layer"
    got = _cppresolve.check_partition(layer, other if two else None, options.d, options.metric)
    if got is None:
        return None
    first, second, a, b = got
    regular = _frame_regular_pairs(first, second, a, b, options)
    if not a["generated"]:
        count_route(name)
        return regular
    columns = _frame_flat_pairs(a, b if two else None, options, (first.layer << 16) | first.datatype)
    local = _pair_layer(first, columns, options.symmetric)
    columns = _kernel.join_check_pairs(local.edge_pair_array, regular.edge_pair_array, options.symmetric, _native=True)
    count_route(name)
    return _pair_layer(layer, columns, options.symmetric)
