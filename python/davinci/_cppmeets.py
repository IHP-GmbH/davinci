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
"""Selections of an audited cut layer decided per stored row: meets and lengths.

Two questions the hierarchical driver (:mod:`davinci._cpphier`) answers
without the layer's flat merged region:

- WHICH ROWS MEET ANOTHER LAYER: ``not_outside`` / ``outside`` (sharing
  area) and the uncounted ``interacting`` / ``not_interacting`` (sharing a
  point) against a polygon layer, from the image relation the partial
  booleans use (``hier/image_relation.hpp``).
- WHETHER A LENGTH FILTER KEEPS ANY STORED SIDE of deferred rectangle edges
  (:class:`davinci._cpphier.HierCppEdges`): when it keeps none, the answer is
  the flat part's.

On caravel_180056c6 the GF180 contact table's CO.1
(``contact.to_edges().without_length(0.22)``) built the contacts' flat
region (13.76 M squares at 112.5 B) and their 55 M edges (16 B each), 2.4 GB,
to keep none of them; CO.3's ``main_contact.not_outside(poly2)`` built
main_contact's region and a copy of the 3.39 M rows kept (+2.2 GB). Here
both read the stored rows' boxes.

Two flat sets such a layer still needs are built for one reader and not
kept:

- THE EDGES OF AN EDGE RELATION OR A DISTANCE CHECK (:func:`settled_copy`):
  deferred rectangle edges are settled into a copy for that call; a
  relation's answer owns only the edges it kept (:func:`owned_edges`), a
  check's is its pairs.
- THE READ'S OWN FLAT REGION read as an argument or under deferred edges
  (:func:`unkept_read_region`), while the read itself has not built it.
"""
from __future__ import annotations

__all__ = ["deferred_length", "hier_meet", "owned_edges", "settled_copy",
           "unkept_read_region", "window_keeps"]

#: The answer bits of ``relate_images``: an image inside, outside, cut (or,
#: with ``touching``, met by the other layer's boundary).
_INSIDE, _OUTSIDE, _CUT = 1, 2, 4

#: An edge relation or a distance check of deferred rectangle edges reads a
#: copy of them settled for that call alone (:func:`settled_copy`; False: the
#: edges settle and keep their flat set, and a relation's answer is a
#: reference into it -- the A/B switch).
_EDGES_APART = [True]
#: An audited read's flat region read as an argument, or under deferred
#: edges, is built for that reader and not kept while the read holds none
#: (:func:`unkept_read_region`; False: the read keeps it -- the A/B switch).
_UNKEPT_READ = [True]


def window_keeps(window, negate, lengths):
    """Which lengths a length filter keeps.

    Parameters
    ----------
    window : tuple
        ``(lo, hi, exact)`` in dbu (``_cppfilters.length_window``): None
        drops a bound; ``exact`` makes the upper bound inclusive.
    negate : bool
        The ``without_length`` form: keep what lies outside the window.
    lengths : numpy.ndarray
        int64 lengths in dbu, every one positive.

    Returns
    -------
    numpy.ndarray
        bool per length: ``lo <= length < hi`` (``<= hi`` when exact),
        inverted for ``negate`` -- the C++ filter's test
        (``bridge/edge_length.hpp``) on a live edge.
    """
    from davinci import _kernel
    lo, hi, exact = window
    return _kernel.port_p3_window_mask(lengths, lo, hi, exact, negate)


def deferred_length(edges, name, bounds, negate):
    """A length filter of deferred edges that keeps no side of any kept rectangle, or None.

    Parameters
    ----------
    edges : davinci._cpphier.HierCppEdges
        The deferred edges.
    name : str
        The command (``with_length`` / ``without_length``).
    bounds : tuple
        Its bounds, as the deck wrote them.
    negate : bool
        The ``without_length`` form.

    Returns
    -------
    davinci._cpphier.HierCppEdges or None
        The same filters with no stored class left -- the flat part's
        edges alone, still deferred -- when no side of any present kept
        rectangle falls on the kept side of the window; None (the route
        answers) otherwise, or when the driver or the switch is off.

    Notes
    -----
    WHY IT IS EXACT. A kept rectangle's merged edges are its own four
    sides in every image (its images touch nothing but identical twins,
    which merge into one), and a side's length is its width or height in
    its cell's frame under every placement the driver takes (unmagnified,
    multiples of 90 degrees). An axis-parallel side's length is a whole
    number of dbu, so the route's rounding leaves it as it is. When the
    window keeps neither the width nor the height of any such row, the kept
    rows add no edge, whichever axis classes are still in. The native
    reduction reads the audit's boxes directly without creating dimension
    columns or length masks.
    """
    from davinci import _cpphier
    from davinci._cppfilters import length_window

    source = edges._esrc
    if source is None or not source._hier_usable() or not _cpphier._LENGTHS[0]:
        return None
    window = length_window(edges, bounds)
    if window is None:
        return None
    if edges._eaxes:
        rows, rectangles = source._hier_rect_rows()
        if not rectangles:
            return None
        from davinci import _kernel
        if _kernel.port_p3_audited_lengths_any(source._haudit.impl, rows,
                                               window[0], window[1], window[2], negate):
            return None
    _cpphier._ANSWERED[name] += 1
    return _cpphier.HierCppEdges.over(source, edges._esteps + ((name, bounds),), frozenset())


def hier_meet(layer, name, other, negate, touching):
    """A polygon selection by meeting ``other``, per stored row, or None.

    Parameters
    ----------
    layer : CppLayer
        The receiver, a polygon layer.
    name : {"not_outside", "outside", "overlapping", "not_overlapping", "interacting", "not_interacting"}
        The command.
    other : Layer
        The argument.
    negate : bool
        The ``outside`` / ``not_interacting`` form: keep the rows that do
        not meet it.
    touching : bool
        False: meeting is sharing AREA (``not_outside`` / ``outside``);
        True: sharing a POINT (``interacting`` / ``not_interacting``).

    Returns
    -------
    davinci._cpphier.HierCppLayer or None
        The present kept rows whose every image meets ``other`` (or, with
        ``negate``, none does), stored; the rows it cannot decide so --
        images on both sides, or a met box of a row that is not a rectangle
        -- with their whole twin groups, projected flat beside the flat part,
        which takes the command the route's way. None (the route answers)
        when ``layer`` is not, or does not view, an audited read, the driver
        is off, ``other`` cannot be related, or most images would go flat.

    Notes
    -----
    EXACT. The relation tests each image's box against ``other``'s merged
    region: met when an edge crosses the box's open interior -- or, with
    ``touching``, meets the closed box, its border included; otherwise the
    whole box lies inside or outside. A rectangle image IS its box: inside
    or met shares area (a point), outside shares none -- for area, a touch
    along an edge or at a point is outside, as on the route
    (``_cpp_area_meet``). A row that is not a rectangle is decided only when
    its box lies wholly on one side. Twins (identical images, merged into
    one) go flat together, so no image is both stored and flat. Memory: the
    argument's edge grid (32 B an edge) and 1 B a row and a cell per thread
    while relating; the answer holds 8 B per kept row.
    """
    from davinci import _cpphier
    from davinci._cppops import _kind, _raw
    from davinci.cpproute import region_of

    view = _cpphier.hier_view(layer)
    if view is None or not (view._hier_usable() and _cpphier._PARTIAL[0] and _cpphier._MEETS[0]) \
            or _kind(other) != "polygon" or _raw(other) \
            or object.__getattribute__(other, "_layout") is not view._layout:
        return None
    try:
        theirs = region_of(other)
    except NotImplementedError:
        return None
    rows = view._hier_present()
    decided = _decide_rows(view, theirs, rows, name, touching, negate)
    if decided is None:
        return None
    stored, flat = decided
    part = view._hier_part_with(flat)
    if part is not None:
        part = getattr(part, name)(other)
    _cpphier._ANSWERED[name] += 1
    _cpphier._ANSWERED[f"{name} rows flat"] += int(flat.size)
    return view._hier_subset(stored, part)


def _decide_rows(view, theirs, rows, name, touching, negate=False):
    """How each present kept row's images meet a merged region.

    Parameters
    ----------
    view : davinci._cpphier.HierCppLayer
        The receiver's hierarchical view.
    theirs : davinci._kernel.Region
        The argument's merged region.
    rows : numpy.ndarray
        int64 present kept rows.
    name : str
        The command, for the refusal counts.
    touching : bool
        A shared point meets (``relate_images(touching=True)``).

    Returns
    -------
    tuple or None
        ``(stored, flat)`` row ids: rows meeting the selection and rows
        requiring projection, closed over twin groups. None (counted) when the
        region cannot be related or most images would go flat.
    """
    from davinci import _cpphier, _kernel
    from davinci.settings import settings

    if theirs.is_empty():
        return (rows if negate else rows[:0]), rows[:0]
    audit = view._haudit
    keep = audit.native.mask(rows)
    threads = int(settings.threads) if settings.threads is not None else 0
    try:
        bits = audit.impl.relate_images(*theirs.hull_and_hole_rings(), keep, threads=threads,
                                        touching=touching, wound=True)
    except ValueError:
        _cpphier._REFUSED[f"{name}: other not related"] += 1
        return None
    native = audit.native
    if type(native) is _kernel.P7Rows:
        stored, flat, refused = _kernel.selection_decide_meets(
            native, rows, bits, negate, _cpphier.MAX_FLAT_SHARE)
    else:  # any other decision handle answers through its decide, as the base called it
        stored, flat, refused = native.decide(
            rows, _kernel.p7_take(bits, rows), mode=1, negate=negate, share=_cpphier.MAX_FLAT_SHARE)
    if refused:
        _cpphier._REFUSED[f"{name}: most goes flat"] += 1
        return None
    return stored, flat


def settled_copy(edges):
    """A settled copy of deferred rectangle edges, for one call to read and drop, or None.

    Parameters
    ----------
    edges : Layer
        The receiver of an edge relation or a distance check.

    Returns
    -------
    davinci._cpphier.HierCppEdges or None
        A new layer over the same deferred chain, already the route's
        answer of it (its flat edge set built); None when ``edges`` is not
        deferred rectangle edges still unsettled, its polygon layer no
        longer answers here, or the switch is off -- the caller then reads
        ``edges`` itself, which settles and keeps its set.

    Notes
    -----
    WHY. Settled, deferred edges keep the route's flat set as long as the
    layer lives, and a relation's route answer is a reference that keeps it
    too. On caravel_180056c6 the GF180 contact table's
    ``main_contact_edges`` (54 M edges, 16 B each: 0.87 GB) settled in
    CO.6b's ``not_outside`` and ``contact_edges`` (55 M) in CO.6a's
    ``enclosed``, and both stayed to the end of the table for one more
    reader or none. A copy goes when its caller returns; the layer stays
    deferred, and its next reader settles another copy (the settle's own
    time again: the region, or the read's, and its edges). The copy is the
    same chain settled the same way, so every answer is the one the layer
    itself would give.
    """
    from davinci import _cpphier

    if not isinstance(edges, _cpphier.HierCppEdges) or not _EDGES_APART[0]:
        return None
    source = object.__getattribute__(edges, "_esrc")
    if source is None or not source._hier_usable():
        return None
    copy = _cpphier.HierCppEdges.over(source, edges._esteps, edges._eaxes)
    copy._hier_settle()
    _cpphier._ANSWERED["edges settled apart"] += 1
    return copy


def owned_edges(like, picked):
    """A relation's kept edges as a layer that owns them alone.

    Parameters
    ----------
    like : Layer
        The receiver: layer, datatype, layout.
    picked : davinci._kernel.Edges
        The kept edges, a new set (the relation's answer over a settled
        copy, :func:`settled_copy`).

    Returns
    -------
    CppLayer
        A hollow edge layer over ``picked``, marked merged (a subset of
        merged edges is merged edges). Not a reference: a reference would
        name the copy's rows and keep the copy. 16 B per kept edge.
    """
    from davinci.cpproute import CppLayer
    from davinci.layer import mark_edges_merged

    return mark_edges_merged(CppLayer.born("edge", like, picked))


def unkept_read_region(layer):
    """An audited read's flat region, built for its readers and not stored in the read, or None.

    Parameters
    ----------
    layer : Layer
        A polygon layer read as an argument (:func:`davinci.cpproute.region_of`).

    Returns
    -------
    davinci._kernel.Region or None
        For the route's own layer over a deep read the hierarchical driver
        has audited, when that layer holds no region yet: the merged region
        the route would build and keep -- the one lent to an earlier reader
        while it is lent (``davinci._cppheld.lent_region``), else built now
        and lent for the next -- NOT stored in the read. None for anything
        else, or with the switch off (the caller reads the layer's own
        region, building and keeping it).

    Notes
    -----
    WHY. Such a read answers its own commands from its stored rows, so its
    flat region is read only as another command's argument or under its
    deferred edges -- and once kept, it stays as long as the deck keeps the
    read. On caravel_180056c6 the GF180 contact table's CO.2b
    (``....interacting(contact, 16)``) built contact's 13.76 M squares
    (1.55 GB) and kept them to the end of the table. Not stored, it is lent
    under the held regions' budget (``davinci._cppheld``), released past it
    or at a table's end; each reader after a release pays the build again
    (about 4 s there). A region the read has built for a command of its own
    (one the route answers on it) is shared, not built again. EXACT: a lent
    region is the same object built from the same stored rows.
    """
    from davinci import _cpphier
    from davinci._cppcmds import _bridged_region, _holds_no_rows
    from davinci._cppheld import lend_region, lent_region
    from davinci.cpproute import CppLayer, _key, _sync_threads

    if not _UNKEPT_READ[0] or type(layer) is not CppLayer:
        return None
    get = object.__getattribute__
    source = get(layer, "_source")
    if source is None or not get(layer, "_valid") or get(layer, "_mhandle") is not None \
            or _cpphier._HANDLE_SLOT.__get__(layer, CppLayer) is not None:
        return None
    entry = _cpphier._AUDITS.get(id(source))
    if entry is None or entry[0]() is not source or entry[1] is None \
            or _holds_no_rows(source):
        return None
    _sync_threads()
    region = lent_region(layer)
    if region is not None:
        _cpphier._ANSWERED["read region lent again"] += 1
        return region
    _cpphier._ANSWERED["read region unkept"] += 1
    region = _bridged_region(source, _key(layer))
    lend_region(layer, region)
    return region
