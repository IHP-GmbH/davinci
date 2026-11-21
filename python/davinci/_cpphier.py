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
"""The hierarchical driver on the C++ route: cut layers kept at stored size.

WHAT IT IS FOR. A via or contact layer is a few thousand stored squares
placed millions of times: on an IHP test chip via2 holds 18,927 stored
rows that the C++ route flattens to 5,357,445 squares before it asks which
of them are squares, or wider than a bound. When every stored row is, in
every placement, one whole merged polygon -- the MERGE AUDIT
(``src/kernel/hier/merge_audit.hpp``) proves it -- the merged layer is
the stored layer, and a per-polygon question is answered once per stored
row in its own cell. The answer is again such a layer: a subset of the
stored rows, never a flat copy.

WHAT IS ANSWERED HERE, on a :class:`HierCppLayer`: ``squares`` /
``non_squares``; ``with_`` / ``without_`` ``bbox_min``, ``bbox_max``
(the same under every quarter turn and mirror), ``bbox_width`` and
``bbox_height`` (a quarter turn trades the axes: each row is measured in
the axis classes its cell occurs in, and a row whose classes disagree
sends the command to the flat route), ``area``; ``a - b`` and ``a & b``
where ``b`` is empty or overlaps no row of ``a`` (the boxes first, then
the geometry core's boolean over the few rows the boxes reach), and -- where
it overlaps some -- PARTIALLY: the rows whose images all lie on one side of
``b`` stay stored, the rest go flat (``src/kernel/hier/image_relation.hpp``);
a shrink (``sized`` by negative offsets), which drops the kept rectangles it
empties without placing them;
``join`` of two subsets of one layer; ``join`` with any other polygon layer
(below); ``size`` / ``is_empty`` from the rows. ``enclosed`` against a
large derived layer and ``separation`` run the flat route's check TILE BY
TILE over the rows' images. Everything else reads the layer's flat merged
region, built on first use from the subset's rows alone -- the C++ route as
it is, on fewer rows.

A JOIN WITH OTHER LAYERS (``activ.join(gatpoly).join(cont)``, read merged
by every command): a stored row whose images all lie inside the other
layer is absorbed by the union and drops out; one whose images all lie
apart from it -- not even touching -- is a merged polygon of its own and
stays stored; the rest go flat into the PART, the other layer's merged
region united with them. The answer keeps its operands, so its ROWS -- what
``output`` writes and ``size`` counts, the route's unmerged concatenation --
are the route's own, built only if something reads them.

THE ROWS THAT GO FLAT. A crossing -- two rows whose images touch and are
not one rectangle -- sends both rows flat in every placement, with every
row twin-connected to them (``row_dirty``): they are projected and merged
once, and every command runs on them the flat route's way, beside the
stored rows' answer (``_hpart``). A seal ring's corners abutting its bars
are the usual case: one cell, placed once.

THE DISTANCE CHECKS. ``space`` and ``enclosed`` run on the hierarchical
context pass (``src/kernel/hier/two_layer.hpp``): per cell its own
shapes are checked once against what every placement shares (its own and
its subtree's shapes within reach), and once more per distinct context
for the shapes something foreign reaches; the markers are placed per
occurrence. The subject is the kept rows plus the flat part's merged
polygons, the latter as rows of the top cell -- each a whole merged
polygon, so the pass meets no merge to do. ``space`` keeps each pair once
(found from both of its shapes); ``enclosed`` reads the other layer's
stored rows as they are. For ``space`` a flat part holding a large or
hollow polygon whose box reaches more than :data:`TOUCH_BUDGET` row images
(a seal ring's frame: its window would be the whole chip) keeps the flat
route; ``enclosed`` leaves the flat part out of the pass and answers it on
the flat route beside it (an enclosed pair is one subject polygon's).

EXACT BY CONSTRUCTION. A clean row's image touches only identical copies of
itself, so each flat merged polygon is either the image of identical clean
rows or a merge of flat rows' images alone; a selection by a measure the
placement does not change keeps exactly the images the flat selection
keeps, and the flat part answers itself.
"""
from __future__ import annotations

import weakref

import numpy as np

from davinci._cppboxes import _box_rings, _cover_boxes, _ring_boxes
from davinci import _cpphier_route as _route, _flatlog
from davinci._cpphier_route import (F_SMALL, MIN_REUSE, MAX_FLAT_SHARE,
                                    _ANSWERED, _REFUSED, _ROUTE_MODE, _ROUTE_TREES, _refuse)
from davinci._cppheld import index_used
from davinci._cpphier_parts import PendingPart, _projected_region, _projected_rings, _view_region
from davinci.cpproute import CppLayer, JoinedRows

__all__ = ["F_SMALL", "MIN_REUSE", "HierCppEdges", "HierCppLayer", "hier_boolean",
           "hier_distance", "hier_filter", "hier_join", "route_counts",
           "set_distance_enabled", "set_enabled", "set_partial_enabled"]

#: The most row images a disjointness test gathers before it gives up.
TOUCH_BUDGET = 100_000

#: The most polygons, and vertices, the other operand of a boolean may hold for the disjointness test to run at all.
OTHER_BUDGET = 4_096
OTHER_VERTICES = 20_000

#: A flat-part polygon with more vertices, or a box more times its own
#: area, is LOOSE: the distance checks' context pass takes it as a row of
#: the top cell only when its box, grown by the reach, meets at most
#: :data:`TOUCH_BUDGET` row images (a frame's window is the chip).
PART_VERTICES = 64
PART_HOLLOW = 4

#: The most work one polygon's vertex-ended keyhole ring may take, in contour
#: vertex visits (its holes x its vertices), for the context pass to read it
#: (``Region.vertex_keyhole_rings``); past it the check takes the flat route.
#: Joining hole by hole grows as holes x vertices where the sweep that
#: ``rings()`` uses grows as vertices x log: measured on plates of 32-gon
#: holes whose cuts land off the grid, 400 holes cost 1.4 times the sweep,
#: 1,600 holes (8.2e7 visits) 4.7 times, 6,400 holes 16 times. At 2**26 the
#: export stays within about four times the sweep; a 4,123-hole lens of a
#: photonics layout (2.1e9) would cost 17 times.
KEYHOLE_WORK = 1 << 26


def _set_route_mode(value):
    """Validate and store the selector mode.

    Parameters
    ----------
    value : str
        Selector text, including an optional fuzz seed.
    """
    global _ROUTE_MODE
    _ROUTE_MODE = _route._set_route_mode(value)
    return _ROUTE_MODE


#: id(read) -> (a weak reference to the read, its audit or None when
#: refused). Weak, so an audit goes with its read: the entry is dropped when
#: the read is collected.
_AUDITS = {}

#: Partial booleans in a row that would send most of a read's images flat,
#: after which that read's overlapping booleans take the flat route without
#: being related first (a local-density scan clipping a fill layer window
#: by window would otherwise relate every image per window).
PARTIAL_GIVE_UP = 3

#: Row images a tile of the tiled two-layer checks gathers at most (a tile
#: past it is halved): about 0.35 GB of check memory a million. The answer's
#: PAIRS are not bounded by a tile -- every tile's pairs are kept (64 B a
#: pair, plus the check's own transient per pair) -- so a pair-dense check
#: costs what the flat route's does: 1 M images in 2 tiles beside 1,000 bars
#: (999,000 pairs) rose 597 MB tiled and 585 MB on the flat route. The
#: saving is the merged flat region the flat route builds, not the pairs.
TILE_IMAGES = 1_000_000

_ENABLED = [True]
_DISTANCE = [True]
_PARTIAL = [True]
#: Each tile of a tiled check is handed only the other layer's polygons
#: within its halo (False: the whole other layer -- the A/B switch).
_TILE_PARTNERS = [True]
#: A tile gathers only the images in the grid cells its partners reach
#: (:func:`_reached_cells`; False: every image of the tile -- the A/B switch).
_TILE_CELLS = [True]
#: ``sized`` drops the kept rows a shrink empties without projecting them
#: (:meth:`HierCppLayer.sized`; False: the route's answer -- the A/B switch).
_SIZED = [True]
#: A length filter of deferred edges that keeps no side of a kept rectangle
#: reads the flat part alone (``davinci._cppmeets.deferred_length``; False:
#: the route's answer -- the A/B switch).
_LENGTHS = [True]
#: ``not_outside`` / ``outside`` / ``interacting`` / ``not_interacting`` of
#: an audited layer decided per stored row (``davinci._cppmeets.hier_meet``;
#: False: the route's answer -- the A/B switch).
_MEETS = [True]
#: Deferred edges of a subset that has not built its flat region read a
#: region made for them alone (:meth:`HierCppEdges._hier_settle`; False: the
#: subset's own, kept -- the A/B switch).
_TRANSIENT_REGION = [True]
#: The context pass keys an array once for every occurrence of its parent
#: that nothing outside reaches (the instance pass; False: every occurrence
#: keyed -- the A/B switch).
_SHARE_LATTICES = [True]
#: The side of those cells, in halos: a cell is a query box of its own, so
#: a smaller cell gathers fewer images far from any partner but walks the
#: placement tree once more per cell.
CELL_HALOS = 8
#: At most this many cells along either side of a tile's grid: a tile far
#: wider than its halo gets wider cells, so the grid stays a few MB.
CELL_GRID_SIDE = 1024

#: The C++ route's own handle slot, which :class:`HierCppLayer` fills on
#: first use.
_HANDLE_SLOT = CppLayer.__dict__["_handle"]

#: The answer bits of ``relate_images``: an image inside, outside, cut (or,
#: in the join's closed test, touching the other layer's boundary).
_INSIDE, _OUTSIDE = 1, 2


def set_distance_enabled(flag):
    """Switch the hierarchical distance checks on or off (A/B runs and tests).

    Parameters
    ----------
    flag : bool
        False: ``space`` and ``enclosed`` read the flat merged region, as
        before the context pass; every other answer here is unchanged.

    Returns
    -------
    bool
        The previous setting.
    """
    was = _DISTANCE[0]
    _DISTANCE[0] = bool(flag)
    return was


def set_partial_enabled(flag):
    """Switch the partial booleans, the tiled checks and the stored count on or off.

    Parameters
    ----------
    flag : bool
        False: a boolean whose other operand overlaps kept rows, a two-layer
        check the context pass does not take, and ``size`` read the flat
        merged region, as before (A/B runs and tests).

    Returns
    -------
    bool
        The previous setting.
    """
    was = _PARTIAL[0]
    _PARTIAL[0] = bool(flag)
    return was


def set_enabled(flag):
    """Switch the hierarchical answers on or off (A/B runs and tests).

    Parameters
    ----------
    flag : bool
        False: every command takes the flat route.

    Returns
    -------
    bool
        The previous setting.
    """
    was = _ENABLED[0]
    _ENABLED[0] = bool(flag)
    return was


def route_counts():
    """Report command and refusal counts, plus opt-in selections.

    Returns
    -------
    dict
        Counts grouped by command, refusal reason and selected route.
    """
    return _route.route_counts(globals())


def _audit_of(read):
    """The merge audit of a deep read, or None when the router declines it.

    Parameters
    ----------
    read : Layer
        A product polygon layer.

    Returns
    -------
    davinci._kernel.HierMergeAudit or None
        A deep, orthogonal, reused, isolated read's audit, cached weakly
        for the lifetime of that read.
    """
    audit = audit_entry(read, keep_abutting=False)
    return None if audit is None or audit.abutting else audit


class _AbuttingVerdict:
    """What is kept of an abutting read's audit that no boolean received: the verdict alone.

    Notes
    -----
    WHY. Asking whether a read is a view (a join's operand, a filter) builds
    its audit; for an abutting read the answer is no, and the audit -- its
    placements' index, row boxes and twin groups -- was kept for the read's
    life in case a cover boolean later took the read as its receiver. On a
    6 x 5.5 mm IHP block psd's (6.8 M images) stayed held through every
    general derivation, which read it never. A receiver builds it again
    (:func:`audit_entry`). Memory: this object.
    """

    __slots__ = ()
    abutting = True
    impl = None


_ABUTTING = _AbuttingVerdict()


def audit_entry(read, keep_abutting=True):
    """The cached audit of a deep read, isolated or abutting, or None.

    Parameters
    ----------
    read : Layer
        A product polygon layer.
    keep_abutting : bool, optional
        True (a cover boolean's receiver): an abutting read's whole audit,
        built again when only its verdict was kept. False: for an abutting
        read only the verdict is kept and answered (:data:`_ABUTTING`).

    Returns
    -------
    _Audit or _AbuttingVerdict or None
        As :func:`_audit_of`, and also for a read whose rows ABUT -- too
        many go flat for the stored rows to be whole merged polygons
        (``abutting`` True): the cover route's booleans
        (``davinci._cpphier_cover``) relate its rows all the same.
    """
    key = id(read)
    entry = _AUDITS.get(key)
    if entry is not None and entry[0]() is read and not (keep_abutting and entry[1] is _ABUTTING):
        return entry[1]
    audit = _new_audit(read)
    if audit is not None and audit.abutting and not keep_abutting:
        audit = _ABUTTING

    def forget(ref, key=key):
        """Drop the entry of a read that is gone.

        Parameters
        ----------
        ref : weakref.ref
            The dead reference; the entry goes only when it is still this
            one's (the id may name a newer read by now).
        key : int
            The read's id.
        """
        if _AUDITS.get(key, (None,))[0] is ref:
            del _AUDITS[key]

    _AUDITS[key] = (weakref.ref(read, forget), audit)
    return audit


def _deep_polygon_read(read):
    """Whether a product layer is a live deep polygon read the audit can take.

    Parameters
    ----------
    read : Layer
        A product layer.

    Returns
    -------
    bool
        True for polygons with a per-row cell column, a layout, not raw,
        carrying no property or net column, and READ FROM THE LAYOUT (the
        store's original record). A generated layer is never taken: its
        rows lie in the top cell's frame whatever its variant column says
        -- ``Layer.from_rings`` writes zeros there -- so the audit would
        read flat rows as a cell's and place them every time that cell is
        placed (a density scan's 45 sloped activ rings, read as rows of a
        cell placed 21,504 times, kept the audit searching for minutes).
    """
    from davinci._cppops import _raw

    get = object.__getattribute__
    if get(read, "_lay_type") != "polygon" or _raw(read) \
            or get(read, "_layout") is None or not get(read, "_valid"):
        return False
    try:
        if get(read, "_polygon_array") is None:
            return False
        lay_id = get(read, "_lay_id")
    except AttributeError:
        return False
    return lay_id is not None and bool(get(read, "_layout").store.is_read(lay_id))


def _select_read_route(read, stored, flat):
    """Select a route for ``read`` and its stored and flat row counts.

    Returns
    -------
    bool
        Whether the native selector takes hierarchy.
    """
    return _route._select_read_route(read, stored, flat, _ROUTE_MODE, _ROUTE_TREES)


def _new_audit(read):
    """Route a read and audit it.

    Returns
    -------
    davinci._kernel.HierMergeAudit or None
        As :func:`_audit_of`; each refusal is counted by reason.
    """
    from davinci import _kernel, _cpphier_tables
    from davinci.settings import settings

    if not _deep_polygon_read(read):
        _refuse(read, 'not a deep polygon read', remember=True)
        return None
    core = read._layout
    try:
        codes = _cpphier_tables.variant_codes(core)
        hier = _cpphier_tables.placement_columns(core, codes)
    except (AttributeError, TypeError, ValueError):
        # a layout without placement columns (a stand-in registry)
        hier = None
    if hier is None or len(hier["tops"]) != 1:
        _refuse(read, 'placements not taken', remember=True)
        return None
    rows = _cpphier_tables.driver_rows(read, "deep", codes, int(hier["tops"][0]))
    if rows is None:
        _refuse(read, 'rows not taken', remember=True)
        return None
    stored, flat = _route._row_counts(core, rows)
    if _route._take_flat(read, stored, flat, globals()):
        _REFUSED["reuse too small"] += 1
        return None
    threads = int(settings.threads) if settings.threads is not None else 0
    try:
        _cpphier_tables.level_check(core)
        audit = _kernel.HierMergeAudit(hier, rows, threads=threads,
                                       placements=_cpphier_tables.placement_table(core, hier))
    except Exception:  # every refusal of the index keeps the flat route
        _refuse(read, 'index refused', remember=True)
        return None
    if audit.refused:
        _refuse(read, 'audit refused', remember=True)
        return None
    abutting = audit.stats()["dirty_flat_rows"] > MAX_FLAT_SHARE * flat
    if abutting:
        # KEPT FOR THE COVER ROUTE, refused here: its rows abut, so they are
        # not each a merged polygon, but a boolean does not need them to be
        _refuse(read, 'too much goes flat', remember=True)
        _flatlog.note(read, "abutting: over MAX_FLAT_SHARE", remember=True)
    # the audit's own cell column (it holds the rows it views): no copy
    return _Audit(audit, rows["cell"], abutting)


class _Audit:
    """An isolated read's audit and the per-row columns its answers read.

    Parameters
    ----------
    impl : davinci._kernel.HierMergeAudit
        The audit.
    cells : numpy.ndarray
        int64, the cell of every stored row.

    Notes
    -----
    NO COPY OF THE C++ COLUMNS: the boxes, areas, kinds, flat marks and
    twin groups are read-only views of the audit's own vectors, and the
    cells the column the audit already holds. Held here beyond those: 8 B a
    clean row, 8 B a stored row for the native decision handle's cell copy,
    1 B a cell of axis classes, 8 B a cell of multiplicity.

    THE PLACEMENT INDEX IS NOT HELD: :attr:`impl` marks it used
    (:func:`index_used`), which releases other audits' indexes past a byte
    budget (``davinci._cppheld``); a released one is rebuilt on demand.
    """

    __slots__ = ("_impl", "boxes", "cells", "kinds", "area2", "axes", "dirty",
                 "clean", "groups", "mult", "flat_partials", "abutting", "native",
                 "part_region", "__weakref__")

    def __init__(self, impl, cells, abutting=False):
        """Keep the audit and views of its per-row columns.

        Parameters
        ----------
        impl : davinci._kernel.HierMergeAudit
            The audit.
        cells : numpy.ndarray
            int64, the cell of every stored row.
        abutting : bool, optional
            True when too many rows go flat for the read to be kept stored
            (:data:`MAX_FLAT_SHARE`): only the cover route reads it then.
        """
        self.abutting = bool(abutting)
        self._impl = impl
        self.boxes = impl.row_boxes()
        self.cells = cells
        self.kinds = impl.row_kinds()
        self.area2 = impl.row_area2()
        self.axes = impl.axis_classes()
        self.dirty = impl.row_dirty()
        from davinci import _kernel

        self.native = _kernel.P7Rows(impl, cells)
        self.clean = self.native.clean()
        self.groups = impl.twin_groups()
        self.mult = impl.multiplicity()
        # partial booleans in a row that came back mostly flat
        self.flat_partials = 0
        # the merged region of the rows that go flat, kept for every view of
        # the read once one has built it (davinci._cpphier_parts, ONE MERGE
        # PER READ); released past that module's share of the memory box
        self.part_region = None
        index_used(self)

    @property
    def impl(self):
        """The C++ audit, for a query that walks its placement index.

        Returns
        -------
        davinci._kernel.HierMergeAudit
            The audit; its index is marked used last (:func:`index_used`),
            and built again by the query when it was released.
        """
        index_used(self)
        return self._impl

    def images(self):
        """The clean rows' placed images, counted.

        Returns
        -------
        int
            Sum over the clean rows of their cells' occurrences. O(rows).
        """
        return self.native.images(self.clean)


def hier_view(layer):
    """The hierarchical form of a route layer, or None.

    Parameters
    ----------
    layer : CppLayer
        A route layer.

    Returns
    -------
    HierCppLayer or None
        ``layer`` itself when it already is one; a view over every row
        when it is an adopted deep read the router takes; None otherwise.
    """
    if not _ENABLED[0]:
        _flatlog.note(layer, "route switched off")
        return None
    if isinstance(layer, HierCppLayer):
        return layer if layer._hbase is not None else None
    if type(layer) is not CppLayer:
        return None
    get = object.__getattribute__
    source = get(layer, "_source")
    if source is None or not get(layer, "_valid"):
        _flatlog.note(layer, "derived / flat result")
        return None
    audit = _audit_of(source)
    if audit is None:
        return None
    part = None
    if audit.clean.shape[0] < audit.dirty.shape[0]:
        # THE ROWS THAT GO FLAT, projected and merged once -- the flat route's
        # own layer, on which every command runs as it always did -- when a
        # command first reads them: a boolean with an empty partner, or a
        # select answered in the cells, never does
        part = PendingPart(layer, source, audit.native.clean(dirty=True), audit)
    return HierCppLayer.over(layer, source, None, audit, whole=layer, part=part)


def hier_distance(layer, name, other, args, kwargs):
    """``space`` / ``enclosed`` / ``separation`` of a plain route layer, hierarchically, or None.

    Parameters
    ----------
    layer : CppLayer
        The receiver, as the C++ route holds it.
    name : str
        The distance check.
    other : Layer or None
        The second layer of a two-layer check.
    args, kwargs : tuple, dict
        The value and the options.

    Returns
    -------
    Layer or None
        The answer when ``layer`` is an adopted deep read the router takes
        and the check is one :meth:`HierCppLayer._hier_pairs` answers --
        or, for ``enclosed`` it refuses and for ``separation``, one
        :meth:`HierCppLayer._hier_tiled` answers; None otherwise -- a
        :class:`HierCppLayer` answers in its own method, and anything else
        takes the route's path.
    """
    if name not in ("space", "enclosed", "separation") or not (_ENABLED[0] and _DISTANCE[0]) \
            or isinstance(layer, HierCppLayer):
        return None
    if name == "separation" and not _PARTIAL[0]:
        return None
    view = hier_view(layer)
    if view is None:
        return None
    got = None if name == "separation" else view._hier_pairs(name, other, args, kwargs)
    if got is None and name != "space" and _PARTIAL[0]:
        got = view._hier_tiled(name, other, args, kwargs)
    return got


#: id(flat part) -> (a weak reference to it, the read, the int64 read rows
#: whose occurrences, merged, ARE that part): a join streams those rows as
#: the read stored them (:func:`_exact_stream`) instead of the part's ring
#: export. The entry goes with the part.
_PROJECTED_PARTS = {}


def _note_projection(part, base, rows):
    """Remember that a flat part is the merged projection of ``rows`` of ``base``.

    Parameters
    ----------
    part : CppLayer
        The flat part, born over that merged projection.
    base : Layer
        The product read.
    rows : numpy.ndarray
        int64 positions into it.

    Returns
    -------
    CppLayer
        ``part`` itself.
    """
    key = id(part)

    def forget(ref, key=key):
        """Drop the entry of a part that is gone (only while it is still this one's).

        Parameters
        ----------
        ref : weakref.ref
            The dead reference.
        key : int
            The part's id.
        """
        if _PROJECTED_PARTS.get(key, (None,))[0] is ref:
            del _PROJECTED_PARTS[key]

    _PROJECTED_PARTS[key] = (weakref.ref(part, forget), base, rows)
    return part


def _projection_of(part):
    """The read rows a flat part is the merged projection of, or None.

    Parameters
    ----------
    part : Layer or None
        A flat part.

    Returns
    -------
    tuple or None
        ``(base, rows)`` as :func:`_note_projection` recorded them; None
        for any other layer, and for a part forgotten since.
    """
    entry = _PROJECTED_PARTS.get(id(part))
    if entry is None or entry[0]() is not part or not _still_valid(part):
        return None
    return entry[1], entry[2]


def _exact_stream(layer):
    """A polygon layer's rows as a ring stream that holds its geometry exactly.

    Parameters
    ----------
    layer : Layer
        A polygon layer of a join.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y, sizes)``. The read's own rows, placed, for a flat part
        that is the projection of read rows (:func:`_projection_of`) and
        for a :class:`HierCppLayer` whose part is one (or none): its kept
        rows and the part's rows. Anything else: the route's stream.

    Notes
    -----
    WHY NOT THE MERGED REGION'S RINGS: a ring stream carries a hole as a
    keyhole, and the export cuts from the hole's leftmost vertex to the
    hull, where a sloped hull edge is met between grid points -- the
    landing is rounded, so the stream's polygon bends up to half a dbu off
    that edge. Merged again (a join's part is merged when read), the bend
    stays: a sloped partner edge then ended a dbu off KLayout's and the
    flat route's, whose join carries the read's own rows (an ``enclosed``
    0.2 um against a metal plate with sloped holes: x 250 vs 251). The
    read's rows are the file's polygons, keyholes where the file put them.
    """
    from davinci import _kernel

    source = _projection_of(layer)
    if source is None and isinstance(layer, HierCppLayer) and layer._hjoin is None \
            and layer._hbase is not None:
        part = None if layer._hpart is None else _projection_of(layer._hpart)
        if layer._hpart is None or (part is not None and part[0] is layer._hbase):
            rows = layer._hier_rows()
            if part is not None:
                rows = _kernel.p7_concat((rows, part[1]))
            source = layer._hbase, rows
    if source is None:
        return CppLayer.adopt(layer)._cpp_stream()
    sizes, x, y = _projected_rings(*source)
    return x, y, np.asarray(sizes, dtype=np.int64)


def hier_boolean(layer, other, op, lift=None):
    """``layer - other`` or ``layer & other`` without geometry, or None.

    Parameters
    ----------
    layer : CppLayer
        The receiver.
    other : Layer
        The second operand.
    op : str
        The route's boolean word.
    lift : callable, optional
        The pair answered in its cells (``davinci._cppcmds._deep_lifted``),
        called with no argument; it answers a Layer or None. Asked AFTER the
        receiver's stored-row answers and BEFORE the cover route.

    Returns
    -------
    Layer or None
        For ``"not"`` the receiver's rows, for ``"and"`` none of them,
        when ``other`` is empty or overlaps no row of the receiver; when it
        overlaps some, the PARTIAL answer (:meth:`HierCppLayer._hier_partial`):
        rows whose images all lie on one side stay stored, the rest are
        computed flat. Otherwise ``lift``'s answer, then -- for a receiver
        with no view -- the cover route's. None when none applies (the flat
        route answers). Why in this order: ``davinci._cppcmds._answered_in_cells``.
    """
    if op not in ("not", "and"):
        return None
    if _ENABLED[0] and type(layer) is CppLayer and _still_valid(layer) \
            and object.__getattribute__(layer, "_source") is not None:
        # A BOOLEAN'S RECEIVER keeps its whole audit, abutting or not: the
        # cover route below reads it (asked first as a view, an abutting
        # read would keep its verdict alone and be audited twice)
        audit_entry(object.__getattribute__(layer, "_source"))
    view = hier_view(layer)
    if view is not None:
        answer = _stored_boolean(layer, view, other, op)
        return answer if answer is not None or lift is None else lift()
    if lift is not None:
        answer = lift()
        if answer is not None:
            return answer
    # AN ABUTTING READ, or a boolean's answer on one: its rows are a
    # cover of the layer, which a boolean reads as well as a merge
    from davinci._cpphier_cover import cover_boolean

    return cover_boolean(layer, other, op)


def _stored_boolean(layer, view, other, op):
    """``layer - other`` or ``layer & other`` over the receiver's view, or None.

    Parameters
    ----------
    layer : CppLayer
        The receiver.
    view : HierCppLayer
        Its hierarchical view (:func:`hier_view`).
    other : Layer
        The second operand.
    op : {"not", "and"}
        The boolean.

    Returns
    -------
    HierCppLayer or None
        :func:`hier_boolean`'s stored-row answers: the receiver's rows kept
        or dropped whole where ``other`` is empty or overlaps none of them,
        else the partial answer. None when ``other`` cannot be related here
        or the partial answer refuses.
    """
    from davinci._cppops import _kind, _raw

    if _kind(other) != "polygon" or _raw(other) \
            or object.__getattribute__(other, "_layout") is not layer._layout:
        return None
    from davinci._cpphier_cover import placed_partner_answer
    from davinci.cpproute import region_of

    # A PARTNER NOT MERGED YET (deep reads, a cover answer) is related as
    # its placed images, as an abutting read's is: never merged whole for
    # this, and the answer keeps the view's rows
    answer = placed_partner_answer(layer, view, other, op)
    if answer is not None:
        return answer
    try:
        # READ ONCE for both questions below: an audited read's region is
        # built for each reader and not kept (``unkept_read_region``), so
        # each asking would merge the whole of it again
        theirs = region_of(other)
    except NotImplementedError:
        _refuse(view, 'boolean operands overlap')
        return None
    disjoint = view._hier_disjoint(theirs)
    if disjoint is None:
        answer = view._hier_partial(other, op, theirs) if _PARTIAL[0] else None
        if answer is None:
            _refuse(view, 'boolean operands overlap')
        return answer
    if op == "not":
        _ANSWERED["__sub__"] += 1
        if disjoint == "empty":
            # NOTHING CHANGES: the same rows and flat part (still unbuilt when
            # nothing read it), and over every row the read's own flat
            # region -- a check on the answer and one on the read share one merge
            return HierCppLayer.over(view, view._hbase, view._hrows, view._haudit,
                                     whole=view._hwhole, part=object.__getattribute__(view, "_hpart_held"))
        # THE FLAT PART takes the boolean the flat route's way
        part = None if view._hpart is None else view._hpart - other
        return view._hier_subset(view._hier_rows(), part)
    _ANSWERED["__and__"] += 1
    part = None if view._hpart is None else view._hpart & other
    from davinci import _kernel

    return view._hier_subset(_kernel.p7_constant(0, 0), part)


def hier_join(layer, other):
    """``layer.join(other)`` with an audited read's rows kept stored, or None.

    Parameters
    ----------
    layer : CppLayer
        The receiver, a plain route layer (a :class:`HierCppLayer` joins in
        its own method).
    other : Layer
        The second operand, a polygon layer.

    Returns
    -------
    HierCppLayer or None
        The view of the operand that is an audited read the router takes
        (or already a :class:`HierCppLayer`) absorbs the other operand
        (:meth:`HierCppLayer._hier_absorb`); when both are, the one placing
        more images stays stored. A merged union does not depend on the
        order, and the answer's rows keep it. None when neither is, or the
        absorbing refuses: the route joins the rows.
    """
    if not (_ENABLED[0] and _PARTIAL[0]) or isinstance(layer, HierCppLayer):
        return None
    operands = (layer, other)
    other = CppLayer.adopt(other)
    mine, theirs = _audit_for_view(layer), _audit_for_view(other)
    if mine is None and theirs is None:
        return None
    # the operand placing more images stays stored first; when its view
    # refuses, the other audited operand is tried
    order = [(layer, other, mine), (other, layer, theirs)]
    if theirs is not None and (mine is None or theirs.images() > mine.images()):
        order.reverse()
    for stored, flat, audit in order:  # loop-ok: two operands
        if audit is None:
            continue
        view = hier_view(stored)
        if view is not None:
            return view._hier_absorb(flat, operands)
    return None


#: id(route join answer) -> (a weak reference to it, weak references to the
#: LEAVES of its join chain): a later join relates stored rows to each leaf's
#: merged region instead of the union's (:func:`_join_pieces`). The entry
#: goes with the answer. Weak, and leaves only: holding each answer's two
#: operands kept every intermediate answer of a chain alive (a chain of K
#: joins held K^2 / 2 layers' rows instead of K).
_JOIN_OPERANDS = {}


def note_join(answer, first, second):
    """Remember the leaves of a join the route answered.

    Parameters
    ----------
    answer : CppLayer
        The route's join answer.
    first, second : Layer
        Its operands; when one is itself a route join, its own leaves are
        taken instead.
    """
    if not (_ENABLED[0] and _PARTIAL[0]):
        return
    try:
        leaves = tuple(weakref.ref(leaf) for leaf in _join_pieces(first) + _join_pieces(second))  # loop-ok: leaves
    except TypeError:
        return  # a leaf that cannot be referenced weakly: relate the union
    key = id(answer)

    def forget(ref, key=key):
        """Drop the entry of an answer that is gone.

        Parameters
        ----------
        ref : weakref.ref
            The dead reference; the entry goes only when it is still this
            one's.
        key : int
            The answer's id.
        """
        if _JOIN_OPERANDS.get(key, (None,))[0] is ref:
            del _JOIN_OPERANDS[key]

    _JOIN_OPERANDS[key] = (weakref.ref(answer, forget), leaves)


def _join_pieces(layer):
    """The leaves a chain of route joins was made of, or the layer itself.

    Parameters
    ----------
    layer : Layer
        A polygon layer.

    Returns
    -------
    list of Layer
        The leaves of the join chain (``activ.join(gatpoly)`` -> activ,
        gatpoly), in order; ``[layer]`` for anything else -- and for a
        chain one of whose leaves is gone or forgotten, which is then
        related as the union it made (exact, only dearer).
    """
    entry = _JOIN_OPERANDS.get(id(layer))
    if entry is None or entry[0]() is not layer:
        return [layer]
    leaves = [ref() for ref in entry[1]]  # loop-ok: leaves
    if any(leaf is None or not _still_valid(leaf) for leaf in leaves):  # loop-ok: leaves
        return [layer]
    return leaves


def _still_valid(layer):
    """Whether a layer has not been forgotten, read without materialising it.

    Parameters
    ----------
    layer : Layer
        Any layer.

    Returns
    -------
    bool
        Its ``_valid`` slot (True when unset).
    """
    try:
        return bool(object.__getattribute__(layer, "_valid"))
    except AttributeError:
        return True


#: id(layer) -> [join answers alive that need it, whether it was a kept view
#: before, a weak reference to it, whether a ``forget`` arrived while held]:
#: the operands a join answer's rows are read from on demand
#: (:meth:`HierCppLayer._hier_join_rows`) and its part is merged from.
_JOIN_HOLDS = {}


def _hold_operands(answer, operands):
    """Keep a join answer's operands usable while the answer lives.

    Parameters
    ----------
    answer : HierCppLayer
        The join's answer.
    operands : iterable of Layer
        What its rows and its part read later.

    Returns
    -------
    tuple of weakref.finalize
        One release per operand held: each runs when the answer is
        collected, and :meth:`HierCppLayer._invalidate` runs them when the
        answer is forgotten first (a release runs once either way).

    Notes
    -----
    Each operand is marked a kept view (``_kept_as_view``), so ``forget``
    leaves it whole -- a deck that forgets an operand after the join, before
    the answer's rows are first read, would otherwise leave the answer
    nothing to read. The answer already holds the operands; the mark only
    stops ``forget`` releasing them early, and a ``forget`` it stops is
    recorded (:func:`defer_forget`). When the last answer needing an
    operand goes -- forgotten or collected -- the mark is restored to what
    it was and a recorded ``forget`` is made then. Without the forgotten
    case the deck's own idiom (``x = a.join(b); x.output(..); a.forget();
    b.forget(); x.forget()``) released neither operand: a forgotten answer
    stays referenced by the program's cache key, so it is never collected.
    """
    from davinci.layer import _kept_view

    releases = []
    for op in operands:  # loop-ok: operands
        key = id(op)
        hold = _JOIN_HOLDS.get(key)
        if hold is None or hold[2]() is not op:
            try:
                ref = weakref.ref(op)
            except TypeError:
                continue
            hold = _JOIN_HOLDS[key] = [0, _kept_view(op), ref, False]
        hold[0] += 1
        try:
            object.__setattr__(op, "_kept_as_view", True)
        except AttributeError:
            pass
        releases.append(weakref.finalize(answer, _release_operand, key, hold[2]))
    return tuple(releases)


def defer_forget(layer):
    """Record a ``forget`` that a join answer's hold stopped (see :func:`_hold_operands`).

    Parameters
    ----------
    layer : Layer
        A layer whose ``forget`` found it a kept view.

    Returns
    -------
    bool
        True when a hold stopped it: the ``forget`` is made when the last
        hold goes. False for a view another layer keeps for good.
    """
    hold = _JOIN_HOLDS.get(id(layer))
    if hold is None or hold[2]() is not layer or hold[1]:
        return False
    hold[3] = True
    return True


def _release_operand(key, ref):
    """One join answer needing the operand ``ref()`` is gone (see :func:`_hold_operands`).

    Parameters
    ----------
    key : int
        The operand's id.
    ref : weakref.ref
        A weak reference to it.
    """
    hold = _JOIN_HOLDS.get(key)
    if hold is None or hold[2] is not ref:
        return
    hold[0] -= 1
    if hold[0] > 0:
        return
    del _JOIN_HOLDS[key]
    op = ref()
    if op is None:
        return
    try:
        object.__setattr__(op, "_kept_as_view", hold[1])
    except AttributeError:
        return
    if hold[3] and _still_valid(op):
        # the forget the hold stopped, made now
        op.forget()


def hier_filter(layer, method, args):
    """A shape filter of a plain route layer that is an audited read, answered by its view, or None.

    Parameters
    ----------
    layer : CppLayer
        The receiver.
    method : str
        The route helper (``_cpp_ratio``, ``_cpp_holes``, ``_cpp_angle``,
        ``to_edges``), which :class:`HierCppLayer` answers per stored row.
    args : tuple
        Its arguments.

    Returns
    -------
    Layer or None
        The view's answer when ``layer`` is a polygon read the router
        takes; None otherwise (the route answers).
    """
    if not (_ENABLED[0] and _PARTIAL[0]) or isinstance(layer, (HierCppLayer, HierCppEdges)) \
            or object.__getattribute__(layer, "_lay_type") != "polygon":
        return None
    view = hier_view(layer)
    return None if view is None else getattr(view, method)(*args)


def _audit_for_view(layer):
    """The audit :func:`hier_view` would take for a route layer, without making the view.

    Parameters
    ----------
    layer : CppLayer
        A route layer.

    Returns
    -------
    _Audit or None
        A usable :class:`HierCppLayer`'s audit, or an adopted deep read's
        when the router takes it; None otherwise (nothing is projected).
    """
    if not _ENABLED[0]:
        _flatlog.note(layer, "route switched off")
        return None
    if isinstance(layer, HierCppLayer):
        return layer._haudit if layer._hier_usable() else None
    if type(layer) is not CppLayer:
        return None
    get = object.__getattribute__
    source = get(layer, "_source")
    if source is None or not get(layer, "_valid"):
        return None
    return _audit_of(source)


def _reached_cells(boxes, tile, halo, grow):
    """The query boxes of a tile's gathering: the grid cells its partners reach.

    Parameters
    ----------
    boxes : numpy.ndarray
        ``(n, 4)`` int64 closed boxes of the other layer's polygons near the
        tile (not empty).
    tile : tuple
        ``(x0, y0, x1, y1)``, the tile.
    halo : int
        dbu: the tile gathers the images within this of it.
    grow : int
        dbu: an image can pair with a polygon only when its box meets the
        polygon's box grown by this (the check's reach and a dbu more).

    Returns
    -------
    numpy.ndarray
        ``(k, 4)`` int64 closed boxes covering exactly the cells of a grid
        over the tile grown by ``halo`` that a grown partner box meets,
        clipped to that grown tile: one box per run of such cells along a
        grid row -- or the grown tile itself, as one box, when every cell
        is reached (a plate or a merged net covers the tile). An image that
        meets a grown partner box meets one of them.

    Notes
    -----
    WHY CELLS: a fill layer's polygons come near few of the contacts of a
    tile, and an image no partner reaches answers no pair and shields
    none -- the route's near-merge drops it after the gathering. Querying
    each partner box would walk the placement tree once per polygon; a
    run of cells holds many of them.

    The reached cells are a union of boxes over a fixed grid, so they are
    painted rather than listed: each box adds +1 / -1 at the four corners
    of its cell range in a difference array, and two prefix sums turn it
    into per-cell cover counts. The work and memory are O(n + cells) --
    4 B a cell plus 64 B a partner box -- however large the boxes are (a
    merged supply net or a plate spans every cell of every tile). The cell
    side is ``CELL_HALOS`` halos, widened when needed so that the grid has
    at most :data:`CELL_GRID_SIDE` cells along either axis.
    """
    from davinci import _kernel

    return _kernel.p7_reached_cells(boxes, tile, halo, grow, CELL_HALOS, CELL_GRID_SIDE)


def _loose_ring_boxes(x, y, sizes):
    """The boxes of the rings that are large or do not fill their box.

    Parameters
    ----------
    x, y, sizes : numpy.ndarray
        A merged region's rings, int64.

    Returns
    -------
    numpy.ndarray
        ``(k, 4)`` int64 boxes x0, y0, x1, y1 of the rings with more than
        :data:`PART_VERTICES` vertices or a box more than
        :data:`PART_HOLLOW` times their area (a frame, a diagonal bar):
        the ones whose window may hold far more than their own
        neighbourhood.
    """
    from davinci import _kernel

    return _kernel.p7_classified_boxes(x, y, sizes, vertices=PART_VERTICES, hollow=PART_HOLLOW)


def _pair_columns(layer):
    """An edge-pair layer's two edges per pair.

    Parameters
    ----------
    layer : Layer
        An edge-pair layer; its columns are numpy.

    Returns
    -------
    tuple of numpy.ndarray
        ``(first, second)``, ``(n, 4)`` int64 each: x1, y1, x2, y2.
    """
    a = layer.edge_pair_array
    from davinci import _kernel
    from davinci.cpproute import _host

    first, second = [_kernel.p7_pack_columns(tuple(_host(c) for c in side))  # loop-ok: schema
                     for side in ((a.a_x1, a.a_y1, a.a_x2, a.a_y2),  # loop-ok: two sides
                                  (a.b_x1, a.b_y1, a.b_x2, a.b_y2))]
    return first, second


def _with_pairs(first, second, layer):
    """Two edge-pair answers as one.

    Parameters
    ----------
    first, second : numpy.ndarray
        ``(n, 4)`` int64, the pass's pairs.
    layer : Layer
        An edge-pair layer (the flat part's answer).

    Returns
    -------
    tuple of numpy.ndarray
        ``(first, second)``: the pass's rows, then the layer's.
    """
    from davinci import _kernel

    theirs = _pair_columns(layer)
    return (_kernel.p7_concat((first, theirs[0]), width=4),
            _kernel.p7_concat((second, theirs[1]), width=4))


def _untied(hier):
    """The placement columns without repeated records (ties).

    Parameters
    ----------
    hier : dict
        The placement columns (``_cpphier_tables.placement_columns``).

    Returns
    -------
    dict
        The same columns, each SREF and each AREF record kept once (the
        first of identical ones: same parent, child, orientation, origin
        and lattice).

    Notes
    -----
    WHY IT IS EXACT HERE: both operands of ``space`` and ``enclosed`` are
    read merged, and a placement repeated on the same spot only lays the
    same shapes on themselves. WHY IT MATTERS: an array placed twice on one
    spot has every member's window met by the other copy, so the pass would
    key every member on its own instead of one per lattice class -- on an
    IHP test chip 5.0 of the 5.1 million via array members of each via layer.
    """
    from davinci import _kernel

    out = dict(hier)
    for prefix, names in (("s_", ("parent", "child", "code", "x", "y")),  # loop-ok: two tables
                          ("a_", ("parent", "child", "code", "x", "y", "cols", "rows",
                                  "cx", "cy", "rx", "ry"))):
        columns = tuple(hier[prefix + name] for name in names)  # loop-ok: column schema
        keep = np.asarray(_kernel.p7_unique_records(columns))
        if keep.size != len(columns[0]):
            for name in names:  # loop-ok: column schema
                out[prefix + name] = _kernel.p7_take(hier[prefix + name], keep)
    return out


def _run_pass(name, hier, rows, intruder, plan):
    """Build the context pass and answer one check on it.

    Parameters
    ----------
    name : {"space", "enclosed"}
        The check; ``space`` builds the pass with partners.
    hier, rows, intruder : dict
        The placement columns and the two layers' row columns.
    plan : davinci._cppchecks._Plan
        The call, read.

    Returns
    -------
    tuple or None
        ``(first, second)``, ``(n, 4)`` int64 each, flat; None (counted)
        when the pass refuses (a crossing, anything its index refuses).
    """
    from davinci import _cppgpu, _kernel
    from davinci.settings import settings

    threads = int(settings.threads) if settings.threads is not None else 0
    # a check that reads whole edges keeps its partners' edges whole
    whole = bool(plan.whole_edges) or bool(plan.rect_modes) or plan.negative \
        or plan.min_projection > 0 or plan.max_projection >= 0
    try:
        hp = _kernel.HierTwoLayer(hier, rows, intruder, plan.d + 1, threads=threads,
                                  partners=name == "space", cut_partners=not whole,
                                  share_lattices=_SHARE_LATTICES[0])
        if not hp.exact:
            _refuse(None, f'{name}: a crossing')
            return None
        call = (float(plan.d), False, plan.metric, plan.angle, plan.zero_distance,
                plan.shielded, plan.whole_edges, plan.min_projection, plan.max_projection)
        if name == "space" and not (plan.rect_modes or plan.negative):
            return _cppgpu.pass_space(hp, call, len(rows["x"]))
        return getattr(hp, name)(*call, rect_modes=plan.rect_modes, negative=plan.negative)
    except Exception:  # every refusal of the pass keeps the flat route
        _refuse(None, f'{name}: pass refused')
        return None


def _joined_parts(first, second):
    """The flat parts of two subsets of one read, joined: their merged union.

    Parameters
    ----------
    first, second : Layer
        Two flat-part answers (route layers over merged polygons of the
        read's flat part; the same polygon may be in both).

    Returns
    -------
    CppLayer
        A route layer over the union of both merged regions.

    Notes
    -----
    A NATIVE UNION, NOT THE ROUTE'S JOIN: that one concatenates both
    operands' stitched rings and merges them again when read, which can
    fill a hole whose corners are polygons meeting at a point (a diagonal
    lattice of squares). The union reads the regions' paths and holes as
    they are.
    """
    from davinci.cpproute import region_of

    return CppLayer.born("polygon", first, region_of(first).boolean(region_of(second), "or"))


def _unmerged_union(like, streams):
    """Ring streams side by side, read merged on first use: the route's join form.

    Parameters
    ----------
    like : Layer
        The layer whose key the answer takes.
    streams : list of tuple
        ``(x, y, sizes)`` per operand, exact (:func:`_exact_stream`).

    Returns
    -------
    CppLayer
        A route layer over every operand's rows, unmerged; its merged view
        is built from them when a command first reads it (16 B a vertex
        while held).
    """
    from davinci import _kernel
    from davinci.cpproute import _key

    stream = [_kernel.p7_concat(cols) for cols in zip(*streams)]  # loop-ok: column schema
    return _ReachedRows.born("polygon", like, _kernel.Region.from_rings(_key(like), *stream, merge=False),
                             False)


class _ReachedRows(CppLayer):
    """Unmerged rows read merged -- a join's flat part, a tile's images -- whose checks merge only what a partner reaches.

    Notes
    -----
    Its two-layer checks always ask which rows the partner reaches before
    merging (``CppChecksMixin._cpp_receiver``, the route's own exact
    near-merge, still refused past half the rows). The route asks only
    when the partner has at most one polygon per 16 receiver rows: on the
    flat route a join holding every contact image passes that test, while
    the part -- the same join without the absorbed contacts -- or one
    tile of the contacts would not, and the whole merge is the expensive
    one (SRAMBlocksTest_filled: the GatPoly:filler union's part, 978,334
    rows, 42.8 s merged whole, against 559,467 filler polygons that reach
    few of them; AFil.c's 26 contact tiles against the activ filler, 15.2
    s merged whole).
    """

    __slots__ = ()
    _few_partners = 0


def _gather_rows(base, rows, cells):
    """Stored rows of a deep read as the context pass's row columns.

    Parameters
    ----------
    base : Layer
        The product read.
    rows : numpy.ndarray
        int64 positions into it.
    cells : numpy.ndarray
        int64, the owning cell of each of ``rows``.

    Returns
    -------
    dict
        ``x``, ``y`` (the read's width), ``sizes`` and ``cell`` per row:
        a copy of those rows' vertices only (stored size, never flat).
    """
    from davinci import _kernel
    from davinci.cpproute import _host

    get = object.__getattribute__
    table = {"x": _host(get(base, "_x")), "y": _host(get(base, "_y")),
             "starts": _host(get(base, "_offsets"))[:-1], "sizes": _host(get(base, "_sizes")),
             "cell": _host(get(base, "_polygon_array").cell_trans_id),
             "owner": _host(get(base, "_polygon_array").cell_trans_id)}
    got = _kernel.p7_gather(table, rows)
    return {"x": got["x"], "y": got["y"], "sizes": got["sizes"], "cell": cells}


class HierCppLayer(CppLayer):
    """A route layer that is a subset of an audited deep read's stored rows.

    Notes
    -----
    ``_hbase`` is the product read (rows in their cells' frames),
    ``_hrows`` the clean stored rows kept (int64, ascending) or None for all
    of them, ``_haudit`` the read's merge audit, ``_hpart`` the answer so
    far on the rows that go flat (a route layer; None when there is none)
    and ``_hwhole`` the read's own route layer, whose merged region a view
    over every row shares. The route's ``_handle`` -- the flat merged
    region -- is built on its first read, from the kept rows and the flat
    part alone: every command answered here never builds it.

    ``_hjoin`` is None, or -- for a JOIN's answer -- the join's operands in
    order. Then ``_handle`` is the route's own rows of that join (every
    operand's rows, unmerged: what ``output`` writes and ``size`` counts),
    built only when read, and the merged view every other command reads
    (``_mhandle``) is the kept rows and the part, as above.
    """

    __slots__ = ("_hbase", "_hrows", "_haudit", "_hwhole", "_hpart_held", "_hjoin", "_hholds")

    @property
    def _hpart(self):
        """The answer on the rows that go flat, built on its first read.

        Returns
        -------
        CppLayer or None
            The flat part (a pending one is built here, once, and kept).
        """
        part = object.__getattribute__(self, "_hpart_held")
        if isinstance(part, PendingPart):
            part = part.build()
            object.__setattr__(self, "_hpart_held", part)
        return part

    @_hpart.setter
    def _hpart(self, value):
        """Set the flat part.

        Parameters
        ----------
        value : CppLayer, PendingPart or None
            The part, a part still to build, or none.
        """
        object.__setattr__(self, "_hpart_held", value)

    @classmethod
    def over(cls, like, base, rows, audit, whole=None, part=None, joined=None):
        """A hierarchical layer over stored rows of an audited read.

        Parameters
        ----------
        like : Layer
            The layer whose identity (layer, datatype, layout) it takes.
        base : Layer
            The product read.
        rows : numpy.ndarray or None
            The stored rows kept, ascending; None for every row.
        audit : davinci._kernel.HierMergeAudit
            The read's audit (isolated).
        whole : CppLayer, optional
            The read's route layer, when ``rows`` is None and ``part`` is
            the read's whole flat part.
        part : Layer, optional
            The answer on the rows that go flat.
        joined : tuple, optional
            A join's operands, in order, when the layer is that join's
            answer: its rows are then the route's rows of the join.

        Returns
        -------
        HierCppLayer
            The layer, its flat region not built.
        """
        # a join's merged view is not its rows: False = built on first read
        obj = cls.born("polygon", like, None, None if joined is None else False)
        for name, value in (("_hbase", base), ("_hrows", rows),  # loop-ok: seven slots
                            ("_haudit", audit), ("_hwhole", whole),
                            ("_hpart", part), ("_hjoin", joined), ("_hholds", ())):
            object.__setattr__(obj, name, value)
        if joined is not None:
            # its rows are read from the operands on demand, and its part
            # merges one of them: a forget must not release them first
            object.__setattr__(obj, "_hholds", _hold_operands(obj, joined))
        return obj

    @property
    def _handle(self):
        """The flat merged region, built from the kept rows on first read.

        Returns
        -------
        davinci._kernel.Region or None
            The region; for a join's answer its rows (the route's, unmerged);
            None once the layer is forgotten.
        """
        got = _HANDLE_SLOT.__get__(self, CppLayer)
        if got is None and self._hbase is not None:
            got = self._hier_flat_region() if self._hjoin is None else self._hier_join_rows()
            _HANDLE_SLOT.__set__(self, got)
        return got

    @_handle.setter
    def _handle(self, value):
        """Set the route's handle slot.

        Parameters
        ----------
        value : davinci._kernel.Region or None
            The flat region, or None to forget it.
        """
        _HANDLE_SLOT.__set__(self, value)

    def _cpp_region(self):
        """The merged region commands read; a join's from its kept rows and part.

        Returns
        -------
        davinci._kernel.Region
            For a join's answer, the kept rows' projection beside the part
            (never a merge of the join's rows, which hold every image the
            union absorbed), built on first read and held; otherwise the
            route's merged read of :attr:`_handle`.
        """
        if self._hjoin is not None and self._hbase is not None and self._mhandle is False:
            from davinci.cpproute import _sync_threads

            _sync_threads()
            self._mhandle = self._hier_flat_region()
        return CppLayer._cpp_region(self)

    def _hier_join_rows(self):
        """A join's rows, the route's way: every operand's rows, in order, unmerged.

        Returns
        -------
        davinci._kernel.Region
            The concatenated rows (what ``CppLayer.join`` holds, chained).
        """
        from davinci import _kernel
        from davinci.cpproute import _key

        from davinci._cpphier_cover import _joined_streams

        streams = [CppLayer.adopt(op)._cpp_stream() for op in self._hjoin]  # loop-ok: operands
        sizes, x, y = _joined_streams([(s, x, y) for x, y, s in streams])  # loop-ok: operands
        stream = (x, y, sizes)
        return _kernel.Region.from_rings(_key(self), *stream, merge=False)

    def _invalidate(self):
        """Forget this layer, its read and audit references included.

        Returns
        -------
        None
            Nothing; the layer answers nothing afterwards.

        Notes
        -----
        A join answer's holds on its operands go now
        (:func:`_hold_operands`): a forgotten layer is kept referenced by
        the program's cache key, so waiting for its collection kept the
        operands for the run.
        """
        try:
            releases = object.__getattribute__(self, "_hholds")
        except AttributeError:
            releases = ()
        for name in ("_hbase", "_hrows", "_haudit", "_hwhole", "_hpart", "_hjoin"):  # loop-ok: six
            object.__setattr__(self, name, None)
        object.__setattr__(self, "_hholds", ())
        CppLayer._invalidate(self)
        for release in releases:  # loop-ok: operands
            release()

    def forget(self):
        """Release this layer; one whose flat region was never built goes as it is.

        Returns
        -------
        bool or None
            True for a layer released without its flat region (it owns
            nothing but its row list); None for a layer a live join answer
            still reads (a kept view, which stays whole until the last such
            answer goes, then is forgotten: :func:`defer_forget`); otherwise
            the route's ``forget``.
        """
        from davinci.layer import _kept_view

        self._check()
        if _kept_view(self):
            defer_forget(self)
            return None
        if _HANDLE_SLOT.__get__(self, CppLayer) is None:
            self._invalidate()
            return True
        return CppLayer.forget(self)

    # ------------------------------------------------------------ the rows

    def _hier_rows(self):
        """The clean stored rows kept, as int64 positions into the read.

        Returns
        -------
        numpy.ndarray
            Ascending; never a row that goes flat.
        """
        if self._hrows is None:
            return self._haudit.clean
        return self._hrows

    def _hier_subset(self, rows, part):
        """A layer over some of the clean stored rows and a flat part.

        Parameters
        ----------
        rows : numpy.ndarray
            int64 positions into the read, ascending.
        part : Layer or None
            The answer on the rows that go flat.

        Returns
        -------
        HierCppLayer
            The layer.
        """
        return HierCppLayer.over(self, self._hbase, rows, self._haudit, part=part)

    def _hier_flat_region(self):
        """The kept rows' flat projection and the flat part, merged.

        Returns
        -------
        davinci._kernel.Region
            The region the C++ route reads.

        Notes
        -----
        The two never touch (the audit's closure), so the merge of both is
        each one's polygons side by side: joined natively, paths and holes
        as they are (``Region.join_apart``), never through a ring export.
        """
        return _view_region(self)

    def _hier_part(self, name, *args):
        """A command's answer on the flat part, or None when there is none.

        Parameters
        ----------
        name : str
            The command.
        *args : object
            Its arguments.

        Returns
        -------
        Layer or None
            The flat route's answer.
        """
        if self._hpart is None:
            return None
        return getattr(self._hpart, name)(*args)

    def _hier_measures(self, rows):
        """The width and height of kept rows in their cells' frames.

        Parameters
        ----------
        rows : numpy.ndarray
            int64 positions into the read.

        Returns
        -------
        tuple of numpy.ndarray
            ``(w, h)``, int64 dbu.
        """
        return self._haudit.native.measures(rows)

    def _hier_present(self):
        """The kept rows the merged layer holds: those of positive area.

        Returns
        -------
        numpy.ndarray
            int64 positions into the read, ascending.

        Notes
        -----
        An audited layer is rectangles, lone simple polygons and zero-area
        rows; a zero-area row is not in the merged layer, so no selection
        keeps it.
        """
        return self._haudit.native.present(self._hier_rows())

    def _hier_select(self, name, keep, rows, args=()):
        """The layer over ``rows[keep]`` and the command's flat-part answer, counted.

        Parameters
        ----------
        name : str
            The command.
        keep : numpy.ndarray
            bool per row of ``rows``.
        rows : numpy.ndarray
            The candidate rows.
        args : tuple, optional
            The command's arguments, for the flat part.

        Returns
        -------
        HierCppLayer
            The answer.
        """
        from davinci import _kernel
        _ANSWERED[name] += 1
        return self._hier_subset(_kernel.p7_choose(rows, keep), self._hier_part(name, *args))

    def _hier_usable(self):
        """Whether this layer still answers hierarchically.

        Returns
        -------
        bool
            False once forgotten or with the route switched off.
        """
        return _ENABLED[0] and self._hbase is not None and self._valid

    # ------------------------------------------------------- the selections

    def _hier_shape(self, name, negate):
        """``squares`` (negate False) or ``non_squares`` (True).

        Parameters
        ----------
        name : str
            The command.
        negate : bool
            Keep the rows that are not squares.

        Returns
        -------
        HierCppLayer
            The answer.
        """
        return self._p3_stored_filter(name, "square", (1,), negate)

    def squares(self):
        """The squares, one decision per stored row.

        Returns
        -------
        Layer
            A :class:`HierCppLayer`, or the flat route's answer.
        """
        if not self._hier_usable():
            return CppLayer.squares(self)
        return self._hier_shape("squares", False)

    def non_squares(self):
        """The polygons that are not squares, one decision per stored row.

        Returns
        -------
        Layer
            A :class:`HierCppLayer`, or the flat route's answer.
        """
        if not self._hier_usable():
            return CppLayer.non_squares(self)
        return self._hier_shape("non_squares", True)

    def _hier_window(self, name, which, bounds, negate):
        """A length or area window, per stored row.

        Parameters
        ----------
        name : str
            The command, for the fallback and the counts.
        which : {"min", "max", "width", "height", "area"}
            What is measured.
        bounds : tuple
            The command's bounds (microns, or square microns for the area).
        negate : bool
            The ``without_`` form.

        Returns
        -------
        Layer
            A :class:`HierCppLayer`; the flat route's answer where a row
            measures differently in the axis classes its cell occurs in.

        Notes
        -----
        Bounds use the shared scalar interface conversion. The native
        filter reads the audit's exact area, bbox and occurrence classes
        together and projects only when image verdicts disagree.
        """
        if not self._hier_usable():
            return getattr(CppLayer, name)(self, *bounds)
        return self._p3_stored_filter(name, which, bounds, negate, 2 if which == "area" else 1)

    def with_bbox_min(self, *bounds):
        """Rows whose smaller bbox side falls in a window (``Layer.with_bbox_min``).

        Returns
        -------
        Layer
            See :meth:`_hier_window`.
        """
        return self._hier_window("with_bbox_min", "min", bounds, False)

    def without_bbox_min(self, *bounds):
        """Rows whose smaller bbox side falls outside a window (``Layer.without_bbox_min``).

        Returns
        -------
        Layer
            See :meth:`_hier_window`.
        """
        return self._hier_window("without_bbox_min", "min", bounds, True)

    def with_bbox_max(self, *bounds):
        """Rows whose larger bbox side falls in a window (``Layer.with_bbox_max``).

        Returns
        -------
        Layer
            See :meth:`_hier_window`.
        """
        return self._hier_window("with_bbox_max", "max", bounds, False)

    def without_bbox_max(self, *bounds):
        """Rows whose larger bbox side falls outside a window (``Layer.without_bbox_max``).

        Returns
        -------
        Layer
            See :meth:`_hier_window`.
        """
        return self._hier_window("without_bbox_max", "max", bounds, True)

    def with_bbox_width(self, *bounds):
        """Rows whose x extent falls in a window, per axis class (``Layer.with_bbox_width``).

        Returns
        -------
        Layer
            See :meth:`_hier_window`.
        """
        return self._hier_window("with_bbox_width", "width", bounds, False)

    def without_bbox_width(self, *bounds):
        """Rows whose x extent falls outside a window, per axis class (``Layer.without_bbox_width``).

        Returns
        -------
        Layer
            See :meth:`_hier_window`.
        """
        return self._hier_window("without_bbox_width", "width", bounds, True)

    def with_bbox_height(self, *bounds):
        """Rows whose y extent falls in a window, per axis class (``Layer.with_bbox_height``).

        Returns
        -------
        Layer
            See :meth:`_hier_window`.
        """
        return self._hier_window("with_bbox_height", "height", bounds, False)

    def without_bbox_height(self, *bounds):
        """Rows whose y extent falls outside a window, per axis class (``Layer.without_bbox_height``).

        Returns
        -------
        Layer
            See :meth:`_hier_window`.
        """
        return self._hier_window("without_bbox_height", "height", bounds, True)

    def with_area(self, *bounds):
        """Rows whose area falls in a window (``Layer.with_area``).

        Returns
        -------
        Layer
            See :meth:`_hier_window`.
        """
        return self._hier_window("with_area", "area", bounds, False)

    def without_area(self, *bounds):
        """Rows whose area falls outside a window (``Layer.without_area``).

        Returns
        -------
        Layer
            See :meth:`_hier_window`.
        """
        return self._hier_window("without_area", "area", bounds, True)

    # ------------------------------------------ per-row shape filters

    def _hier_rect_rows(self):
        """The present kept rows, and whether every one is a rectangle.

        Returns
        -------
        tuple
            ``(rows, rectangles)``: int64 positions; True when each is an
            axis-parallel rectangle (then so is every image of it, under the
            audit's orthogonal placements).
        """
        rows = self._hier_present()
        return rows, self._haudit.native.rectangles(rows)

    def ongrid(self, *grid):
        """Off-grid vertices, decided per stored simple polygon.

        Returns
        -------
        Layer
            Placed off-grid vertices beside the flat part's markers;
            placements off either grid keep the route's answer.
        """
        from davinci._cpphier_polygons import ongrid

        return ongrid(self, grid)

    def _cpp_ratio(self, name, bounds, negate, which):
        """Invariant ratios, decided per stored simple polygon.

        Returns
        -------
        Layer
            A stored subset, or the route's answer at a bound.
        """
        from davinci._cpphier_polygons import ratio

        return ratio(self, name, bounds, negate, which)

    def _cpp_holes(self, name, bounds, negate):
        """Polygons by hole count: a clean stored row has none.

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
            A :class:`HierCppLayer`: every kept row when a count of zero is
            kept, none otherwise (a clean row is a rectangle or a simple
            ring, never a hole's keyhole); the route's answer for arguments
            it does not read.
        """
        from davinci._cppops import hole_window

        if not (self._hier_usable() and _PARTIAL[0]):
            return CppLayer._cpp_holes(self, name, bounds, negate)
        window = hole_window(bounds, negate)
        if window is None:
            return CppLayer._cpp_holes(self, name, bounds, negate)
        lo, hi, empty, whole = window
        rows = self._hier_present()
        if empty or whole:
            kept = bool(whole)
        else:
            zero_in = (lo is None or lo <= 0) and (hi is None or hi >= 0)
            kept = zero_in != bool(negate)
        from davinci import _kernel
        selected = rows if kept else _kernel.port_p3_constant(0, 0)
        _ANSWERED[name] += 1
        return self._hier_subset(selected, self._hier_part(name, *bounds))

    def _cpp_angle(self, name, args, negate):
        """Corner windows, selected once per stored simple ring in C++.

        Returns
        -------
        Layer
            The selected rows' placed markers and the flat part's answer.
        """
        from davinci._cpphier_polygons import angle

        return angle(self, name, args, negate)

    def to_edges(self):
        """Every edge of every merged polygon; the kept rectangles' edges deferred.

        Returns
        -------
        Layer
            A :class:`HierCppEdges` when every kept row is a rectangle (its
            axis-angle filters are answered without the edges); the route's
            answer otherwise. (A generator that reads an edge's direction
            under a mirror takes the cell-frame edges of ``_esrc`` itself:
            ``_port_p1_cmds._framed_receiver``.)
        """
        rows, rectangles = self._hier_rect_rows()
        if not (self._hier_usable() and _PARTIAL[0]) or not rectangles:
            return CppLayer.to_edges(self)
        _ANSWERED["to_edges"] += 1
        return HierCppEdges.over(self, (), frozenset("hv") if rows.size else frozenset())

    def sized(self, *args):
        """The polygons offset outward, or inward if negative; vanishing rows unplaced.

        Parameters
        ----------
        *args : float or str
            ``(d,)``, ``(dx, dy)`` or ``(d, mode)``, microns.

        Returns
        -------
        Layer
            A :class:`HierCppLayer` with no kept row and the flat part's
            answer as its part, when no kept row survives the offset: there
            are none, or the offset shrinks (both offsets negative) and every
            kept row is a rectangle whose narrower side is at most twice the
            smaller shrink. When some kept rows survive a shrink, the route's
            answer on the survivors and the part alone (the vanishing rows
            are never projected); the route's answer on the whole layer for
            a growth of kept rows or a spelling the route does not read.

        Notes
        -----
        EXACT BY THE AUDIT. A kept row's image touches only identical copies
        of itself, so it is a merged polygon of its own, apart from every
        other polygon; a shrink of polygons that do not touch is each one's
        shrink, and a rectangle shrunk by ``d`` on each side keeps
        ``(w - 2 d) x (h - 2 d)`` -- nothing once either is not positive,
        in every corner mode, under every orthogonal placement (the only ones
        the audit takes; a quarter turn trades ``w`` and ``h``, so the test
        uses the narrower side against the smaller offset).

        WHY: the decks find over-wide contacts as
        ``cont.sized(-d).sized(d)`` with ``2 d`` the contact's width. On
        SRAMBlocksTest_filled the route projected and sized the 14.7 M
        contact images for it (+2.6 GB); every one of them vanishes, and the
        answer costs +17 MB. The native survivor pass reads the audit's
        boxes directly, retaining one selection byte per stored row and
        the surviving row ids, without expanding placement columns.
        """
        from davinci._cppops import _raw, size_args

        if not (self._hier_usable() and _PARTIAL[0] and _SIZED[0]) or _raw(self):
            return CppLayer.sized(self, *args)
        parsed = size_args(self, args)
        if parsed is None:
            return CppLayer.sized(self, *args)
        dx, dy, _mode = parsed
        rows = self._hier_present()
        survivors = rows
        if rows.size and dx < 0 and dy < 0:
            survivors = self._haudit.native.shrink_survivors(rows, dx, dy)
        if survivors.size == 0:
            _ANSWERED["sized"] += 1
            return self._hier_subset(survivors, self._hier_part("sized", *args))
        if survivors.size == rows.size or dx > 0 or dy > 0:
            _refuse(self, 'sized: kept rows survive')
            return CppLayer.sized(self, *args)
        _ANSWERED["sized: survivors on the route"] += 1
        return CppLayer.sized(self._hier_subset(survivors, self._hpart), *args)

    def join(self, other):
        """Both layers' rows; two subsets of one read stay one subset.

        Returns
        -------
        Layer
            A :class:`HierCppLayer` over the union of the rows when both
            are subsets of the same audited read (neither a join's answer);
            with any other polygon layer the join's answer that keeps the
            rows lying apart from it stored (:meth:`_hier_absorb`); the
            route's join when that refuses.
        """
        from davinci import _kernel
        from davinci._cppops import _kind, _raw

        if not self._hier_usable():
            return CppLayer.join(self, other)
        if isinstance(other, HierCppLayer) and other._hier_usable() \
                and other._hbase is self._hbase and self._hjoin is None and other._hjoin is None:
            _ANSWERED["join"] += 1
            parts = [p for p in (self._hpart, other._hpart) if p is not None]  # loop-ok: two
            part = _joined_parts(*parts) if len(parts) == 2 else (parts[0] if parts else None)
            return self._hier_subset(_kernel.p7_union_rows(self._hier_rows(), other._hier_rows()), part)
        if _PARTIAL[0] and _kind(other) == "polygon" and not _raw(other):
            operands = (self._hjoin or (self,)) + (other,)
            got = self._hier_absorb(other, operands)
            if got is not None:
                from davinci.cpproute import count_route

                count_route("join")
                return got
        return CppLayer.join(self, other)

    def _hier_absorb(self, other, operands):
        """The join of this layer and ``other`` (any polygon layer), read merged.

        Parameters
        ----------
        other : Layer
            The layer joined in; never kept stored here (a subset of another
            read is taken by its merged region).
        operands : tuple
            The join's operands in order, the answer's rows.

        Returns
        -------
        HierCppLayer or None
            The kept rows whose every image lies APART from ``other`` --
            its closed box meets no edge of ``other``'s merged region, and
            its centre lies outside -- stay stored; rows whose every image
            lies inside drop out (the union absorbs them); the rest, with
            their whole twin groups when a twin would stay, go flat into the
            part beside ``other``'s rows and the flat part so far. A route
            join's operands are related one by one (:func:`_join_pieces`):
            apart from every one is apart, inside one is absorbed. None
            (counted) when ``other`` is not a polygon layer of this layout
            or cannot be related. However many images go flat, the answer is
            no dearer than the route's join, which exports every image.

        Notes
        -----
        EXACT, read merged: the union is ``other`` and the part's images
        (merged in the part) plus each kept image, which touches neither
        -- nor any image but its identical twins, the audit's closure --
        and so is one merged polygon of the union, as stored. TOUCHING
        COUNTS here (``relate_images(touching=True)``): an image sharing an
        edge with ``other`` merges with it, so it goes flat. Cost, while kept
        rows remain: each operand's merged region (dropped again unless the
        operand held it) and its edge grid; then the
        part is held UNMERGED (``other``'s rows, the flat rows' images, the
        flat part so far) and merged once, when a command reads it. With no
        kept row left a join only concatenates rows. The rows of the answer
        -- every image -- are built only if read.
        """
        from davinci import _cpphier_join, _kernel
        from davinci._cppops import _kind, _raw

        if _kind(other) != "polygon" or _raw(other) \
                or object.__getattribute__(other, "_layout") is not self._layout:
            return None
        rows = self._hier_rows()
        if rows.size and _cpphier_join._DEFER_RELATE[0]:
            # RELATED WHEN READ, not now: a separation of the join relates
            # nothing, and a chain relates once
            _ANSWERED["join deferred"] += 1
            return _cpphier_join._DeferredHierJoin.waiting(self, rows, self._hpart, (other,), operands)
        if rows.size:
            try:
                stored, flat = self._hier_join_classes((other,), rows)
            except NotImplementedError:
                return None
            except ValueError:
                _refuse(self, 'join: other not related')
                return None
            # NO SHARE LIMIT, unlike a partial boolean: the route's join
            # exports every image, so projecting only the flat ones never
            # costs more
            flat_rows = _kernel.p7_choose(rows, flat)
            rows = _kernel.p7_choose(rows, stored)
        else:
            flat_rows = rows
        part = _cpphier_join.join_part(self, (other,), flat_rows, self._hpart)
        _ANSWERED["join rows flat"] += int(flat_rows.size)
        _ANSWERED["join absorbed"] += 1
        return HierCppLayer.over(self, self._hbase, rows, self._haudit, part=part, joined=operands)

    def _hier_join_classes(self, others, rows):
        """Which kept rows a join with ``others`` keeps stored, and which go flat.

        Parameters
        ----------
        others : tuple of Layer
            The polygon layers joined in.
        rows : numpy.ndarray
            int64 kept rows (not empty).

        Returns
        -------
        tuple of numpy.ndarray
            ``(stored, flat)``, bool per row: stored = every image apart
            from every one of ``others`` (not even touching); flat = the
            rest that have an image and are not wholly inside one of them,
            with the twins of flat rows. A row that is neither is absorbed
            by the union.

        Raises
        ------
        NotImplementedError, ValueError
            An operand the route cannot read, or one ``relate_images``
            refuses (the caller keeps the route's join).

        Notes
        -----
        EACH OPERAND OF A JOIN CHAIN ON ITS OWN: the union's merge can be
        far dearer than its operands' (OpenTestChip's activ + gatpoly:
        120 s, poly lines tie the activ islands into a few huge clusters).
        Apart from every operand is apart from the union; inside one operand
        is inside the union; the rest go flat, where the part answers them
        exactly.
        """
        audit = self._haudit
        pieces = [piece for other in others for piece in _join_pieces(other)]  # loop-ok: operands
        relations = []
        for piece in pieces:  # loop-ok: a chain's operands
            bits = self._hier_relate_piece(piece, rows)
            if bits is not None:
                relations.append(bits)
        return audit.native.join_flags(rows, relations)

    def _hier_relate_piece(self, piece, rows):
        """``relate_images`` of kept rows against one operand, touching counted.

        Parameters
        ----------
        piece : Layer
            A polygon layer.
        rows : numpy.ndarray
            int64 kept rows.

        Returns
        -------
        numpy.ndarray or None
            uint8 bits per row; None when the operand is empty. A merged
            region made here only to relate is not kept by the operand.
        """
        from davinci import _kernel
        from davinci.cpproute import region_of
        from davinci.settings import settings

        keep = self._haudit.native.mask(rows)
        threads = int(settings.threads) if settings.threads is not None else 0
        # a deferred join's rows, too, go back to unbuilt (its operands stay)
        plain = type(piece) in (CppLayer, JoinedRows)
        held = (_HANDLE_SLOT.__get__(piece, CppLayer), piece._mhandle) if plain else None
        try:
            theirs = region_of(piece)
            if theirs.is_empty():
                return None
            # its hulls and holes as rings of their own, as the partial
            # boolean reads them: no keyhole cut whose landing on a sloped
            # edge is rounded enters the relation
            bits = self._haudit.impl.relate_images(*theirs.hull_and_hole_rings(), keep,
                                                   threads=threads, touching=True, wound=True)
            return _kernel.p7_take(bits, rows)
        finally:
            if plain and piece._valid:
                piece._handle, piece._mhandle = held

    # ------------------------------------------------------------ booleans

    def _hier_disjoint(self, theirs):
        """Whether ``theirs`` overlaps no kept clean row (interiors).

        Parameters
        ----------
        theirs : davinci._kernel.Region
            The other operand's merged region (a polygon layer of the same
            layout, read by the caller).

        Returns
        -------
        str or None
            ``"empty"`` when it is empty; ``"apart"`` when no kept clean
            row's image touches the box of one of its polygons, or the
            images that do overlap none of its polygons (the geometry core's
            boolean over those images alone); None when they overlap, when
            it holds more than :data:`OTHER_BUDGET` polygons, when the
            images reached exceed :data:`TOUCH_BUDGET`. The flat part is
            not asked: it takes the boolean itself.
        """
        from davinci import _kernel
        from davinci._cppcmds import _boolean_of
        from davinci.cpproute import _key

        if theirs.is_empty():
            return "empty"
        # The budgets first, from the counts, before the ring stream: a
        # stitched ring has at least its rings' vertices, so a region past
        # either budget by its counts is past it streamed. Streaming a region
        # of 910,712 polygons only to decline it took 5 s on a loaded server
        # (GF180 caravel_1800c979, pplus), on every boolean against it.
        if theirs.count() > OTHER_BUDGET or theirs.vertex_count() > OTHER_VERTICES:
            return None
        x, y, sizes = theirs.rings()
        if x.shape[0] > OTHER_VERTICES:
            return None
        keep = self._haudit.native.mask(self._hier_rows())
        found = self._haudit.impl.placed_rows_touching(_cover_boxes(x, y, sizes), keep,
                                                       cap=TOUCH_BUDGET)
        if found.shape[0] == 0:
            return "apart"
        if found.shape[0] > TOUCH_BUDGET:
            return None
        mine = _kernel.Region.from_rings(_key(self), *_box_rings(found),
                                         merge=True)
        pieces, _merged = _boolean_of(mine, theirs, "and")
        return "apart" if pieces.is_empty() else None

    def _hier_part_with(self, rows):
        """The flat part grown by more of the kept rows, as a route layer.

        Parameters
        ----------
        rows : numpy.ndarray
            int64 kept rows that go flat now (whole twin groups).

        Returns
        -------
        Layer or None
            Those rows' every image, projected and merged, beside the flat
            part so far (the two never touch: the audit's closure); the
            flat part as it is when ``rows`` is empty.
        """
        from davinci.cpproute import region_of

        if rows.size == 0:
            return self._hpart
        region = _projected_region(self, self._hbase, rows, why="crossing rows")
        if self._hpart is not None:
            theirs = region_of(self._hpart)
            if not theirs.is_empty():
                region = region.join_apart(theirs)
        return CppLayer.born("polygon", self, region)

    def _hier_partial(self, other, op, theirs, bits=None, near=None):
        """``self & other`` / ``self - other`` where ``other`` overlaps some kept rows.

        Parameters
        ----------
        other : Layer
            A polygon layer of the same layout.
        op : {"and", "not"}
            The boolean.
        theirs : davinci._kernel.Region or None
            ``other``'s merged region, read by the caller (None with
            ``bits``).
        bits : numpy.ndarray, optional
            uint8 per row of the audit, how its images lie against
            ``other`` (1 inside, 2 outside, 4 neither), decided by the caller
            without ``other``'s merge (``davinci._cpphier_cover.
            placed_partner_bits``); the relate to ``theirs`` is skipped, and
            a refusal of this ATTEMPT is not counted towards
            :data:`PARTIAL_GIVE_UP` (the merged route is still to be tried).
        near : davinci._cpphier_cover._PlacedRings, optional
            ``other`` as its placed images: the flat part's boolean reads
            only those near it (``_cpphier_cover.near_flat_leg``).

        Returns
        -------
        HierCppLayer or None
            The kept rows whose images all lie inside ``other`` (``and``) or
            all outside it (``not``), stored; the rows with an image cut by
            ``other``'s boundary or images on both sides -- with their whole
            twin groups -- projected flat beside the flat part, which takes
            the boolean the flat route's way. None (counted) when ``other``'s
            region cannot be related (its rings run both ways round, or its
            edge grid would pass its budget).

        Notes
        -----
        EXACT: an image inside ``other`` is its own piece of ``a & b`` and
        no piece of ``a - b``; one outside the reverse (sharing an edge or a
        corner is outside: no area). Every image of a row kept stored is of
        that one kind, so the stored row answers for each of them; the flat
        rows answer themselves. ``hier/image_relation.hpp`` decides each
        image exactly, once per cell where a subtree lies clear of
        ``other``'s boundary. Memory: ``other``'s edge grid, 1 B a row (and a
        cell) per thread, then the flat rows' images only.
        """
        from davinci import _kernel
        from davinci.settings import settings

        audit = self._haudit
        if audit.flat_partials >= PARTIAL_GIVE_UP:
            _refuse(self, 'partial boolean: given up on this read')
            return None
        rows = self._hier_rows()
        if bits is not None:
            bits = _kernel.p7_take(bits, rows)
        else:
            keep = audit.native.mask(rows)
            threads = int(settings.threads) if settings.threads is not None else 0
            try:
                # its hulls and holes as rings of their own: a keyhole cut's
                # landing on a sloped edge is rounded, and an image could be
                # related to that bend instead of to the edge
                bits = audit.impl.relate_images(*theirs.hull_and_hole_rings(), keep,
                                                threads=threads, wound=True)
                bits = _kernel.p7_take(bits, rows)
            except ValueError:
                _refuse(self, 'partial boolean: other not related')
                return None
        kept, flat, refused = audit.native.decide(rows, bits, negate=op == "not", share=MAX_FLAT_SHARE)
        if refused:
            _refuse(self, "partial boolean: most goes flat")
            if theirs is not None:
                audit.flat_partials += 1
            return None
        audit.flat_partials = 0
        part = self._hier_part_with(flat)
        if part is not None:
            from davinci._cpphier_cover import near_flat_leg

            part = (near_flat_leg(self, part, near, op) if near is not None
                    else part & other if op == "and" else part - other)
        _ANSWERED["__and__" if op == "and" else "__sub__"] += 1
        _ANSWERED["partial rows flat"] += int(flat.size)
        return self._hier_subset(kept, part)

    def _hier_tiles(self, rows, halo, partners=None, grow=None):
        """The kept rows' placed images, tile by tile.

        Parameters
        ----------
        rows : numpy.ndarray
            int64 kept rows.
        halo : int
            dbu: each tile also gathers the images within this of it.
        partners : numpy.ndarray, optional
            ``(n, 4)`` int64 closed boxes of the other layer's polygons: a
            tile none of them comes within ``halo`` of is skipped before
            its images are gathered, and each tile is handed the rows of
            those that do.
        grow : int, optional
            dbu, with ``partners``: an image pairs only when its box meets
            a partner box grown by this, so a tile gathers only the images
            in the grid cells such grown boxes meet (:func:`_reached_cells`)
            -- each once, though several cells find it.

        Yields
        ------
        tuple
            ``((x0, y0, x1, y1), boxes, near)``: the tile, half-open; the
            ``(k, 4)`` int64 boxes (top frame) of the images touching it
            grown by ``halo``; and the int64 rows of ``partners`` within
            ``halo`` of it, ascending (None without ``partners``). The tiles
            partition the images' box: first a grid of about twice as many
            tiles as the images' count needs at :data:`TILE_IMAGES` (so a
            gathering past the budget is rare); a tile past it is halved
            along its longer side while that side is over four halos.

        Notes
        -----
        Memory: one tile's boxes (32 B an image) at a time; an image within
        ``halo`` of two tiles is gathered by both. The partner boxes are
        bucketed by the native grid once (8 B an entry):
        a tile reads its own bucket, a halved tile its parent's, never
        every partner box.
        """
        from davinci import _kernel

        return _kernel.P7TileCursor(self._haudit.impl, self._haudit.native.mask(rows),
                                    self._haudit.native.images(rows), halo, partners,
                                    grow if _TILE_CELLS[0] else None, cap=TILE_IMAGES,
                                    cell_halos=CELL_HALOS, grid_side=CELL_GRID_SIDE)

    def _hier_tiled(self, name, other, args, kwargs):
        """A two-layer check of the kept rows, tile by tile, or None.

        Parameters
        ----------
        name : {"enclosed", "separation"}
            The check.
        other : Layer
            Its other layer.
        args, kwargs : tuple, dict
            The value and the options, as the deck wrote them.

        Returns
        -------
        Layer or None
            The edge-pair answer: per tile the flat route's check on the
            tile's images (with a halo) against ``other``, the pairs kept
            whose subject edge's midpoint lies in the tile; the flat part's
            own answer beside. None (counted) when a kept row is not a
            rectangle or the call is not one the plan reads.

        Notes
        -----
        WHY EXACT: a pair is decided by its subject polygon -- one image,
        the one its subject edge lies on -- and what lies within the check's
        reach of that edge (the other layer, and the images that may shield
        it). An image holding a point of the tile touches the tile, and
        everything within reach of its edges lies within reach plus the
        largest image of the tile: the halo. Each pair is kept by exactly
        one tile (half-open tiles, the midpoint in doubled coordinates); a
        twin pair of images is gathered and merged together, so it pairs
        once. A tile that no box of ``other``'s polygons comes within the
        halo of can hold no pair and is skipped unread; one where ``other``
        is sparse (a polygon per ``_FEW_PARTNERS`` images or fewer) goes to
        the check as the route's unmerged carrier, whose receiver merges
        only the images a partner reaches -- the route's own exact path.
        WHY: the flat route builds the whole layer's merged region
        and the check's edges at once (on SRAMBlocksTest_filled's 14.7 M
        contacts, 5.2 GB above the run for one ``enclosed``); here one
        tile's at a time (:data:`TILE_IMAGES`).
        """
        import math

        from davinci import _kernel
        from davinci._cppchecks import _FEW_PARTNERS, _pair_layer, plan_distance_check
        from davinci.cpproute import _answer_width, _key, _sync_threads, _width, count_route, region_of
        from davinci.layer import Layer

        if not isinstance(other, Layer) or getattr(other, "_lay_type", None) != "polygon":
            # the body's own error (a TypeError naming the check) or answer
            _refuse(self, f'{name} tiled: other not a polygon layer')
            return None
        plan = plan_distance_check(self, name, args, kwargs)
        if plan is None or plan.net_match != "any":
            _refuse(self, f'{name} tiled: options')
            return None
        rows = self._hier_present()
        if not self._haudit.native.rectangles(rows):
            _refuse(self, f"{name} tiled: a row not a rectangle")
            return None
        # the square metric reaches d * sqrt(2) along an axis
        reach = 2 * plan.d if plan.metric == "square" else plan.d
        halo = reach + 1 + self._haudit.native.max_span(rows)
        region = region_of(other)
        partner_boxes = None if plan.negative else _ring_boxes(*region.rings())
        by_rows = not plan.negative and _TILE_PARTNERS[0] and partner_boxes.shape[0] == region.count()
        _sync_threads()
        cursor = self._hier_tiles(rows, halo, partner_boxes, grow=reach + 2)
        sloped = math.isqrt(2 * plan.d * plan.d) + 2 if plan.metric == "square" else plan.d + 1
        part = region_of(self._hpart) if plan.negative and self._hpart is not None else None
        first, second, tiles = cursor.check(region, _key(self), plan, by_rows, plan.d + 1,
                                            sloped, _FEW_PARTNERS, _width(self._layout) == np.int64, part)
        _ANSWERED["tiles"] += tiles
        # THE TILES ARE DONE: their cursor (the audit's keep and partner boxes), the partner boxes and this
        # reader's region go before the flat part's check builds what it reads. 1.2.0's tiles were a generator
        # the loop had exhausted (_cpphier.py:2904-2917 at 7e98fa4d), so nothing of them was held there.
        del cursor, partner_boxes, region, part
        if self._hpart is not None and not plan.negative:
            first, second = _with_pairs(first, second, getattr(self._hpart, name)(other, *args, **kwargs))
        columns = _kernel.p7_pair_result(first, second, _answer_width(self._layout, first, second) == np.int64)
        _ANSWERED[f"{name} tiled"] += 1
        count_route(name)
        return _pair_layer(self, columns, plan.symmetric)

    def _hier_tile_pairs(self, name, other, args, kwargs, tile, found):
        """One tile's pairs of a two-layer check: those whose subject edge's midpoint it holds.

        Parameters
        ----------
        name : str
            The check.
        other : Layer
            Its other layer.
        args, kwargs : tuple, dict
            The value and the options.
        tile : tuple
            ``(x0, y0, x1, y1)``, half-open.
        found : numpy.ndarray
            ``(k, 4)`` int64, the image boxes within the halo of the tile.

        Returns
        -------
        tuple of numpy.ndarray
            ``(first, second)``, ``(n, 4)`` int64 each.

        Notes
        -----
        The tile goes to the check as the route's unmerged carrier
        (:class:`_ReachedRows`), so the check merges only the images a
        partner reaches -- or, past half of them, the whole tile (twins
        fold).
        """
        from davinci import _kernel
        from davinci.cpproute import _key

        carrier = _kernel.Region.from_rings(_key(self), *_box_rings(found), merge=False)
        layer = _ReachedRows.born("polygon", self, carrier, merged=False)
        first, second = _pair_columns(getattr(CppLayer, name)(layer, other, *args, **kwargs))
        return _kernel.p7_owned_pairs(first, second, tile)

    @property
    def sizes(self):
        """Uniform vertex counts without placing rings; mixed counts use the route.

        Returns
        -------
        numpy.ndarray
            The merged polygons' vertex counts in the route's row order.
        """
        from davinci._cpphier_polygons import sizes

        return sizes(self)

    def select(self, rows):
        """Retain hierarchy for an all-or-none row selection.

        Returns
        -------
        Layer
            The stored view for a uniform vertex-count predicate; arbitrary
            row selections retain the route's numbering and validation.
        """
        from davinci._cpphier_polygons import select

        return select(self, rows)

    # --------------------------------------------------------------- counts

    def _hier_count(self):
        """The merged polygons of the kept rows, without the flat region.

        Returns
        -------
        int
            Each kept row's occurrences, summed, when the audit met no twin
            and no tie (every image is then its own merged polygon);
            otherwise the distinct image boxes, counted tile by tile (twins
            and tied copies are one box on one spot, and one polygon).
        """
        rows = self._hier_present()
        audit = self._haudit
        stats = audit.impl.stats()
        if stats["twins"] == 0 and stats["ties"] == 0:
            return audit.native.images(rows)
        return self._hier_tiles(rows, 0).count()

    @property
    def size(self):
        """Polygons, counted from the stored rows when the flat region is not built.

        Returns
        -------
        int
            The merged polygon count: :meth:`_hier_count` plus the flat
            part's, or the route's count of a built region. A join's answer
            counts its rows, the route's way.
        """
        if not (self._hier_usable() and _PARTIAL[0]) or self._hjoin is not None \
                or _HANDLE_SLOT.__get__(self, CppLayer) is not None:
            return CppLayer.size.fget(self)
        part = 0 if self._hpart is None else int(self._hpart.size)
        _ANSWERED["size"] += 1
        return self._hier_count() + part

    def __len__(self):
        """Polygons, as :attr:`size`.

        Returns
        -------
        int
            The count.
        """
        return self.size

    def is_empty(self):
        """Whether the layer holds no polygon, without the flat region.

        Returns
        -------
        bool
            True when no kept row is placed anywhere and the flat part is
            empty; a join's answer asks its rows, the route's way.
        """
        if not (self._hier_usable() and _PARTIAL[0]) or self._hjoin is not None \
                or _HANDLE_SLOT.__get__(self, CppLayer) is not None:
            return CppLayer.is_empty(self)
        rows = self._hier_present()
        if self._haudit.native.has_images(rows):
            return False
        return self._hpart is None or self._hpart.is_empty()

    # ------------------------------------------------------ distance checks

    def _hier_subject_rows(self, reach=0, with_part=True):
        """The context pass's subject: the kept rows, then the flat part's polygons.

        Parameters
        ----------
        reach : int, optional
            The pass's reach in dbu.
        with_part : bool, optional
            False leaves the flat part out (a check it answers apart).

        Returns
        -------
        tuple or None
            ``(hier, rows)``: the placement columns and the row columns,
            the flat part's merged polygons appended as rows of the top
            cell; None (counted) when the placements are not taken or a
            loose flat-part polygon (:func:`_loose_ring_boxes`) has more
            than :data:`TOUCH_BUDGET` row images within reach of its box --
            a seal frame, whose box is the chip. A seal ring's diagonal
            corner bars reach nothing and are taken.
        """
        from davinci import _kernel, _cpphier_tables
        from davinci.cpproute import region_of

        core = self._hbase._layout
        codes = _cpphier_tables.variant_codes(core)
        hier = _cpphier_tables.placement_columns(core, codes)
        if hier is None or len(hier["tops"]) != 1:
            _refuse(self, 'placements not taken')
            return None
        hier = _untied(hier)
        rows = self._hier_present()
        got = _gather_rows(self._hbase, rows, _kernel.p7_take(self._haudit.cells, rows))
        part = None if self._hpart is None or not with_part else region_of(self._hpart)
        if part is not None and not part.is_empty():
            # ONE RING A POLYGON, merged back where the pass reads it: the
            # cuts end on vertices, so no hole's landing bends a sloped edge
            exported = part.vertex_keyhole_rings(KEYHOLE_WORK)
            if exported is None:
                _refuse(self, 'a flat-part polygon with too many sloped holes')
                return None
            x, y, sizes = exported
            loose = _loose_ring_boxes(x, y, sizes)
            if loose.shape[0]:
                keep = self._haudit.native.mask(rows)
                grown = _kernel.p7_grown_boxes(loose, reach)
                found = self._haudit.impl.placed_rows_touching(grown, keep, cap=TOUCH_BUDGET)
                if found.shape[0] > TOUCH_BUDGET:
                    _refuse(self, 'a flat-part polygon reaching too far')
                    return None
            # THE FLAT PART IS THE TOP CELL'S OWN: its polygons are merged
            # and touch no clean row, so each is one whole subject polygon
            top = int(hier["tops"][0])
            width = got["x"].dtype
            got = {"x": _kernel.p7_concat((got["x"], x), wide=width == np.int64),
                   "y": _kernel.p7_concat((got["y"], y), wide=width == np.int64),
                   "sizes": _kernel.p7_concat((got["sizes"], sizes)),
                   "cell": _kernel.p7_concat((got["cell"], _kernel.p7_constant(sizes.shape[0], top)))}
        return hier, got

    def _hier_pairs(self, name, other, args, kwargs):
        """``space`` or ``enclosed`` on the context pass, or None for the flat route.

        Parameters
        ----------
        name : {"space", "enclosed"}
            The check.
        other : Layer or None
            The enclosing layer of ``enclosed``.
        args, kwargs : tuple, dict
            The value and the options, as the deck wrote them.

        Returns
        -------
        Layer or None
            The flat edge-pair answer (``space`` symmetric, each pair once);
            None (counted) when the call, the operands or the pass are not
            ones taken here.

        Notes
        -----
        The shared parser supplies every scalar option. The pass refuses
        the square metric and a net constraint; ``enclosed`` refuses whole edges and a
        projection window, which read a partner edge's whole length and
        the pass hands it the metal clipped near each via. The reach is d
        plus one dbu. The pass is built per call and freed with it:
        the index, the cells' own shapes and their contexts (about the
        stored rows' size plus the distinct contexts), never a flat copy.
        """
        from davinci import _kernel
        from davinci._cppchecks import _pair_layer, plan_distance_check
        from davinci.cpproute import _answer_width, count_route

        plan = plan_distance_check(self, name, args, kwargs)
        if plan is None or plan.net_match != "any" or plan.metric == "square" \
                or (name == "enclosed" and (plan.whole_edges or plan.min_projection
                                            or plan.max_projection >= 0)):
            _refuse(self, f'{name}: options')
            return None
        # AN ENCLOSED PAIR IS ONE SUBJECT POLYGON'S AND THE OTHER LAYER'S:
        # the flat part answers itself on the flat route, beside the pass
        subject = self._hier_subject_rows(plan.d + 1, with_part=name == "space")
        if subject is None:
            return None
        hier, rows = subject
        intruder = self._hier_intruder_rows(other, hier) if name == "enclosed" else \
            {"x": rows["x"][:0], "y": rows["y"][:0], "sizes": _kernel.p7_constant(0, 0),
             "cell": _kernel.p7_constant(0, 0)}
        if intruder is None:
            return None
        answer = _run_pass(name, hier, rows, intruder, plan)
        if answer is None:
            return None
        first, second = answer
        if name == "enclosed" and self._hpart is not None:
            first, second = _with_pairs(first, second,
                                        self._hpart.enclosed(other, *args, **kwargs))
        columns = _kernel.p7_pair_result(first, second, _answer_width(self._layout, first, second) == np.int64)
        _ANSWERED[name] += 1
        count_route(name)
        return _pair_layer(self, columns, plan.symmetric)

    def _hier_intruder_rows(self, other, hier):
        """The enclosing layer's stored rows, for ``enclosed``'s pass.

        Parameters
        ----------
        other : Layer
            The enclosing layer.
        hier : dict
            The placement columns (their top owns no read row).

        Returns
        -------
        dict or None
            The row columns of ``other``'s product read when it is a plain
            deep read of this layout; else its flat merged region's rings
            as rows of the top cell (foreign geometry every placement
            sees, which the pass clips near each subject shape); None
            (counted) when it is neither (another layout, edges, raw
            rows, rows in a variant frame).

        Notes
        -----
        A DERIVED ENCLOSING LAYER (``activ.join(mask) - digibnd``) has no
        stored rows; its flat region is what the flat route's check reads
        too. It is taken only when small (:data:`OTHER_BUDGET` polygons,
        :data:`OTHER_VERTICES` vertices): every placement sees it as
        foreign geometry, clipped and keyed per context, which costs more
        than the flat check once it is large.
        """
        from davinci import _kernel, _cpphier_tables
        from davinci._cppops import _kind, _raw
        from davinci.cpproute import region_of

        top = int(hier["tops"][0])
        source = object.__getattribute__(other, "_source") if type(other) is CppLayer else None
        if source is not None and _deep_polygon_read(source) \
                and source._layout is self._hbase._layout:
            rows = _cpphier_tables.driver_rows(source, "deep", _cpphier_tables.variant_codes(source._layout), top)
            if rows is not None:
                return rows
        if _kind(other) != "polygon" or _raw(other) \
                or object.__getattribute__(other, "_layout") is not self._hbase._layout:
            _refuse(self, 'enclosed: other not taken')
            return None
        try:
            region = region_of(other)
        except NotImplementedError:
            _refuse(self, 'enclosed: other not taken')
            return None
        # the counts first, so a region refused for its size is never exported
        # (its ring stream holds every ring vertex and more)
        exported = None
        if region.count() <= OTHER_BUDGET and region.vertex_count() <= OTHER_VERTICES:
            exported = region.vertex_keyhole_rings(KEYHOLE_WORK)  # no landing rounded (as the subject's part)
        if exported is None or exported[0].shape[0] > OTHER_VERTICES:
            # FOREIGN TO EVERY PLACEMENT, it is clipped and keyed in every
            # context: on SRAMBlocksTest_filled Cnt.c's 23,057 activ polygons
            # took 13.4 s there against 1.8 s on the flat route
            _refuse(self, 'enclosed: derived other too large')
            return None
        x, y, sizes = exported
        return {"x": x, "y": y, "sizes": sizes.astype(np.int64),
                "cell": _kernel.p7_constant(sizes.shape[0], top)}

    def space(self, *args, **kwargs):
        """``space`` on the context pass (see the module notes), or the flat route.

        Returns
        -------
        Layer
            The edge-pair answer.
        """
        if self._hier_usable() and _DISTANCE[0]:
            got = self._hier_pairs("space", None, args, kwargs)
            if got is not None:
                return got
        return CppLayer.space(self, *args, **kwargs)

    def enclosed(self, other, *args, **kwargs):
        """``enclosed`` on the context pass (see the module notes), or the flat route.

        Returns
        -------
        Layer
            The edge-pair answer.
        """
        got = self._cpp_empty_partner("enclosed", other, args, kwargs)
        if got is not None:
            return got
        if self._hier_usable() and _DISTANCE[0]:
            got = self._hier_pairs("enclosed", other, args, kwargs)
            if got is None and _PARTIAL[0]:
                got = self._hier_tiled("enclosed", other, args, kwargs)
            if got is not None:
                return got
        return CppLayer.enclosed(self, other, *args, **kwargs)

    def separation(self, other, *args, **kwargs):
        """``separation``, tile by tile over the kept rows (:meth:`_hier_tiled`), or the flat route.

        Returns
        -------
        Layer
            The edge-pair answer.
        """
        got = self._cpp_empty_partner("separation", other, args, kwargs)
        if got is not None:
            return got
        if self._hier_usable() and _DISTANCE[0] and _PARTIAL[0]:
            got = self._hier_tiled("separation", other, args, kwargs)
            if got is not None:
                return got
        return CppLayer.separation(self, other, *args, **kwargs)


class HierCppEdges(CppLayer):
    """``to_edges()`` of a :class:`HierCppLayer` whose kept rows are rectangles, deferred.

    Notes
    -----
    WHAT IT HOLDS: the polygon layer (``_esrc``), the edge filters applied
    since (``_esteps``, each ``(name, args)``), and which axis classes of
    the kept rectangles' edges those filters left (``_eaxes``: ``"h"``,
    ``"v"``). Every edge of a rectangle's image is horizontal or vertical,
    and the images touch neither each other (but identical twins, which
    merge into one) nor the flat part, so the merged edges are the
    rectangles' own beside the part's. An exact absolute ``with_angle`` /
    ``without_angle`` of 0 or 90 degrees narrows the classes without
    reading an edge. Once no class is left, the layer IS the same filters
    on the flat part's edges alone.

    ANYTHING ELSE -- a read of its rows, ``output``, another filter --
    first makes it the route's own answer of the recorded chain (``to_edges``
    of the polygon layer's flat region, or of the flat part alone when no
    class is left, then each filter in turn) and takes that layer's state.
    The deck's angle checks (``cont.to_edges().without_angle(0, True)
    .without_angle(90, True)``) so never build a contact layer's edges.
    """

    __slots__ = ("_esrc", "_esteps", "_eaxes")

    @classmethod
    def over(cls, source, steps, axes):
        """A deferred edge layer.

        Parameters
        ----------
        source : HierCppLayer
            The polygon layer whose edges these are.
        steps : tuple
            The ``(name, args)`` edge filters applied since ``to_edges``.
        axes : frozenset
            The kept rectangles' edge classes still in (``"h"``, ``"v"``).

        Returns
        -------
        HierCppEdges
            The layer, nothing built.
        """
        obj = cls.born("edge", source, None)
        for name, value in (("_esrc", source), ("_esteps", steps), ("_eaxes", axes)):  # loop-ok: three
            object.__setattr__(obj, name, value)
        return obj

    @property
    def _handle(self):
        """The route's edge set, made on first read (:meth:`_hier_settle`).

        Returns
        -------
        davinci._kernel.Edges or None
            The edges; None once the layer is forgotten.
        """
        if _HANDLE_SLOT.__get__(self, CppLayer) is None and self._esrc is not None:
            self._hier_settle()
        return _HANDLE_SLOT.__get__(self, CppLayer)

    @_handle.setter
    def _handle(self, value):
        """Set the route's handle slot.

        Parameters
        ----------
        value : davinci._kernel.Edges or None
            The edges, or None to forget them.
        """
        _HANDLE_SLOT.__set__(self, value)

    def __getattr__(self, name):
        """Become the route's answer first, then read an unset Layer slot.

        Parameters
        ----------
        name : str
            The attribute normal lookup did not find.

        Returns
        -------
        object
            The slot's value: the route's answer may hold it already (a
            reference's ``_index_ref``); otherwise the route materialises
            it, as for any of its layers.
        """
        from davinci.cpproute import _SLOTS

        if name in _SLOTS and object.__getattribute__(self, "_esrc") is not None:
            self._hier_settle()
            try:
                return object.__getattribute__(self, name)
            except AttributeError:
                pass
        return CppLayer.__getattr__(self, name)

    def _hier_settle(self):
        """Become the route's answer of the recorded chain, state and all.

        Notes
        -----
        The base is the polygon layer itself while a class of the kept
        rectangles' edges is still in, otherwise its flat part (or nothing);
        the route answers ``to_edges`` of it and then each recorded filter,
        and this layer takes every slot of that answer.
        """
        from davinci import _kernel
        from davinci._cppmeets import _UNKEPT_READ
        from davinci.cpproute import _copy_slots, _key

        source, steps, axes = self._esrc, self._esteps, self._eaxes
        if axes and _TRANSIENT_REGION[0] and source._hjoin is None \
                and _HANDLE_SLOT.__get__(source, CppLayer) is None \
                and (source._hrows is not None or source._hwhole is None or _UNKEPT_READ[0]):
            # A SUBSET'S FLAT REGION, MADE FOR ITS EDGES ALONE, is not kept:
            # nothing else may ever read it (every per-row answer here reads
            # the rows), and the edges are a copy of their own. On
            # caravel_180056c6 (GF180 CO.6b) main_contact = contact - sramcore
            # kept 13.59 M squares (112.5 B each) for the table only to take
            # their edges. A later reader of the region projects it again.
            # A view of a whole read shares the read's region when it has
            # one, and otherwise reads one made for it (_cppmeets).
            base = CppLayer.born("polygon", source, source._hier_flat_region())
        elif axes:
            base = source
        elif source._hpart is not None:
            base = source._hpart
        else:
            base = CppLayer.born("polygon", source, _kernel.Region.empty(_key(source)))
        layer = CppLayer.to_edges(base)
        for name, args in steps:  # loop-ok: the recorded filters
            layer = getattr(layer, name)(*args)
        layer = CppLayer.adopt(layer)
        for name in ("_esrc", "_esteps", "_eaxes"):  # loop-ok: three slots
            object.__setattr__(self, name, None)
        _copy_slots(layer, self)
        for name in ("_handle", "_mhandle", "_rings", "_source"):  # loop-ok: the route's slots
            slot = CppLayer.__dict__[name]
            slot.__set__(self, slot.__get__(layer, CppLayer))

    def _cpp_angle(self, name, args, negate):
        """An absolute 0 / 90 degree edge filter narrows the deferred classes.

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
            A :class:`HierCppEdges` for an exact absolute 0 or 90 degree
            filter; the route's answer (the chain made first) otherwise.
        """
        from davinci._cppops import edge_angle

        source = self._esrc
        if source is None or not source._hier_usable():
            return CppLayer._cpp_angle(self, name, args, negate)
        selector = edge_angle(args)
        if selector is None or not (selector[2] and selector[3]) or selector[0] not in (0.0, 90.0):
            return CppLayer._cpp_angle(self, name, args, negate)
        axis = frozenset("h" if selector[0] == 0.0 else "v")
        axes = self._eaxes - axis if negate else self._eaxes & axis
        _ANSWERED[name] += 1
        return HierCppEdges.over(source, self._esteps + ((name, args),), axes)

    def _cpp_length(self, name, bounds, negate):
        """A length filter that keeps no side of any kept rectangle empties the deferred classes.

        Parameters
        ----------
        name : str
            The command (``with_length`` / ``without_length``).
        bounds : tuple
            Its bounds, as the deck wrote them.
        negate : bool
            The ``without_length`` form.

        Returns
        -------
        Layer
            ``davinci._cppmeets.deferred_length``'s answer -- the same
            filters on the flat part's edges alone, still deferred -- or the
            route's (the chain made first).
        """
        from davinci._cppmeets import deferred_length

        answer = deferred_length(self, name, bounds, negate)
        return CppLayer._cpp_length(self, name, bounds, negate) if answer is None else answer

    def _invalidate(self):
        """Forget this layer and its deferred chain.

        Returns
        -------
        None
            Nothing; the layer answers nothing afterwards.
        """
        for name in ("_esrc", "_esteps", "_eaxes"):  # loop-ok: three slots
            object.__setattr__(self, name, None)
        CppLayer._invalidate(self)

    def forget(self):
        """Release this layer; one never made goes as it is.

        Returns
        -------
        bool or None
            True for a layer released before anything was built; otherwise
            the route's ``forget``.
        """
        if self._esrc is not None:
            self._invalidate()
            return True
        return CppLayer.forget(self)


_flatlog.wrap_classes((HierCppLayer, HierCppEdges))
