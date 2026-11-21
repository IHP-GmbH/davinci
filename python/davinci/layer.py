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
"""A layer, and the arrays it is made of.

WHAT A LAYER IS. One layer of one layout, held as struct-of-arrays: columns,
not objects. Every column is a numpy array VIEWING the engine's own buffer --
no copy is taken, which is the whole reason the engine stores geometry this
way.

WHAT A LAYER IS NOT. It carries no counts. A count is the length of a column
and can be asked for at any time; baking one into the read made the read
report on itself, and made `read_layer` look like it returned "what I just
read" when the numbers actually describe the whole layer.

Cells are not here either. Which cells carry geometry is a property of the
DESIGN, not of a layer's geometry -- it lives in the layout's own cell
structure, which a layer read updates.

THE TYPES. `lay_type` says what the layer holds, and it is the only
thing that decides what the layer will hand out:

    "polygon"     polygons. Every geometry layer read from a layout is this.
    "edge"        edges, as a derived layer.
    "edge_pair"   edge pairs, as produced by a two-edge check.
    "text"        labels. Read with read_labels().

Each has a "_ref" REFERENCE variant -- "polygon_ref", "edge_ref",
"edge_pair_ref", "text_ref": a layer that OWNS NO GEOMETRY and names rows
of a layer that does. `select(rows)` is what makes one, and the rows are
POSITIONS in the ultimate owning array -- a select OF a select is
flattened at construction, so a reference is always one hop from the
geometry however many commands produced it.

THERE IS NO MATERIALIZATION, ONLY ACCESS (user decision, 2026-08-24). A
reference's `x`, `y` and `offsets` ARE the owner's columns, the same
objects, never copied; `sizes`, `starts` and the polygon columns are
gathered to the reference's own rows so that row i is row i everywhere;
and the vertices themselves are gathered ONLY inside a kernel call
(`row_vertices`), for the length of that call, proportional to the answer
rather than to the layer.

A layer's TYPE IS PART OF ITS IDENTITY: layer 63/0 read as geometry and 63/0
read as labels are two different layers, with two ids and two sets of tables.
They used to share one, which meant forgetting the geometry destroyed the
labels.

A POLYGON LAYER STORES VERTICES, NOT EDGES. One ragged stream -- `x`, `y`
and `sizes` -- where polygon i owns `sizes[i]` consecutive vertices in ring
order, first point NOT repeated. The ring closes implicitly, so a polygon's
vertex count IS its edge count.

The edges are BUILT when something asks (`edges()`), never stored. Storing
them writes every interior vertex twice and needs an owner column beside
them: 24 bytes per edge at int32 against 8 per vertex.

THERE ARE NO PER-EDGE DERIVED COLUMNS. `edge_info` held two -- a length
and an orthogonality flag -- and was removed on 2026-08-22: nothing read
it. Not a deck in any of the three PDK repos, not the C++ core, not one
line of the package; every reader was a test of the column itself. Its
`length` was also Chebyshev, `max(|dx|, |dy|)`, while being documented as
"the edge's length" in three places -- a 3-4-5 edge reported 4 -- so what
was being carried for every edge of every layer was both unused and
misleading. The per-POLYGON facts it was computed alongside (`ortho`,
`ring`) stay; see `_build_polygon_facts`.

`edge_array` still raises on a polygon layer: an `edge` layer is a different
thing, produced by an operation, and a check written against edges must not
silently run on the outlines of polygons.
"""
from __future__ import annotations

from davinci._command_bodies import layer as _layer_bodies

import numpy as np

__all__ = ["Layer", "PolygonArray",
           "EdgeArray", "EdgePairArray", "TextArray", "LAYER_TYPES",
           # RE-EXPORTED from davinci.flatweight, which they moved to on
           # 2026-09-04. Named here because pyflakes does not read
           # `# noqa` and the battery runs pyflakes: an `__all__` entry
           # is what tells it a re-export is a use, not a dead import.
           "flat_multiplicity", "flat_area_weight",
           "weighted_flat_totals"]

# The imports below sit after ``__all__`` rather than above it, which
# is why they carry E402; the order is load-bearing.
from davinci.arrays import (PolygonArray,  # noqa: E402,F401
                            EdgeArray, EdgePairArray, TextArray)
from davinci.builders import PolygonBuildMixin  # noqa: E402
from davinci.checks import DistanceChecksMixin  # noqa: E402
from davinci.conversions import EdgePairConversionMixin  # noqa: E402
from davinci.drcexpr import DrcExprMixin  # noqa: E402
from davinci.density import DensityMixin  # noqa: E402
from davinci.evaluate import PropertyCommandsMixin  # noqa: E402
from davinci.measure import MeasureMixin  # noqa: E402
from davinci.interactions import InteractionMapMixin  # noqa: E402
from davinci.selects import RowSelectsMixin  # noqa: E402
from davinci.splitsel import SelectSplitMixin  # noqa: E402
from davinci.rawreport import RawReportMixin  # noqa: E402

LAYER_TYPES = ("polygon", "edge", "edge_pair", "text",
               "polygon_ref", "edge_ref", "edge_pair_ref", "text_ref")


# ---------------------------------------------------------- multiplicity
#
# HOW MANY TIMES EACH CELL APPEARS IN THE FLAT PROJECTION. It is a
# fact about the DESIGN's placements and nothing else -- not about a
# layer's geometry, and not about any merge -- so it belongs beside
# the layer that can answer it rather than inside the operation that
# happened to want it first.
#
# It is what lets a stored layer say what its flat projection WOULD
# hold without flattening anything: 97,482 rows reporting 8,844,659
# polygons, in integer arithmetic, where a bug in the flattener
# cannot make the two agree.


def flatten_plan(core):
    """Build the hierarchy plan from compiled columns.

    Returns
    -------
    dict
        Native-backed views, parameters and a placement-tree handle.
    """
    from davinci._port_p8_cmds import native_plan

    return native_plan(core)


def flatten_plan_reference(core):
    """Compatibility spelling of the native hierarchy-plan interface.

    Returns
    -------
    dict
        The same plan as ``flatten_plan``; no independent oracle is retained here.
    """
    return flatten_plan(core)


def _host_array(column):
    """A column, or a slice of one, as a numpy array on the host.

    Parameters
    ----------
    column : numpy.ndarray or sequence
        A stored column (a view of engine memory) or a generated one.

    Returns
    -------
    numpy.ndarray
        The values, without a copy where the column is one already.
    """
    return np.asarray(column)


# THE FLAT WEIGHTING, split out on 2026-09-04 to stay under the
# style gate's 3500-line cap -- see flatweight.py. Re-exported here
# because both the package and the test tree import these from
# `davinci.layer`, and a move is not a reason to break that.
from davinci.flatweight import (flat_multiplicity,  # noqa: E402
                                flat_area_weight,
                                weighted_flat_totals)


def _take_rows(col, idx, ix):
    """One column of a per-row table, restricted to some rows.

    Parameters
    ----------
    col : numpy.ndarray or None
        The column. None passes through -- a fact that has not been
        computed yet is still not computed for a subset of it.
    idx : numpy.ndarray
        The rows (unused: ``ix`` is read).
    ix : numpy.ndarray
        The same rows, as the column is indexed.

    Returns
    -------
    numpy.ndarray or None
        The column's rows, at its own width.
    """
    from davinci._kernel import facade_column

    return None if col is None else facade_column(col, rows=ix)


def _gather_polygons(cols, idx, base=None):
    """A PolygonArray's columns, gathered to a reference's rows.

    Parameters
    ----------
    cols : PolygonArray or None
        The owner's per-row columns.
    idx : numpy.ndarray
        Row positions to keep.
    base : StoredLayer, optional
        Live owner record for deriving deferred facts after its Layer is gone.

    Returns
    -------
    PolygonArray or None
        The same four columns, one row per referenced row.

    Notes
    -----
    SMALL COLUMNS ONLY. These are four per-row facts; the vertices they
    describe stay with the owner and are never copied here. Gathering
    them is what makes row i of a reference row i in everything the
    reference hands out.
    """
    if cols is None:
        return None
    ix = np.asarray(idx)
    out = PolygonArray(_take_rows(cols.cell_trans_id, idx, ix),
                       _take_rows(cols.vertex_count, idx, ix),
                       _take_rows(cols._ortho, idx, ix),
                       _take_rows(cols._ring, idx, ix))
    if cols._facts is not None:
        out.defer_facts(lambda: _gather_polygon_facts(cols, idx, ix, base))
    return out


def _gather_polygon_facts(cols, idx, ix, base):
    """Derive selected polygon facts from storage the reference keeps alive.

    Returns
    -------
    tuple of numpy.ndarray
        Native-backed orthogonal and repeated-vertex flags.
    """
    from davinci._kernel import facade_gather_rings

    if base is None:
        return _take_rows(cols.ortho, idx, ix), _take_rows(cols.ring, idx, ix)
    return _facts_of_columns(*facade_gather_rings(base.x, base.y, base.sizes, ix))


def _polygon_facts(ref):
    """A layer's per-polygon ``ortho`` and ``ring`` columns, vectorized.

    Parameters
    ----------
    ref : weakref.ref
        The layer, whose vertices view memory the layout may release.

    Returns
    -------
    tuple of numpy.ndarray
        See :func:`_facts_of_columns`.

    Raises
    ------
    RuntimeError
        When the layer is gone -- its vertices with it.
    """
    layer = ref()
    if layer is None or layer._x is None:
        # NEVER FROM FREED MEMORY: a read layer's vertices view the
        # engine's buffers, which a dropped or forgotten layer no longer
        # owns -- the same rule `_invalidate` enforces for every accessor.
        raise RuntimeError(
            "polygon facts asked of a layer that is gone or was forgotten "
            "-- read them from a live layer")
    return _facts_of_columns(layer._x, layer._y, layer._sizes,
                             layer._offsets)


def _facts_of_columns(x, y, sizes, off):
    """Compute polygon flags in one compiled column call.

    Returns
    -------
    tuple of numpy.ndarray
        Orthogonal-edge and repeated-vertex flags backed by native buffers.
    """
    from davinci._kernel import facade_polygon_facts

    return facade_polygon_facts(x, y, sizes)


def layer_state_names(cls=None):
    """Every state name a Layer slot copier transfers, in a safe order.

    Parameters
    ----------
    cls : type, optional
        A Layer class whose own slots are included too; :class:`Layer`
        when omitted.

    Returns
    -------
    tuple of str
        Each slot of :class:`Layer` and its mixins once, ``_layout``
        first; the id slots by their PROPERTY names (``_lay_id``, not the
        slot behind it) and the claim store not at all.

    Notes
    -----
    A COPY OF A LAYER'S STATE IS A NEW CLAIM. Copied through the
    property, the target claims the ids it now names, and the source's
    claims stay the source's until it dies; copied slot to slot, two
    layers would release a claim made once. ``_layout`` comes first so
    the target knows its store before its first id arrives.
    """
    held = {slot: name for name, slot in _CLAIMED_IDS.items()}
    names = ["_layout"]
    for klass in (cls or Layer).__mro__:  # loop-ok: class chain
        for slot in getattr(klass, "__slots__", ()):  # loop-ok: slot names
            name = held.get(slot, slot)
            if name not in names and name not in ("__weakref__",
                                                  "_claim_store"):
                names.append(name)
    return tuple(names)


def edges_known_merged(layer) -> bool:
    """Whether an edge layer's rows are known to be merged edges already.

    Parameters
    ----------
    layer : Layer
        Any layer, a hollow C++ answer included.

    Returns
    -------
    bool
        True when a merge made these rows, or they are a selection of
        rows a merge made (a subset of merged edges is merged edges);
        False when nothing says so, which only costs the merge again.

    Notes
    -----
    WHY A MARK OF ITS OWN. ``_clean`` speaks for polygon rows, and route
    edge answers carry it set for reasons of their own; a selector that
    trusted it would read split or repeated edges as they stand. This
    mark is set in exactly three places -- an edge merge's answer (either
    route), a selection of a marked layer, a materialised marked route
    answer -- and read raw, so an unset slot is False and the read does
    not materialise the layer.
    """
    try:
        return bool(object.__getattribute__(layer, "_edges_merged"))
    except AttributeError:
        return False


def mark_edges_merged(layer):
    """Record that an edge layer's rows are merged edges.

    Parameters
    ----------
    layer : Layer
        An edge layer an edge merge produced, or a selection of one.

    Returns
    -------
    Layer
        ``layer``, marked (see :func:`edges_known_merged`).
    """
    object.__setattr__(layer, "_edges_merged", True)
    return layer


def _kept_view(layer) -> bool:
    """Whether another layer keeps ``layer`` as its merged or flat view.

    Parameters
    ----------
    layer : Layer
        Any layer, a hollow C++ answer included.

    Returns
    -------
    bool
        The ``_kept_as_view`` mark, read raw: an unset slot (a hollow
        answer born before any view was made of it) is False, and the
        read does not materialise the layer.
    """
    try:
        return bool(object.__getattribute__(layer, "_kept_as_view"))
    except AttributeError:
        return False


def _is_narrow(column) -> bool:
    """Whether a coordinate column is held at int32.

    Parameters
    ----------
    column : numpy.ndarray or None
        A vertex column, or None on a layer that holds none.

    Returns
    -------
    bool
        True for an int32 column, read from its dtype without touching
        its values.
    """
    return column is not None and str(column.dtype) == "int32"


def _widened(column):
    """An int32 coordinate column at int64: the same values, a new buffer.

    Parameters
    ----------
    column : numpy.ndarray
        An int32 vertex column.

    Returns
    -------
    numpy.ndarray
        The column at int64. 8 bytes per value; exact, since every int32
        value is an int64 one.
    """
    from davinci._kernel import facade_column

    return facade_column(column, "int64")


def _run_promoted(layout) -> bool:
    """Whether a layout's run is int64 -- opened so, or promoted since.

    Parameters
    ----------
    layout : Layout or None
        The layout a layer belongs to; None for a layer that owns its
        columns outright.

    Returns
    -------
    bool
        True when the run's coordinate width is int64. A registry that
        names no width (a store with no file behind it) never promoted.
    """
    return getattr(layout, "coord_width", None) == "int64"


def _plan_at_run_width(plan, layout):
    """A flatten plan, or None when it predates its run's promotion.

    Parameters
    ----------
    plan : dict or None
        A plan from :func:`flatten_plan`, however it was kept: on a
        layer, or handed on from a command's receiver to its answer.
    layout : Layout or None
        The layout the plan describes.

    Returns
    -------
    dict or None
        ``plan`` when its placement columns are at the run's width;
        None when they are int32 and the run is int64, so the caller
        builds the plan again from the widened tables.

    Notes
    -----
    A plan computed while the run was int32 can be handed to a layer
    after a promotion widened it, and every transform through it then
    refuses the mixed width. One dtype test of one column per plan handed out; a run that never
    promotes keeps every plan.
    """
    if plan is None or not _is_narrow(plan.get("s_dx")):
        return plan
    return None if _run_promoted(layout) else plan


def keep_plan(layer, plan) -> None:
    """Give a layer the flatten plan it keeps.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The layer.
    plan : dict or None
        The plan (:func:`flatten_plan`); None clears the layer's.

    Notes
    -----
    The one place a plan is installed or handed on from one layer to the
    layer a command answers, so the rule stays in one spelling.
    """
    layer._plan = plan  # noqa: SLF001


def _record_at_run_width(record) -> None:
    """Widen a stored polygon record's int32 vertex columns, once.

    Parameters
    ----------
    record : StoredLayer or ReservedLayer
        The record a reference reads its owner's vertices from.

    Notes
    -----
    THE CALLER HAS ESTABLISHED THAT THE RUN IS INT64. A read record never
    reaches the copy: the layout rebinds it to the widened tables' own
    views at the promotion. A GENERATED record is copied here, and the
    copy replaces the record's columns, so every reference, the owner and
    every copy of the owner then share the one int64 column. A
    reservation (``ReservedLayer``) is left alone: its columns do not
    exist yet, and they are built at the run's width when first read.
    """
    from davinci.store import StoredLayer

    if not isinstance(record, StoredLayer):
        return
    if _is_narrow(record.x):
        record.x = _widened(record.x)
    if _is_narrow(record.y):
        record.y = _widened(record.y)


#: The three fields that name a registry record, each by the slot that
#: holds its value. A layer reads and writes them through properties
#: (:func:`_claimed_id`), so every write keeps the store's claim count.
_CLAIMED_IDS = {"_lay_id": "_lay_id_held",
                "_ref_base_id": "_ref_base_id_held",
                "_edge_owner_id": "_edge_owner_id_held"}


def _claim_store(layer):
    """The registry a layer's claims are counted in, resolved once.

    Parameters
    ----------
    layer : Layer
        Any layer, possibly one whose slots are not all set yet.

    Returns
    -------
    davinci.store.LayerStore or None
        The store recorded at the layer's first claim; else its layout's
        store, recorded now; None when the layer has neither, and then
        it never claims.

    Notes
    -----
    RECORDED, NOT RE-READ. ``_invalidate`` clears ``_layout`` after it
    clears the ids, and a layer that registers without a layout (a
    store builder's columns) is handed its store directly: the claims a
    layer made are released in the store they were made in, so the
    count stays exact whatever happens to ``_layout`` in between. A
    layer that names an id before any store is known records ``False``
    and stays outside the count for its life, so it can never release
    a claim it did not make.
    """
    try:
        store = object.__getattribute__(layer, "_claim_store")
    except AttributeError:
        store = None
    if store is None:
        try:
            layout = object.__getattribute__(layer, "_layout")
        except AttributeError:
            layout = None
        # `is None`, NEVER TRUTHINESS: an empty store has len() 0.
        store = getattr(layout, "store", None)
        object.__setattr__(layer, "_claim_store",
                           False if store is None else store)
    return None if store is False else store


def _claimed_id(slot):
    """A property over one id slot that keeps the store's claim count.

    Parameters
    ----------
    slot : str
        The slot holding the id (a value of :data:`_CLAIMED_IDS`).

    Returns
    -------
    property
        Reads the slot (AttributeError while unset, as a plain slot
        does, so a hollow layer still materialises on the read); a write
        claims the new id before it releases the old one, so writing an
        id over itself never lets the record go.

    Notes
    -----
    WHY A PROPERTY. Ids reach a layer from a dozen places -- a
    registration, a selection, a slot copy on materialisation and
    adoption -- and each of them writes
    the field by name (``object.__setattr__`` included, which honours a
    property). Counting in the field itself is the one place none of
    them can bypass. Cost: one dict update per write; nothing per row.
    """

    def get(self):
        """The id this field holds.

        Returns
        -------
        int or None
            The registry id.

        Raises
        ------
        AttributeError
            While the slot is unset.
        """
        return object.__getattribute__(self, slot)

    def put(self, value):
        """Hold ``value``, moving this layer's claim to it.

        Parameters
        ----------
        value : int or None
            The id to name, or None to name nothing.
        """
        try:
            old = object.__getattribute__(self, slot)
        except AttributeError:
            old = None
        if value is None and old is None:
            object.__setattr__(self, slot, None)
            return
        store = _claim_store(self)
        if value is not None:
            value = int(value)
            if store is not None:
                store.claim(value)
        object.__setattr__(self, slot, value)
        if old is not None and store is not None:
            store.release(old)

    return property(get, put)


class Layer(RowSelectsMixin, PolygonBuildMixin, DistanceChecksMixin,
            EdgePairConversionMixin, DrcExprMixin, DensityMixin,
            PropertyCommandsMixin, MeasureMixin, SelectSplitMixin,
            InteractionMapMixin, RawReportMixin):
    """One layer: its arrays, and what kind of thing it holds.

        layer = layout.read_layer(8, 0)
        layer.lay_type          -> "polygon"
        layer.size              -> polygons, because it is a polygon layer
        layer.polygon_array     -> the columns
        layer.edge_array        -> TypeError: a polygon layer has no edges
        layer.vertices_of(0)    -> the coordinates of polygon 0
        sel = layer.select(rows) -> a "polygon_ref" over those rows
        sel.x is layer.x        -> True: a reference copies no geometry

    THE ARRAYS ARE VIEWS OF ENGINE MEMORY. Nothing was copied, which is
    also why a reference into them is free: it is an index array, and the
    vertices stay exactly where the read put them.

    FORGET LIVES HERE, not on the layout, because a layer knows its own
    identity. `layout.forget_layer(63, 0)` could not say whether the polygons
    or the labels on 63/0 were meant; `layer.forget()` cannot be ambiguous.
    It RAISES on anything holding arrays -- see `forget`.
    """

    # __weakref__ is in the slots on purpose: the layout tracks live handles
    # WEAKLY so it can invalidate them without keeping them alive, and a
    # __slots__ class cannot be weakly referenced unless it says so. Without
    # it the layout would need strong references, and those plus the layer's
    # own back-reference would be a cycle that refcounting cannot break.
    __slots__ = ("_lay_type", "_layer", "_datatype", "_polygon_array",
                 "_edge_array", "_edge_pair_array", "_text_array",
                 "_x", "_y", "_sizes", "_offsets",
                 "_multiplicity", "_plan", "_flat_ratio", "_flat_view", "_cell_frames",
                 "_local_bbox", "_deep_bbox",
                 "_merged", "_lay_id_held", "_ref_base_id_held", "_index_ref",
                 "_edge_owner_id_held", "_claim_store",
                 "_net", "_net_frame", "_props", "_raw_rows", "_raw", "_deep_rows", "_in_cells",
                 "_clean", "_mview",
                 "_clean", "_mview", "_kept_as_view", "_edges_merged",
                 "_edge_variants", "_edge_resolved", "_layout", "_valid",
                 "__weakref__")

    # THE REGISTRY IDS, each a claim on the record it names: this layer's
    # own record, the record a reference reads rows of, and the polygon
    # owner a generated edge layer's `poly_id` counts. A generated record
    # lives exactly as long as some layer names it (`LayerStore.release`).
    # INVARIANT: a layer and the record its `_lay_id` names hold the SAME
    # coordinates -- every writer of `_lay_id` sets `_x`/`_y` and the record
    # together, and nothing rewrites `_x` on a registered layer afterwards.
    # `_at_run_width` relies on it: after a promotion it takes the record's
    # int64 columns in place of the layer's int32 ones, unread. A new writer
    # of `_x` on a registered layer must update its record too.
    _lay_id = _claimed_id(_CLAIMED_IDS["_lay_id"])
    _ref_base_id = _claimed_id(_CLAIMED_IDS["_ref_base_id"])
    _edge_owner_id = _claimed_id(_CLAIMED_IDS["_edge_owner_id"])

    def __del__(self):
        """Release the claims this layer holds as it dies.

        Notes
        -----
        THE OWNER'S FINALISER: the last layer naming a generated record
        takes the record with it (``LayerStore.release``), so a command's
        answer no longer outlives every layer that could read it. Reads
        the slots raw -- a hollow layer may have none set -- and never
        raises: a finaliser that fails at interpreter exit has nothing
        left to report to.
        """
        try:
            store = object.__getattribute__(self, "_claim_store")
        except AttributeError:
            return
        if store is None or store is False:
            return
        for slot in ("_lay_id_held", "_ref_base_id_held",  # loop-ok: three
                     "_edge_owner_id_held"):
            try:
                held = object.__getattribute__(self, slot)
            except AttributeError:
                continue
            if held is not None:
                try:
                    store.release(held)
                except Exception:  # noqa: BLE001 -- see the note above
                    return

    def __copy__(self):
        """A second layer over the same rows, holding its own claims.

        Returns
        -------
        Layer
            A layer of the same class sharing every slot's value -- the
            columns, the handles, the caches -- with each registry id
            CLAIMED again.

        Notes
        -----
        THE DEFAULT COPY WOULD DOUBLE-RELEASE. ``copy.copy`` of a slotted
        object copies the id slots as plain values, without a claim, so
        the copy's death gave back the original's claim and dropped a
        record the original still read. Copied through the id properties
        (:func:`layer_state_names`), each id is claimed once more, in the
        store the original's claims were made in (copied first). Slots
        a hollow C++ answer has not set yet stay unset on the copy, which
        materialises on its own first read. No geometry is copied: ~8
        bytes per slot and one count change per id.

        """
        cls = type(self)
        out = cls.__new__(cls)
        try:
            store = object.__getattribute__(self, "_claim_store")
        except AttributeError:
            store = None
        if store is not None:
            object.__setattr__(out, "_claim_store", store)
        for name in layer_state_names(cls):  # loop-ok: slot names
            try:
                value = object.__getattribute__(self, name)
            except AttributeError:
                continue
            object.__setattr__(out, name, value)
        return out

    def __init__(self, lay_type, layer, datatype,
                 polygon_array=None, edge_array=None, edge_pair_array=None,
                 text_array=None, layout=None):
        """Bind a layer's arrays and its type.

        Parameters
        ----------
        lay_type : str
            One of ``LAYER_TYPES``. A layer's TYPE IS PART OF ITS
            IDENTITY: 63/0 read as geometry and 63/0 read as labels are
            two different layers.
        layer, datatype : int
            Which layer.
        polygon_array, edge_array, edge_pair_array, text_array : object, optional
            The arrays this layer holds; which ones are set follows
            ``lay_type``.
        layout : Layout, optional
            The layout the arrays view.

        Raises
        ------
        ValueError
            For an unknown ``lay_type``.

        Notes
        -----
        The reference to the layout is STRONG, deliberately: a layer
        must not outlive the memory it views. The layout holds only
        weak references back, so this is not a cycle and a dropped
        layer dies at once.
        """
        if lay_type not in LAYER_TYPES:
            raise ValueError(
                f"lay_type must be one of {LAYER_TYPES}, got {lay_type!r}")
        self._lay_type = lay_type
        # RAGGED VERTICES -- the one annotation a polygon layer uses,
        # whether it was read from a file or produced by a flatten.
        self._x = self._y = self._sizes = None
        self._offsets = None
        self._multiplicity = None
        # THE FLATTEN PLAN AND THE FLATNESS RATIO DERIVED FROM IT, both
        # cached and both facts about the LAYOUT rather than about this
        # layer's geometry. They live here because the layout a layer
        # holds is the C object and has no `__dict__` to cache into.
        self._plan = self._flat_ratio = self._cell_frames = None
        # THE ROUTED FLAT COPY, built at most once. See
        # :func:`davinci.flatness.as_flat`.
        self._flat_view = None
        self._local_bbox = self._deep_bbox = None
        # EMPTY UNTIL A MERGE ASKS. Finding the interactions is a walk
        # over the whole hierarchy, so it is not something a read pays
        # for -- see `polygon_interactions_array`.
        self._interactions = self._lattice = None
        self._pair_frame_map = None
        self._halo_map = None
        self._groups = self._merged = None
        # THE REFERENCE FIELDS. `_lay_id` is this layer's registry id in
        # its layout's store, set when it registers and None until then;
        # a reference needs one to point AT. `_ref_base_id` and
        # `_index_ref` are what makes this layer a reference, and are
        # None on anything that owns its rows.
        self._lay_id = self._ref_base_id = self._index_ref = None
        # THE USER PROPERTY COLUMNS, None until `evaluate` or
        # `evaluate_nets` writes one. A read never carries them: the
        # reference's own note says GDS cannot spell a named property,
        # and davinci's reader is ruled not to read the numbered ones.
        self._props = None
        # THE POLYGON LAYER A GENERATED EDGE LAYER CAME FROM, by registry
        # id. Set only by `from_edge_array`; None everywhere else. The
        # report needs it to bounds-check `poly_id`, and the layer and
        # datatype cannot answer that question -- a join keeps its first
        # operand's numbers while owning its own, longer, polygon array,
        # so a lookup by those numbers finds the wrong owner.
        self._edge_owner_id = None
        # THE NET COLUMN. int64 per row, dense over one extraction, set
        # by `nets()`; None on every layer that carries none. It follows
        # a select, survives `merged`, and is dropped by every builder --
        # see `davinci.connectivity`. `_net_frame` goes with it: the cell
        # each net id of a DEEP extraction was resolved in, one table per
        # extraction, shared by reference (None when the ids are flat).
        self._net = None
        self._net_frame = None
        # THE RAW STATE. `_raw_rows` is the ring stream a GENERATING
        # command merged on its way out, kept so `raw()` can answer with
        # the rows as they were produced; None on every layer whose rows
        # nobody post-merged. `_raw` marks the layer `raw()` made: its
        # rows are read AS IS by every command, the reference's
        # `merged_semantics = false`. Neither travels: a select, a
        # boolean, a sizing of a raw layer is a fresh layer and, as in
        # the reference, a clean one -- only `join` keeps its left
        # operand's state.
        self._raw_rows = None
        self._raw = False
        # MERGED SEMANTICS. `_clean` says this layer's rows are ALREADY
        # merged polygons -- a boolean's, a merge's, a sizing's, a
        # generating command's, or a selection of any of those -- so a
        # command reads them as they are. `_mview` caches the merged
        # view every command reads off a layer that is not: a read
        # layer's rows as the file wrote them, a join, a flatten. See
        # `_merged_view`. Neither is consulted on a raw() layer, whose
        # rows are read AS IS by ruling.
        self._clean = False
        self._mview = None
        # A VIEW ANOTHER LAYER KEEPS -- its merged view or its flat view
        # -- which `forget()` leaves alone: see there.
        self._kept_as_view = False
        # EDGE ROWS KNOWN TO BE MERGED EDGES -- see `edges_known_merged`.
        self._edges_merged = False
        # DEEP-GENERATED: rows a command computed that still sit in
        # their cells' own frames, attributed by the variant column --
        # the merged output of a hierarchical layer is the first. The
        # flag is what keeps `flatness` from reading "generated" as
        # "already the flat projection".
        self._deep_rows = False
        # A deep answer a report writes in its cells rather than flat
        # (``StoredLayer.in_cells``); set by the producer, at birth.
        self._in_cells = False
        # THE PER-EDGE VARIANT COLUMN of a deep edge OWNER: rows a deep
        # edge command computed, coordinates still in cell frames, one
        # `cell_trans_id` per row. None on every other layer -- a flat
        # generated edge layer's rows are the projection and carry no
        # frame to name.
        self._edge_variants = None
        self._edge_resolved = False
        self._layer = int(layer)
        self._datatype = int(datatype)
        self._polygon_array = polygon_array
        self._edge_array = edge_array
        self._edge_pair_array = edge_pair_array
        self._text_array = text_array
        # A STRONG reference to the layout, deliberately: a layer must not
        # outlive the memory it views. The layout holds only WEAK references
        # back, so this is not a cycle and a dropped layer dies at once.
        self._layout = layout
        self._valid = True

    @classmethod
    def from_vertices(cls, layer, datatype, x, y, sizes,
                      polygon_array=None, layout=None, *, copy=False):
        """A polygon layer over a ragged vertex stream.

        Parameters
        ----------
        layer, datatype : int
            Which layer.
        x, y : array
            Vertices at the run width. Polygon i owns ``sizes[i]``
            consecutive rows, in ring order, first point NOT repeated.
        sizes : array
            Vertices per polygon -- and therefore edges per polygon,
            because the ring closes implicitly.
        polygon_array : PolygonArray, optional
            Per-polygon columns. Built empty-ish when absent, which is
            the flatten case: a flat polygon belongs to no variant.
        layout : Layout, optional
            The layout the arrays view, or None when this layer owns
            them outright.
        copy : bool, optional
            True to copy native buffers when this layer owns its rows on
            the C++ route. The default retains their owner. External arrays
            are always normalized to native storage.

        Returns
        -------
        Layer
            ``lay_type="polygon"``.

        Notes
        -----
        THE SAME SHAPE FOR BOTH SOURCES. A layer read from a file and a
        layer produced by flattening one differ in whose frame the
        coordinates are in, not in how they are held -- so they are one
        class, one lifecycle, and one set of accessors.

        ``layout=None`` means this layer OWNS its columns rather than
        viewing engine memory, which is what ``forget`` branches on.
        """
        from davinci import _kernel
        from davinci._port_p1_cmds import _column_width, store_polygon
        borrowed = not copy or layout is not None
        metadata = (polygon_array if layout is not None
                    else store_polygon(polygon_array))
        obj = cls("polygon", layer, datatype, polygon_array=metadata, layout=layout)
        from davinci.arrays.edge import native_column

        if not borrowed:
            x, y, sizes = _kernel.port_p1_rings((x, y, sizes), width=_column_width(x))
        obj._x, obj._y = native_column(x), native_column(y)
        obj._sizes = native_column(sizes)
        generated = (polygon_array is None
                     and layout is not None and hasattr(layout, "store"))
        if generated:
            from davinci.arrays import PolygonArray

            _offsets, frames, counts = _kernel.port_p1_metadata(obj._sizes)
            obj._polygon_array = PolygonArray(frames, counts)
        obj._build_polygon_facts()
        if generated:
            obj._register(layout.store, is_original=False)
        return obj

    @classmethod
    def from_edge_array(cls, source, edge_array):
        """Create and register one generated owning edge layer.

        Parameters
        ----------
        source : Layer
            The receiver the edges came from -- a polygon layer whose
            boundaries were copied, an edge layer a command derived new
            edges from, or an edge-pair layer one side of every pair
            was taken from. It supplies the layout, the layer and
            datatype, and the coordinate width the payload must match.
        edge_array : EdgeArray
            Completed five-column edge payload.

        Returns
        -------
        Layer
            A registered ``lay_type="edge"`` owner with a fresh id.

        Raises
        ------
        TypeError
            If the source/payload kinds or coordinate widths disagree.
        NotImplementedError
            If the source has no layout registry.
        """
        if not isinstance(source, Layer) or not isinstance(edge_array, EdgeArray):
            raise TypeError("from_edge_array needs a Layer and an EdgeArray")
        if source.lay_type.removesuffix("_ref") not in ("polygon", "edge",
                                                        "edge_pair"):
            source._require("polygon")
        if source.coord_dtype != _public_coord_width(
                edge_array.dtype, "the generated edge width"):
            raise TypeError("generated edges must retain the source coordinate width")
        if source._layout is None:
            raise NotImplementedError(
                "generated layers register at birth, but the source has no "
                "layout registry")
        from davinci._port_p1_cmds import store_edges

        obj = cls("edge", source.layer, source.datatype,
                  edge_array=store_edges(edge_array),
                  layout=source._layout)
        obj._register(source._layout.store, is_original=False)
        # WHICH POLYGON LAYER `poly_id` COUNTS ROWS OF. Carried by id
        # rather than re-derived later from the layer and datatype: those
        # are inherited from the source and a generated source does not
        # own the registry slot they name. A join keeps its first
        # operand's numbers while owning a longer polygon array of its
        # own, so the lookup finds the ORIGINAL layer and every id past
        # its last row looks out of range.
        # The source is one of FOUR things, per this method's own
        # docstring, and each answers the question differently. Taking
        # `source.lay_id` unconditionally is right for only the first.
        #
        #   an owning POLYGON layer  -> its own registry id
        #   a polygon REFERENCE      -> the id of the layer it references
        #   an EDGE layer            -> whatever polygon owner IT carries
        #   an EDGE-PAIR layer       -> the pair layer itself, or the one
        #                               a pair reference resolves through
        #
        # The fourth is not a polygon owner at all: an edge taken from a
        # pair has no polygon, its `poly_id` is the PAIR's row, and the
        # report attributes it to the top cell the way it attributes the
        # pair (`_generated_edge_report_arrays`). A reference's rows are
        # the base's, so its id is the base's, as for a polygon.
        #
        # A reference owns no registry slot, so `lay_id` is None for one,
        # and the base is the correct answer rather than merely the
        # available one: a reference's `poly_id` values index the BASE's
        # polygon array, not the reference's own row space. Measured on a
        # two-polygon layer referenced down to its second row -- the
        # generated edges carry poly_id 1, the base's index, not 0.
        #
        # An edge source has no polygon array of its own at all, so its
        # `lay_id` names the wrong kind of layer entirely; the polygon
        # owner it was given at birth is the one to pass along.
        #
        # Both were found in one GF180 deck run:
        # `ndmy.area(15_000, None).to_edges()` for the reference case and
        # `de3_ndmy_area.join(de3_l1)` for the edge case, each reporting
        # `'NoneType' object has no attribute 'cell_trans_id'` -- the
        # fallback had resolved a layer owning no polygon array.
        if source.lay_type.removesuffix("_ref") == "edge":
            obj._edge_owner_id = source._edge_owner_id
        else:
            obj._edge_owner_id = source.lay_id
            if obj._edge_owner_id is None:
                obj._edge_owner_id = source._ref_base_id
        return obj

    @classmethod
    def from_edge_pairs(cls, source, edge_pair_array):
        """Create and register one generated owning edge-pair layer.

        Parameters
        ----------
        source : Layer
            The receiver the check ran on -- a polygon or an edge layer,
            owner or reference. It supplies the layout, the layer and
            datatype, and the coordinate width the pairs must match.
        edge_pair_array : EdgePairArray
            The eight endpoint columns and the per-pair symmetric flag.
            The native pair rows that own those columns are accepted too:
            they offer the same column interface.

        Returns
        -------
        Layer
            A registered ``lay_type="edge_pair"`` owner with a fresh id.

        Raises
        ------
        TypeError
            If the source is not a Layer, the payload is not an
            EdgePairArray, or the widths disagree.
        NotImplementedError
            If the source has no layout registry.

        Notes
        -----
        THE THIRD TWIN, beside ``from_rings`` and ``from_edge_array``,
        down to the argument order and the refusals: a generated layer
        registers AT BIRTH under a fresh id, so a select over a check's
        answer can build a reference that resolves through the store.
        Every one of the two-edge checks ends here, and nothing else
        produces an edge-pair layer.

        A PAIR CARRIES NO CELL. The command surface is flat, so the rows
        a check runs on are already the flat projection and the pairs
        sit in the top cell's frame; the report attributes them there.
        """
        from davinci import _kernel

        if not isinstance(source, Layer) or not isinstance(
                edge_pair_array, (EdgePairArray, _kernel.PairRows)):
            raise TypeError("from_edge_pairs needs a Layer and an EdgePairArray")
        if source.coord_dtype != _public_coord_width(
                edge_pair_array.dtype, "the generated edge-pair width"):
            raise TypeError(
                "generated edge pairs must retain the source coordinate width")
        if source._layout is None:
            raise NotImplementedError(
                "generated layers register at birth, but the source has no "
                "layout registry")
        from davinci._port_p1_cmds import store_pairs

        obj = cls("edge_pair", source.layer, source.datatype,
                  edge_pair_array=store_pairs(edge_pair_array),
                  layout=source._layout)
        obj._register(source._layout.store, is_original=False)
        return obj

    def _host_offsets(self) -> bool:
        """Build the native exclusive size scan.

        Returns
        -------
        bool
            True once ``_offsets`` views its native buffer.
        """
        from davinci._kernel import facade_offsets

        self._offsets = facade_offsets(self._sizes)
        return True

    def _build_polygon_facts(self) -> None:
        """Derive the offsets now, and the per-POLYGON facts on first read.

        Notes
        -----
        Three things have a consumer: the ragged `_offsets` every
        accessor indexes through -- built here, now -- and `ortho` per
        polygon and `ring`, whether the outline encloses a hole, which
        :func:`_polygon_facts` derives the first time either is read
        (``PolygonArray.defer_facts``).

        WHO THE DEFERRAL HOLDS depends on whose memory the vertices are.
        A layer that views the layout's buffers (``_layout`` set) is held
        WEAKLY, so the deferral keeps nothing alive the layout would free.
        A layer that OWNS its columns (``_layout`` None: a store record's
        rows, a flattened layer) hands the deferral the columns
        themselves -- the same arrays, no copy -- so the facts stay
        readable after that layer object is dropped: a store record is
        filled through a throwaway layer, and its polygon array outlives
        it. A self-contained deferral already on the polygon array (the
        record's, passed to a layer built over that record) is kept: it
        describes the same rows and does not depend on any layer.
        """
        import functools

        self._host_offsets()
        if self._polygon_array is None:
            return
        import weakref

        pending = self._polygon_array._facts
        if isinstance(pending, functools.partial) \
                and pending.func is _facts_of_columns:
            return
        if self._layout is None:
            self._polygon_array.defer_facts(functools.partial(
                _facts_of_columns, self._x, self._y, self._sizes,
                self._offsets))
            return
        ref = weakref.ref(self)
        self._polygon_array.defer_facts(lambda: _polygon_facts(ref))

    # ------------------------------------------------------------ identity

    @property
    def lay_type(self) -> str:
        """What kind of thing this layer holds.

        Returns
        -------
        str
            ``"polygon"``, ``"edge"``, ``"edge_pair"`` or ``"text"``.
        """
        return self._lay_type

    @property
    def layer(self) -> int:
        """The layer number.

        Returns
        -------
        int
            As read.
        """
        return self._layer

    @property
    def datatype(self) -> int:
        """The datatype.

        Returns
        -------
        int
            As read.
        """
        return self._datatype

    @property
    def valid(self) -> bool:
        """Whether this layer's memory is still there.

        Returns
        -------
        bool
            False once the layout has forgotten it.
        """
        return self._valid

    @property
    def layout(self):
        """The layout this layer was read from; None once forgotten.

        Returns
        -------
        Layout or None
            The layout, or None once forgotten.

        Notes
        -----
        PUBLIC because a report is declared against a layout and takes
        only the layer, so it has to be able to CHECK that the layer it
        is handed came from that layout. Reading a private attribute
        across the Python/Cython boundary to do that would make the
        check look optional.
        """
        return self._layout

    # ---------------------------------------------------------- references

    def _register(self, store, is_original=True, lay_id=None) -> int:
        """Put this layer in a layout's registry and keep its id.

        Parameters
        ----------
        store : davinci.store.LayerStore
            The layout's registry.
        is_original : bool, optional
            True for a layer read from the layout; False for one that
            owns geometry a command generated, which registers AT BIRTH
            under a fresh id.
        lay_id : int, optional
            An id the store reserved for these columns
            (``LayerStore.reserve``) instead of a fresh one.

        Returns
        -------
        int
            The registry id, also kept as :attr:`lay_id`.

        Notes
        -----
        CALLED BY THE READ, not by a user. It lives here rather than in
        the Cython layer so that which columns are registered is
        readable and testable beside the accessors that read them back.

        THE CLAIM IS COUNTED IN ``store``, which a layer registering
        without a layout (a store builder's columns) has no other way to
        name.
        """
        try:
            known = object.__getattribute__(self, "_claim_store")
        except AttributeError:
            known = None
        if known is None:
            object.__setattr__(self, "_claim_store", store)
        self._lay_id = store.register(
            self._layer, self._datatype, self._lay_type,
            self._x, self._y, self._sizes, self._offsets,
            self._polygon_array, edge_array=self._edge_array,
            is_original=is_original,
            edge_pair_array=self._edge_pair_array,
            text_array=self._text_array, deep_rows=self._deep_rows,
            edge_variants=self._edge_variants,
            edge_resolved=self._edge_resolved, in_cells=self._in_cells,
            lay_id=lay_id)
        return self._lay_id

    @property
    def edge_owner_id(self):
        """The registry id of the layer ``poly_id`` indexes.

        Returns
        -------
        int or None
            The owning polygon layer's id for a generated edge layer --
            or the owning EDGE-PAIR layer's, for edges taken from pairs
            by ``first_edges`` / ``second_edges``, whose ``poly_id`` is
            the pair's row -- and None for every other layer.

        Notes
        -----
        A generated edge layer inherits its source's layer and datatype,
        which is enough to say WHICH DESIGN LAYER it describes and not
        enough to find the rows its ``poly_id`` column counts: a join
        keeps its first operand's numbers while owning its own, longer,
        polygon array. Resolving the owner by those numbers therefore
        finds the original read layer and rejects perfectly good ids.
        """
        return self._edge_owner_id

    @property
    def lay_id(self):
        """This layer's registry id in its layout, or None.

        Returns
        -------
        int or None
            The id, or None for a layer that never registered -- which
            is anything that owns its arrays outright and has no layout
            to register with.
        """
        return self._lay_id

    @property
    def is_ref(self) -> bool:
        """Whether this layer owns no geometry and names another's rows.

        Returns
        -------
        bool
            True for the four ``_ref`` kinds.
        """
        return self._lay_type.endswith("_ref")

    @property
    def index_ref(self):
        """The owner's rows this reference is made of.

        Returns
        -------
        numpy.ndarray
            Native-owned int64 positions in the ultimate owning array, sorted
            ascending and unique.

        Raises
        ------
        TypeError
            If this layer owns its rows, and so references nothing.
        """
        self._check()
        if self._index_ref is None:
            raise TypeError(
                f"layer {self._layer}/{self._datatype} is a "
                f"{self._lay_type!r} layer and owns its rows -- only a "
                f"reference has an index_ref")
        from davinci.arrays.edge import native_column

        self._index_ref = native_column(self._index_ref)
        return self._index_ref

    @property
    def net_ids(self):
        """Expose native net-id storage for the layer's rows.

        Returns
        -------
        numpy.ndarray or None
            Native-backed net ids, or None when no net ids are assigned.
        """
        from davinci.arrays.edge import native_column

        self._check()
        self._net = native_column(self._net)
        return self._net

    def nets(self, connectivity=None):
        """This layer's rows, each carrying its net id -- the reference's ``layer.nets``.

        Parameters
        ----------
        connectivity : davinci.connectivity.Connectivity, optional
            The netter the layer was connected in. Omitted, the
            layout's most recently created connectivity is used, as
            the reference's bare ``layer.nets`` uses its default
            netter.

        Returns
        -------
        Layer
            A ``polygon_ref`` over every row, :attr:`net_ids` set.

        Raises
        ------
        RuntimeError
            If no connectivity exists for this layout.
        ValueError
            If this layer took part in no ``connect``.

        Notes
        -----
        The deck spelling is ``connectivity.nets(layer)``; both are one
        call. The net filters of the reference (``nets("VDD")``) select
        by netlist name and have no deck site; they are not taken.
        """
        from davinci.connectivity import default_for

        self._check()
        if connectivity is None:
            connectivity = default_for(self._layout)
        return connectivity.nets(self)

    def select(self, rows):
        """Run the preserved ``select`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        from davinci._port_p8_cmds import select_rows

        return select_rows(self, rows)

    def select_edges(self, rows):
        """Run the preserved ``select_edges`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return _layer_bodies.LayerBodies.select_edges(self, rows)

    def _require_registered(self) -> int:
        """This layer's registry id, or refuse to be referenced.

        Returns
        -------
        int
            The registry id.

        Raises
        ------
        NotImplementedError
            If this layer never registered. A reference resolves through
            its layout's store, so a layer outside the store cannot be
            named -- which today is exactly the layers that own
            generated geometry and have no layout.
        """
        if self._lay_id is None:
            raise NotImplementedError(
                f"layer {self._layer}/{self._datatype} is not in a layout's "
                f"registry, so nothing can reference it -- a layer that owns "
                f"generated geometry registers at birth, and none does yet")
        return self._lay_id

    def _refbase(self):
        """The record this reference resolves through, or None.

        Returns
        -------
        davinci.store.StoredLayer or None
            The owner's columns, or None when this layer owns its rows.

        Notes
        -----
        EVERY ACCESSOR OF THE VERTICES ASKS THIS FIRST, so it is where a
        layer made before a mid-run promotion is brought to the run's
        width (:meth:`_at_run_width`, and the record a reference reads):
        the commands then see one width, as they require, and refuse
        nothing that was read in the right order.
        """
        self._at_run_width()
        if self._ref_base_id is None:
            return None
        base = self._layout.store.base(self._ref_base_id)
        if _run_promoted(self._layout):
            _record_at_run_width(base)
        return base

    def _at_run_width(self) -> None:
        """Bring this layer's vertex columns to its layout's width.

        Notes
        -----
        A GDS opens int32, and a read that meets a coordinate past the
        narrow bound widens every table of the run to int64. The layout
        keeps the int32 buffers a promotion replaces, so a layer made
        before it stays RIGHT -- but at int32, beside layers born int64,
        and the commands take every operand at one width. So on its next
        use after the promotion such a layer is brought to int64:

        * its columns become its record's when the record is already
          int64 -- a read's record is rebound by the layout at the
          promotion to the widened tables' own views, so a read layer
          widens with NO copy;
        * otherwise they are widened once (8 bytes per value) and the
          copy replaces the record's columns too, when the record holds
          the very same column, so the owner, its copies and every
          reference into it share one int64 column;
        * the caches computed from the int32 columns -- local and deep
          bboxes, the flatten plan and the flatness ratio derived from
          it, the merge groups, a raw ring stream -- are dropped or
          widened, and rebuilt at the run's width when next asked for.

        A run that never promotes pays a dtype test per call and nothing
        else; neither does an int64 run (an OASIS open that measured the
        extent), whose columns are never narrow. A hollow C++ answer is
        left alone (its slots are read raw, so this never materialises
        it): its columns are made when first read, at the run's width.
        """
        try:
            x = object.__getattribute__(self, "_x")
            y = object.__getattribute__(self, "_y")
        except AttributeError:
            return
        if not (_is_narrow(x) or _is_narrow(y)) \
                or not _run_promoted(self._layout):
            return
        from davinci.store import StoredLayer

        record = None
        if self._lay_id is not None:
            try:
                record = self._layout.store.base(self._lay_id)
            except KeyError:
                record = None
        if not isinstance(record, StoredLayer):
            record = None
        for slot, mine in (("x", x), ("y", y)):  # loop-ok: two columns
            if not _is_narrow(mine):
                continue
            theirs = None if record is None else getattr(record, slot)
            if theirs is mine:
                theirs = _widened(mine)
                setattr(record, slot, theirs)
            elif theirs is None or _is_narrow(theirs) \
                    or len(theirs) != len(mine):
                theirs = _widened(mine)
            object.__setattr__(self, "_" + slot, theirs)
        self._plan = self._flat_ratio = self._cell_frames = None
        self._local_bbox = self._deep_bbox = None
        self._merged = None
        raw = self._raw_rows
        if raw is not None:
            raw_x, raw_y, *rest = raw
            self._raw_rows = (
                _widened(raw_x) if _is_narrow(raw_x) else raw_x,
                _widened(raw_y) if _is_narrow(raw_y) else raw_y, *rest)

    def _row_identity(self):
        """WHICH stored rows this layer's rows are.

        Returns
        -------
        key : tuple
            Identifies the ARRAY these rows live in. Two layers share
            it exactly when they name the same stored rows.
        rows : numpy.ndarray or None
            Each row's position in that array, or None when this layer
            IS the owner and row ``i`` is owner row ``i``.

        Notes
        -----
        FOR THE RELATIONS BETWEEN TWO RAW OPERANDS, WHICH EXCLUDE A ROW
        FROM BEING ITS OWN PARTNER (under merged semantics a polygon is
        its own partner and nothing is excluded). The exclusion follows
        the STORED ROW -- measured, and
        it is neither the object nor the value: a layer and a reference
        into it name the same rows and exclude them, while two
        geometrically identical rows in different arrays are ordinary
        partners. The registry id is what makes that testable, and a
        layer that owns generated geometry outside any registry falls
        back to its own identity, which is the only thing it has.
        """
        if self._index_ref is not None:
            return ("store", self._ref_base_id), self._index_ref
        if self._lay_id is not None:
            return ("store", self._lay_id), None
        return ("object", id(self)), None

    def _require_kind(self, want: str) -> None:
        """Refuse an accessor whose kind this layer cannot answer for.

        Parameters
        ----------
        want : str
            The base kind the accessor needs.

        Raises
        ------
        TypeError
            If this layer is neither that kind nor its reference.

        Notes
        -----
        A REFERENCE ANSWERS FOR ITS BASE KIND. It resolves every one of
        these accessors through the owner, so refusing it here would
        refuse the operations references exist to make cheap.
        """
        self._check()
        if self._lay_type not in (want, want + "_ref"):
            self._require(want)

    def row_vertices(self):
        """Expose contiguous native polygon rows.

        Returns
        -------
        tuple of numpy.ndarray
            Coordinates, counts and offsets; references gather in C++.
        """
        return self._host_row_vertices()

    def _host_row_vertices(self):
        """:meth:`row_vertices` as host numpy columns.

        Returns
        -------
        x, y : numpy.ndarray
            Vertices at the run's coordinate width, rows adjacent.
        sizes : numpy.ndarray
            int64 vertices per row.
        offsets : numpy.ndarray
            int64 exclusive scan of ``sizes``, the total as its last row.

        Notes
        -----
        THE SAME ROWS IN THE SAME ORDER as :meth:`row_vertices`: an owning
        layer hands over its own columns uncopied, a reference gathers its
        rows' vertices (proportional to the answer, stored nowhere). For the
        C++ route, which reads host columns: a column held on a device goes
        through :meth:`row_vertices` and comes back to the host.
        """
        from davinci._kernel import facade_column, facade_gather_rings

        self._require_kind("polygon")
        base = self._refbase()
        if base is not None:
            return facade_gather_rings(base.x, base.y, base.sizes, self._index_ref)
        return (self._x, self._y, facade_column(self._sizes, "int64"),
                self._offsets)

    # ------------------------------------------------------ per-row filters

    def _dbu(self) -> int:
        """The run's database units per micron.

        Returns
        -------
        int
            The integer every rule value in microns converts against.

        Raises
        ------
        NotImplementedError
            If this layer has no layout. A rule value is a size in the
            FILE's units, so a layer outside a layout has nothing to
            convert against -- which today is exactly the layers that
            own generated geometry.
        """
        self._check()
        if self._layout is None:
            raise NotImplementedError(
                f"layer {self._layer}/{self._datatype} has no layout, so a "
                f"rule value in microns cannot be converted -- a layer that "
                f"owns generated geometry registers at birth, and none does "
                f"yet")
        return int(self._layout.dbu)

    def with_area(self, *bounds):
        """Run the preserved ``with_area`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return _layer_bodies.LayerBodies.with_area(self, *bounds)

    # ------------------------------------------- whole-layer reductions

    def area(self, *bounds):
        """Run the preserved ``area`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return _layer_bodies.LayerBodies.area(self, *bounds)

    @property
    def bbox(self):
        """Run the preserved ``bbox`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        from davinci._port_p8_cmds import native_bbox

        return native_bbox(self)

    def is_empty(self):
        """Test whether a polygon receiver has no stored rows.

        Returns
        -------
        bool
            True for an empty polygon layer or polygon reference.
        """
        self._check()
        if self._lay_type not in ("polygon", "polygon_ref"):
            raise TypeError("is_empty reduces a polygon layer")
        return self.size == 0

    # ---------------------------------------------------------------- size

    @property
    def size(self):
        """Read the presented payload's row count.

        Returns
        -------
        int
            Owning or reference rows, as appropriate.
        """
        self._check()
        if self._index_ref is not None:
            return int(self._index_ref.shape[0])
        if self._lay_type == "polygon":
            return int(self._sizes.shape[0])
        if self._lay_type == "edge":
            return self._edge_array.size
        if self._lay_type == "edge_pair":
            return self._edge_pair_array.size
        if self._lay_type == "text":
            return self._text_array.size
        raise NotImplementedError(f"no row carrier for {self._lay_type!r}")

    def __len__(self) -> int:
        """Row count.

        Returns
        -------
        int
            The same number :attr:`size` gives.
        """
        return self.size

    # -------------------------------------------------------------- arrays

    @property
    def polygon_array(self) -> PolygonArray:
        """The polygon columns.

        Returns
        -------
        PolygonArray
            The columns.

        Raises
        ------
        TypeError
            If this is not a polygon layer.

        Notes
        -----
        GATHERED TO A REFERENCE'S OWN ROWS, and cached, so that row i is
        row i in the columns exactly as it is in ``sizes``. They are
        four small per-row columns -- never the vertices, which stay
        with the owner.
        """
        self._require_kind("polygon")
        base = self._refbase()
        if base is not None and self._polygon_array is None:
            self._polygon_array = _gather_polygons(
                base.polygon_array, self._index_ref, base)
        return self._polygon_array

    @property
    def edge_array(self) -> EdgeArray:
        """The owned or transiently resolved edge columns.

        Returns
        -------
        EdgeArray
            Full columns for an owner, or selected columns for a reference.

        Raises
        ------
        TypeError
            If this is not an edge layer or edge reference.
        RuntimeError
            If an invalid bare edge owner has no payload.

        Notes
        -----
        A reference stores only ``index_ref``. This accessor gathers for
        the duration of the call and does not cache geometry on the ref.
        Its ultimate base may be an EdgeArray owner or a polygon owner's
        implicit edge-row space.
        """
        from davinci._kernel import facade_column, facade_implicit_edges

        self._require_kind("edge")
        base = self._refbase()
        if base is not None:
            if base.edge_array is None:
                return EdgeArray(*facade_implicit_edges(
                    base.x, base.y, base.offsets, self._index_ref))
            array = base.edge_array
            columns = tuple(facade_column(getattr(array, n), rows=self._index_ref)
                            for n in ("poly_id", "x1", "y1", "x2", "y2"))  # loop-ok: columns
            return EdgeArray(*columns)
        if self._edge_array is None:
            raise RuntimeError("edge layer owns no EdgeArray payload")
        return self._edge_array

    @property
    def edge_pair_array(self) -> EdgePairArray:
        """The owned or transiently resolved edge-pair columns.

        Returns
        -------
        EdgePairArray
            Full columns for an owner, or gathered columns for a
            reference.

        Raises
        ------
        TypeError
            If this is not an edge-pair layer or edge-pair reference.
        RuntimeError
            If an invalid bare edge-pair owner has no payload.

        Notes
        -----
        An edge pair is what a two-edge check emits -- a width or a
        space violation is a PAIR of edges, not a polygon and not a
        single edge. A reference stores only ``index_ref`` and gathers
        for the duration of the call, exactly as ``edge_array`` does.
        """
        from davinci._kernel import facade_column

        self._require_kind("edge_pair")
        base = self._refbase()
        if base is not None:
            array = base.edge_pair_array
            names = ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2")
            columns = tuple(facade_column(getattr(array, n), rows=self._index_ref)
                            for n in names)  # loop-ok: pair columns
            symmetric = (None if array.symmetric is None else
                         facade_column(array.symmetric, rows=self._index_ref))
            return EdgePairArray(*columns, symmetric=symmetric)
        if self._edge_pair_array is None:
            raise RuntimeError("edge-pair layer owns no EdgePairArray payload")
        return self._edge_pair_array

    @property
    def text_array(self) -> TextArray:
        """The owned or transiently resolved label columns.

        Returns
        -------
        TextArray
            Full columns for an owner, or gathered columns for a
            reference.

        Raises
        ------
        TypeError
            If this is not a text layer or a text reference.
        RuntimeError
            If an invalid bare text owner has no payload.

        Notes
        -----
        A REFERENCE GATHERS, exactly as ``edge_array`` and
        ``edge_pair_array`` do. ``texts()`` with no output mode answers
        with a ``text_ref``, and a selection nothing can read back would
        be a trap rather than an answer.
        """
        from davinci._kernel import facade_column, facade_strings

        self._require_kind("text")
        base = self._refbase()
        if base is not None:
            array, rows = base.text_array, self._index_ref
            return TextArray(
                facade_column(array.cell_trans_id, rows=rows),
                facade_column(array.x, rows=rows),
                facade_column(array.y, rows=rows),
                lambda: facade_strings(array.text, rows))
        if self._text_array is None:
            raise RuntimeError("text layer owns no TextArray payload")
        return self._text_array

    # ----------------------------------------------------------- polygons

    def vertices_of(self, index: int):
        """The (x, y) coordinates of one polygon, as an (N, 2) array.

        Parameters
        ----------
        index : int
            Polygon row.

        Returns
        -------
        numpy.ndarray
            An ``(N, 2)`` array of coordinates.

        Notes
        -----
        The supported way to read a polygon layer's coordinates. It
        slices the ragged vertex stream for you, so a caller never has
        to carry the offsets around.

        ON A REFERENCE the index is the REFERENCE'S row, and the slice
        is taken out of the owner's stream at that row's own start --
        which is what :attr:`starts` is for.
        """
        from davinci._kernel import facade_points

        self._require_kind("polygon")
        n = self.size
        if index < 0 or index >= n:
            raise IndexError(f"polygon {index} out of range (layer holds {n})")
        base = self._refbase()
        x, y = (self._x, self._y) if base is None else (base.x, base.y)
        start = int(self.starts[index])
        stop = start + int(self.sizes[index])
        return facade_points(x[start:stop], y[start:stop])

    @property
    def x(self):
        """Vertex x column of a polygon layer, at the run's coordinate width.

        Returns
        -------
        numpy.ndarray
            A view of native-owned storage.

        Notes
        -----
        A REFERENCE HANDS BACK THE OWNER'S COLUMN, the same object --
        ``sel.x is layer.x``. There is no materialization, only access:
        the reference's rows are named by :attr:`index_ref` and located
        by :attr:`starts`, and nothing is ever copied to make one.
        """
        self._require_kind("polygon")
        base = self._refbase()
        return self._x if base is None else base.x

    @property
    def y(self):
        """Vertex y column of a polygon layer, at the run's coordinate width.

        Returns
        -------
        numpy.ndarray
            A view of native-owned storage.

        Notes
        -----
        The owner's column on a reference, exactly as :attr:`x` is.
        """
        self._require_kind("polygon")
        base = self._refbase()
        return self._y if base is None else base.y

    @property
    def sizes(self):
        """Vertices per polygon, in ROW order.

        Returns
        -------
        numpy.ndarray
            A view of native-owned storage.

        Notes
        -----
        GATHERED ON A REFERENCE, and cached: its rows are not the
        owner's rows, so this is per-row like every other small column
        and row i means the same thing here as in :attr:`starts`.
        """
        self._require_kind("polygon")
        base = self._refbase()
        if base is not None and self._sizes is None:
            ix = np.asarray(self._index_ref)
            self._sizes = _take_rows(base.sizes, self._index_ref, ix)
        return self._sizes

    def rows_with_vertices(self, at_least=None, exactly=None):
        """Row positions whose polygon ring has the requested number of vertices.

        Parameters
        ----------
        at_least : int, optional
            Inclusive lower vertex count, used when ``exactly`` is absent.
        exactly : int, optional
            Exact vertex count; takes precedence over ``at_least``.

        Returns
        -------
        numpy.ndarray
            Native-owned int64 row positions, in the receiver's row order,
            suitable for :meth:`select`. Counts are those of :attr:`sizes`,
            including its raw/merged and reference semantics.

        Raises
        ------
        ValueError
            Neither count is given, or the chosen count is negative.
        TypeError
            The chosen count is not an integer, or this is not a polygon layer.
        """
        import operator
        from davinci import _kernel

        self._require_kind("polygon")
        value = exactly if exactly is not None else at_least
        if value is None or operator.index(value) < 0:
            raise ValueError("give a nonnegative vertex count")
        counts = self.sizes
        mask = _kernel.p7_window_mask(
            counts, operator.index(value), operator.index(value) if exactly is not None else None, exact=True)
        return _kernel.p7_choose(_kernel.facade_sequence(len(counts), increment=True), mask)

    @property
    def offsets(self):
        """Exclusive scan of the OWNING layer's sizes.

        Returns
        -------
        numpy.ndarray
            Native-owned int64 offsets, with the total last.

        Notes
        -----
        THE OWNER'S SCAN ON A REFERENCE, matching :attr:`x` -- never
        ``cumsum0(sizes)``, which would describe a contiguous stream a
        reference does not have. What a ref-aware kernel wants is
        :attr:`starts`, which says where each row really is.
        """
        self._require_kind("polygon")
        base = self._refbase()
        return self._offsets if base is None else base.offsets

    @property
    def starts(self):
        """First vertex of each row, in the stream :attr:`x` names.

        Returns
        -------
        numpy.ndarray
            Native-owned int64 positions, one per row.

        Notes
        -----
        THE ROW-INDEXED ACCESSOR EVERY REF-AWARE KERNEL TAKES. On an
        owning layer it is ``offsets[:-1]``; on a reference it is the
        owner's offsets read at the referenced rows. One name, so a
        kernel written against it works on either without a branch.
        """
        from davinci._kernel import facade_column

        self._require_kind("polygon")
        base = self._refbase()
        if base is None:
            return self._offsets[:-1]
        return facade_column(base.offsets, "int64", self._index_ref)

    def edges(self):
        """Run the preserved ``edges`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return _layer_bodies.LayerBodies.edges(self)

    def to_edges(self):
        """Run the preserved ``to_edges`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return _layer_bodies.LayerBodies.to_edges(self)

    @property
    def coord_dtype(self):
        """The run's coordinate width.

        Returns
        -------
        numpy.dtype
            int32 or int64, taken from whichever array this layer
            holds.

        Notes
        -----
        A POLYGON LAYER READS IT OFF ITS VERTICES. It used to read
        ``_edge_array.dtype`` -- and a polygon layer has had no edge
        array since the ragged-vertex change, so this raised
        AttributeError on the commonest layer there is, and took
        ``__repr__`` with it. Nothing in the package called it, which is
        the only reason it survived to be found by a test.

        A REFERENCE READS THE OWNER'S WIDTH, because the coordinates it
        names are the owner's. It cannot differ, and taking it from
        anywhere else would let it appear to.

        ALWAYS A NUMPY DTYPE. :func:`coord_width` is the one place the
        width is settled. IT ASKS THE COLUMN, IT DOES NOT COPY IT: the
        column's own ``.dtype`` is both correct and free.
        """
        self._check()
        base = self._refbase()
        where = f"layer {self._layer}/{self._datatype} coordinate width"
        if base is not None and base.edge_array is not None:
            return _public_coord_width(base.edge_array.dtype, where)
        if base is not None and base.edge_pair_array is not None:
            return _public_coord_width(base.edge_pair_array.dtype, where)
        if base is not None:
            return _public_coord_width(base.x.dtype, where)
        if self._lay_type == "polygon":
            return _public_coord_width(self._x.dtype, where)
        if self._lay_type == "edge":
            return _public_coord_width(self._edge_array.dtype, where)
        if self._lay_type == "edge_pair":
            return _public_coord_width(self._edge_pair_array.a_x1.dtype, where)
        if self._lay_type == "text":
            return _public_coord_width(self._text_array.dtype, where)
        raise NotImplementedError(
            f"{self._lay_type!r} layers are declared but nothing "
            f"constructs one yet")

    # -------------------------------------------------------------- internal

    # ------------------------------------------------------ multiplicity

    @property
    def multiplicity(self):
        """Expose each cell's native placement multiplicity.

        Returns
        -------
        numpy.ndarray
            An int64 view of native-owned counts.
        """
        from davinci._port_p8_cmds import native_multiplicity

        self._check()
        self._require("polygon")
        if self._multiplicity is None:
            self._multiplicity = native_multiplicity(self._layout)
        return self._multiplicity

    def multiplicity_totals(self):
        """Reduce projected count and doubled area in native code.

        Returns
        -------
        tuple
            Projected raw count and doubled area, or None for a nonpolygon.
        """
        from davinci._port_p8_cmds import native_totals

        self._check()
        return native_totals(self)

    @property
    def flatness_ratio(self):
        """Compare stored rows with the native projected count.

        Returns
        -------
        float
            Stored count divided by projected count, or one when empty.
        """
        from davinci._port_p8_cmds import native_ratio

        self._check()
        return native_ratio(self)

    def as_flat(self):
        """Return the cached native projection under the flattening policy.

        Returns
        -------
        Layer
            A flat layer, or a receiver retained by the selected policy.
        """
        from davinci._port_p8_cmds import as_flat_layer

        return as_flat_layer(self)

    # -------------------------------------------------------------- boxes

    def _local_bboxes(self, nct):
        """Pass one: what each variant's OWN geometry spans.

        Parameters
        ----------
        nct : int
            Cell-transform variant count.

        Returns
        -------
        BBoxArray
            One row per variant, in the variant's own frame.

        Notes
        -----
        A DIRECT SCATTER, no walk. Every polygon already carries its
        ``cell_trans_id``, so the box is four reductions over the vertex
        columns keyed by that -- one pass, whatever the hierarchy looks
        like.

        Only IDENTITY variants come back occupied: a cell's local
        geometry is attached to its identity variant when the layer is
        read (see layer_reader.cpp), and every other variant of that
        cell holds no polygons of its own. That is not a gap; it is
        where the geometry is.

        The reduction itself is ``_kernel.facade_local_boxes`` -- boxes by
        owner id, which knows nothing about variants. All this adds is
        WHOSE id to reduce by, which is the part that is about cells.
        """
        from davinci._kernel import facade_local_boxes
        from davinci.arrays import BBoxArray

        return BBoxArray(*facade_local_boxes(
            self._x, self._y, self._sizes,
            self._polygon_array.cell_trans_id, nct))

    def _deep_bboxes(self, local, plan):
        """Pass two: what each variant spans with everything beneath it.

        Parameters
        ----------
        local : BBoxArray
            Pass one's result, used as the seed.
        plan : dict
            The flatten plan.

        Returns
        -------
        BBoxArray
            One row per variant, in the variant's own frame.

        Notes
        -----
        In the core when the plan carries the layout's placement tree
        (``PlacementTree.variant_boxes``: the same level sweep, the same
        work type, the same arithmetic); otherwise, and as the oracle,
        :meth:`_deep_bboxes_reference`. The core sweeps host columns: the
        seed and the plan's columns come off the device once, the answer
        goes back to the seed's device once.
        """
        from davinci._port_p8_cmds import deep_boxes

        return deep_boxes(self, local)

    def _deep_bboxes_reference(self, local, plan):
        """Compatibility spelling of the native bounding-box sweep.

        Returns
        -------
        BBoxArray
            Native-backed per-variant boxes; independent oracles belong outside the facade.
        """
        return self._deep_bboxes(local, plan)

    @property
    def local_bbox_array(self):
        """What each variant's OWN geometry spans, per cell_trans_id.

        Returns
        -------
        BBoxArray
            Row index is the cell_trans_id.

        Raises
        ------
        TypeError
            If this is not a polygon layer.

        Notes
        -----
        Cached. Occupied only on IDENTITY variants -- a cell's local
        geometry is attached to its identity variant when the layer is
        read, and no other variant of that cell holds polygons of its
        own.
        """
        self._check()
        self._require("polygon")
        self._at_run_width()
        if self._local_bbox is None:
            self._local_bbox = self._local_bboxes(self._nct())
        return self._local_bbox

    @property
    def deep_bbox_array(self):
        """What each variant spans WITH everything beneath it.

        Returns
        -------
        BBoxArray
            Row index is the cell_trans_id.

        Raises
        ------
        TypeError
            If this is not a polygon layer.

        Notes
        -----
        Cached, and it is the expensive one: it needs the flatten plan,
        so the first ask pays for a level walk. Nothing is flattened --
        an array contributes its span arithmetically, so a 200x200
        lattice costs two minima and two maxima rather than 40,000
        placements.
        """
        self._check()
        self._require("polygon")
        self._at_run_width()
        if self._deep_bbox is None:
            self._deep_bbox = self._deep_bboxes(self.local_bbox_array, None)
        return self._deep_bbox

    @property
    def merge_route(self):
        """Run the preserved ``merge_route`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return _layer_bodies.LayerBodies.merge_route.fget(self)

    def merged(self, overlap_count=1):
        """Run the preserved ``merged`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return _layer_bodies.LayerBodies.merged(self, overlap_count)

    @property
    def merged_polygon_array(self):
        """Run the preserved ``merged_polygon_array`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return _layer_bodies.LayerBodies.merged_polygon_array.fget(self)

    def merge_interaction_groups(self, select=None, overlap=1):
        """Run the preserved ``merge_interaction_groups`` body.

        Returns
        -------
        object
            The command's preserved eager result.
        """
        return _layer_bodies.LayerBodies.merge_interaction_groups(self, select, overlap)

    def _nct(self):
        """How many cell-transform variants the layout has.

        Returns
        -------
        int
            Variant count, which is the box arrays' row count.
        """
        return len(self._layout.cell_trans_columns()["cell"])

    def forget(self):
        """Release this layer: a reference, or a generated owner.

        Returns
        -------
        bool or None
            ``False`` on a dropped reference, ``True`` on a released generated owner,
            and ``None`` on a layer that stays usable: one read from the
            layout, or the merged or flat view another layer keeps.

        Raises
        ------
        RuntimeError
            If this layer has already been forgotten. Asking a dead
            handle to do anything is a caller error whichever kind it
            was, and stays one.

        Notes
        -----
        A GENERATED OWNER IS RELEASED: its columns, caches and its claim
        on its store record go now. References into it keep the RECORD
        (each one claims it), so they read the same rows as before; the
        record goes with the last of them. Measured on a 2 M-contact
        design: the deck's contact split forgets its 2 M-row owner after
        taking both selections, and that owner had been kept for the
        whole run (~0.39 GB) because forgetting an owner did nothing.

        A READ STAYS, AND NOTHING HAPPENS: its rows view the layout's
        buffers, other layers share them, and the layout releases them,
        not the layer. Its merged view (and its flat region) stays too, so every selection taken from it, before or
        after the call, names the same merged-view rows.

        SO DOES A VIEW ANOTHER LAYER KEEPS -- what ``merged()`` and
        ``as_flat()`` hand out. Its owner would rebuild it under a new
        registry id, and a relation between a selection taken before and
        one taken after would then stop excluding a row from being its
        own partner (``_row_identity``); it goes with the layer that
        keeps it.

        A COMMAND MAY ANSWER ITS OWN RECEIVER: ``merged()`` of an empty
        layer, ``as_flat()`` of a flat one, ``evaluate()`` with nothing
        to skip. ``forget()`` on such an answer is ``forget()`` on the
        receiver.
        """
        self._check()
        if _kept_view(self):
            # a join answer that still reads this layer makes the forget
            # when it goes (davinci._cpphier.defer_forget)
            from davinci._cpphier import defer_forget

            defer_forget(self)
            return None
        if self._index_ref is not None:
            self._invalidate()
            return False
        if self._is_read():
            # `None`, not `False`: `False` is the reference's answer and
            # means "dropped, and it held no memory", which is a
            # different fact from "nothing happened".
            return None
        self._invalidate()
        return True

    def _is_read(self) -> bool:
        """Whether this owner's rows are a layout read's.

        Returns
        -------
        bool
            True when its registry id names a record read from the
            layout; False for a generated or unregistered owner.

        Notes
        -----
        READS THE SLOT RAW and asks the store without resolving the id:
        a hollow route layer must not materialise, nor a reserved id be
        built, only to be told it is going away.
        """
        try:
            lay_id = object.__getattribute__(self, "_lay_id")
        except AttributeError:
            return False
        layout = object.__getattribute__(self, "_layout")
        if lay_id is None or layout is None:
            return False
        return layout.store.is_read(lay_id)

    def flatten(self):
        """Project polygon rows through the native placement tree.

        Returns
        -------
        Layer
            An owning layer over native flat rows, without merging.
        """
        from davinci._port_p8_cmds import flatten_layer

        return flatten_layer(self)

    def _flatten_plan(self):
        """This layer's flatten plan, built once and kept.

        Returns
        -------
        dict
            Whatever :func:`flatten_plan` returns, for this layer's
            layout.

        Notes
        -----
        CACHED, and that is the whole of what this method adds. The
        plan is a fact about the LAYOUT and nothing about this layer's
        geometry, and it was rebuilt at each of the eight sites in this
        file that ask for one -- roughly 1 ms per rebuild on a
        1,610-cell design, with occasional 60-100 ms excursions
        whenever a generation-2 collection lands inside the window.
        Neither cost is large and both are pure waste.

        It is cached on the LAYER rather than on the layout because the
        layout a layer holds is the C object, which has no ``__dict__``
        to cache into. Two layers of one layout therefore build one
        plan each.

        A plan cached before a mid-run promotion holds the placement
        tables at int32; :meth:`_at_run_width` drops it with the layer's
        columns, so the plan asked for here is the widened tables'. A plan
        handed on after the widening but built before the promotion is
        rebuilt too.
        """
        self._at_run_width()
        plan = _plan_at_run_width(self._plan, self._layout)
        if plan is None:
            plan = flatten_plan(self._layout)
        keep_plan(self, plan)
        return plan

    def _flatten_compose(self, plan, memory_slab=None, device=None,
                         with_source=False):
        """Expand the rows with the compiled placement tree.

        Returns
        -------
        tuple of numpy.ndarray
            Sizes and coordinates, with source rows when requested; native host buffers.
        """
        from davinci._kernel import facade_column
        from davinci.placement import _memory_box_bytes, layout_tree
        from davinci.settings import settings

        self._at_run_width()
        x, y, sizes, offsets = self._host_row_vertices()
        answer = layout_tree(self._layout).expand(
            x, y, offsets[:-1], sizes, self.polygon_array.cell_trans_id,
            with_source=with_source, threads=settings.threads or 1, host=True,
            budget=_memory_box_bytes())
        return tuple(facade_column(c) for c in answer)  # loop-ok: output columns

    def _props_rewritten(self) -> None:
        """Forget every cached view that carries a copy of the property columns.

        Notes
        -----
        CALLED BY EVERY WRITER THAT REPLACES ``_props`` ON A LIVE LAYER.
        Two caches hold the columns as they were when they were built:
        the flattened view (:func:`davinci.flatness.as_flat`, which every
        flat-route command reads instead of the receiver) and the merged
        view (:meth:`merged`, which joins the columns of what merged).
        Neither tracks the receiver's columns afterwards, so a column
        written in place after either was built was missing from every
        later flat-route command: ``as_flat()``, then an in-place
        ``evaluate``, then ``merged_props()`` returned the old names and
        a ``selected_if`` on the new one selected nothing. Both are
        rebuilt on the next use; the geometry caches (plan, interaction
        groups, the union of ``merged_interaction_groups``) do not depend
        on the columns and are kept.
        """
        self._flat_view = None
        self._mview = None

    def _invalidate(self) -> None:
        """Mark this layer dead when the layout releases its memory.

        Notes
        -----
        Called BY THE LAYOUT, not by the layer. Every array reference
        is dropped so a stale accessor raises rather than reading freed
        engine memory -- the ragged vertices and the derived edge
        columns included, since those view the same buffer.
        """
        self._x = self._y = self._sizes = None
        self._offsets = None
        self._multiplicity = None
        self._plan = self._flat_ratio = self._flat_view = self._cell_frames = None
        self._local_bbox = self._deep_bbox = None
        self._interactions = self._lattice = None
        self._pair_frame_map = None
        self._halo_map = None
        self._groups = self._merged = None
        self._mview = None
        # THE REFERENCE FIELDS GO TOO. On a dropped reference the index
        # array IS the memory it held; on an invalidated owner the
        # registry id would otherwise outlive the record it names -- and
        # a generated edge layer's claim on its polygon owner with it.
        self._lay_id = self._ref_base_id = self._index_ref = None
        self._edge_owner_id = None
        self._net = self._net_frame = None
        self._props = None
        self._valid = False
        self._polygon_array = None
        self._edge_array = None
        self._edge_pair_array = None
        self._text_array = None
        self._layout = None

    def _check(self) -> None:
        """Refuse to use a forgotten layer.

        Raises
        ------
        RuntimeError
            If the layout has released this layer's memory. The message
            says how to get a live one, because the fix is to read
            again rather than to work around it.
        """
        if not self._valid:
            raise RuntimeError(
                f"layer {self._layer}/{self._datatype} has been forgotten -- "
                f"its arrays viewed engine memory that is now released. Read "
                f"it again to get a live layer.")

    def _require(self, want: str) -> None:
        """Refuse an accessor that does not match this layer's type.

        Parameters
        ----------
        want : str
            The type the accessor needs.

        Raises
        ------
        RuntimeError
            If the layer has been forgotten.
        TypeError
            If the type does not match. Asking a POLYGON layer for
            edges gets its own message, because that is the mistake
            worth naming: the edges exist, and handing them over would
            let a check run on outlines without saying so.
        """
        self._check()
        if self._lay_type != want:
            if want == "edge" and self._lay_type == "polygon":
                raise TypeError(
                    f"layer {self._layer}/{self._datatype} is a polygon "
                    f"layer; its edges are the polygons' backing store, not "
                    f"its content. Use vertices_of(i) for coordinates.")
            raise TypeError(
                f"layer {self._layer}/{self._datatype} is a "
                f"{self._lay_type!r} layer, not {want!r}")

    def __repr__(self) -> str:
        """Layer, type, size and coordinate width.

        Returns
        -------
        str
            One line, or a FORGOTTEN marker.
        """
        if not self._valid:
            return (f"<davinci.Layer {self._layer}/{self._datatype} "
                    f"{self._lay_type} FORGOTTEN>")
        return (f"<davinci.Layer {self._layer}/{self._datatype} "
                f"{self._lay_type} size={self.size} "
                f"coord={self.coord_dtype}>")


# Share the facade's symbol table without calling a legacy implementation.
_layer_bodies.__dict__.update({
    name: value for name, value in globals().items()
    if name not in ("__name__", "__package__", "__loader__", "__spec__",
                    "__file__", "__cached__")})
Layer.merged.__doc__ = _layer_bodies.LayerBodies.merged.__doc__
Layer.merged_polygon_array = property(
    Layer.merged_polygon_array.fget, Layer.merged_polygon_array.fset,
    Layer.merged_polygon_array.fdel, _layer_bodies.LayerBodies.merged_polygon_array.__doc__)
Layer.merge_interaction_groups.__doc__ = _layer_bodies.LayerBodies.merge_interaction_groups.__doc__


Layer.net_ids = property(
    Layer.net_ids.fget, Layer.net_ids.fset,
    Layer.net_ids.fdel, _layer_bodies.LayerBodies.net_ids.__doc__)
Layer.area.__doc__ = _layer_bodies.LayerBodies.area.__doc__
Layer.bbox = property(
    Layer.bbox.fget, Layer.bbox.fset,
    Layer.bbox.fdel, _layer_bodies.LayerBodies.bbox.__doc__)
Layer.is_empty.__doc__ = _layer_bodies.LayerBodies.is_empty.__doc__
Layer.size = property(
    Layer.size.fget, Layer.size.fset,
    Layer.size.fdel, _layer_bodies.LayerBodies.size.__doc__)
Layer.multiplicity = property(
    Layer.multiplicity.fget, Layer.multiplicity.fset,
    Layer.multiplicity.fdel, _layer_bodies.LayerBodies.multiplicity.__doc__)
Layer.multiplicity_totals.__doc__ = _layer_bodies.LayerBodies.multiplicity_totals.__doc__
Layer.flatness_ratio = property(
    Layer.flatness_ratio.fget, Layer.flatness_ratio.fset,
    Layer.flatness_ratio.fdel, _layer_bodies.LayerBodies.flatness_ratio.__doc__)
Layer.merge_route = property(
    Layer.merge_route.fget, Layer.merge_route.fset,
    Layer.merge_route.fdel, _layer_bodies.LayerBodies.merge_route.__doc__)


Layer.select.__doc__ = _layer_bodies.LayerBodies.select.__doc__
Layer.select_edges.__doc__ = _layer_bodies.LayerBodies.select_edges.__doc__
Layer.with_area.__doc__ = _layer_bodies.LayerBodies.with_area.__doc__
Layer.edges.__doc__ = _layer_bodies.LayerBodies.edges.__doc__
Layer.to_edges.__doc__ = _layer_bodies.LayerBodies.to_edges.__doc__
Layer.as_flat.__doc__ = _layer_bodies.LayerBodies.as_flat.__doc__
Layer.flatten.__doc__ = _layer_bodies.LayerBodies.flatten.__doc__


def _public_coord_width(dtype, where):
    """Validate coordinate dtype metadata at the public boundary.

    Returns
    -------
    numpy.dtype
        The shared signed coordinate width.
    """
    from davinci._runcontext import coord_width as native_width

    return native_width(dtype, where)
