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
"""The C++ route: every Layer command answered by the geometry core.

WHAT IT IS. The commands this module names run in ``davinci._kernel`` --
the geometry core's Clipper2 booleans, selectors and edges, and the
route's own sizer. The deck does not change: it calls the Layer API, and
every answer is still a :class:`~davinci.layer.Layer`.

A :class:`CppLayer` IS A LAYER THAT HOLDS A HANDLE. Its columns -- ``x``,
``y``, ``sizes``, the polygon or edge array, the registry id -- are not
built when the layer is born; they are MATERIALISED the first time
anything reads one, which is whenever an accessor, a report output or a
test asks. A chain of routed commands therefore never copies geometry
into Python at all: ``layer - circles`` hands one flat-engine
``PolygonSet`` to the next ``ongrid`` and only the markers come out.

THE READ STAYS THE PRODUCT'S. ``Layout.read_layer`` returns the product
read wrapped in a CppLayer; its handle is built when a routed command
first needs it, by flattening the stored rows (``Layer.flatten``, the
product's own composition) and merging them in C++. KLayout's merged
semantics hold: every handle a command reads is merged.

WHAT IS REFUSED. A call a command's C++ method cannot take -- a keyword
it does not read, a wrong arity, an argument of the wrong kind -- is
handed to the command's Layer method, the interface, which checks the
call and raises in the command's own words (:meth:`CppCommandsMixin.
_cpp_fallback`). Nothing is computed there. :func:`route_counts` says
which commands answered and which calls were refused.
"""
from __future__ import annotations

import atexit
import functools
import os
import sys

import numpy as np

from davinci import _flatlog
from davinci._kernel import _RouteCounts, _reset_route_counts, _operand_handle_slots

from davinci.layer import Layer, layer_state_names

__all__ = ["CppLayer", "generated_layer", "install", "log_summary", "route_counts"]

#: Per command name: calls answered in C++, and calls that fell back.
_ROUTED = _RouteCounts()
_FALLEN = _RouteCounts()

#: Every slot a Layer has, across its mixins, the registry ids by their
#: counted names: in copy order (``_layout`` first), and as a set.
_SLOT_ORDER = layer_state_names()
_SLOTS = frozenset((*_SLOT_ORDER, "_x", "_y", "_sizes", "_offsets", "_index_ref", "_net"))

#: The slots a hollow layer is born with that are not geometry: a
#: materialisation keeps them as they are.
_IDENTITY = ("_layer", "_datatype", "_layout", "_valid",
             "_raw", "_buffer_net", "_net_frame", "_props")

_INT64_MAX = (1 << 63) - 1

#: The original Layer attributes the routing replaced, by name.
_ORIGINAL = {}


def route_counts():
    """How many calls each routed command answered, and how many it refused.

    Returns
    -------
    dict
        ``{"cpp": {name: n}, "fallback": {name: n}}``: ``"fallback"`` counts
        the calls handed to the command's interface (:meth:`davinci.
        _cppcmds.CppCommandsMixin._cpp_fallback`), each one refused there.
    """
    return {"cpp": _ROUTED.snapshot(), "fallback": _FALLEN.snapshot()}


def log_summary():
    """Log this process's route counts and flatten costs on demand.

    Returns
    -------
    None
        One native run-log line per route, including hierarchy refusals.
        The existing exit summary remains unchanged.
    """
    from davinci import _cpphier

    counts = route_counts()
    counts.update(_cpphier.route_counts())
    for label, values in counts.items():  # loop-ok: route counter categories
        body = ", ".join(f"{key} {value}" for key, value in sorted(values.items()))
        _flatlog.log(f"[ROUTE] {label}: {sum(values.values())} calls ({body}) pid={os.getpid()}")
    events, size, seconds = _flatlog.totals()
    _flatlog.log(f"[ROUTE] flat: {events} events bytes={size} seconds={seconds:.6f} pid={os.getpid()}")


def _summary():
    """Print the route summary of a routed run, to stderr.

    Returns
    -------
    None
        Nothing; one line per route when anything was routed, and one
        more when the span merge had to merge a cluster in bands because
        the strips' seams would not glue (a fault of the engine, counted
        process-wide by ``_kernel.strip_merge_fallback_counts``; each
        such merge also logged a warning when it happened).
    """
    if _ROUTED or _FALLEN:
        for label, counts in (("cpp", _ROUTED), ("fallback", _FALLEN)):  # loop-ok: two
            body = ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
            sys.stderr.write(f"davinci.cpproute {label}: "
                             f"{sum(counts.values())} calls ({body})\n")
    # The geometry core merged nothing if it was never loaded.
    kernel = sys.modules.get("davinci._kernel")
    if kernel is None:
        return
    clusters, rings = kernel.strip_merge_fallback_counts()
    if clusters:
        sys.stderr.write(f"davinci.cpproute strip merge fell back to bands: "
                         f"{clusters} cluster(s) ({rings} rings) -- an engine "
                         f"fault, please report it\n")
    # The device lane, when a GPU run used it (davinci._cppgpu).
    lane = kernel.lane_counters()
    if lane["calls"] or lane["declined"] or lane["rejected_answers"]:
        sys.stderr.write(f"davinci.cpproute device lane: {lane['calls']} calls "
                         f"answered, {lane['declined']} declined, "
                         f"{lane['host_subjects']} subjects handed back, "
                         f"{lane['device_markers']} markers, "
                         f"{lane['rejected_answers']} rejected answers "
                         f"({kernel.lane_device()})\n")

    if lane["rejected_answers"]:
        sys.stderr.write("davinci.cpproute device answer rejection: an engine "
                         "fault, please report it\n")


def _after_fork():
    """Start worker diagnostics with this process's calls alone.

    Returns
    -------
    None
        Route counters and any inherited command context are reset.
    """
    _reset_route_counts(_ROUTED, _FALLEN)
    hier = sys.modules.get("davinci._cpphier")
    if hier is not None:
        hier._ANSWERED.clear()
        hier._REFUSED.clear()
    _flatlog._CURRENT.set(None)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)

atexit.register(_summary)


def count_route(name):
    """Count one call answered in C++.

    Parameters
    ----------
    name : str
        The command.

    Notes
    -----
    NO DEVICE MARK. A command on this route computes on the host on
    every run, and a device trace reports its host work rather than
    failing it. The distance checks a GPU run sends to the device are
    counted apart, by ``davinci._cppgpu.device_counts``.
    """
    _ROUTED.record(name)


def _key(layer):
    """The geometry core's layer key of a layer.

    Parameters
    ----------
    layer : Layer
        Any layer.

    Returns
    -------
    int
        ``layer << 16 | datatype``, each masked to 16 bits.
    """
    return ((layer._layer & 0xFFFF) << 16) | (layer._datatype & 0xFFFF)


def _host(column):
    """A column as a host numpy array, without a copy where possible.

    Parameters
    ----------
    column : numpy.ndarray
        The column.

    Returns
    -------
    numpy.ndarray
        The same values.
    """
    from davinci._kernel import _PinnedColumn, _P3Column

    if isinstance(column, _PinnedColumn) and not isinstance(column, _P3Column):
        return column.export()
    return np.asarray(column)


def _copy_slots(source, target):
    """Copy every Layer slot ``source`` has set onto ``target``.

    Parameters
    ----------
    source : Layer
        A full layer.
    target : Layer
        The layer taking its state; it claims every registry id it now
        names (``layer_state_names``).
    """
    from davinci._kernel import _operand_copy_slots

    _operand_copy_slots(source, target, _SLOT_ORDER)


def _width(layout):
    """The run's coordinate dtype.

    Parameters
    ----------
    layout : object
        The core layout a layer views.

    Returns
    -------
    numpy.dtype
        int64 when the run is int64, int32 otherwise.
    """
    return np.int64 if getattr(layout, "coord_width", "int32") == "int64" \
        else np.int32


def _answer_width(layout, *columns):
    """The dtype a route answer's columns are stored in.

    Parameters
    ----------
    layout : object
        The core layout the answer views.
    *columns : numpy.ndarray
        The answer's coordinate columns, as the geometry core gave them
        (int64).

    Returns
    -------
    numpy.dtype
        The run's width (:func:`_width`), every value fitting it.

    Raises
    ------
    OverflowError
        If a value does not fit that width.

    Notes
    -----
    NEVER NARROWED SILENTLY. The geometry core answers in int64, and a value
    past int32 on an int32 run wrapped in the cast to int32 and moved the
    shape to the far side of the plane. A real layout does
    not get there -- the reader widens a layout whose coordinates come
    near the int32 edge -- but a layer whose columns are wider than its
    layout says does. It is refused, as the conversions refuse it
    (``conversions._run_width``); widening instead would make a
    layer whose width disagrees with its layout's. One min/max pass per
    column, no copy.
    """
    return _checked_width(_width(layout), *columns)


def _checked_width(width, *columns):
    """:func:`_answer_width` for a width already read off the layout.

    Parameters
    ----------
    width : numpy.dtype
        The run's width, :func:`_width`.
    *columns : numpy.ndarray
        The answer's coordinate columns, int64.

    Returns
    -------
    numpy.dtype
        ``width``.

    Raises
    ------
    OverflowError
        If a value does not fit it.
    """
    from davinci._kernel import _operand_checked_width

    return _operand_checked_width(width, columns)


def _sync_threads():
    """Hand ``settings.threads``, when set, to the geometry core's OpenMP.

    Returns
    -------
    None
        Nothing.
    """
    from davinci._runcontext import sync

    sync()


from davinci._cppops import CppCommandsMixin  # noqa: E402


from davinci import _port_routes  # noqa: E402


@_operand_handle_slots
class CppLayer(*_port_routes.mixins(), CppCommandsMixin, Layer):
    """A Layer whose geometry lives in a flat-engine handle.

    Notes
    -----
    BORN HOLLOW. Only the identity slots are set at birth -- type,
    layer, datatype, layout, validity -- and every other Layer slot is
    left UNSET, so the first read of one lands in :meth:`__getattr__`,
    which materialises the whole layer and answers. After that the layer
    is an ordinary Layer that also keeps its handle.

    ``_source`` holds the product layer an adopted CppLayer was made
    from, keeping the engine memory its columns view alive.
    ``_mhandle`` is the merged handle commands read, which differs from
    ``_handle`` for a ``join`` -- the join's rows are its operands' rows,
    unmerged, and every command still reads them merged -- and for a
    boolean whose pieces touch at a point: KLayout answers the pieces
    apart and merges them before a merged-semantics command reads them.

    ``_split`` marks a ``-`` answer split by its partner's reach
    (``_cpp_boolean_by_reach``): its handle holds PARTS of the answer --
    the rows the partner never reached, then the pieces of the reached
    ones -- which may overlap and repeat, while the answer itself is their
    merge. Unlike a join's, those parts are not the answer's rows, so
    every reader of rows -- the columns, ``output``, ``size`` /
    ``sizes``, a row-index ``select`` -- reads the merged view
    (:meth:`_cpp_rows_handle`); only the connectivity reads the parts
    (:func:`rows_for_nets`).

    ``_outline`` marks an edge layer that is the edges of a merged polygon
    set, set where ``to_edges`` makes it from the merged region: the edge
    parts clip then need not key its endpoints as cuts when every edge is
    axis-parallel (``_port_p2.pxi`` ``port_p2_clip_prepare``).
    """

    __slots__ = ("_handle", "_mhandle", "_outline", "_rings", "_source", "_split")

    # Set through ``object.__setattr__`` where a layer is born or adopted;
    # declared here for readers (an annotation only, the slot is the storage).
    _mhandle: object

    @classmethod
    def born(cls, kind, like, handle, merged=None):
        """A hollow layer over a handle a command just produced.

        Parameters
        ----------
        kind : {"polygon", "edge"}
            What the handle holds.
        like : Layer
            The receiver: its layer, datatype and layout are inherited.
        handle : davinci._kernel.Region or davinci._kernel.Edges
            The geometry, as the command produced it.
        merged : davinci._kernel.Region, optional
            The merged view commands read, when it differs.

        Returns
        -------
        CppLayer
            The layer.
        """
        from davinci._kernel import _operand_born

        return _operand_born(cls, kind, like, handle, merged)

    @classmethod
    def adopt(cls, layer):
        """A product layer, given a handle -- built when first needed.

        Parameters
        ----------
        layer : Layer
            Any product layer.

        Returns
        -------
        CppLayer
            A full layer sharing ``layer``'s columns.

        Notes
        -----
        NOT CACHED. The handle lives on the CppLayer, so it lives as long
        as whoever holds the CppLayer: ``Layout.read_layer`` adopts every
        read once, and a deck keeps its reads, so a read layer is bridged
        once per run -- again only after ``davinci._cppheld`` released its
        region past the byte budget. A transient product layer -- a fallback's answer --
        is bridged each time a routed command takes it, and its handle
        dies with that command's operands.
        """
        if isinstance(layer, CppLayer):
            return layer
        obj = cls.__new__(cls)
        _copy_slots(layer, obj)
        for name, value in (("_handle", None), ("_mhandle", None),  # loop-ok: fixed
                            ("_rings", None), ("_source", layer),
                            ("_split", False)):
            object.__setattr__(obj, name, value)
        return obj

    def __getattr__(self, name):
        """Materialise on the first read of an unset Layer slot.

        Parameters
        ----------
        name : str
            The attribute normal lookup did not find.

        Returns
        -------
        object
            The slot's value, once the layer holds its columns.

        Raises
        ------
        AttributeError
            For any name that is not a Layer slot.
        """
        if name in _SLOTS:
            self._cpp_materialise()
            return object.__getattribute__(self, name)
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}")

    def _invalidate(self):
        """Mark this layer dead with the read it adopted, handles included.

        Notes
        -----
        Called by the layout's ``_forget`` (``_core._invalidate_with``):
        the columns this layer copied from its source view memory that is
        being released. The flat-engine handles hold their own copy of the
        geometry, but a forgotten layer answers nothing on either route,
        so they go too.
        """
        Layer._invalidate(self)
        for name in ("_handle", "_mhandle", "_rings", "_source"):  # loop-ok: four slots
            object.__setattr__(self, name, None)

    def _cpp_materialise(self):
        """Build the Layer columns from the handle, once.

        Raises
        ------
        RuntimeError
            If the layer has no handle to build from.
        """
        from davinci._kernel import _operand_materialise, _operand_saved_slot

        if self._handle is None:
            raise RuntimeError("a hollow C++ layer lost its handle")
        # THE IDENTITY SLOTS ARE THIS LAYER'S, not the fresh owner's: a body
        # may have set a net or property column on the hollow layer since
        # its birth (``nets()`` gives its select answer the net ids), and
        # copying the owner's defaults over them wiped that column.
        kept = {name: _operand_saved_slot(self, name)
                for name in _IDENTITY}  # loop-ok: fixed slots
        # THE MERGED-VIEW OWNER a selection registered (`_cpp_view_owner`)
        # stays this layer's merged view: references name its rows.
        mview = _set_slot(self, "_mview")
        if mview is not None:
            kept["_mview"] = mview
        # SO DOES THE MARK of a view another layer keeps (`forget()`), and
        # that of rows known to be merged edges (`edges_known_merged`).
        for name in ("_kept_as_view", "_edges_merged"):  # loop-ok: two slots
            if _set_slot(self, name):
                kept[name] = True
        # SO DO A GENERATED ANSWER'S COMPUTED ROWS (`_raw_rows`, what `raw()`
        # hands back): the columns built here are the merge's polygons, and
        # without them `polygons(...).raw()` read after any other command on
        # the layer answered the merged rows (one marker where the computed
        # rows hold two -- the NAT.6 chain's `raw().inside(nat)`).
        try:
            raw_rows = _operand_saved_slot(self, "_raw_rows")
        except AttributeError:
            raw_rows = None
        if raw_rows is not None:
            kept["_raw_rows"] = raw_rows
        reserved = _set_slot(self, "_lay_id")
        full = _operand_materialise(self, reserved)
        _copy_slots(full, self)
        for name, value in kept.items():  # loop-ok: fixed slots
            object.__setattr__(self, name, value)

    def _cpp_rings(self):
        """This layer's rows as a product ring stream, cached.

        Returns
        -------
        tuple of numpy.ndarray
            ``(x, y, sizes)``, int64: the handle's rows, or a split
            answer's merged view (:meth:`_cpp_rows_handle`).

        Notes
        -----
        THE STREAM'S OWN ARRAYS, as 1.2.0 kept them: ``rings()`` already
        hands back fresh int64 columns the layer owns. A second copy of
        each (``facade_column``) put three column-copy teams and a
        transient 16 B per vertex at every materialise (GF180 caravel
        comp: 16.2 M rows under one ``to_edges``) and changed no byte.
        """
        from davinci._kernel import _operand_cached_rings

        return _operand_cached_rings(self)


class MergedView(CppLayer):
    """``merged()`` of a route layer: its merged region now, its rows later.

    Notes
    -----
    TWO READERS, TWO FORMS, ONE ANSWER. A routed command reads the
    receiver's merged region, which the route builds once from the flat
    projection and keeps -- so the view's handle is that region and a
    routed consumer costs nothing more. An accessor or the report reads
    ROWS, built only on that first read
    (:meth:`_cpp_materialise`): that same region's rings for a flat
    receiver, the receiver's merge in its cells for a deep one.

    It behaves as an adopted read does: not hollow, its ``_source`` the
    receiver, its handle the merged region, a selection's reference naming
    the owner born over that region (``_cpp_view_owner``).

    WHY: on OpenTestChip (deep, the C++ route) Pad.fR_M1's
    ``metal1.merged().interacting(pad)`` built the deep merge -- 3,599
    stored rows to 194,453 rows in the cells, +2.2 GB and 62 s -- only for
    ``interacting`` to flatten and merge it again. Memory added before the
    rows are read: none (the region is the receiver's).
    """

    __slots__ = ()

    @classmethod
    def over(cls, receiver, region):
        """The view of ``receiver`` whose handle is ``region``.

        Parameters
        ----------
        receiver : CppLayer
            The route layer ``merged()`` was asked of.
        region : davinci._kernel.Region
            Its merged region, as its routed commands read it.

        Returns
        -------
        MergedView
            The view, marked as one its receiver keeps.
        """
        view = cls.born("polygon", receiver, region)
        object.__setattr__(view, "_source", receiver)
        object.__setattr__(view, "_kept_as_view", True)
        return view

    def _cpp_materialise(self):
        """Build the rows once: the region's rings, or a deep receiver's merge.

        Raises
        ------
        RuntimeError
            If the view lost its receiver.

        Notes
        -----
        A FLAT RECEIVER'S ROWS ARE THE REGION THE ROUTE ALREADY HOLDS -- the
        receiver's merge, which every routed command reads -- written out
        as rings once (16 B per vertex at int64), as any route answer's rows
        are. Their order and first vertices are the region's.

        A DEEP RECEIVER'S ROWS STAY ITS MERGE IN ITS CELLS
        (``_port_p2_cmds._native_merge_in_cells``), so a reader of them
        works on the hierarchy instead of a flat copy of a deep layer;
        where that merge declines, the merge of the placed rows attributed
        to the top answers.

        THE VIEW'S OWN RELATIONS ARE NOT THE ANSWER'S. ``_mview`` (the owner
        this view's selections name) and ``_kept_as_view`` stay what they
        were, None included: copying them from the built owner made the
        view name another layer's owner as its own, and with an empty
        receiver (whose ``_mview`` is this view) the view became its own
        merged-view owner and the next selection of the receiver walked
        that chain without end (``RecursionError`` in ``_cpp_view_owner``).
        """
        from davinci import flatness

        receiver = self._source
        if receiver is None:
            raise RuntimeError("a merged view lost its receiver")
        kept = {name: _set_slot(self, name)
                for name in ("_mview", "_kept_as_view")}  # loop-ok: two slots
        if receiver._layout is not None and flatness.prefers_deep(receiver):
            from davinci._kernel import _operand_saved_slot

            kept.update({name: _operand_saved_slot(self, name)
                         for name in _IDENTITY})  # loop-ok: fixed slots
            # UNCACHED: the receiver's `_mview` is this view, so the cached
            # `merged()` would hand it back unbuilt. The compiled merge in the
            # cells; where it declines, the merge of the placed rows
            # attributed to the top (`projected`).
            from davinci._port_p2_cmds import _native_merge_in_cells

            _copy_slots(_native_merge_in_cells(receiver, counted=False, projected=True), self)
        else:
            CppLayer._cpp_materialise(self)
        for name, value in kept.items():  # loop-ok: fixed slots
            object.__setattr__(self, name, value)


#: The route's own handle slot, which the layers below fill on first read.
_HANDLE_SLOT = CppLayer.__dict__["_handle"]

#: A route join of reads answers with its rows built when first read
#: (:class:`JoinedRows`; False: the rows are joined at once -- the A/B switch).
_DEFER_JOIN = [True]


def set_join_deferred(flag):
    """Switch the deferred route join on or off (A/B runs and tests).

    Parameters
    ----------
    flag : bool
        False: a route join of reads concatenates their rows at once, as
        before :class:`JoinedRows`.

    Returns
    -------
    bool
        The previous setting.
    """
    was = _DEFER_JOIN[0]
    _DEFER_JOIN[0] = bool(flag)
    return was


class JoinedRows(CppLayer):
    """A route join's answer whose rows are concatenated only when first read.

    Notes
    -----
    ``_joperands`` holds the layers the rows are read from, in order -- a
    chain of such joins is held as its leaves -- and ``_jholds`` the holds
    that keep them usable while the answer lives
    (``davinci._cpphier._hold_operands``). The route's ``_handle`` -- every
    operand's rows, unmerged, what a route join holds -- is built on its
    first read, exactly as the join built it before; the merged view
    (``_mhandle``) is what the join gave it: the operands' held union, or
    False (merged from the rows when first read).

    WHY. A boolean whose partner is a join of deep reads relates each
    operand on its own (``davinci._cpphier_cover``) and never reads the
    join's rows. On a 6 x 5.5 mm IHP block ``activ - psd.join(nsd_block)``
    exported psd's 6.8 M placed images as the join's flat rows, +790 MB
    held and +1.3 GB at the peak, for nothing. Memory before the rows are
    read: the operand tuple; after, what the join held before.
    """

    __slots__ = ("_joperands", "_jholds")

    @classmethod
    def over(cls, like, operands, merged):
        """A join answer over operands whose rows are read later.

        Parameters
        ----------
        like : CppLayer
            The join's receiver: its identity is the answer's.
        operands : tuple of CppLayer
            The layers whose rows, in order, are the answer's rows.
        merged : davinci._kernel.Region or bool
            The merged view, or False to merge the rows when first read.

        Returns
        -------
        JoinedRows
            The answer, its rows not built.
        """
        from davinci._cpphier import _hold_operands

        obj = cls.born("polygon", like, None, merged)
        object.__setattr__(obj, "_joperands", tuple(operands))
        object.__setattr__(obj, "_jholds", _hold_operands(obj, operands))
        return obj

    @property
    def _handle(self):
        """The join's rows, concatenated from the operands on first read.

        Returns
        -------
        davinci._kernel.Region or None
            The rows, unmerged; None once the layer is forgotten.

        Raises
        ------
        RuntimeError
            When an operand was invalidated before the rows were read.
        """
        from davinci._kernel import _operand_joined_handle

        return _operand_joined_handle(self)

    @_handle.setter
    def _handle(self, value):
        """Set the route's handle slot.

        Parameters
        ----------
        value : davinci._kernel.Region or None
            The rows, or None to forget them.
        """
        _HANDLE_SLOT.__set__(self, value)

    def rows_built(self):
        """Whether the rows have been concatenated, asked without building them.

        Returns
        -------
        bool
            True once the handle slot holds the rows.
        """
        from davinci._kernel import _operand_joined_built

        return _operand_joined_built(self)

    def pending_operands(self):
        """The operands a later join may take instead of this answer's rows.

        Returns
        -------
        tuple of CppLayer or None
            The operands while the rows are not built and the answer is
            valid; None otherwise.
        """
        from davinci._kernel import _operand_joined_pending

        return _operand_joined_pending(self)

    def _cpp_hollow(self):
        """Whether this layer holds only route geometry, asked without building the rows.

        Returns
        -------
        bool
            True while it holds its operands or its rows.
        """
        from davinci._kernel import _operand_joined_hollow

        return _operand_joined_hollow(self, CppLayer._cpp_hollow)

    def _invalidate(self):
        """Forget this layer and release its holds on the operands.

        Returns
        -------
        None
            Nothing; the layer answers nothing afterwards.
        """
        from davinci._kernel import _operand_joined_invalidate

        _operand_joined_invalidate(self, CppLayer._invalidate)

    def forget(self):
        """Release this layer; one whose rows were never built goes as it is.

        Returns
        -------
        bool or None
            True for an answer released without its rows; otherwise the
            route's ``forget``.
        """
        from davinci._kernel import _operand_joined_forget

        return _operand_joined_forget(self, CppLayer.forget)


def _concatenated_rows(operands):
    """The operands' rows, in order, unmerged: what a route join holds.

    Parameters
    ----------
    operands : tuple of CppLayer
        The join's operands (reads, or layers holding their rows).

    Returns
    -------
    davinci._kernel.Region
        Each operand's rows (``_cpp_rows_region``), joined left to right.

    Raises
    ------
    RuntimeError
        When an operand was invalidated: its rows are gone.
    """
    from davinci._kernel import _operand_concatenated

    return _operand_concatenated(operands)


def _set_slot(layer, name):
    """A slot's value if it is set, without materialising the layer.

    Parameters
    ----------
    layer : Layer
        Any layer, hollow or full.
    name : str
        The slot.

    Returns
    -------
    object
        Its value, or None when it is unset.
    """
    try:
        return object.__getattribute__(layer, name)
    except AttributeError:
        return None


def _from_record(like, record):
    """A full layer over the columns a store record holds.

    Parameters
    ----------
    like : CppLayer
        The hollow layer the record was reserved for: layer, datatype,
        layout, and whether its rows are merged.
    record : davinci.store.StoredLayer
        Its columns, built by :func:`reserve_owner`'s builder.

    Returns
    -------
    Layer
        The layer, ``lay_id`` the record's, its columns the record's own
        objects (no copy).
    """
    from davinci._kernel import _operand_from_record

    return _operand_from_record(like, record)


def reserve_owner(layer):
    """The registry id of a hollow layer's own rows, reserved once.

    Parameters
    ----------
    layer : CppLayer
        A hollow polygon or edge layer: its handle's rows are the rows a
        reference into it names.

    Returns
    -------
    int
        Its ``lay_id``: the one it has, or one the store reserves now and
        fills from the handle the first time anything resolves it.

    Notes
    -----
    THE BUILDER HOLDS THE HANDLE AND PLAIN VALUES, not the layer: the
    store belongs to the layout, and a builder holding a layer would hold
    the layout that holds the store (``store.py``, on cycles). The
    columns it registers are what :func:`_polygon_layer` or
    :func:`_edge_layer` would build -- one copy of the handle's rows, made
    only when an accessor or a report reads them.
    """
    from davinci._kernel import _operand_reserve_owner

    return _operand_reserve_owner(layer)


def _register_rows(kind, key, handle, store, lay_id):
    """Build a handle's rows as columns and register them under an id.

    Parameters
    ----------
    kind : {"polygon", "edge"}
        What the handle holds.
    key : tuple
        ``(layer, datatype, width)``.
    handle : davinci._kernel.Region or davinci._kernel.Edges
        The rows.
    store : davinci.store.LayerStore
        Where they register.
    lay_id : int
        The reserved id.

    Raises
    ------
    OverflowError
        If a coordinate does not fit the run's width.
    """
    from davinci._kernel import _operand_register_rows

    _operand_register_rows(kind, key, handle, store, lay_id)


def _owner_over(kind, layer, datatype, width, layout, data):
    """An owning, unregistered layer over a route answer's rows.

    Parameters
    ----------
    kind : {"polygon", "edge"}
        What ``data`` holds.
    layer, datatype : int
        The layer's numbers.
    width : numpy.dtype
        The run's width (:func:`_width`).
    layout : object or None
        The core layout the layer views; None for columns a store record
        keeps.
    data : tuple or numpy.ndarray
        ``(x, y, sizes)`` int64 for polygons, ``(n, 4)`` rows for edges.

    Returns
    -------
    Layer
        The layer; its ``poly_id`` column (edges) counts its own rows.

    Raises
    ------
    OverflowError
        If a coordinate does not fit ``width`` (:func:`_checked_width`).
    """
    from davinci._kernel import _operand_owner_over

    return _operand_owner_over(kind, layer, datatype, width, layout, data)


def _polygon_layer(like, x, y, sizes, clean=True):
    """A registered polygon layer over a ring stream.

    Parameters
    ----------
    like : Layer
        Supplies layer, datatype and layout.
    x, y, sizes : numpy.ndarray
        The ring stream, int64.
    clean : bool, optional
        Whether the rows are merged, so a reader may take them as they
        are.

    Returns
    -------
    Layer
        The owner, registered under a fresh id.

    Raises
    ------
    OverflowError
        If a coordinate does not fit the run's width (:func:`_answer_width`).
    """
    from davinci._kernel import _operand_polygon_layer

    return _operand_polygon_layer(like, x, y, sizes, clean)


def _edge_layer(like, rows):
    """A registered edge layer over ``(n, 4)`` rows, its own owner.

    Parameters
    ----------
    like : Layer
        Supplies layer, datatype and layout.
    rows : numpy.ndarray
        x1, y1, x2, y2 per edge.

    Returns
    -------
    Layer
        The edge owner. Its edges sit in the top cell's frame, as every
        flat-generated edge does.

    Raises
    ------
    OverflowError
        If a coordinate does not fit the run's width (:func:`_answer_width`).
    """
    from davinci._kernel import _operand_edge_layer

    return _operand_edge_layer(like, rows)


def pair_layer(like, first, second):
    """A registered edge-pair layer over two ``(n, 4)`` edge row sets.

    Parameters
    ----------
    like : Layer
        Supplies layer, datatype and layout.
    first, second : numpy.ndarray
        Row i of each is the pair's two edges.

    Returns
    -------
    Layer
        The owner; no pair symmetric. Pairs sit in the top cell.

    Raises
    ------
    OverflowError
        If a coordinate does not fit the run's width (:func:`_answer_width`).
    """
    from davinci._kernel import _operand_pair_layer

    return _operand_pair_layer(like, first, second)


def rows_for_nets(layer):
    """The layer whose rows the C++ net extraction reads for ``layer``.

    Parameters
    ----------
    layer : Layer
        A layer registered with a connectivity.

    Returns
    -------
    Layer
        ``layer`` itself; for a split ``-`` answer (``CppLayer._split``) a
        layer over its parts -- the far rows and the pieces, unmerged, as
        a join's rows are -- sharing its handle (no geometry copied).

    Notes
    -----
    WHY. Two rows that share a point conduct, so the parts make the nets
    their merge makes, and reading the parts never builds that merge: on
    basilisk (deep) the merge of ``metal1_drw - metal1_res`` is a power
    mesh of 10 M rings, which the connectivity is the only reader of. The
    nets' rows (``nets()``, the antenna) are then the parts, read merged
    by any merged-semantics command, as a join's are.
    """
    from davinci._kernel import _operand_rows_for_nets

    return _operand_rows_for_nets(layer)


def region_of(layer):
    """The merged flat-engine region of any polygon layer.

    Parameters
    ----------
    layer : Layer
        A polygon layer, product or C++.

    Returns
    -------
    davinci._kernel.Region
        Its merged geometry, flat, in the top cell's frame.

    Raises
    ------
    NotImplementedError
        When the layer cannot be bridged -- a raw layer, a reference
        into an unflattened layer, anything that is not polygons.

    Notes
    -----
    An audited deep read that holds no region yet hands back one built for
    this reader and not kept (``davinci._cppmeets.unkept_read_region``).
    """
    from davinci._kernel import _operand_region_of

    return _operand_region_of(layer)


def edges_of(layer):
    """The flat-engine edge set of any edge layer.

    Parameters
    ----------
    layer : Layer
        An edge layer, product or C++.

    Returns
    -------
    davinci._kernel.Edges
        Its edges.

    Raises
    ------
    NotImplementedError
        When the layer is not a flat edge layer.
    """
    return CppLayer.adopt(layer)._cpp_edges()


def _on_route_host(method, args, kwargs):
    """Call a route method on the host, even from inside a device block.

    Parameters
    ----------
    method : callable
        A bound route method.
    args, kwargs : tuple, dict
        Its arguments.

    Returns
    -------
    object
        Its answer.

    Notes
    -----
    A route command reached from a kernel running in the device block
    (``_kernel.run_context_accelerated``) leaves that block for its length:
    only the kernel that opened it computes on the device. Off the block
    -- every call but such a nested one -- this is one context read.
    """
    from davinci._kernel import _call_on_route_host

    return _call_on_route_host(method, args, kwargs)


def _dispatcher(name, original):
    """The Layer method that sends a routed command to the C++ route.

    Parameters
    ----------
    name : str
        The command.
    original : callable
        The Layer method it replaces.

    Returns
    -------
    callable
        A method that adopts a plain product layer and runs the route's
        own method on it; any other receiver, or a keyword call of a
        command that reads none, runs ``original`` (the interface).
    """
    from davinci._cppops import KEYWORD_COMMANDS

    takes_keywords = name in KEYWORD_COMMANDS

    def dispatch(self, *args, **kwargs):
        """Route one call.

        Returns
        -------
        object
            The command's answer.
        """
        if (kwargs and not takes_keywords) or type(self) is not Layer:
            return original(self, *args, **kwargs)
        if name in ("raw", "as_flat"):
            answer = original(self, *args, **kwargs)
            count_route(name)
            return answer
        adopted = CppLayer.adopt(self)
        answer = _on_route_host(getattr(adopted, name), args, kwargs)
        return self if name == "as_flat" and answer is adopted else answer

    # The public method's name and docs are carried on: they render into
    # the API pages and name the command in a refusal.
    functools.update_wrapper(dispatch, original)
    dispatch.__davinci_cpp_original__ = original
    return _flatlog.routed_command(name, dispatch)


def install():
    """Put the dispatcher on every routed Layer command, once.

    Returns
    -------
    None
        Nothing; a second call changes nothing.
    """
    if _ORIGINAL:
        return
    from davinci._cppops import ROUTED_COMMANDS

    for name in ROUTED_COMMANDS:  # loop-ok: command names
        # ON THE CLASS THAT DEFINES IT, not on Layer: a facade mixin owns
        # each command, and `vars(Layer)` is part of what the suite pins
        # (an `__or__` there would shadow the class operator's lookup).
        owner = next((k for k in Layer.__mro__  # loop-ok: class chain
                      if name in vars(k)), None)
        if owner is None:
            continue
        original = vars(owner)[name]
        _ORIGINAL[name] = original
        setattr(owner, name, _dispatcher(name, original))


def generated_layer(receiver, stream):
    """A generated ring stream merged by the C++ core, on the C++ route.

    Parameters
    ----------
    receiver : davinci.layer.Layer
        The command's receiver (an edge-pair layer for ``polygons``, a
        polygon layer for ``corners``): the answer takes its layer,
        datatype and layout.
    stream : tuple of numpy.ndarray
        ``(x, y, sizes)`` the command just computed, at the run's width.

    Returns
    -------
    CppLayer or None
        The merged answer as a C++-route layer, its rows the merge's
        polygons and ``raw()`` the computed rows; None for an empty
        stream, or when the C++ side refuses the stream (the caller then
        merges the rows itself).

    Notes
    -----
    WHY. On a fill lattice the euclidean pairs of a spacing check are
    sloped trapezoids crossing each other at every gap: the IHP deck's
    NBL.d on UHEE628_S2024_FILL turns 90,652 of them into 386 polygons
    with 39,347 holes, and the C++ merge answers the area KLayout 0.30.9
    answers to the dbu^2. The next command reads the region as it is,
    with no export of the rows.

    Memory: the stream as int64 host columns while the region is built
    (16 B per vertex, transient), then the region (the merge's polygons).
    """
    from davinci._kernel import _operand_generated_layer

    return _operand_generated_layer(receiver, stream)
