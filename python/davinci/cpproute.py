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
import collections
import functools
import os
import sys

import numpy as np

from davinci import _flatlog

from davinci.layer import Layer, layer_state_names

__all__ = ["CppLayer", "generated_layer", "install", "log_summary", "route_counts"]

#: Per command name: calls answered in C++, and calls that fell back.
_ROUTED = collections.Counter()
_FALLEN = collections.Counter()

#: Every slot a Layer has, across its mixins, the registry ids by their
#: counted names: in copy order (``_layout`` first), and as a set.
_SLOT_ORDER = layer_state_names()
_SLOTS = frozenset(_SLOT_ORDER)

#: The slots a hollow layer is born with that are not geometry: a
#: materialisation keeps them as they are.
_IDENTITY = ("_layer", "_datatype", "_layout", "_valid",
             "_raw", "_net", "_net_frame", "_props")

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
    return {"cpp": dict(_ROUTED), "fallback": dict(_FALLEN)}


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
    _ROUTED.clear()
    _FALLEN.clear()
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
    _ROUTED[name] += 1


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
    for name in _SLOT_ORDER:  # loop-ok: slot names
        try:
            value = object.__getattribute__(source, name)
        except AttributeError:
            continue
        object.__setattr__(target, name, value)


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
    if width is np.int64:
        return width
    from davinci._kernel import facade_fits

    for column in columns:  # loop-ok: coordinate columns
        parts = (column[:, i] for i in range(column.shape[1])) if column.ndim == 2 else (column,)  # loop-ok: coordinate columns
        if not all(facade_fits(part, width) for part in parts):  # loop-ok: coordinate columns
            raise OverflowError(
                "the route's answer has a coordinate that does not fit the "
                "run's int32 width")
    return width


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
        obj = cls.__new__(cls)
        for name, value in (("_lay_type", kind),  # loop-ok: fixed slots
                            ("_layer", like._layer),
                            ("_datatype", like._datatype),
                            ("_layout", like._layout), ("_valid", True),
                            ("_raw", False), ("_net", None),
                            ("_net_frame", None), ("_props", None),
                            ("_edges_merged", False),
                            ("_handle", handle), ("_rings", None),
                            ("_mhandle", merged), ("_source", None),
                            ("_split", False)):
            object.__setattr__(obj, name, value)
        return obj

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
        if self._handle is None:
            raise RuntimeError("a hollow C++ layer lost its handle")
        # THE IDENTITY SLOTS ARE THIS LAYER'S, not the fresh owner's: a body
        # may have set a net or property column on the hollow layer since
        # its birth (``nets()`` gives its select answer the net ids), and
        # copying the owner's defaults over them wiped that column.
        kept = {name: object.__getattribute__(self, name)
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
        raw_rows = _set_slot(self, "_raw_rows")
        if raw_rows is not None:
            kept["_raw_rows"] = raw_rows
        reserved = _set_slot(self, "_lay_id")
        if reserved is not None:
            # AN ID A REFERENCE ALREADY NAMES (`reserve_owner`): the columns
            # are the store's record under it, built once, so this layer
            # and every reference into it read the same columns.
            full = _from_record(self, self._layout.store.base(reserved))
        elif self._lay_type == "edge":
            full = _edge_layer(self, self._handle.rows())
        else:
            # MERGED-CLEAN ONLY WHEN THE ROWS ARE THE MERGED VIEW: a join's
            # rows overlap, and a reader that took them as merged would read
            # the overlaps twice (`a.join(b).area()`).
            full = _polygon_layer(self, *self._cpp_rings(),
                                  clean=self._cpp_rows_merged())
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
        if self._rings is None:
            self._rings = self._cpp_rows_handle().rings()
        return self._rings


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
            kept.update({name: object.__getattribute__(self, name)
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
        got = _HANDLE_SLOT.__get__(self, CppLayer)
        if got is None and self._joperands is not None:
            got = _concatenated_rows(self._joperands)
            _HANDLE_SLOT.__set__(self, got)
        return got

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
        return _HANDLE_SLOT.__get__(self, CppLayer) is not None

    def pending_operands(self):
        """The operands a later join may take instead of this answer's rows.

        Returns
        -------
        tuple of CppLayer or None
            The operands while the rows are not built and the answer is
            valid; None otherwise.
        """
        if self.rows_built() or not object.__getattribute__(self, "_valid"):
            return None
        return self._joperands

    def _cpp_hollow(self):
        """Whether this layer holds only route geometry, asked without building the rows.

        Returns
        -------
        bool
            True while it holds its operands or its rows.
        """
        return self._joperands is not None or CppLayer._cpp_hollow(self)

    def _invalidate(self):
        """Forget this layer and release its holds on the operands.

        Returns
        -------
        None
            Nothing; the layer answers nothing afterwards.
        """
        releases = _set_slot(self, "_jholds") or ()
        object.__setattr__(self, "_joperands", None)
        object.__setattr__(self, "_jholds", ())
        CppLayer._invalidate(self)
        for release in releases:  # loop-ok: operands
            release()

    def forget(self):
        """Release this layer; one whose rows were never built goes as it is.

        Returns
        -------
        bool or None
            True for an answer released without its rows; otherwise the
            route's ``forget``.
        """
        from davinci.layer import _kept_view

        if _kept_view(self) or self.rows_built():
            return CppLayer.forget(self)
        self._check()
        self._invalidate()
        return True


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
    rows = None
    for operand in operands:  # loop-ok: operands
        if not object.__getattribute__(operand, "_valid"):
            raise RuntimeError("a join's operand was forgotten before its rows were read")
        mine = operand._cpp_rows_region()
        rows = mine if rows is None else rows.boolean(mine, "join")
    return rows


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
    if record.lay_type == "edge":
        out = Layer("edge", like._layer, like._datatype,
                    edge_array=record.edge_array, layout=like._layout)
        out._edge_owner_id = record.lay_id
    else:
        out = Layer.from_vertices(like._layer, like._datatype, record.x,
                                  record.y, record.sizes,
                                  polygon_array=record.polygon_array,
                                  layout=like._layout)
        out._offsets = record.offsets
        out._clean = like._cpp_rows_merged()
    out._lay_id = record.lay_id
    return out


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
    held = _set_slot(layer, "_lay_id")
    if held is not None:
        return held
    handle, kind = layer._cpp_rows_handle(), layer._lay_type
    key = (layer._layer, layer._datatype, _width(layer._layout))

    def build(store, lay_id):
        """Register the handle's rows under the reserved id.

        Parameters
        ----------
        store : davinci.store.LayerStore
            The store resolving the id.
        lay_id : int
            The id.
        """
        _register_rows(kind, key, handle, store, lay_id)

    # AN EDGE OWNER IS RESERVED LIKE A POLYGON ONE, not registered at once.
    # The builder holds the edge set's memory cache only while a layer
    # names the id: the store drops a reserved id's builder with its last
    # claim (``LayerStore.release``), so the cache does not outlive the
    # layers that could read it. Registering at once copied every edge of
    # the owner into columns at its first routed selection -- 24 B per edge
    # kept, 56 B per edge at the peak -- for a selection that names a few:
    # on a design of 13.8 M flat contacts, 55 M edges for each selection
    # of ``contact.to_edges()``. AND IT IS DESCRIBED, so a question about
    # the owner itself -- original? deep? written flat? -- is answered
    # without building it (``store.ReservedLayer``): a report write of a
    # reference into it asks exactly that.
    store = layer._layout.store
    described = ((layer._layer, layer._datatype, "edge", int(handle.count()))
                 if kind == "edge" else None)
    lay_id = store.reserve(build, described)
    object.__setattr__(layer, "_lay_id", lay_id)
    return lay_id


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
    layer, datatype, width = key
    data = handle.rows() if kind == "edge" else handle.rings()
    out = _owner_over(kind, layer, datatype, width, None, data)
    out._register(store, is_original=False, lay_id=lay_id)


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
    from davinci.arrays import EdgeArray, PolygonArray
    from davinci._kernel import facade_column, facade_sequence

    if kind == "edge":
        # NUMPY COLUMNS, as the polygon answers below
        width = _checked_width(width, *(data[:, i] for i in range(4)))
        cols = [facade_column(data[:, i], width)
                for i in range(4)]  # loop-ok: four columns
        ids = facade_sequence(data.shape[0], increment=True)
        return Layer("edge", layer, datatype,
                     edge_array=EdgeArray(ids, *cols), layout=layout)
    x, y, sizes = data
    width = _checked_width(width, x, y)
    counts = facade_column(sizes, "uint32")
    # NUMPY COLUMNS, as a layer read from the file holds them.
    # These generated columns own their storage. Build their deferred facts
    # before attaching the layout used for identity and registration, so a
    # store reference can outlive the temporary materialisation layer.
    out = Layer.from_vertices(
        layer, datatype,
        facade_column(x, width),
        facade_column(y, width),
        facade_column(sizes, "int64"),
        polygon_array=PolygonArray(facade_sequence(counts.size, "uint32"),
                                   counts),
        layout=None)
    out._layout = layout
    return out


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
    out = _owner_over("polygon", like._layer, like._datatype,
                      _width(like._layout), like._layout, (x, y, sizes))
    out._register(like._layout.store, is_original=False)
    out._clean = clean
    return out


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
    out = _owner_over("edge", like._layer, like._datatype,
                      _width(like._layout), like._layout, rows)
    out._register(like._layout.store, is_original=False)
    out._edge_owner_id = out.lay_id
    return out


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
    from davinci.arrays import EdgePairArray
    from davinci._kernel import facade_column, facade_sequence

    width = _answer_width(like._layout, first, second)
    # numpy columns, as the route's distance answers hold them (_cppchecks._pair_layer)
    cols = [facade_column(side[:, i], width)
            for side in (first, second)  # loop-ok: two sides
            for i in range(4)]  # loop-ok: four columns
    sym = facade_sequence(int(first.shape[0]), "bool")
    out = Layer("edge_pair", like._layer, like._datatype,
                edge_pair_array=EdgePairArray(*cols, symmetric=sym),
                layout=like._layout)
    out._register(like._layout.store, is_original=False)
    return out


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
    from davinci._cpphier_cover import HierCoverLayer

    if isinstance(layer, HierCoverLayer) and layer._ctable is not None:
        # a cover's kept images and part, unmerged: they conduct as rows
        return layer.net_rows()
    if not isinstance(layer, CppLayer) or not _set_slot(layer, "_split"):
        return layer
    return CppLayer.born("polygon", layer, layer._handle, merged=False)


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
    from davinci._cppmeets import unkept_read_region

    region = unkept_read_region(layer)
    return CppLayer.adopt(layer)._cpp_region() if region is None else region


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
    from davinci._kernel import run_context_accelerated, run_context_width

    layout = getattr(getattr(method, "__self__", None), "_layout", None)
    if layout is not None:
        run_context_width(getattr(layout, "coord_width", "int32"))
    before = run_context_accelerated(False)
    try:
        return method(*args, **kwargs)
    finally:
        run_context_accelerated(before)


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
    from davinci import _kernel

    if int(stream[2].shape[0]) == 0:
        return None
    x, y, sizes = (_kernel.facade_column(c, "int64")
                   for c in stream)  # loop-ok: ring columns
    try:
        region = _kernel.Region.from_rings(_key(receiver), x, y, sizes,
                                           merge=True)
    except (ValueError, TypeError, OverflowError, ArithmeticError,
            RuntimeError, MemoryError):
        return None
    del x, y, sizes
    out = CppLayer.born("polygon", receiver, region)
    # the computed rows, for `raw()`
    object.__setattr__(out, "_raw_rows", stream)
    object.__setattr__(out, "_clean", True)
    return out
