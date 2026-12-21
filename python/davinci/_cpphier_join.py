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
"""A join holding an audited read's stored rows, related only when read.

WHAT IT IS FOR. A deck joins a cut layer to the layers it sits on and checks
the union against a partner: the IHP GatPoly:filler spacing is
``activ.join(gatpoly).join(cont).join(psd).join(nsd_block).join(salblock)
.separation(gatpoly_filler, 1.1)``. :mod:`davinci._cpphier` keeps the
contacts STORED in such a join (:meth:`HierCppLayer._hier_absorb`): a contact
image apart from every other layer is a merged polygon of the union as it is
stored, one inside another layer is absorbed, the rest go flat. Deciding that
relates every image to each layer's merged region -- 43 M contact images on a
3.6 x 5 mm design -- for a check that reads only the images near a filler
polygon.

SO THE JOIN WAITS (:class:`_DeferredHierJoin`): the layers joined in are held,
a further join adds one, a ``separation`` relates nothing and reads only the
stored images within its reach of the partner, and any other command relates
the rows to every waiting layer at once, giving the same merged union the
joins would have given one by one.
"""

from __future__ import annotations

import math

import numpy as np

from davinci import _cpphier, _kernel
from davinci._cpphier import (_ANSWERED, _REFUSED, HierCppLayer, _exact_stream,
                              _projected_rings, _ReachedRows, _unmerged_union)
from davinci.cpproute import CppLayer

#: A join that keeps stored rows relates them to the layers joined in only
#: when a command reads it, and a ``separation`` of it relates nothing
#: (:class:`_DeferredHierJoin`; False: related at every join -- the A/B
#: switch, :func:`set_join_relate_deferred`).
_DEFER_RELATE = [True]

#: The slots behind :class:`_DeferredHierJoin`'s ``_hrows`` / ``_hpart``.
_HROWS_SLOT = HierCppLayer.__dict__["_hrows"]
_HPART_SLOT = HierCppLayer.__dict__["_hpart"]

#: The most cells the near join's zone grid (``P7Zone``) has along either axis: two
#: int64 tables of at most 4097 x 4097 entries (128 MB each) while a
#: separation gathers its rows. On a 5 mm design a cell is 1.2 um, about the
#: reach of the IHP filler spacings.
ZONE_GRID_SIDE = 4096

#: The share of the process's memory box that one near join's operand
#: exports may stay pinned in between its two passes (:func:`_pinned_streams`).
JOIN_PIN_SHARE = 8


def set_join_relate_deferred(flag):
    """Switch the deferred relating of a join's stored rows on or off.

    Parameters
    ----------
    flag : bool
        False: a join relates the stored rows to the layer joined in at
        once, and a separation of it reads the related rows, as before (A/B
        runs and tests).

    Returns
    -------
    bool
        The previous setting.
    """
    was = _DEFER_RELATE[0]
    _DEFER_RELATE[0] = bool(flag)
    return was


def _deferring():
    """Whether joins wait to relate their stored rows.

    Returns
    -------
    bool
        :func:`set_join_relate_deferred`'s setting, with the partial route
        on.
    """
    return bool(_DEFER_RELATE[0] and _cpphier._PARTIAL[0])


def join_part(view, others, flat_rows, part):
    """A join's flat part: the operands' rows, the rows gone flat and the part so far, unmerged.

    Parameters
    ----------
    view : HierCppLayer
        The layer whose stored rows the join keeps.
    others : tuple of Layer
        The polygon layers joined in (never kept stored).
    flat_rows : numpy.ndarray
        int64 kept rows that go flat now; every image of each is placed.
    part : Layer or None
        The flat part so far.

    Returns
    -------
    Layer
        The only piece as it is, or a :class:`davinci._cpphier._ReachedRows`
        over every piece's rows, merged once when a command reads it.

    Notes
    -----
    UNMERGED: uniting the merged regions at every join of a chain cost 26 s
    per step on SRAMBlocksTest_filled's six-layer GatPoly:filler union. Each
    piece goes in as the rows the read stored where it can
    (:func:`davinci._cpphier._exact_stream`): a merged region's ring export
    bends a sloped edge where a keyhole lands. Memory: every piece's
    vertices copied once (16 B a vertex) while the part is held.
    """
    pieces = [CppLayer.adopt(other) for other in others]  # loop-ok: operands
    if flat_rows.size:
        sizes, x, y = _projected_rings(view._hbase, flat_rows)
        pieces.append((x, y, np.asarray(sizes, dtype=np.int64)))
    if part is not None:
        pieces.append(part)
    if len(pieces) == 1:
        return pieces[0]
    return _unmerged_union(view, [
        piece if isinstance(piece, tuple) else _exact_stream(piece) for piece in pieces])  # loop-ok: pieces


def _stream_layers(layers):
    """The layers whose rows a carrier streams, a pending route join taken as its operands.

    Parameters
    ----------
    layers : iterable of Layer
        Polygon layers of a join.

    Returns
    -------
    list of Layer
        The same layers in order, except that a route join whose rows are
        not built yet (:meth:`davinci.cpproute.JoinedRows.pending_operands`)
        is replaced by its operands: the same rows, streamed one operand at
        a time, and the join does not build and keep every row of all of
        them for one read.
    """
    from davinci.cpproute import JoinedRows

    out = []
    for layer in layers:  # loop-ok: operands
        pending = layer.pending_operands() if isinstance(layer, JoinedRows) else None
        out.extend(_stream_layers(pending) if pending else (layer,))
    return out


def _pinned_streams(native, layers):
    """Stream every operand into a near join once, keeping the exports that fit the pin budget.

    Parameters
    ----------
    native : davinci._kernel.P7NearJoin
        The join being assembled; each operand's stream is added to it in
        operand order, so the first operand that fails to export fails first.
    layers : list of Layer
        Its operands (:func:`_stream_layers`).

    Returns
    -------
    list
        Per operand, its exported ``(x, y, sizes)`` while the exports kept so
        far fit ``memory box // JOIN_PIN_SHARE`` bytes, else None: the slope
        pass takes a kept export as it is and exports the others again.

    Notes
    -----
    MEMORY FOR SPEED WHILE IT CANNOT OOM: keeping every export spares the
    slope pass a second flat export of each operand, at the cost of holding
    them together; past the budget an operand is held one at a time, as
    before. The budget is read from the run's memory box when the join is
    assembled, so ``settings.max_memory_gb`` and a cgroup limit decide.
    """
    budget = _kernel._cache_memory_share(JOIN_PIN_SHARE)
    pinned, held = [], 0
    for layer in layers:  # loop-ok: operand handles, in order
        stream = _exact_stream(CppLayer.adopt(layer))
        native.add(*stream)
        size = sum(len(column) * column.dtype.itemsize for column in stream)  # loop-ok: three columns
        if held + size <= budget:
            held += size
            pinned.append(stream)
        else:
            pinned.append(None)
    return pinned


class _DeferredHierJoin(HierCppLayer):
    """A join's answer whose stored rows are not yet related to the layers joined in.

    Notes
    -----
    ``_hwait`` holds the polygon layers joined in since the stored rows
    were last related (never kept stored), in order. Until a command reads
    the rows or the flat part, nothing is related and no part is built:

    - a further ``join`` adds its layer to ``_hwait``, so a chain of K joins
      holds K layers and copies none (relating at every join rebuilt the
      part from the previous part's rows each time);
    - ``separation`` relates nothing (:meth:`_near_separation`);
    - anything else reads ``_hrows`` / ``_hpart``, which first relates the
      rows to every waiting layer at once (:meth:`_settle_join`): the same
      merged union the joins make one by one.

    WHY: the IHP deck's GatPoly:filler spacing joins the contacts to five
    layers and checks the join against the filler alone. Relating every
    contact image to each layer's merged region took 11 of the joins' 14 s
    on a 2 x 2 mm design and raised the resident memory by 5.2 GB on a
    3.6 x 5 mm one (greyhound_ihp_top), where the check reads only the
    contacts near a filler polygon. Memory while deferred: the tuple of
    waiting layers.
    """

    __slots__ = ("_hwait",)

    @classmethod
    def waiting(cls, like, rows, part, others, operands):
        """A join answer whose kept rows wait to be related to ``others``.

        Parameters
        ----------
        like : HierCppLayer
            The layer whose stored rows the join keeps (its read, its audit
            and its identity).
        rows : numpy.ndarray
            int64 kept rows, ascending, not related to ``others`` yet.
        part : Layer or None
            The flat part so far.
        others : tuple of Layer
            The polygon layers joined in and not related yet.
        operands : tuple
            The join's operands in order: the answer's rows.

        Returns
        -------
        _DeferredHierJoin
            The answer; nothing related, nothing copied.
        """
        obj = cls.over(like, like._hbase, rows, like._haudit, part=part, joined=operands)
        object.__setattr__(obj, "_hwait", tuple(others))
        return obj

    def _waiting(self):
        """The layers joined in and not related yet.

        Returns
        -------
        tuple of Layer
            Empty once related (or forgotten).
        """
        try:
            return object.__getattribute__(self, "_hwait")
        except AttributeError:
            return ()

    @property
    def _hrows(self):
        """The kept rows, related to every waiting layer first.

        Returns
        -------
        numpy.ndarray or None
            int64 kept rows, ascending.
        """
        self._settle_join()
        return _HROWS_SLOT.__get__(self, HierCppLayer)

    @_hrows.setter
    def _hrows(self, value):
        """Set the kept rows' slot.

        Parameters
        ----------
        value : numpy.ndarray or None
            The rows.
        """
        _HROWS_SLOT.__set__(self, value)

    @property
    def _hpart(self):
        """The flat part, built once every waiting layer is related.

        Returns
        -------
        Layer or None
            The part.
        """
        self._settle_join()
        return _HPART_SLOT.__get__(self, HierCppLayer)

    @_hpart.setter
    def _hpart(self, value):
        """Set the flat part's slot.

        Parameters
        ----------
        value : Layer or None
            The part.
        """
        _HPART_SLOT.__set__(self, value)

    def _settle_join(self):
        """Relate the kept rows to every waiting layer at once, as the joins would one by one.

        Notes
        -----
        EXACT, the merged union a join at a time makes: a row apart from
        every waiting layer stays stored, one wholly inside any of them is
        absorbed, the rest go flat with their twins
        (:meth:`HierCppLayer._hier_join_classes`); the part -- every waiting
        layer's rows beside the flat rows and the part so far -- is built
        once. When a layer cannot be related every row goes flat: the
        route's own join, every image in the part.
        """
        others = self._waiting()
        if not others:
            return
        object.__setattr__(self, "_hwait", ())
        if self._hbase is None:
            return
        rows = _HROWS_SLOT.__get__(self, HierCppLayer)
        try:
            stored, flat = self._hier_join_classes(others, rows)
        except (NotImplementedError, ValueError):
            _REFUSED["join: other not related"] += 1
            kept_rows, flat_rows = rows[:0], rows
        else:
            flat_rows, kept_rows = _kernel.hier_split_join(rows, flat, stored)
        part = join_part(self, others, flat_rows, _HPART_SLOT.__get__(self, HierCppLayer))
        _HROWS_SLOT.__set__(self, kept_rows)
        _HPART_SLOT.__set__(self, part)
        _ANSWERED["join rows flat"] += int(flat_rows.size)
        _ANSWERED["join absorbed"] += 1

    def _invalidate(self):
        """Forget this layer and the layers waiting to be related.

        Returns
        -------
        None
            Nothing; the layer answers nothing afterwards.
        """
        object.__setattr__(self, "_hwait", ())
        HierCppLayer._invalidate(self)

    def join(self, other):
        """Another layer joined in: it waits with the others, nothing related or copied.

        Returns
        -------
        Layer
            A :class:`_DeferredHierJoin` over the same rows waiting on one
            layer more; :meth:`HierCppLayer.join` -- related first -- for a
            call this does not take.
        """
        from davinci._cppops import _kind, _raw
        from davinci.cpproute import count_route

        others = self._waiting()
        if not (others and _deferring() and self._hier_usable()) \
                or _kind(other) != "polygon" or _raw(other) \
                or object.__getattribute__(other, "_layout") is not self._layout:
            return HierCppLayer.join(self, other)
        _ANSWERED["join deferred"] += 1
        count_route("join")
        return _DeferredHierJoin.waiting(self, _HROWS_SLOT.__get__(self, HierCppLayer),
                                         _HPART_SLOT.__get__(self, HierCppLayer),
                                         others + (other,), self._hjoin + (other,))

    def separation(self, other, *args, **kwargs):
        """``separation`` relating nothing (:meth:`_near_separation`), or as a related join.

        Returns
        -------
        Layer
            The edge-pair answer.
        """
        got = self._near_separation(other, args, kwargs) if self._waiting() else None
        if got is not None:
            return got
        return HierCppLayer.separation(self, other, *args, **kwargs)

    def _near_separation(self, other, args, kwargs):
        """``separation`` over the operands' rows and the stored images a partner reaches, or None.

        Parameters
        ----------
        other : Layer
            The partner.
        args, kwargs : tuple, dict
            The value and the options, as the deck wrote them.

        Returns
        -------
        Layer or None
            The edge-pair answer; None (counted) when the options read whole
            edges, a kept row is not a rectangle, the partner cannot be read,
            or it reaches most of the rows -- the join is then related and
            checked as before.

        Notes
        -----
        WHY EXACT: a pair needs a partner edge within ``d``, and the
        route's two-layer check merges only the rows whose box meets a
        partner edge's box grown by its reach, with the rows whose box meets
        one of their sloped edges (``Region.rows_in_reach``) -- the rows the
        whole merge agrees with there. A kept row is a rectangle, so an
        image the partner reaches meets a partner polygon's box grown by the
        reach: those images (and some near them, gathered by grid cell) go
        to the check as rows beside the operands' and the part's rows near
        it (:meth:`_near_carrier`), with every row and image meeting the box
        of a reached sloped row. Every row or image left out is one that
        check would not merge, so the pairs are the ones the related join
        gives. Nothing is related: an image lying in an operand merges into
        it, as in the union.

        Memory: the gathered images (32 B a box while gathered, 64 B a ring
        in the check's rows) and operand rows, transient; no image the
        partner does not come near is placed, and the operands are exported
        one at a time.
        """
        from davinci._cppchecks import plan_distance_check
        from davinci._cppops import _kind, _raw
        from davinci.cpproute import region_of

        if not (_deferring() and _cpphier._DISTANCE[0] and self._hier_usable()) \
                or _kind(other) != "polygon" or _raw(other):
            return None
        plan = plan_distance_check(self, "separation", args, kwargs)
        if plan is None or plan.net_match != "any" or plan.whole_edges \
                or plan.min_projection > 0 or plan.max_projection >= 0:
            _REFUSED["join deferred: separation options"] += 1
            return None
        rows = self._hier_present_unrelated()
        if not self._haudit.native.rectangles(rows):
            _REFUSED["join deferred: a row not a rectangle"] += 1
            return None
        try:
            theirs = region_of(other)
        except NotImplementedError:
            return None
        reach = int(plan.d) + 1
        sloped_reach = math.isqrt(2 * int(plan.d) ** 2) + 2 if plan.metric == "square" else reach
        carrier = self._no_rows() if theirs.is_empty() else \
            self._near_carrier(rows, theirs, reach, sloped_reach)
        if carrier is None:
            _REFUSED["join deferred: partner reaches most rows"] += 1
            return None
        _ANSWERED["separation near the partner"] += 1
        return CppLayer.separation(carrier, other, *args, **kwargs)

    def _no_rows(self):
        """The check's rows against an empty partner: none, nothing exported.

        Returns
        -------
        _ReachedRows
            An empty unmerged carrier with this layer's identity (a design
            without fill pairs nothing, and reads no operand).
        """
        from davinci import _kernel
        from davinci.cpproute import _key

        return _ReachedRows.born("polygon", self, _kernel.Region.empty(_key(self)), False)

    def _hier_present_unrelated(self):
        """The kept rows of positive area, read without relating them.

        Returns
        -------
        numpy.ndarray
            int64 positions into the read, ascending.
        """
        rows = _HROWS_SLOT.__get__(self, HierCppLayer)
        return self._haudit.native.present(rows)

    def _near_carrier(self, rows, theirs, reach, sloped_reach):
        """The rows the check merges: the operands', the part's and the kept images' near the partner, or None.

        Parameters
        ----------
        rows : numpy.ndarray
            int64 kept rows, every one a rectangle.
        theirs : davinci._kernel.Region
            The partner, merged (not empty).
        reach, sloped_reach : int
            dbu: how far the check's merge reaches from a partner edge, and
            from a sloped one along an axis (``Region.rows_in_reach``); a row
            or an image is gathered when its box may meet a partner
            polygon's box grown by the larger (the native near join's zone
            grid and the grid cells it gathers by).

        Returns
        -------
        davinci.cpproute.CppLayer or None
            The gathered rows the partner reaches, with the rows that can
            cross their sloped edges, merged as the check would merge them;
            None when the partner reaches more than half of the join's rows
            (every operand row and every image), where the check would merge
            them all.

        Notes
        -----
        WHY NOT EVERY OPERAND ROW: the check merges only the rows whose box
        meets a partner edge's box grown by its reach (the seeds) and the
        rows whose box meets the box of a sloped seed edge there (the
        cutters, ``Region.rows_in_reach``). A seed's box meets a grown
        partner polygon box, so the seeds are among the rows gathered here;
        a cutter can lie anywhere along a long sloped edge, so once the
        seeds are known, every row and image meeting the box of a gathered
        sloped row that the partner reaches is gathered too. Over the
        gathered rows the check's seeds and cutters are then its seeds and
        cutters over all of them, so its merge -- and every pair -- is the
        one it makes over every row. That merge is made here, of the same
        rows in the same order, and handed to the check as the answer's
        merged view.

        Memory: the operands' flat streams (16 B a vertex, 8 B a ring) kept
        for the slope pass while they fit :data:`JOIN_PIN_SHARE` of the
        memory box, the rest exported one at a time and again for that pass
        (:func:`_pinned_streams`); the zone's table (8 B a cell, at most
        4097 x 4097 cells) and the gathered rows.
        """
        from davinci.cpproute import _key, _sync_threads

        _sync_threads()
        native = _kernel.P7NearJoin(
            self._haudit.impl, self._haudit.native.mask(rows), self._haudit.native.images(rows),
            theirs, _key(self), reach, sloped_reach, _cpphier.TILE_IMAGES,
            _cpphier._TILE_CELLS[0], _cpphier.CELL_HALOS, _cpphier.CELL_GRID_SIDE, ZONE_GRID_SIDE)
        layers = list(self._waiting())
        part = _HPART_SLOT.__get__(self, HierCppLayer)
        if part is not None:
            layers.append(part)
        layers = _stream_layers(layers)
        pinned = _pinned_streams(native, layers)
        phase = native.prepare()
        if not phase:
            return None
        if phase == 2:
            for layer, stream in zip(layers, pinned):  # loop-ok: operand handles for the native slope pass
                native.add(*(stream if stream is not None else _exact_stream(CppLayer.adopt(layer))))
        del pinned
        picked, merged, images, operands = native.finish()
        _ANSWERED["join images gathered"] += images
        _ANSWERED["join operand rows gathered"] += operands
        return CppLayer.born("polygon", self, picked, merged)
