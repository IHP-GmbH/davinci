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
"""The layers a reference can point AT, and the ids that name them.

A REFERENCE LAYER OWNS NO GEOMETRY. It names rows of a layer that does,
in that layer's own numbering, and reaches the vertices through this
store. So something has to hold the columns and hand out the ids, and
that is what is here.

WHY THE STORE HOLDS COLUMNS AND NOT ``Layer`` OBJECTS. A ``Layer`` holds
its layout STRONGLY -- it must not outlive the memory it views -- and the
layout holds its handles WEAKLY so a dropped layer dies at once
(``_core.pyx``). Registering ``Layer`` objects here would be a strong map
in the other direction, which is exactly the cycle that arrangement
exists to avoid. Columns have no back-reference, so there is no cycle and
the existing lifecycle is untouched.

WHY AN ID RATHER THAN THE LAYER KEY. The engine already has a layer key
-- ``(layer << 16) | datatype`` -- and it would have done for as long as
only file-loaded layers can be referenced. It will not do for long: a
command that generates new shapes produces a layer that owns geometry and
is not any file's layer, and a reference into it needs a name. The
registry id is that name, available now, so the day it is needed is an
addition rather than a migration.

THE FLAT IMPORT TAKES NO HIERARCHY. The parked design carried a cached
interaction map on each record so a reference could inherit it instead of
walking the hierarchy again. That win is hierarchical and stays with
the layer's own interaction map (:mod:`davinci.interactions`); a record
here is columns and identity, nothing else.

FORGETTING. The engine's own release primitive calls
:meth:`LayerStore.drop` for a read -- otherwise the columns here would
keep viewing memory the allocator has handed back.

A GENERATED RECORD LIVES AS LONG AS A LAYER NAMES IT. Every layer field
that holds an id -- an owner's own id, a reference's base, a generated
edge layer's polygon owner -- is a CLAIM (:meth:`LayerStore.claim`), given
back when the field changes or the layer dies (:meth:`LayerStore.release`).
The last release drops the record, and with it the columns: a command's
answer that nobody can read any more no longer stays until the layout
closes. Measured before this rule on a 2 M-contact design: the store's
generated records grew from 3 MB to 725 MB over one full deck run, 53
records of them named by no live layer. A record read from the layout
is never dropped this way: it views the engine's buffers, and only the
read release frees those.
"""

from __future__ import annotations

import collections
import threading

__all__ = ["StoredLayer", "LayerStore"]

#: WHETHER THIS THREAD IS APPLYING COUNT CHANGES, in any store. A
#: finaliser the collector runs on such a thread only queues its release
#: (:meth:`LayerStore._count`): waiting for a lock there could wait on
#: the thread itself, or on another thread waiting for this one's lock.
_APPLYING = threading.local()


class StoredLayer:
    """One referenceable layer's columns, and what names it.

    Holds no logic. A reference resolves to one of these and reads the
    vertex stream out of it; the reference's own ``index_ref`` says
    which of its rows the reference is made of.
    """

    __slots__ = ("lay_id", "layer", "datatype", "lay_type", "is_original",
                 "x", "y", "sizes", "offsets", "polygon_array",
                 "edge_array", "edge_pair_array", "text_array",
                 "deep_rows", "edge_variants", "edge_resolved", "in_cells")

    def __init__(self, lay_id, layer, datatype, lay_type, x, y, sizes,
                 offsets, polygon_array, edge_array, is_original,
                 edge_pair_array=None, text_array=None, deep_rows=False,
                 edge_variants=None, edge_resolved=False, in_cells=False):
        """Bind one referenceable layer.

        Parameters
        ----------
        lay_id : int
            The registry id. Unique within one layout, and the value a
            reference layer stores.
        layer, datatype : int
            Which layer, for messages and for the key lookup.
        lay_type : str
            One of ``LAYER_TYPES``; part of a layer's identity.
        x, y : array
            The vertex streams, AT THE RUN'S WIDTH. Never copied by
            anything here.
        sizes : array
            Vertices per row.
        offsets : array
            Exclusive scan of ``sizes``, with the total as its last row.
        polygon_array : PolygonArray
            The per-row columns.
        edge_array : EdgeArray
            The five columns of an owning edge layer, or None.
        is_original : bool
            True when this came from a Layout read, False when the layer
            owns geometry a command generated.
        edge_pair_array : EdgePairArray, optional
            The columns of an owning edge-pair layer, or None.
        text_array : TextArray, optional
            The columns of an owning LABEL layer, or None.
        """
        self.lay_id = int(lay_id)
        self.layer, self.datatype = int(layer), int(datatype)
        self.lay_type = lay_type
        self.x, self.y = x, y
        self.sizes, self.offsets = sizes, offsets
        self.polygon_array = polygon_array
        self.edge_array = edge_array
        self.edge_pair_array = edge_pair_array
        self.text_array = text_array
        self.is_original = bool(is_original)
        # GENERATED IS NO LONGER A SYNONYM FOR FLAT. A deep command's
        # output owns rows a command computed -- generated -- that
        # still sit in their cells' own frames, attributed by the
        # variant column. The flag says so, because the zeroed variant
        # column of a flat generated layer is indistinguishable from
        # an honest attribution to cell zero.
        self.deep_rows = bool(deep_rows)
        # THE PER-EDGE VARIANT COLUMN of a DEEP edge owner -- rows a
        # deep edge command computed, still in their cells' frames.
        # None on every other kind, including flat generated edges.
        self.edge_variants = edge_variants
        # WHETHER THOSE ROWS WERE COMPUTED UNDER THE WALK: attributed
        # to RESOLUTION frames (an edge boolean's or merge's answer),
        # in which case any two rows that coincide in flat space share
        # a frame and a frame-scoped scan is exact -- as opposed to a
        # row-local answer (centers, segments, a join of streams) whose
        # rows keep their own cells' frames and may coincide across
        # cells. Read by the deep edge merge.
        self.edge_resolved = bool(edge_resolved)
        # WHETHER A REPORT WRITES THESE ROWS IN THEIR CELLS. A deep
        # answer whose every row is in its own cell's frame (its identity
        # variant) is a marker of that cell wherever the cell is placed --
        # exactly what a report cell means, resolved through the layout
        # -- so the writer need not project it flat first. Set by the
        # producers that answer per cell on purpose (the lifting boolean
        # route); every other deep answer keeps the flat projection.
        self.in_cells = bool(in_cells)

    @property
    def size(self) -> int:
        """Row count.

        Returns
        -------
        int
            Rows in the owning layer's typed columns.
        """
        if self.lay_type == "polygon":
            return int(self.sizes.shape[0])
        if self.lay_type == "edge":
            return self.edge_array.size
        if self.lay_type == "edge_pair":
            return self.edge_pair_array.size
        if self.lay_type == "text":
            return self.text_array.size
        raise NotImplementedError(
            f"stored size for {self.lay_type!r} is not implemented")

    def __repr__(self) -> str:
        """Id, layer, kind and size.

        Returns
        -------
        str
            One line.
        """
        kind = "original" if self.is_original else "generated"
        return (f"<StoredLayer #{self.lay_id} {self.layer}/{self.datatype} "
                f"{self.lay_type} {kind} rows={self.size}>")


class ReservedLayer:
    """A reserved id's record before its columns are built.

    Answers what a record says about ITSELF -- id, layer, kind, and that
    it is generated flat rows (not original, not deep, written flat) --
    from the reservation, and builds the columns (:meth:`LayerStore.base`
    with ``build=True``) only when one of them is read, handing the read
    to the built record.

    WHY: a report write, a flatness question or a provenance check reads
    only those flags of a reference's owner, and answering them by
    building the owner copied every row of it -- on a design of 13.8 M
    flat contacts, a write of ``contact.to_edges().without_length(0.22)``
    built the owner's 55 M edges as columns (+1.26 GB, kept with the
    owner) to learn that it is not original.
    """

    __slots__ = ("lay_id", "layer", "datatype", "lay_type", "_store", "_size")

    #: The flags every reserved owner has: a command's flat answer.
    is_original = False
    deep_rows = False
    edge_resolved = False
    in_cells = False
    edge_variants = None

    def __init__(self, store, lay_id, layer, datatype, lay_type, size=None):
        """Bind the reservation.

        Parameters
        ----------
        store : LayerStore
            The store that reserved the id.
        lay_id : int
            The id.
        layer, datatype : int
            The owner's layer numbers.
        lay_type : str
            Its kind, ``"polygon"`` or ``"edge"``.
        size : int, optional
            Native row count, when supplied with the reservation.
        """
        self._store = store
        self.lay_id = int(lay_id)
        self.layer, self.datatype = int(layer), int(datatype)
        self.lay_type = lay_type
        self._size = size

    @property
    def size(self):
        """Read the native row count without constructing geometry columns.

        Returns
        -------
        int
            Described count, or the built record's count for old reservations.
        """
        return (self._store.base(self.lay_id, build=True).size
                if self._size is None else self._size)

    def __getattr__(self, name):
        """Build the columns on the first read of one, and answer from them.

        Parameters
        ----------
        name : str
            A :class:`StoredLayer` attribute this stand-in does not hold.

        Returns
        -------
        object
            The built record's attribute.
        """
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._store.base(self.lay_id, build=True), name)


class LayerStore:
    """The per-layout registry: ids in, columns out.

        lay_id = store.register(...)     -> a name for this layer
        store.base(lay_id)               -> its columns
        store.drop(l, d, kind)           -> the record goes, the id never
                                            comes back

    One of these belongs to each open layout. It is not shared, because
    an id means nothing outside the layout that issued it.
    """

    __slots__ = ("_by_id", "_by_key", "_next", "_pending", "_described",
                 "_claims", "_changes", "_lock")

    def __init__(self):
        """Start empty, issuing ids from zero.

        Notes
        -----
        The counter never goes backwards, not even across a
        :meth:`drop` or a :meth:`clear` -- an id that has been handed to
        a reference must not later name something else.
        """
        self._by_id = {}
        self._by_key = {}
        self._next = 0
        # IDS HANDED OUT BEFORE THEIR COLUMNS EXIST (:meth:`reserve`): id ->
        # the builder that registers them on the first :meth:`base`.
        self._pending = {}
        # WHAT A RESERVED ID'S RECORD SAYS ABOUT ITSELF, when its reservation
        # said it (:meth:`reserve`): id -> (layer, datatype, lay_type).
        self._described = {}
        # LAYERS NAMING EACH ID (:meth:`claim`): id -> count, ids with
        # no claim absent. Measured on CPython, ~84 bytes per live id:
        # ~52 for the dict entry, ~32 for an int key not shared already.
        self._claims = {}
        # COUNT CHANGES WAITING FOR THE LOCK (:meth:`_count`): the
        # releases of finalisers run on a thread that is applying
        # changes, and the change of each thread waiting for the lock.
        self._changes = collections.deque()
        self._lock = threading.Lock()

    def register(self, layer, datatype, lay_type, x, y, sizes, offsets,
                 polygon_array, edge_array=None, is_original=True,
                 edge_pair_array=None, text_array=None, deep_rows=False,
                 edge_variants=None, edge_resolved=False, in_cells=False,
                 lay_id=None):
        """Give a layer an id, or return the one it already has.

        Parameters
        ----------
        layer, datatype : int
            Which layer.
        lay_type : str
            One of ``LAYER_TYPES``.
        x, y, sizes, offsets : array
            The columns; see :class:`StoredLayer`.
        polygon_array : PolygonArray
            The per-row columns.
        edge_array : EdgeArray, optional
            The columns when ``lay_type == "edge"``.
        is_original : bool, optional
            True for a Layout read; False for generated geometry, which
            registers AT BIRTH under a fresh id.
        edge_pair_array : EdgePairArray, optional
            The columns when ``lay_type == "edge_pair"``.
        text_array : TextArray, optional
            The columns when ``lay_type == "text"``. A LABEL layer is
            registered for the same reason every other kind is: `texts`
            answers with a REFERENCE over the labels that matched, and a
            reference resolves through this store.
        lay_id : int, optional
            An id :meth:`reserve` handed out, whose builder is now
            registering the columns under it; omitted, a fresh id.

        Returns
        -------
        int
            The registry id.

        Notes
        -----
        EVERY CALL ISSUES A FRESH ID, and it is the engine that makes
        that safe for an original: reading a live layer a second time
        RAISES rather than handing out a second handle onto one buffer
        (``src/core/hierarchy/layer_reader.cpp``), so an original's key
        cannot already be here. A re-read after a release goes through
        :meth:`drop` first and gets a NEW id -- which is the
        ids-never-reused rule doing exactly its job.

        ONLY AN ORIGINAL IS KEYED. Two commands that both produce rows
        for 8/0 produce two different layers, so a generated layer is
        findable by its id and by nothing else.
        """
        if lay_id is None:
            lay_id = self._next
            self._next += 1
        elif lay_id in self._by_id or not 0 <= lay_id < self._next:
            raise ValueError(f"lay_id {lay_id} was not reserved here")
        self._pending.pop(lay_id, None)
        self._described.pop(lay_id, None)
        self._by_id[lay_id] = StoredLayer(
            lay_id, layer, datatype, lay_type, x, y, sizes, offsets,
            polygon_array, edge_array, is_original, edge_pair_array,
            text_array, deep_rows, edge_variants, edge_resolved, in_cells)
        if is_original:
            self._by_key[(int(layer), int(datatype), lay_type)] = lay_id
        return lay_id

    def reserve(self, build, described=None):
        """An id now, for columns registered when first asked for.

        Parameters
        ----------
        build : callable
            ``build(store, lay_id)``: registers the columns under
            ``lay_id`` (:meth:`register` with ``lay_id=``). Called at most
            once, by the first :meth:`base` of the id that reads columns.
        described : tuple, optional
            ``(layer, datatype, lay_type[, size])`` of a generated FLAT owner:
            given, :meth:`base` answers a :class:`ReservedLayer` until a
            column is read; omitted, the first :meth:`base` builds.

        Returns
        -------
        int
            The id, issued like any other and never reissued.

        Notes
        -----
        FOR AN OWNER WHOSE ROWS LIVE OUTSIDE PYTHON. The C++ route answers
        a selection as a reference into the merged view it read, and that
        view is a flat-engine handle: copying its rows into columns for
        every selection would cost what the reference exists to save. The
        builder holds the handle and plain values, never a ``Layer`` (see
        the module notes on cycles), and a chain of routed commands never
        calls it; a report or an accessor that resolves the reference
        does, once.
        """
        lay_id = self._next
        self._next += 1
        self._pending[lay_id] = build
        if described is not None:
            self._described[lay_id] = tuple(described)
        return lay_id

    def base(self, lay_id, build=False):
        """The columns behind one id.

        Parameters
        ----------
        lay_id : int
            A registry id.
        build : bool, optional
            Build a described reservation's columns now. By default a
            described reservation answers a :class:`ReservedLayer`, which
            builds them on the first read of one.

        Returns
        -------
        StoredLayer or ReservedLayer
            Its record.

        Raises
        ------
        KeyError
            If no such id is live in this layout -- never issued, or
            dropped because the engine released the memory it viewed.
        """
        lay_id = int(lay_id)
        described = self._described.get(lay_id)
        if described is not None and not build and lay_id in self._pending:
            return ReservedLayer(self, lay_id, *described)
        builder = self._pending.pop(lay_id, None)
        if builder is not None:
            builder(self, lay_id)
        try:
            return self._by_id[int(lay_id)]
        except KeyError:
            raise KeyError(
                f"lay_id {lay_id} is not live in this layout -- either it "
                f"was never registered here, or the layer it named has been "
                f"released and every reference into it died with it") from None

    def id_of(self, layer, datatype, lay_type):
        """The id an original already has, if it has one.

        Parameters
        ----------
        layer, datatype : int
            Which layer.
        lay_type : str
            One of ``LAYER_TYPES``.

        Returns
        -------
        int or None
            The id, or None if this layer was never registered.
        """
        return self._by_key.get((int(layer), int(datatype), lay_type))

    def originals(self, lay_type):
        """The live records of the layers read from the layout, of one kind.

        Parameters
        ----------
        lay_type : str
            One of ``LAYER_TYPES``.

        Returns
        -------
        list of StoredLayer
            One per read layer of that kind still held; O(reads).

        Notes
        -----
        FOR THE LAYOUT'S PROMOTION. A read record's columns are views of
        the tables, and a mid-run promotion widens the tables: the layout
        rebinds each record to the widened tables' views through this.
        """
        return [self._by_id[lay_id]
                for (_layer, _datatype, kind), lay_id in self._by_key.items()
                if kind == lay_type and lay_id in self._by_id]

    def drop(self, layer, datatype, lay_type) -> None:
        """Forget a record because its memory is going away.

        Parameters
        ----------
        layer, datatype : int
            Which layer.
        lay_type : str
            One of ``LAYER_TYPES``.

        Notes
        -----
        THE ONLY CALLER IS THE ENGINE'S RELEASE PRIMITIVE. The columns
        here are views of engine memory, so a record that outlived the
        tables would hand a reference a window onto freed pages. The id
        is not reissued: a later read of the same layer registers a new
        one, and every reference still holding the old id raises.
        """
        got = self._by_key.pop((int(layer), int(datatype), lay_type), None)
        if got is not None:
            self._by_id.pop(got, None)

    def drop_generated(self, lay_id) -> None:
        """Forget a generated record whose columns view a released read.

        Parameters
        ----------
        lay_id : int
            The record's id; an id already gone is ignored.

        Notes
        -----
        THE ENGINE'S RELEASE PRIMITIVE CALLS THIS beside :meth:`drop`, for
        a generated owner registered over the read's own views (the
        flatten of rows already flat copies nothing). Its record would
        otherwise outlive the tables and hand a reference into it a window
        onto freed pages. Claims on the id stay counted and are released
        as usual; the id is never reissued, so they raise in :meth:`base`.
        An original record is left alone -- only :meth:`drop` removes one.
        """
        record = self._by_id.get(int(lay_id))
        if record is not None and not record.is_original:
            self._by_id.pop(int(lay_id), None)

    def claim(self, lay_id) -> None:
        """Count one more layer naming ``lay_id``.

        Parameters
        ----------
        lay_id : int
            A registry id, live, reserved, or already dropped (a claim
            on a dropped id keeps nothing and costs one dict entry).

        Notes
        -----
        CALLED BY THE LAYER'S ID FIELDS (``davinci.layer._claimed_id``),
        never by a command: whoever writes an id into a layer has
        claimed it.
        """
        self._count(int(lay_id), 1)

    def release(self, lay_id) -> None:
        """Count one layer fewer naming ``lay_id``; drop it at the last.

        Parameters
        ----------
        lay_id : int
            An id claimed earlier.

        Notes
        -----
        AT ZERO A GENERATED RECORD GOES, its columns with it, and so does
        a reserved id's builder (which holds the flat-engine handle the
        columns would have been built from). A read's record stays: it
        views the engine's buffers and goes only through :meth:`drop`.
        The id is never reissued, so a stale integer that outlived every
        layer naming it raises in :meth:`base` rather than reading
        another layer's rows.
        """
        self._count(int(lay_id), -1)

    def _count(self, lay_id, step) -> None:
        """Queue one change of a claim count, then apply every queued one.

        Parameters
        ----------
        lay_id : int
            The id whose count changes.
        step : int
            +1 for a claim, -1 for a release.

        Notes
        -----
        A COUNT IS A READ-MODIFY-WRITE, and two threads interleaving one
        lose an update: measured, 8 threads creating and dropping
        references to one record ended with counts of 4 to 32 where 1 was
        right, and threads that only claimed left the count below the
        live layers, so the record went while a reference still named
        it. So every change is applied under ``_lock``.

        A FINALISER NEVER WAITS. A layer's finaliser releases its claims,
        and the collector may run one on a thread that is applying
        changes -- holding this lock, or another store's, or about to
        take one. Waiting there could deadlock (the lock is not
        reentrant, and a reentrant one would let the inner release land
        between the outer read and write), so on such a thread the
        change only goes on ``_changes`` (an append is atomic) and the
        thread's own drain applies it (:meth:`_apply_queued`). Every
        other change waits for the lock, so a holder applies its own
        change plus at most one queued change per waiting thread and the
        releases of its own finalisers -- not every change the other
        threads make while it holds the lock. The order of the queue is
        the order the fields were written, so a layer's claim always
        precedes its own release.
        """
        self._changes.append((lay_id, step))
        if getattr(_APPLYING, "active", False):
            _APPLYING.owed.append(self)
            return
        self._apply_queued()

    def _apply_queued(self) -> None:
        """Apply every queued change under ``_lock``, waiting for it.

        Notes
        -----
        THE THREAD IS MARKED APPLYING from before it waits for the lock
        until after it lets the lock go, so a finaliser the collector
        runs on it anywhere in between only queues -- into this store or
        another one -- and notes the store in the thread's ``owed``
        list. A change queued after its store's last drain would be left
        behind, so every store in that list is drained again, the same
        way, once this one is let go. Only this thread's own finalisers
        fill the list, so the extra holds end.
        """
        stores = [self]
        while stores:
            store = stores.pop()
            # THE LIST IS BOUND HERE: once the mark is cleared below, a
            # finaliser may start a drain of its own on this thread, which
            # replaces the thread's list.
            owed = _APPLYING.owed = []
            _APPLYING.active = True
            try:
                # ACQUIRE AND RELEASE BY NAME, not `with`: a lock wrapped to
                # count holds needs only those two methods.
                store._lock.acquire()
                try:
                    store._apply_all()
                finally:
                    store._lock.release()
            finally:
                _APPLYING.active = False
            for other in owed:  # loop-ok: stores this thread queued into
                if not any(other is s for s in stores):
                    stores.append(other)

    def _apply_all(self) -> None:
        """Apply the queued changes in order, until none is left.

        Notes
        -----
        Runs only under ``_lock``; only the holder pops, so the queue
        cannot empty between the test and the pop.
        """
        while self._changes:
            self._apply_count(*self._changes.popleft())

    def _apply_count(self, lay_id, step) -> None:
        """Apply one count change; drop the record when none is left.

        Parameters
        ----------
        lay_id : int
            The id.
        step : int
            +1 or -1.

        Notes
        -----
        Runs only under ``_lock`` (:meth:`_apply_queued`). The record is
        popped, not deleted: :meth:`clear` runs without the lock and may
        have emptied the map since the record was read.
        """
        left = self._claims.get(lay_id, 0) + step
        if left > 0:
            self._claims[lay_id] = left
            return
        self._claims.pop(lay_id, None)
        self._pending.pop(lay_id, None)
        self._described.pop(lay_id, None)
        record = self._by_id.get(lay_id)
        if record is not None and not record.is_original:
            self._by_id.pop(lay_id, None)

    def is_reserved(self, lay_id) -> bool:
        """Whether ``lay_id`` is reserved and its columns not built yet.

        Parameters
        ----------
        lay_id : int
            A registry id.

        Returns
        -------
        bool
            True while :meth:`reserve`'s builder waits for the first
            :meth:`base`; False once it ran, and for any other id.
        """
        return int(lay_id) in self._pending

    def is_read(self, lay_id) -> bool:
        """Whether ``lay_id`` names a record read from the layout.

        Parameters
        ----------
        lay_id : int
            A registry id.

        Returns
        -------
        bool
            True for a live original record; False for a generated one,
            a reserved id not built yet (it is never built here), or an
            id no longer live.
        """
        record = self._by_id.get(int(lay_id))
        return record is not None and record.is_original

    def is_live(self, lay_id) -> bool:
        """Whether ``lay_id`` names a record held now.

        Parameters
        ----------
        lay_id : int
            A registry id.

        Returns
        -------
        bool
            True for a built record, original or generated; False for a
            reserved id not built yet and for an id dropped or released.
        """
        return int(lay_id) in self._by_id

    def claims(self, lay_id) -> int:
        """How many layers name ``lay_id`` now.

        Parameters
        ----------
        lay_id : int
            A registry id.

        Returns
        -------
        int
            The count; 0 for an id no live layer names. A change another
            thread is applying at this moment may not be in it yet.
        """
        return self._claims.get(int(lay_id), 0)

    def clear(self) -> None:
        """Drop every record. Called when the layout itself goes away.

        Notes
        -----
        The layout's memory is what the records view, so they are
        meaningless past its lifetime and holding them would keep dead
        views reachable.

        NOT UNDER ``_lock``: the layout can go away inside a layer's
        finaliser, which may run while this thread applies a count, and
        waiting for the lock there would never end. A count applied
        after the clear names a record that is no longer here, which
        keeps nothing.
        """
        self._by_id.clear()
        self._by_key.clear()
        self._pending.clear()
        self._described.clear()
        self._claims.clear()

    def __len__(self) -> int:
        """How many layers are live in the registry.

        Returns
        -------
        int
            Record count, an id reserved for columns not yet built
            included.
        """
        return len(self._by_id) + len(self._pending)

    def __repr__(self) -> str:
        """Record count and the next id to be issued.

        Returns
        -------
        str
            One line.
        """
        return f"<LayerStore layers={len(self._by_id)} next_id={self._next}>"
