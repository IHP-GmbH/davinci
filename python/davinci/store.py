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

from davinci._kernel import ReadColumnSlot, _LayerRegistry, _ReservedLayerPayload, _StoredLayerPayload

__all__ = ["StoredLayer", "LayerStore"]


class StoredLayer(_StoredLayerPayload):
    """One referenceable layer's columns, and what names it.

    Holds no logic. A reference resolves to one of these and reads the
    vertex stream out of it; the reference's own ``index_ref`` says
    which of its rows the reference is made of.
    """

    x = ReadColumnSlot("_buffer_x", follow_width=True)
    y = ReadColumnSlot("_buffer_y", follow_width=True)
    sizes = ReadColumnSlot("_buffer_sizes")
    offsets = ReadColumnSlot("_buffer_offsets")

    __slots__ = ()

    def __init__(self, lay_id, layer, datatype, lay_type, x, y, sizes,
                 offsets, polygon_array, edge_array, is_original,
                 edge_pair_array=None, text_array=None, deep_rows=False,
                 edge_variants=None, edge_resolved=False, in_cells=False):
        """Bind the columns and identity of one owner.

        Parameters
        ----------
        lay_id, layer, datatype, lay_type : object
            Registry identity and layer kind.
        """
        super().__init__(lay_id, layer, datatype, lay_type, x, y, sizes,
                         offsets, polygon_array, edge_array, is_original,
                         edge_pair_array, text_array, deep_rows, edge_variants,
                         edge_resolved, in_cells)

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


class ReservedLayer(_ReservedLayerPayload):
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

    __slots__ = ()

    #: The flags every reserved owner has: a command's flat answer.
    is_original = False
    deep_rows = False
    edge_resolved = False
    in_cells = False
    edge_variants = None

    def __init__(self, store, lay_id, layer, datatype, lay_type, size=None):
        """Bind the reservation until a caller asks for columns.

        Parameters
        ----------
        store : LayerStore
            The registry that owns the builder.
        """
        super().__init__(store, lay_id, layer, datatype, lay_type, size)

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
        return self._built_attribute(name)


class LayerStore(_LayerRegistry):
    """The per-layout registry: ids in, columns out.

        lay_id = store.register(...)     -> a name for this layer
        store.base(lay_id)               -> its columns
        store.drop(l, d, kind)           -> the record goes, the id never
                                            comes back

    One of these belongs to each open layout. It is not shared, because
    an id means nothing outside the layout that issued it.
    """

    __slots__ = ()

    def __init__(self):
        """Start empty, issuing ids from zero.

        Notes
        -----
        The counter never goes backwards, not even across a
        :meth:`drop` or a :meth:`clear` -- an id that has been handed to
        a reference must not later name something else.
        """
        self._start()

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
        return self._register_record(
            StoredLayer, layer, datatype, lay_type, x, y, sizes, offsets,
            polygon_array, edge_array, is_original, edge_pair_array,
            text_array, deep_rows, edge_variants, edge_resolved, in_cells,
            lay_id)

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
        return self._reserve(build, described)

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
        return self._base(ReservedLayer, lay_id, build)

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
        return self._id_of(layer, datatype, lay_type)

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
        return self._originals(lay_type)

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
        self._drop(layer, datatype, lay_type)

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
        self._drop_generated(lay_id)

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
        return self._is_reserved(lay_id)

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
        return self._is_read(lay_id)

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
        return self._is_live(lay_id)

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
        return self._claims_for(lay_id)

    def clear(self) -> None:
        """Drop every record. Called when the layout itself goes away.

        Notes
        -----
        The layout's memory is what the records view, so they are
        meaningless past its lifetime and holding them would keep dead
        views reachable.

        Finalizers may reenter while the old records are released.
        """
        self._clear()

    def __len__(self) -> int:
        """How many layers are live in the registry.

        Returns
        -------
        int
            Record count, an id reserved for columns not yet built
            included.
        """
        return self._length()

    def __repr__(self) -> str:
        """Record count and the next id to be issued.

        Returns
        -------
        str
            One line.
        """
        return self._summary()
