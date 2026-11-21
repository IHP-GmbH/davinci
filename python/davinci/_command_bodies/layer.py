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
"""Preserved eager bodies moved out of :mod:`davinci.layer`."""

from __future__ import annotations

# ``self`` is a real ``Layer``: these methods are bound onto it.
# pylint: disable=no-member,assigning-non-slot

from davinci._command_bodies import unanswered


def _select_rows(layer, rows):
    """Check a selection's rows and compose them onto the owner's.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The receiver.
    rows : numpy.ndarray or sequence of int
        Row positions within this layer, sorted ascending and unique.

    Returns
    -------
    tuple
        ``(base_id, within, idx)``: the owner's registry id, the rows
        within this layer, and the same rows numbered in the owner.

    Notes
    -----
    User rows are validated at the interface, then a native gather composes
    them onto the owner's rows. A reference stays one hop from its owner.
    """
    from davinci import _kernel
    from davinci._hostforms import host_check_rings
    if layer._index_ref is None:
        base_id = layer._require_registered()
        within = host_check_rings(rows, layer.size, "select")
        return base_id, within, within
    within = host_check_rings(rows, int(layer._index_ref.shape[0]), "select")
    index = _kernel.facade_column(layer._index_ref, "int64", rows=within)
    return layer._ref_base_id, within, index


def _flatten_reference(layer):
    """``flatten()`` of a reference: its own rows, gathered, as an owner.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A ``polygon_ref`` layer (a selection answered as row positions in
        another layer).

    Returns
    -------
    Layer
        A generated polygon owner whose ``x`` / ``y`` / ``sizes`` are
        exactly the reference's rows, in the top cell's frame.

    Raises
    ------
    TypeError
        If the reference's rows sit in their cells' frames: composing
        them needs the owner's hierarchy, which a gather does not carry.

    Notes
    -----
    WHY: on a reference, ``x`` / ``y`` are the OWNER's columns (no copy is
    made to answer a selection) while ``sizes`` holds the selected rows, so
    the three read as one stream mix rows of different polygons. Export
    goes through ``flatten()``, whose answer owns its stream. A reference
    over rows already flat -- what the C++ route's selections answer --
    only needs its rows gathered, proportional to the answer.
    Empty references and selected top-cell rows also need no placement,
    even when other rows in the design belong to placed child cells.
    Child-frame rows require flattening their owner before selecting the
    intended subset again; stored-row access does not project placements.
    Properties already follow the reference's rows: copy them independently
    without applying the owner's row indices a second time.
    """
    from copy import deepcopy

    from davinci import flatness
    from davinci.layer import Layer

    layer._check()
    if not (int(layer.size) == 0 or flatness._is_flat_already(layer)
            or flatness._all_in_top(layer)):
        raise TypeError(
            "flatten() of a reference into rows held in their cells' frames "
            "is not supported: flatten the owner before making the selection, "
            "then select the intended subset in the flat owner")
    x, y, sizes, _ = layer.row_vertices()
    out = Layer.from_rings(layer, x, y, sizes)
    out._props = deepcopy(layer._props)
    return out


class LayerBodies:
    """The interface of the direct :class:`Layer` commands: their checks and documentation."""

    __slots__ = ()

    def merged(self, overlap_count=1):
        """Merge this layer -- THE merge, and A COMMAND.

        Parameters
        ----------
        overlap_count : int, optional
            How many input polygons must cover a point for it to be in
            the answer. 1, the default, is the union. Only a polygon
            receiver takes it.

        Returns
        -------
        Layer
            A registered owning layer of the receiver's own base kind:
            ``polygon`` over the merged rings, or ``edge`` over the
            merged collection, at this layer's coordinate width.

        Raises
        ------
        RuntimeError
            If the layout has released this layer's memory.
        TypeError
            If this holds neither polygons nor edges, or an edge
            receiver was given an overlap count.
        ValueError
            If ``overlap_count`` is not an integer.

        Notes
        -----
        THE OVERLAP COUNT IS THE ONE ARGUMENT, and it is the
        reference's own: ``merged(N)`` answers the ground at least N of
        the input polygons share, so ``merged(2)`` is what two
        overlapping shapes have in common and ``merged(1)`` is the
        union. The reference clamps a count below one up to one
        (``max(0, min_wc - 1)`` on a predicate of "more than"), and so
        does this.

        Each source polygon contributes one wherever its own winding is
        nonzero: coverage is ``sum_r [w_r != 0] >= max(1,N)``. Both lobes
        of a self-crossing ring count; winding 2 within one source still
        counts once. Different sources never cancel. A keyhole hole has
        winding zero in its source, including across the cut's return edge.

        AN OVERLAP COUNT IS A POLYGON QUESTION. The reference refuses
        it on an edge layer in as many words -- there is no area for
        two edges to share -- and so does this; a bare ``merged()`` on
        edges is still the winding merge below.

        AN EDGE RECEIVER IS ACCEPTED, and this is the route to a merged
        edge collection. The four edge selectors the reference runs over
        its MERGED receiver -- ``with_length``, ``without_length``,
        ``interacting``, ``not_interacting`` -- call it for the caller
        (unless the receiver is raw or merged already); no other command
        merges an edge receiver, and none merges edge OUTPUT. It is a
        WINDING: two coincident edges running opposite ways CANCEL, and
        that is what makes the answer the boundary of the merged
        REGION rather than a tidied pile of segments. Two abutting
        5-micron edges become one 10-micron edge -- the form a length
        window reads -- and the answer is marked merged
        (``davinci.layer.mark_edges_merged``) so no selector merges
        it again.

        IT RETURNS A LAYER, not the kernel's dict. Commands with
        merged-operand semantics obtain their merged inputs themselves;
        callers need not merge every input explicitly.

        A REFERENCE IS ACCEPTED and materialised first. A reference's
        rows live in someone else's array, so merging it in place would
        merge the OWNER; the copy carries the layout with it so the
        route still sees the design the rows came from.

        THE NATIVE MERGE supports flat and hierarchical layers.
        Under bending placements it merges per cell in C++; a routed
        command builds the flat merged view when it needs one.

        THE MERGE OF AN EMPTY LAYER IS THE EMPTY LAYER, returned
        without asking three kernels to prove it.

        ``overlap_count`` is accepted; there is no per-call device
        or slab-size override.
        """
        from davinci.evaluate import _overlap_count

        self._check()
        _overlap_count(overlap_count)
        raise unanswered("merged")

    @property
    def merged_polygon_array(self):
        """The merged rings, once a hierarchical merge has run.

        Returns
        -------
        dict or None
            ``x``, ``y``, ``sizes``, ``cell_trans_id`` and ``group``.
            None until :meth:`merge_interaction_groups` has run.

        Raises
        ------
        TypeError
            If this is not a polygon layer.

        Notes
        -----
        A SECOND GEOMETRY, not a replacement. The stored rings stay
        exactly as read -- a merge is one question asked of a layer,
        not a change to it -- and ``cell_trans_id`` here names the
        variant each merged ring was RESOLVED at, which for a group
        that reached across placements is the shallowest cell involved.
        """
        self._check()
        self._require("polygon")
        return self._merged

    def merge_interaction_groups(self, select=None, overlap=1):
        """Union each interaction group, at the level it belongs at.

        Parameters
        ----------
        select : array_like of int, optional
            Which groups to resolve, as group indices -- any integer
            array or sequence, flattened to a contiguous numpy int64
            array; all of them when omitted.
        overlap : int, optional
            Coverage count for the union kernel; 1 is the union.

        Returns
        -------
        dict
            The merged geometry, also cached on this layer: numpy
            arrays ``x`` and ``y`` (at the layer's coordinate width),
            ``sizes``, ``group`` (each ring's group index) and
            ``cell_trans_id`` (the cell variant it resolved in).

        Raises
        ------
        TypeError
            If this is not a polygon layer, or ``select`` is a string
            or holds non-integer objects.
        IndexError
            If ``select`` names a group this layer does not have.
        NotImplementedError
            Where the native map cannot keep a row's attribution or a
            counted union's crossings are fractional.

        Notes
        -----
        NOT WIRED INTO ``merged``. This is the internal operation
        several commands will want, and leaving it off the user-facing
        merge is deliberate: nothing should start paying for a
        hierarchy walk because it asked for something else.
        """
        raise unanswered("merge_interaction_groups")

    @property
    def net_ids(self):
        """The net of every row, or None when this layer carries none.

        Returns
        -------
        numpy.ndarray or None
            int64 per row, dense over one extraction, shared with every
            other layer of that extraction so ids compare across
            layers. Set by :meth:`nets`; kept by every select and by
            ``merged``; dropped by every builder.
        """
        raise unanswered("net_ids")

    def area(self, *bounds):
        """The layer's total area -- or the polygons whose area fits.

        Parameters
        ----------
        *bounds : int or float or None, optional
            NO argument reduces the whole layer to one number. One or
            two are a window and this delegates to :meth:`with_area`.

        Returns
        -------
        davinci.results.ScaledInteger or Layer
            The exact total in square microns with no argument; the
            reference :meth:`with_area` returns with a window.

        Raises
        ------
        TypeError
            If this layer is not polygons, or the call is neither zero,
            one nor two bounds.
        NotImplementedError
            If this layer has no layout to scale the total against.
        OverflowError
            If a ring, or the total, exceeds what int64 holds exactly.

        Notes
        -----
        TWO COMMANDS SHARE ONE NAME, because KLayout's decks do. The
        no-argument form is ``Region#area``, the total; the windowed
        form is ``with_area``, a filter -- and the PDK decks call
        ``.area(min, max)`` at 32 sites expecting a LAYER back, while
        nothing calls the bare property. Splitting them by arity is
        what lets both keep working; what must never happen is a
        silent number where a deck expects polygons.

        MERGED, AS THE REFERENCE'S ``area`` IS. Overlapping rows are
        counted once: the total is the merged polygons' (measured on
        KLayout 0.30.9: two overlapping 1 x 1 boxes read 1.5, not 2),
        and a ``raw()`` receiver's rows contribute separately.

        EXACT, AND UNDIVIDED. The answer carries an integer numerator
        in square dbu beside its scale, so the ratio a deck actually
        wants -- ``poly.area() / chip.area()`` -- stays exact instead of
        rounding through a float on the way out.
        """
        raise unanswered("area")

    @property
    def bbox(self):
        """The box that bounds every row of this layer.

        Returns
        -------
        davinci.results.Box
            Four integer dbu corners at the run's width, or an
            explicitly EMPTY box.

        Raises
        ------
        TypeError
            If this layer is neither polygons nor edges.
        NotImplementedError
            If this layer has no layout to scale the corners against.

        Notes
        -----
        A PROPERTY, because the decks read it as one: ``chip_bbox =
        CHIP.bbox``, then ``chip_bbox.width`` and ``.height``.

        BOTH RECEIVERS, ONE ANSWER. A polygon layer bounds its
        vertices; an edge layer bounds BOTH endpoints of every edge,
        which is not the same reduction and gives the same answer for
        the edges of the same polygons.

        EMPTY IS A STATE. A layer with no vertices has no box, and
        :attr:`~davinci.results.Box.empty` says so rather than
        returning the point box at the origin -- which is a real answer
        a different layer really gives.

        NO ARITHMETIC. The corners are coordinates that were already in
        the columns, so a layer spanning the whole signed range reports
        it exactly instead of being refused for a difference nobody
        asked for.
        """
        raise unanswered("bbox")

    def is_empty(self) -> bool:
        """Whether this layer holds no rows at all.

        Returns
        -------
        bool
            True when the row count is zero.

        Raises
        ------
        TypeError
            If this layer is not polygons.
        RuntimeError
            If the layer has been forgotten.

        Notes
        -----
        A METHOD, AND WITHOUT THE QUESTION MARK. KLayout spells it
        ``is_empty?``, which is not a legal Python identifier -- the
        same problem ``in_`` solves with a trailing underscore. The
        decks write ``seal_l_l1.is_empty()``, so this is called.

        OBJECT EMPTINESS, NOT GEOMETRIC. A row with no vertices has
        an empty box; point and collinear rows have degenerate boxes.
        All have zero area, and this answers False for each: the
        question is whether there are rows, and it is answered from the
        row count without reading a single coordinate.
        """
        raise unanswered("is_empty")

    @property
    def size(self) -> int:
        """How many of whatever this layer holds.

        Returns
        -------
        int
            The count.

        Notes
        -----
        Dispatched on ``lay_type``, so it is always the count of the
        layer's OWN content: polygons for a polygon layer, never its
        backing edges.

        A REFERENCE COUNTS ITS OWN ROWS, not the owner's, and does it
        without touching the owner at all -- the length of the index is
        the answer for every one of the four reference kinds.
        """
        self._check()
        raise unanswered("size")

    @property
    def multiplicity(self):
        """How many times each cell appears in the flat projection.

        Returns
        -------
        numpy.ndarray
            An int64 count per cell, a view of the native placement
            tree's own column; the top cell is one.

        Raises
        ------
        TypeError
            If this is not a polygon layer.
        OverflowError
            If a cell's count exceeds int64.

        Notes
        -----
        CACHED, because it is the same vector for every question asked
        of this layer and the level pass that builds it is not free.

        A fact about the DESIGN, not about this layer's geometry: two
        layers of one layout have the same multiplicity. It is read off
        the layout's placement tree -- the one a flatten of this layer
        uses -- and kept on the layer that asked.
        """
        raise unanswered("multiplicity")

    def multiplicity_totals(self):
        """Flat row count and doubled area, WITHOUT flattening.

        Returns
        -------
        int
            Rows the flat projection would hold.
        int or None
            Their total doubled area in dbu^2 for a polygon receiver;
            None for a kind that has no area.

        Raises
        ------
        RuntimeError
            If the layout has released this layer's memory.
        TypeError
            For a text REFERENCE, which cannot exist: a text layer never
            registers, so nothing can point at one.

        Notes
        -----
        The hier-equals-flat gate, and it is trustworthy precisely
        BECAUSE no flattening happens -- a bug in the flattener cannot
        make it agree with itself.

        EVERY RECEIVER KIND ANSWERS, not only a polygon one. The
        weighting rules, the fast passes and what a reference resolves
        through are all in :mod:`davinci.flatness`; this is the surface.

        WHAT IT STILL CANNOT PROMISE. A non-orthogonal placement rounds
        its vertices to the grid, so its true area differs from any
        prediction by up to the perimeter in dbu -- irreducible, and the
        reason this is exact for orthogonal placements at any
        magnification and approximate otherwise.
        """

        self._check()
        raise unanswered("multiplicity_totals")

    @property
    def flatness_ratio(self) -> float:
        """How close this layer's stored form already is to its flat one.

        Returns
        -------
        float
            Stored rows over the rows the flat projection would hold, in
            ``(0.0, 1.0]``. 1.0 for a design with no reuse and for every
            layer a command produced; 0.001 for a cell of a thousand
            shapes placed a thousand times.

        Raises
        ------
        RuntimeError
            If the layout has released this layer's memory.

        Notes
        -----
        WHAT EVERY COMMAND ROUTES ON -- see :attr:`merge_route` and
        :meth:`as_flat`. Cached, and neither operand needs a flatten:
        the numerator is :attr:`size` and the denominator is the count
        half of :meth:`multiplicity_totals`.
        """

        self._check()
        # The C++ route answers this (``_port_p8_cmds.native_ratio``);
        # the interface is reached only for a call that route refuses.
        raise unanswered("flatness_ratio")

    @property
    def merge_route(self):
        """Which route ``merged`` over this layer takes.

        Returns
        -------
        str
            ``"flat"`` above the flatten threshold -- the projection is
            cheap and the flat kernels run on it -- or ``"deep"`` at or
            below it for a stored polygon OWNER, whose merge resolves
            its interaction groups in place.

        Raises
        ------
        RuntimeError
            If the layout has released this layer's memory.
        TypeError
            If this is not a polygon layer.
        NotImplementedError
            If :attr:`flatness_ratio` is at or below the threshold on a
            receiver the deep merge cannot serve -- a REFERENCE, whose
            rows are a subset of a walk that maps the whole layer.

        Notes
        -----
        THE DISPATCH ALONE, separated from the merge so that "which
        route was taken" can be asserted without running one. A test
        that had to time a merge to make that statement would be
        measuring something else.

        IT ROUTES ON THE RATIO. It used to ask ``design_is_flat`` and
        refuse ANY hierarchy at all, which refused a design that was
        99% flat exactly as hard as one that was 0.1% flat. On a flat
        layout the answer still costs two integer comparisons, because
        :func:`davinci.layout.design_is_flat` is the ratio's own first
        fast pass.
        """
        from davinci import flatness

        self._check()
        self._require("polygon")
        deep_ok = not self.is_ref and self._polygon_array is not None
        return flatness.route(self, deep=deep_ok)

    def select(self, rows):
        """The reference layer naming a subset of this layer's rows.

        Parameters
        ----------
        rows : numpy.ndarray or sequence
            Row positions to keep, sorted ascending and unique. On a
            reference these are positions WITHIN it, not in its owner.

        Returns
        -------
        Layer
            A ``"<kind>_ref"`` layer over the same layer/datatype,
            owning no geometry.

        Raises
        ------
        ValueError
            If ``rows`` is not a sorted, in-range set.
        NotImplementedError
            If this layer owns arrays but never registered, so there is
            nothing for a reference to point at -- or if ``rows`` is a
            CALLABLE, which is the reference's block form.

        Notes
        -----
        THE BLOCK FORM IS NOT HERE, AND THE REFUSAL SAYS SO. The
        reference's ``select { |polygon| ... }`` runs an interpreter
        callback per row -- "inherently slow", in its own
        documentation -- and both ported ``get_circle`` helpers call it
        that way. A per-row Python callback is exactly what this
        package does not do, so the guard names the gap instead of
        failing deep inside with an unreadable error.

        THE FULL-SELECT PRIMITIVE. Every command that keeps some rows
        and changes no coordinate ends here, which is why the kinds it
        can produce are exactly the kinds that exist.

        A SELECT OF A SELECT IS ONE HOP. The rows are composed against
        the existing reference at construction, so the result names the
        ultimate owner directly and no accessor ever walks a chain.
        """
        raise unanswered("select")

    def select_edges(self, rows):
        """Reference selected implicit boundary rows of polygons.

        Parameters
        ----------
        rows : numpy.ndarray or sequence
            Sorted unique positions in this layer's implicit edge stream.

        Returns
        -------
        Layer
            An ``edge_ref`` one hop from the ultimate polygon owner.

        Notes
        -----
        Row ``j`` ends at vertex ``j``. On a polygon reference, input rows
        are positions in that reference and are mapped to ultimate rows at
        construction, just as :meth:`select` flattens polygon chains.

        NOT ROUTED, deliberately. This is index arithmetic over the rows
        the receiver already has, not a command -- and the row positions
        a caller passes are positions in THAT stream. Flattening here
        would silently re-number them. The commands that produce edges,
        :meth:`edges` and :meth:`to_edges`, route their receiver instead.
        """
        raise unanswered("select_edges")

    def with_area(self, *bounds):
        """The polygons whose area falls in a window, as a reference.

        Parameters
        ----------
        *bounds : int or float or None
            One value selects that area EXACTLY; two are ``(min, max)``
            with ``None`` for an open bound. Square microns, converted
            once against the run's ``dbu``.

        Returns
        -------
        Layer
            A ``"polygon_ref"`` over the rows that pass, in this
            layer's own row order, owning no geometry.

        Raises
        ------
        TypeError
            If this layer is not polygons, or the call is neither one
            bound nor two.
        NotImplementedError
            If this layer has no layout to convert a rule value
            against, or owns arrays it never registered.

        Notes
        -----
        MEASURED AGAINST THE ORACLE, NOT DERIVED. The window is
        HALF-OPEN -- ``min <= A < max`` -- so a polygon exactly on the
        lower bound is KEPT and one exactly on the upper is NOT. A
        row's area is the floored half of the doubled shoelace and the
        threshold stays single, which is what makes the exact form
        ``A == T`` admit both ``2T`` and ``2T + 1``.

        ``0`` IS A BOUND AND ``None`` IS NOT ONE. They are told apart
        by identity and never by truth: a zero minimum is a live
        comparison that happens to admit every area, and dropping it
        for being falsy would be a different command. Two open bounds
        select everything, which is the identity and not an error, and
        a minimum above the maximum selects nothing without a guard --
        the two comparisons simply cannot both hold.

        NOTHING IS MATERIALISED. The measurement streams the owner's
        vertices and the answer is row POSITIONS, so an empty layer
        takes the ordinary path and yields an empty reference rather
        than meeting an early return, and no coordinate is copied.
        """

        self._require_kind("polygon")
        raise unanswered("with_area")

    def edges(self):
        """The layer's edges as columns, BUILT NOW rather than stored.

        Returns
        -------
        tuple of numpy.ndarray
            ``(x1, y1, x2, y2)``, one row per edge: integer columns at
            the run's coordinate width (int32 or int64), as the rows
            store them.

        Raises
        ------
        TypeError
            If this layer is neither polygons nor a polygon reference.

        Notes
        -----
        THE IMPLICIT STREAM, AS DRAWN: row ``j`` ENDS at vertex ``j``
        (:func:`davinci._native_builders.drawn_edges`), one row per stored
        vertex of the flat rows. A structural accessor over this layer's
        own rows, which is why it does NOT read the merged polygons:
        :meth:`to_edges` is the command.
        """
        from davinci._native_builders import drawn_edges

        self._require_kind("polygon")
        return drawn_edges(self)[1:]

    def to_edges(self):
        """Materialize polygon boundaries as a registered edge layer.

        Returns
        -------
        Layer
            Fresh owning ``edge`` layer, one row per source vertex.

        Notes
        -----
        MERGED SEMANTICS: the edges are the MERGED polygons' boundaries
        -- an interior seam of two overlapping or abutting rows is not
        an edge, as the reference's ``edges`` has it -- unless the
        receiver is ``raw()``. Measured on the contact testcase:
        ``metal1.to_edges()`` gave 1,200 edges over the raw rows and
        KLayout 1,180, the 42.84 um of difference being interior seams
        (``evidence/contact/twin_contact_merged``). Beyond the merge
        this copies endpoints and provenance only; it walks no
        hierarchy and does no coordinate arithmetic.

        ON AN EDGE-PAIR LAYER it is the reference's ``edges`` on an
        edge-pair collection: both edges of every pair as one edge
        layer, the first then the second, pair by pair. The polygon
        form's name is kept because ``edges()`` on this engine is the
        raw column form; see the edge-pair conversions for the rows.
        """

        if self.lay_type.removesuffix("_ref") != "edge_pair":
            self._require_kind("polygon")
        raise unanswered("to_edges")

    def as_flat(self):
        """This layer as the flat rows a command runs on.

        Returns
        -------
        Layer
            ``self`` when its rows already ARE the flat projection, or a
            flattened copy when they are not.

        Raises
        ------
        RuntimeError
            If the layout has released this layer's memory.
        NotImplementedError
            When :attr:`merge_route` refuses the layer.

        Notes
        -----
        THE ONE ROUTING CALL every command makes, and the reason it
        returns a LAYER rather than a verdict: above the threshold the
        command runs on flattened rows, which are not the rows the
        caller holds.
        """

        self._check()
        # The C++ route answers this (``_port_p8_cmds.as_flat_layer``);
        # the interface is reached only for a call that route refuses.
        raise unanswered("as_flat")

    def flatten(self):
        """The layer flattened into the TOP CELL's frame, UNMERGED.

        Returns
        -------
        Layer
            A polygon layer over the flat rings, unmerged. The SAME
            class a read returns -- it differs in whose frame the
            coordinates are in, not in how they are held.

        Raises
        ------
        TypeError
            If this is not a polygon layer.

        Notes
        -----
        A REFERENCE expands only its selected rows. Child-cell rows
        are projected through their cell-transform variants, once per
        placed copy, into the top-cell frame.

        THE EXPANSION runs in C++ through the native placement tree.
        Python passes the vertex columns, row offsets and selected
        cell-transform ids to it. The internal allocation budget is
        ``davinci.placement._memory_box_bytes()``; there is no public
        slab-size argument.

        THE ANSWER REGISTERS AT BIRTH, as every generated layer does
        (``from_rings``): a generated owner of the source's layout, its
        rows flat in the top cell's frame. Being registered it can be
        referenced (``select``, ``with_area``) and turned into registered
        edges (``to_edges``).

        IT COPIES NOTHING IT DOES NOT HAVE TO. A hierarchical source is
        projected through the placement tree into new arrays the answer
        owns, so forgetting the
        source leaves it usable. A source whose rows are already flat
        (all in the top cell, or generated) is its own projection, and
        the answer VIEWS the source's columns: on a read, those are the
        engine's buffers. An answer whose vertices ARE a read's buffer --
        found by comparing data pointers with each held read, O(reads),
        so a flatten of a flatten of a read is caught as well -- is
        registered to be invalidated with the read
        (``_invalidate_with``), its store record included, so the
        layout's release of that layer turns a later use of the
        answer, or of a reference into it, into an exception rather than
        a read of released memory -- as it does for the read itself.
        Every column is a host array; there is no device copy to own.
        The answer is registered with the source's layout because an
        unregistered, layout-less answer would read as rows in their
        cells' frames, and the flat bridge would compose the flat rows a
        second time. A source with no layout keeps the layout-less
        answer: there is no registry to enter. Memory beside the
        vertices: the per-row columns every generated layer carries, 8
        bytes per row.
        """
        raise unanswered("flatten")
