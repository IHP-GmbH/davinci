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
# Moved from _kernel.pyx: the hierarchical columns, the two-layer index, the merge audit and the merge.

def lift_clip(dict hier, dict subject, dict intruder, int64_t top, bint want_and=False,
              bint want_not=True, uint32_t layer_key=0, int threads=0,
              PlacementTable placements=None, bint narrow=False, *, bint _native=False):
    """``and`` / ``not`` of two deep operands answered in the cells (``hier/lift_clip.hpp``).

    Parameters
    ----------
    hier : dict
        As :class:`HierTwoLayer`'s.
    subject, intruder : dict
        The operands' stored rows: ``x``, ``y``, ``sizes``, ``cell``.
    top : int
        The cell whose projection counts.
    want_and, want_not : bool, optional
        Which answers to build.
    layer_key : int, optional
        For the merged sets.
    threads : int, optional
        0 = OpenMP's default.
    placements : PlacementTable, optional
        The layout's shared table.
    narrow : bool, optional
        Answer the coordinates as int32 (an int32 run): each comes back None
        when a value leaves int32.

    Returns
    -------
    tuple
        ``(and, not)``, each ``((x, y, sizes), cell)`` -- int64 rings in the
        store's winding, each in the frame of its cell -- or None when not
        asked.

    Raises
    ------
    ValueError
        For malformed columns and for whatever the index refuses.

    Notes
    -----
    The lift (release 1.2.0's Python ``lift_clip``) in one call: each subject row
    answered against its own subtree, pieces an outside intruder can reach
    lifted. Memory: the index, the contexts, the pieces, the answer.
    """
    cdef list keep = []
    cdef CHierarchyView h = _hierarchy_view(hier, keep)
    cdef CRowsView sv = _rows_view(subject, keep)
    cdef CRowsView iv = _rows_view(intruder, keep)
    cdef CSharedPlacements shared
    if placements is not None:
        shared = placements._impl
        keep.append(placements)
    cdef CLiftAnswer out
    with nogil:
        c_lift_clip(h, sv, iv, top, want_and, want_not, layer_key, threads, shared, out)
    cdef size_t answer_vertices = out.and_rings.x.size() + out.not_rings.x.size()
    got_and = _lift_result(out.and_rings, out.and_cell, narrow, _native) if want_and else None
    got_not = _lift_result(out.not_rings, out.not_cell, narrow, _native) if want_not else None
    # THE LIFT'S FREED HEAP GOES BACK: its pieces, contexts and outcomes were
    # small blocks in every thread's arena and its int64 answer was freed as
    # it was copied, all of it kept resident by glibc until trimmed. Only
    # after a large answer: the trim walks every arena of the process.
    if answer_vertices >= (1 << 20):
        malloc_trim(0)
    return got_and, got_not


def _exact_contact_segment_tests():
    """Segment tests the halo map's exact contact has made; FOR TESTS ONLY.

    Returns
    -------
    int
        Since the process began: segment-against-segment tests of the exact
        contact map (``halo_map(..., exact=True)`` at a zero halo). They grow
        with the edges near each contact, not with the product of two
        polygons' sizes.
    """
    return c_exact_contact_segment_tests()


def _ring_stream_teams():
    """Thread teams the ring streams have opened; FOR TESTS ONLY.

    Returns
    -------
    int
        Since the process began: teams opened by the ring stream every
        ``Region.rings()`` is written through (``bridge::ring_stream``) --
        only for a batch whose holes' join work, or whose copy, passes the
        measured line; never for a region of light polygons.
    """
    return ring_stream_team_count()


def halo_map(dict hier, dict rows, int64_t top, int64_t halo, int threads=0,
             PlacementTable placements=None, bint exact=False, *, bint _native=False):
    """The halo map of one hierarchical layer (``hier/halo_map.hpp``).

    Parameters
    ----------
    hier : dict
        As :class:`HierTwoLayer`'s.
    rows : dict
        The layer's rows: ``x``, ``y`` (int32 or int64), ``sizes``,
        ``cell`` (int64), every row in an identity frame of its cell.
    top : int
        The cell whose projection counts.
    halo : int
        The distance, dbu (0: boxes that touch).
    threads : int, optional
        0 = OpenMP's default.
    placements : PlacementTable, optional
        The layout's shared table.
    exact : bool, optional
        At a zero halo, pair rows whose closed polygons share a point (an
        exact contact map) instead of rows whose boxes touch.

    Returns
    -------
    tuple or None
        ``(first, second, lattice)``: int64 distinct row pairs (first <
        second, sorted) whose images' boxes come within ``halo`` somewhere
        in the projection, and an int64 ``(k, 3)`` table of distinct ``(p,
        q, cell)`` (p <= q) for the rows an array's own members bring
        within ``halo``, with the cell the array is stated in. None when the
        search gave up (an array too dense to search).

    Raises
    ------
    ValueError
        For malformed columns and for whatever the index refuses (a
        non-orthogonal placement).

    Notes
    -----
    The halo map (``hier/halo_map.hpp``) as sets: the stored pairs and the lattice rows' ``(pid_1,
    pid_2, cell)``, which is all a resolve groups on. Memory: the index, then
    8 B a pair and 24 B a lattice row in the answer.
    """
    cdef list keep = []
    cdef CHierarchyView h = _hierarchy_view(hier, keep)
    cdef CRowsView rv = _rows_view(rows, keep)
    cdef CSharedPlacements shared
    if placements is not None:
        shared = placements._impl
        keep.append(placements)
    cdef vector[int64_t] first
    cdef vector[int64_t] second
    cdef vector[int64_t] lattice
    cdef cppbool ok
    with nogil:
        ok = c_halo_map_columns(h, rv, top, halo, threads, shared, first,
                                second, lattice, exact)
    if not ok:
        return None
    a = _audit_words(first, _native)
    b = _audit_words(second, _native)
    packed = _audit_words(lattice, _native)
    return a, b, packed if _native else packed.reshape(-1, 3)


cdef class HierMergeAudit:
    """The merge audit of one hierarchical layer (``hier/merge_audit.hpp``).

    Whether every stored row of a layer is, in every placement, one whole
    merged polygon -- an axis-parallel rectangle that touches nothing but
    identical copies of itself. When it is, a per-polygon question is
    answered once per stored row.

    Parameters
    ----------
    hier : dict
        As :class:`HierTwoLayer`'s.
    rows : dict
        The layer's rows: ``x``, ``y`` (int32 or int64), ``sizes``,
        ``cell`` (int64), every row in an identity frame of its cell.
    threads : int, optional
        0 = OpenMP's default.

    Raises
    ------
    ValueError
        For malformed columns and for whatever the index refuses.

    Notes
    -----
    The audit VIEWS the row columns (it keeps their boxes, 32 B a row, and
    4 + 9 B per placement of index). Native pins and external buffer leases
    keep the inputs live through index rebuilds. Its per-row answers
    (:meth:`row_boxes`, :meth:`row_kinds`,
    :meth:`row_area2`, :meth:`row_dirty`) are read-only numpy views of its
    own vectors, which keep this object alive -- never copies.
    """


    def __cinit__(self, dict hier, dict rows, int threads=0, PlacementTable placements=None):
        cdef list admissions = []
        cdef CHierarchyView h = _hierarchy_view(hier, admissions)
        cdef CRowsView rv = _rows_view(rows, admissions)
        cdef CSharedPlacements shared
        if placements is not None:
            self._placements = placements
            shared = placements._impl
        cdef AuditInputs inputs
        self._external = _retain_audit_inputs(inputs, admissions)
        with nogil:
            self._owner = open_audit(inputs, h, rv, threads, shared)
        self._impl = self._owner.get()

    @property
    def isolated(self):
        """Whether every stored row is its own merged polygon everywhere."""
        return bool(self._impl.isolated())

    @property
    def refused(self):
        """Whether the search gave up (nothing is proved then)."""
        return bool(self._impl.refused())

    def row_dirty(self, *, bint _native=False):
        """Per row, whether it goes flat.

        Returns
        -------
        numpy.ndarray
            bool per row: in a crossing, neither a rectangle nor a simple
            polygon, or twin-connected to such a row. Every other row is in
            every placement one whole merged polygon touching no flat row.
            A read-only view of the audit's own bytes (no copy).
        """
        return self._column(AuditField.Dirty, _native)

    def polygon_markers(self, rows, bint grid=False, int64_t gx=1, int64_t gy=1,
                        double lo=0, double hi=360, bint negate=False, *, bint _native=False):
        """Select once per stored ring and place its clockwise marker pairs.

        Parameters
        ----------
        rows : array-like
            Positions of clean positive-area rows.
        grid : bool
            Test vertices against gx/gy; otherwise select interior angles.
        gx, gy : int
            Positive grids, in dbu.
        lo, hi : float
            Half-open interior-angle window, degrees.
        negate : bool
            Select corners outside the window.

        Returns
        -------
        numpy.ndarray
            Distinct sorted pairs, eight int64 coordinates per row.
        """
        cdef _HierColumn selection = _audit_rows(rows, "hier polygon markers: rows must be one-dimensional")
        cdef const int64_t* selected = selection.native.words()
        cdef int64_t count = selection.count
        cdef vector[int64_t] out
        with nogil:
            out = self._impl.polygon_markers(selected, count, grid, gx, gy, lo, hi, negate)
        result = _audit_words(out, _native)
        return result if _native else result.reshape(-1, 8)

    def polygon_vertex_counts(self, rows, *, bint _native=False):
        """Merged vertex counts of the clean stored rings, computed natively.

        Parameters
        ----------
        rows : array-like
            Positions of clean positive-area rows.

        Returns
        -------
        numpy.ndarray
            One normalized vertex count per stored row.
        """
        cdef _HierColumn selection = _audit_rows(rows, "hier vertex counts: rows must be one-dimensional")
        cdef const int64_t* selected = selection.native.words()
        cdef int64_t count = selection.count
        cdef vector[int64_t] out
        with nogil:
            out = self._impl.polygon_vertex_counts(selected, count)
        return _audit_words(out, _native)

    def row_boxes(self, *, bint _native=False):
        """Each row's box in its own cell's frame.

        Returns
        -------
        numpy.ndarray
            ``(rows, 4)`` int64: x0, y0, x1, y1; a read-only view of the
            index's boxes (no copy).
        """
        return self._column(AuditField.Boxes, _native)

    def row_kinds(self, *, bint _native=False):
        """Per row, what it is.

        Returns
        -------
        numpy.ndarray
            uint8 per row: 1 an axis-parallel rectangle of positive area, 2
            a simple polygon of positive area that is not one, 3 a row of
            zero area (the merged layer does not hold it), 0 anything else.
            A read-only view (no copy).
        """
        return self._column(AuditField.Kinds, _native)

    def row_area2(self, *, bint _native=False):
        """Per row, twice its area, exact (0 for kinds 0 and 3).

        Returns
        -------
        numpy.ndarray
            int64 per row; a read-only view (no copy).
        """
        return self._column(AuditField.Area2, _native)

    cdef object _column(self, AuditField field, bint native):
        cdef TypedSpan span = audit_column(self._owner, field)
        if native:
            if field == AuditField.Multiplicity or not span.length():
                return numpy_column_v1(self, span)
            return pinned_column_v1(self, span)
        cdef Py_ssize_t width = 4 if field == AuditField.Boxes else 1
        cdef Py_ssize_t rows = span.length() // width
        if not rows:
            if field == AuditField.Dirty:
                return np.empty(0, np.uint8).view(bool)
            dtype = _hier_dtypes[<int>span.kind()]
            return np.empty((0, width), dtype) if width > 1 else np.empty(0, dtype)
        cdef CheckedView view = span.view(span.kind(), span.width(), 0, span.length())
        return np.asarray(_AuditColumn.over(self, view.data, rows, width, view.width,
                                            _pin_formats[<int>view.kind]))

    def axis_classes(self, *, bint _native=False):
        """Per cell, the axis classes its occurrences take.

        Returns
        -------
        numpy.ndarray
            uint8 per cell: bit 0 an occurrence keeps the axes, bit 1 one
            swaps them (an odd quarter turn); 0 for a cell no top reaches.
        """
        if _native:
            return self._column(AuditField.Axes, True)
        return _geom_bytes(self._impl.axis_classes())

    def multiplicity(self, *, bint _native=False):
        """Per cell, how many times it occurs flat (saturating at 2**63 - 1).

        Returns
        -------
        numpy.ndarray
            int64 per cell.
        """
        if _native:
            return self._column(AuditField.Multiplicity, True)
        return _copy_held64(&self._impl.multiplicity())

    def placed_rows_touching(self, queries, keep=None, int64_t cap=100000, *, bint _native=False):
        """The placed boxes of the row occurrences touching some query box.

        Parameters
        ----------
        queries : numpy.ndarray
            ``(m, 4)`` int64 boxes x0, y0, x1, y1 in the top cell's frame
            (closed: a shared edge or corner touches).
        keep : numpy.ndarray, optional
            One uint8 per row: only the rows marked count. Every row when
            omitted.
        cap : int, optional
            The budget: the search stops after ``cap + 1`` boxes.

        Returns
        -------
        numpy.ndarray
            ``(k, 4)`` int64 boxes in the top cell's frame; more than
            ``cap`` rows when the budget was exceeded.

        Raises
        ------
        ValueError
            If ``keep`` does not hold one value per row.
        """
        cdef vector[CHierBox] q
        cdef vector[CHierBox] found
        cdef const uint8_t* keep_ptr = NULL
        cdef _HierColumn bounds = _audit_boxes(queries, True)
        cdef _HierColumn mask
        with nogil:
            import_boxes(bounds.native.words(), bounds.count // 4, q)
        if keep is not None:
            mask = _audit_keep(keep, self._impl.stats().rows, "placed_rows_touching: one keep value per row")
            if mask.count:
                keep_ptr = <const uint8_t*>mask.native.data
        with nogil:
            found = self._impl.placed_rows_touching(q, keep_ptr, cap)
        if _native:
            return numpy_column_v1(None, take_boxes(found))
        out = np.empty((found.size(), 4), dtype=np.int64)
        cdef int64_t[:, ::1] ov = out
        export_boxes(found, &ov[0, 0] if found.size() else NULL)
        return out

    def image_box(self):
        """The box, in the top's frame, of every placed row.

        Returns
        -------
        tuple or None
            ``(x0, y0, x1, y1)`` int, closed; None when nothing is placed.
        """
        cdef CHierBox b = self._impl.image_box()
        if b.empty():
            return None
        return (b.x0, b.y0, b.x1, b.y1)

    def twin_groups(self, *, bint _native=False):
        """Per row, its twin group (rows drawing one rectangle on one spot).

        Returns
        -------
        numpy.ndarray
            int32 per row, a read-only view (no copy): rows sharing an id
            are twin-connected; a row going flat takes its group along.
        """
        return self._column(AuditField.Twins, _native)

    def relate_images(self, x, y, sizes, keep=None, int threads=0, bint touching=False,
                      bint wound=False, bint unmerged=False):
        """How each row's placed images lie against a merged region.

        Parameters
        ----------
        x, y, sizes : numpy.ndarray
            The region's rings (x and y int32 or int64): a merged region's
            export (outers one way round, holes keyholed), or with ``wound``
            its hulls and holes as rings of their own
            (``Region.hull_and_hole_rings``).
        keep : numpy.ndarray, optional
            One uint8 per row: only the rows marked are asked (the rest
            answer 0). Every row when omitted.
        threads : int, optional
            0 = OpenMP's default (the edge grid's build and the walk).
        touching : bool, optional
            True: an image whose closed box meets the boundary -- a shared
            edge or corner included -- answers 4 (a join's test: such an
            image merges with the region). False: only one the boundary
            passes through (a boolean's test: touching shares no area).
        wound : bool, optional
            The rings are hulls clockwise and holes counter-clockwise, each
            with the region on its right: no keyhole cut, whose landing on
            a sloped edge the export rounds by up to half a dbu, bends an
            edge the images are related to.
        unmerged : bool, optional
            With ``wound``: the rings are any rings -- abutting, overlapping,
            nested, never merged (each placed image of a stored layer) -- and
            the region is their union (``EdgeGrid``'s union form). Exact; an
            edge inside the union where images meet makes the images it
            passes through "cut" (computed by the caller, never decided).
            Refused with ``touching`` (a join's test needs a merged region).

        Returns
        -------
        numpy.ndarray
            uint8 per row, the OR over its images of 1 (an image inside the
            region), 2 (outside: no area shared; with ``touching`` not even
            a point), 4 (cut by its boundary; with ``touching`` also met).

        Raises
        ------
        ValueError
            When the region's rings run both ways round, its edge grid would
            pass its budget, or ``keep`` is not one value per row.

        Notes
        -----
        ``hier/image_relation.hpp``: a subtree no edge of the region enters
        is answered once per cell; elsewhere each image by its box. Memory:
        the region's grid (:class:`ImageRegion`, built for this call and
        released after it) and 1 B per row and per cell a thread.
        """
        if unmerged and (touching or not wound):
            raise ValueError("relate_images: unmerged rings must be wound, with no touching test")
        region = ImageRegion(x, y, sizes, threads=threads, wound=wound, unmerged=unmerged)
        return self.relate_to(region, keep=keep, threads=threads, touching=touching)

    def relate_to(self, ImageRegion region, keep=None, int threads=0, bint touching=False,
                  query_rows=None, query_boxes=None, bint contexts=True, *, bint _native=False):
        """How each row's (or each query box's) placed images lie against a built region.

        Parameters
        ----------
        region : ImageRegion
            The region, binned once (it may serve several calls).
        keep : numpy.ndarray, optional
            One uint8 per row: only the rows marked are asked (the rest
            answer 0). Every row when omitted; ignored with queries.
        threads : int, optional
            0 = OpenMP's default.
        touching : bool, optional
            As :meth:`relate_images`; refused for a union-form region.
        query_rows, query_boxes : numpy.ndarray, optional
            Given together: ask boxes instead of rows -- query ``k`` is the
            box ``query_boxes[k]`` (x0, y0, x1, y1, closed, int64) in the
            cell frame of row ``query_rows[k]``, and must lie inside that
            row's box (a piece of the row). Its images are the row's.
        contexts : bool, optional
            False: every own row (query) of an occurrence is tested image
            by image, never answered from a local key -- for rows too few a
            cell for the key to pay (:func:`_image_contexts`). The answers
            are the same either way.

        Returns
        -------
        numpy.ndarray
            uint8 per row (per query, in the order given), the OR over its
            images of 1 (inside), 2 (outside), 4 (cut), as
            :meth:`relate_images`.

        Raises
        ------
        ValueError
            When ``keep`` is not one value per row, a query names no row or
            its box is not inside the row's, or the walk refuses.

        Notes
        -----
        Pieces of this audit's rows are related on its own index (which
        holds the placements once) instead of an index of their own.
        Memory: 1 B per row (query) and per cell a thread, 8 B a row and 40
        B a query for the query table.
        """
        return _audit_relations(self, region, keep, threads, touching, query_rows, query_boxes, contexts, _native)

    def stats(self):
        """Counts and phase times of the audit.

        Returns
        -------
        dict
            Rows (stored, zero-area, non-rectangles), cells reached, the flat
            row count, pairs searched, ties, lattice offsets, twins,
            crossings, and the index and search times in seconds.
        """
        cdef const CMergeAuditStats* s = &self._impl.stats()
        return {"rows": s.rows, "degenerate_rows": s.degenerate_rows,
                "plain_rows": s.plain_rows, "non_rect_rows": s.non_rect_rows,
                "reached_cells": s.reached_cells, "flat_rows": s.flat_rows,
                "item_pairs": s.item_pairs, "ties": s.ties,
                "lattice_offsets": s.lattice_offsets, "twins": s.twins,
                "crossings": s.crossings, "dirty_rows": s.dirty_rows,
                "dirty_flat_rows": s.dirty_flat_rows, "t_index": s.t_index,
                "t_audit": s.t_audit}

    def release_index(self):
        """Free the placement index the audit searched; the answers stay.

        Returns
        -------
        bool
            True when it was freed; False when it was not built, or a query
            running on another thread still reads it.

        Notes
        -----
        The index holds every placement record of the layout (about 110 B
        a record), the per-row and per-cell answers far less (about 46 B a
        stored row, 9 B a cell). Every view taken from this object stays
        valid: the row boxes are handed over, not copied. A later
        :meth:`placed_rows_touching`, :meth:`relate_images` or
        :meth:`image_box` builds the index again first, from the same
        columns (:meth:`stats` ``t_index`` is what that costs).
        """
        return bool(self._impl.release_index())

    @property
    def index_held(self):
        """Whether the placement index is built now."""
        return bool(self._impl.index_held())

    def index_bytes(self):
        """Bytes the placement index holds now; 0 once released.

        Returns
        -------
        int
            The capacities of the index's own vectors.
        """
        return int(self._impl.index_bytes())


cdef object _copy_held64(const vector[int64_t]* v):
    """A C++ int64 vector the caller still holds, copied into a numpy array."""
    arr = np.empty(v.size(), dtype=np.int64)
    cdef int64_t[::1] view = arr
    if v.size():
        with nogil:
            stream_copy64(v[0], &view[0])
    return arr


cdef class HierMerge:
    """The hierarchical read merge of one layer (``hier/hier_merge.hpp``).

    Every cell's own rows merged in the cell's frame, then the merged
    polygons that touch a polygon of another placed instance found per
    cell (never per placement), with repeated constellations searched once;
    the touching pieces resolved into clusters at the lowest cell where
    they meet, each cluster unioned once per cell.

    Parameters
    ----------
    hier : dict
        As :class:`HierTwoLayer`'s.
    rows : dict
        The layer's rows: ``x``, ``y`` (int32 or int64), ``sizes``,
        ``cell`` (int64), every row in an identity frame of its cell.
    layer_key : int
        ``layer << 16 | datatype``, the span merge's key.
    threads : int, optional
        0 = OpenMP's default.
    placements : PlacementTable, optional
        The layout's shared placement table.
    memo_bytes : int, optional
        What the search's memos may hold (bytes); past it they stop growing
        and the search repeats work instead.

    Raises
    ------
    ValueError
        For malformed columns and for whatever the index refuses.

    Notes
    -----
    The row columns are read during construction only. What is held: the
    merged polygons (16 B a vertex, 24 B a ring), one byte a polygon of
    marks, the index over the merged polygons (about 110 B a placement
    record plus 40 B a polygon), about 70 B an item (a merged polygon or an
    image a touch reached) and the clusters' unions (24 B a vertex).
    """


    def __cinit__(self, dict hier, dict rows, uint32_t layer_key, int threads=0,
                  PlacementTable placements=None, int64_t memo_bytes=256 << 20):
        self._impl = NULL
        self._layer_key = layer_key
        keep = []
        cdef CHierarchyView h = _hierarchy_view(hier, keep)
        cdef CRowsView rv = _rows_view(rows, keep)
        cdef CSharedPlacements shared
        if placements is not None:
            shared = placements._impl
        with nogil:
            self._impl = new CHierMerge(h, rv, layer_key, threads, shared, memo_bytes)

    def __dealloc__(self):
        if self._impl != NULL:
            del self._impl

    def stats(self):
        """Counts and phase times of the merge and the search.

        Returns
        -------
        dict
            Stored rows, merged polygons and holes, carrying and reached
            cells, item pairs, constellations searched and skipped by the
            memo, lattice offsets, ties, window descents and memo hits,
            polygon pairs tested and touching, marked polygons; the records
            (paths, pairs, hits, array offsets), the cells of whole content,
            the images made, the clusters unioned and the rings they read,
            the answer's polygons per cell (all cells, the top cells), the
            placed polygons and how many of them a top cell's unions hold;
            the merge, index, search, resolve and union times in seconds.
        """
        cdef const CHierMergeStats* s = &self._impl.stats()
        return {"stored_rows": s.stored_rows, "merged_polygons": s.merged_polygons,
                "merged_holes": s.merged_holes, "carrying_cells": s.carrying_cells,
                "reached_cells": s.reached_cells, "item_pairs": s.item_pairs,
                "constellations": s.constellations, "memo_hits": s.memo_hits,
                "lattice_offsets": s.lattice_offsets,
                "dual_descents": s.dual_descents, "ties": s.ties,
                "window_queries": s.window_queries, "window_hits": s.window_hits,
                "polygon_pairs": s.polygon_pairs, "touching_pairs": s.touching_pairs,
                "marked_polygons": s.marked_polygons,
                "largest_descent": s.largest_descent,
                "memo_constellations": s.memo_constellations,
                "memo_windows": s.memo_windows,
                "memo_window_refs": s.memo_window_refs,
                "memo_bytes_held": s.memo_bytes_held,
                "path_nodes": s.path_nodes, "pair_records": s.pair_records,
                "hit_records": s.hit_records, "lattice_records": s.lattice_records,
                "content_cells": s.content_cells, "image_items": s.image_items,
                "clusters_unioned": s.clusters_unioned, "union_rings": s.union_rings,
                "hier_shapes": s.hier_shapes, "top_shapes": s.top_shapes,
                "placed_polygons": s.placed_polygons, "top_pooled": s.top_pooled,
                "t_merge": s.t_merge, "t_index": s.t_index, "t_search": s.t_search,
                "t_resolve": s.t_resolve, "t_union": s.t_union}

    def merged(self):
        """The per-cell merged polygons.

        Returns
        -------
        dict
            ``hx hy hsizes hcell``: one hull ring per polygon (clockwise)
            and its cell; ``ox oy osizes oowner``: the hole rings
            (counter-clockwise), grouped by polygon, and their polygon.
            int64 copies.
        """
        return {"hx": _copy_held64(&self._impl.hull_x()),
                "hy": _copy_held64(&self._impl.hull_y()),
                "hsizes": _copy_held64(&self._impl.hull_sizes()),
                "hcell": _copy_held64(&self._impl.hull_cell()),
                "ox": _copy_held64(&self._impl.hole_x()),
                "oy": _copy_held64(&self._impl.hole_y()),
                "osizes": _copy_held64(&self._impl.hole_sizes()),
                "oowner": _copy_held64(&self._impl.hole_owner())}

    def marks(self, *, bint _native=False):
        """Per merged polygon, whether it leaves its cell.

        Returns
        -------
        numpy.ndarray
            bool per polygon: it touches or overlaps a polygon of another
            placed instance in some placement.
        """
        cdef vector[uint8_t] flags
        with nogil:
            flags = self._impl.marks()
        return _p5_result(take_flags(flags), _native)

    def flat_view(self, str mode="clusters", *, bint _native=False):
        """The flat merge's polygons, built from the hierarchy.

        Parameters
        ----------
        mode : str, optional
            ``"clusters"``: every cell occurrence's root clusters and the
            images of its children's leaving clusters (the answer);
            ``"top_pool"``: every polygon that touches nothing placed as it
            stands, the rest merged in one pool (the first stage's view);
            ``"resident"``: every polygon placed and nothing merged -- a
            deliberately wrong answer wherever two instances touch (an
            exactness check's own test).

        Returns
        -------
        tuple of numpy.ndarray
            ``(x, y, sizes)`` int64: per polygon its hull clockwise, then
            its holes counter-clockwise.

        Raises
        ------
        ValueError
            For another mode.
        """
        cdef vector[int64_t] x
        cdef vector[int64_t] y
        cdef vector[int64_t] sizes
        cdef int code
        if mode == "clusters":
            code = 0
        elif mode == "resident":
            code = 1
        elif mode == "top_pool":
            code = 2
        else:
            raise ValueError(f"flat_view: unknown mode {mode!r}")
        with nogil:
            self._impl.flat_view(x, y, sizes, <CFlatViewMode>code)
        return _audit_words(x, _native), _audit_words(y, _native), _audit_words(sizes, _native)

    def region(self):
        """The ``"clusters"`` view held as a MERGED region, with no ring stream between.

        Returns
        -------
        Region
            The flat merge's polygons -- but for a crossing of two
            placements' sloped edges between grid points, rounded in the
            frame of the cell where they meet, up to 1 dbu from the flat
            merge's (KLayout's deep merge rounds it there too) -- one path
            a ring, each hole owned by the hull it was written after, the
            islands' parents found by containment, no union run over them
            (the clusters were unioned per cell).
        """
        cdef unique_ptr[CPolygonSet] ptr
        with nogil:
            ptr = self._impl.flat_region()
        return Region.wrap(move(ptr), self._layer_key)


def strange_polygon_check(x, y, sizes, variants=None, *, bint _native=False):
    """Raw per-polygon winding markers, calculated entirely in C++.

    Returns
    -------
    tuple
        Marker x, y, sizes and inherited cell variants (int64 columns).
    """
    return _merge_strange_stream(x, y, sizes, variants, _native)


def strange_polygon_stats(bint reset=False):
    """Native source-polygon counts since the last reset.

    Returns
    -------
    dict
        Counts of quick-rejected, swept and flagged source polygons.
    """
    cdef vector[uint64_t] counts = c_strange_polygon_stats(reset)
    return {"quick_rejected": counts[0], "swept": counts[1], "flagged": counts[2]}
