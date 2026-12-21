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

cdef class HierTwoLayer:
    """The hierarchical two-layer driver (``src/kernel/hier/two_layer.hpp``).

    One context pass over a subject and an intruder layer, held in their
    cells' frames, serving ``enclosed`` and ``not``, both answered flat in
    the top cell's frame.

    Parameters
    ----------
    hier : dict
        ``cell_count``, ``tops`` and the placement columns, int64:
        ``s_parent s_child s_code s_x s_y`` (SREFs) and ``a_parent
        a_child a_code a_x a_y a_cols a_rows a_cx a_cy a_rx a_ry``
        (AREF lattices). Codes are orientations 0..7 (rotation + 4 *
        mirror).
    subject, intruder : dict
        Rows: ``x``, ``y`` (int32 or int64), ``sizes``, ``cell`` (int64).
    reach : int
        The context reach in dbu, at least every distance asked.
    use_band : bool, optional
        False computes every placement as if nothing foreign were near
        (the gate's failure proof).
    threads : int, optional
        0 = OpenMP's default.
    partners : bool, optional
        The space form: subject shapes within reach of an own shape are
        its partners (:meth:`space`); every subject row must be a whole
        merged polygon. Such a pass answers only :meth:`space`.
    cut_partners : bool, optional
        With ``partners``: a foreign partner enters a context as its edges
        within reach, the horizontal and vertical ones cut to the cell's
        clip box along their line, so placements that see the same local
        geometry share one context. True (the default) refuses a
        :meth:`space` with ``whole_edges`` or a projection window, which
        read whole edges; build with False for those (edges kept whole).
    share_lattices : bool, optional
        True (the default): an array whose parent occurrence nothing
        outside that parent reaches takes the context keying of the first
        such occurrence of the same placement and parent orientation, so a
        small array inside a cell placed a million times is keyed once.
        False keys every occurrence (the comparison switch).

    Raises
    ------
    ValueError
        If a placement column's length is not its table's (``s_parent``'s
        for the SREF columns, ``a_parent``'s for the AREF ones), or the
        row columns disagree; and for whatever the index refuses.

    Notes
    -----
    The pass copies what it keeps (the rows by cell, the placements as an
    occurrence tree); the caller's arrays are released when the
    constructor returns.
    """


    def __cinit__(self, dict hier, dict subject, dict intruder,
                  int64_t reach, bint use_band=True, int threads=0,
                  bint partners=False, bint cut_partners=True, bint share_lattices=True, *,
                  bint _native=False):
        self._column_results = _native
        cdef list pins = []
        cdef CHierarchyView h = _hierarchy_view(hier, pins)
        cdef CRowsView sv = _rows_view(subject, pins)
        cdef CRowsView iv = _rows_view(intruder, pins)
        with nogil:
            self._impl = h_open_pass(h, sv, iv, reach, use_band, threads, partners, cut_partners, share_lattices)

    @property
    def reach(self):
        """The context reach in dbu."""
        return self._impl.get().reach()

    @property
    def exact(self):
        """Whether every merged subject polygon lies in one occurrence.

        False: a subject shape touches one of another occurrence, and both
        operations refuse (the caller falls back).
        """
        return bool(self._impl.get().exact())

    def enclosed(self, double rule_dbu, bint le=False,
                 str metric="euclidian", double angle_limit=90.0,
                 str zero_distance="touching", bint shielded=True,
                 bint whole_edges=False, int64_t min_projection=0,
                 int64_t max_projection=-1,
                 unsigned int rect_modes=0, bint negative=False,
                 int64_t lane_budget=0, int64_t lane_min_edges=0):
        """``subject.enclosed(intruder, d)``, flat.

        Parameters
        ----------
        rule_dbu : float
            The rule value d in dbu, a whole number, at most the reach.
        le : bool, optional
            ``<=`` rather than ``<`` (the value plus one dbu).
        metric, angle_limit, zero_distance, shielded, whole_edges,
        min_projection, max_projection : optional
            As :meth:`Region.distance_pairs`.
        lane_budget, lane_min_edges : int, optional
            Offer the device lane each problem of at least
            ``lane_min_edges`` edges (both layers' together), with
            ``lane_budget`` host bytes (a two-layer check:
            ``lane::run_two_layer_check``); 0 (the default) keeps every
            problem on the host.

        Returns
        -------
        tuple of numpy.ndarray
            ``(first, second)``, ``(n, 4)`` int64 each, clockwise
            (interior to the right of each edge), top cell's frame.

        Raises
        ------
        KeyError
            For a word that is not one of the distance checks'.
        ValueError
            For a distance beyond the reach.
        RuntimeError
            When the pass is not exact (a subject cluster crosses an
            occurrence boundary).
        """
        return _hier_distance(self._impl.get(), False, rule_dbu, le, metric, angle_limit, zero_distance,
                              shielded, whole_edges, min_projection, max_projection, lane_budget, lane_min_edges,
                              rect_modes, negative, self._column_results)

    def space(self, double rule_dbu, bint le=False,
              str metric="euclidian", double angle_limit=90.0,
              str zero_distance="touching", bint shielded=True,
              bint whole_edges=False, int64_t min_projection=0,
              int64_t max_projection=-1, int64_t lane_budget=0,
              int64_t lane_min_edges=0,
              unsigned int rect_modes=0, bint negative=False):
        """``subject.space(d)``, flat, on a pass built with ``partners``.

        Parameters
        ----------
        rule_dbu : float
            The rule value d in dbu, a whole number; d (plus one dbu with
            ``le``) at most the reach.
        le : bool, optional
            ``<=`` rather than ``<`` (the value plus one dbu).
        metric, angle_limit, zero_distance, shielded, whole_edges,
        min_projection, max_projection : optional
            As :meth:`Region.distance_pairs`.
        lane_budget, lane_min_edges : int, optional
            The device lane (:func:`lane_configure`) for the pass's problems
            of at least ``lane_min_edges`` edges, with ``lane_budget``
            device bytes each; 0 (the default) keeps every problem on the
            CPU kernels. Never the answer, as for
            :meth:`Region.distance_pairs`.

        Returns
        -------
        tuple of numpy.ndarray
            ``(first, second)``, ``(n, 4)`` int64 each, clockwise
            (interior to the right of each edge), top cell's frame; each
            pair once, the smaller edge (by x1, y1, x2, y2) first.

        Raises
        ------
        KeyError
            For a word that is not one of the distance checks'.
        ValueError
            For a distance beyond the reach; for ``whole_edges`` or a
            projection window on a pass built with ``cut_partners``.
        RuntimeError
            When the pass is not exact, or was built without partners.

        Notes
        -----
        Memory: every pair is found from both of its shapes, so the peak is
        about 200 B per distinct pair (the found rows 128 B, their order
        8 B, the answer 64 B; 194 B measured on 2.0 million pairs), and the
        answer holds 64 B per pair until it is copied out.
        """
        return _hier_distance(self._impl.get(), True, rule_dbu, le, metric, angle_limit, zero_distance,
                              shielded, whole_edges, min_projection, max_projection, lane_budget, lane_min_edges,
                              rect_modes, negative, self._column_results)

    def not_(self):
        """``subject - intruder``, flat.

        Returns
        -------
        tuple of numpy.ndarray
            ``(x, y, sizes)``, int64: outers clockwise, holes keyholed.

        Raises
        ------
        RuntimeError
            When the pass is not exact.
        """
        cdef CRingStream answer
        with nogil:
            self._impl.get().subtract(answer)
        return _export_region_rings(answer)

    def not_rows(self):
        """The number of rows :meth:`not_` would answer, flat.

        Counted per context and occurrence, without writing a vertex; the
        not itself is computed (if not held yet) and kept for the
        :meth:`not_` that may follow.

        Returns
        -------
        int
            ``len(sizes)`` of :meth:`not_`'s answer.

        Raises
        ------
        RuntimeError
            When the pass is not exact.
        """
        cdef int64_t rows
        with nogil:
            rows = self._impl.get().not_rows()
        return int(rows)

    def stats(self):
        """Counts and phase times of the pass.

        Returns
        -------
        dict
            The occurrence-tree and context counts, the crossing / twin /
            tie counts, the answers held, and the phase times in seconds
            (``src/kernel/hier/two_layer.hpp``, ``TwoLayerStats``).
        """
        cdef CTwoLayerStats s
        with nogil:
            s = self._impl.get().stats()
        return {"cells": s.cells, "occurrences": s.occurrences,
                "contexts": s.contexts,
                "empty_occurrences": s.empty_occurrences,
                "own_shapes": s.own_shapes, "band_shapes": s.band_shapes,
                "flat_shapes": s.flat_shapes, "nodes": s.nodes,
                "lattices": s.lattices, "lattice_members": s.lattice_members,
                "lattice_keyed": s.lattice_keyed,
                "lattice_shared": s.lattice_shared,
                "big_rows": s.big_rows, "big_tiles": s.big_tiles,
                "crossing_local": s.crossing_local,
                "crossing_contexts": s.crossing_contexts,
                "crossing_occurrences": s.crossing_occurrences,
                "twins_local": s.twins_local,
                "twin_contexts": s.twin_contexts,
                "twin_occurrences": s.twin_occurrences,
                "tie_contexts": s.tie_contexts,
                "silent_occurrences": s.silent_occurrences,
                "held_enclosed": s.held_enclosed, "held_not": s.held_not,
                "near_local": s.near_local,
                "space_duplicates": s.space_duplicates,
                "t_index": s.t_index,
                "t_local": s.t_local, "t_contexts": s.t_contexts,
                "t_enclosed": s.t_enclosed, "t_not": s.t_not,
                "t_space": s.t_space}


cdef class _AuditColumn:
    """A read-only buffer over one of a merge audit's per-row vectors.

    ``numpy.asarray`` of it is a VIEW of the C++ vector, not a copy; the
    array's base is this object, which holds the audit, so the vector lives
    as long as any array over it. The audit never changes its vectors once
    built, so the view stays valid.
    """


    @staticmethod
    cdef _AuditColumn over(object owner, const void* data, Py_ssize_t rows,
                           Py_ssize_t width, Py_ssize_t itemsize, bytes fmt):
        # rows x width items of `itemsize` bytes, C order; width 1 = 1-D
        cdef _AuditColumn out = _AuditColumn.__new__(_AuditColumn)
        out._owner = owner
        out._data = data
        out._ndim = 1 if width == 1 else 2
        out._shape[0] = rows
        out._shape[1] = width
        out._strides[0] = itemsize * width
        out._strides[1] = itemsize
        out._format = fmt
        return out

    def __getbuffer__(self, Py_buffer* buffer, int flags):
        if flags & PyBUF_WRITABLE:
            raise BufferError("an audit column is read-only")
        buffer.buf = <void*>self._data
        buffer.obj = self
        buffer.len = self._shape[0] * self._strides[0]
        buffer.readonly = 1
        buffer.itemsize = self._strides[self._ndim - 1]
        buffer.format = self._format
        buffer.ndim = self._ndim
        buffer.shape = self._shape
        buffer.strides = self._strides
        buffer.suboffsets = NULL
        buffer.internal = NULL

    def __releasebuffer__(self, Py_buffer* buffer):
        pass


cdef class PlacementTable:
    """A layout's placement records, built once and shared by the indexes over them.

    Parameters
    ----------
    hier : dict
        As :class:`HierMergeAudit`'s (only the placement columns are read,
        during the build).

    Raises
    ------
    ValueError
        For what the index refuses (a placement outside the cell table, a
        lattice past its budgets).

    Notes
    -----
    The records do not depend on any layer, so every
    :class:`HierMergeAudit` of one layout may take the same table instead of
    building its own: 72 B a placement held once (an IHP block of 8.4 M
    placements: about 575 MiB per audited layer otherwise). An audit keeps
    the table alive; this object may be dropped (it supports weak
    references, for a cache that does not hold the table).
    """


    def __cinit__(self, dict hier):
        cdef list keep = []
        cdef CHierarchyView h = _hierarchy_view(hier, keep)
        with nogil:
            self._impl = build_placement_table(h)


cdef class ImageRegion:
    """A region's edges binned once, to relate placed images to (``EdgeGrid``).

    Parameters
    ----------
    x, y, sizes : numpy.ndarray
        The region's rings: x and y both int32 or both int64 (read at their
        own width, never widened), ``sizes`` per ring. A merged region's
        export (outers one way round, holes keyholed), or with ``wound`` its
        hulls and holes as rings of their own (``Region.hull_and_hole_rings``).
    threads : int, optional
        0 = OpenMP's default.
    wound : bool, optional
        The rings are hulls clockwise and holes counter-clockwise, each with
        the region on its right.
    unmerged : bool, optional
        With ``wound``: the rings may abut, overlap and nest (each placed
        image of a stored layer, never merged); the region is their union.

    Raises
    ------
    ValueError
        When the rings run both ways round, the grid would pass its budget,
        the region spans 2^32 or more on an axis, or ``unmerged`` is asked
        without ``wound``.

    Notes
    -----
    Built once, related to any number of row sets
    (:meth:`HierMergeAudit.relate_to`). The rings are read during the build
    only. Memory: 16 B an edge, 4 B per bin entry, 8 B a bin (12 in the union
    form, plus 4 B a ring and 4 B per ring-bin entry).
    """


    def __cinit__(self, x, y, sizes, int threads=0, bint wound=False, bint unmerged=False):
        self._impl = NULL
        if unmerged and not wound:
            raise ValueError("ImageRegion: unmerged rings must be wound")
        cdef list keep = []
        cdef CRowsView rv = _ring_view(x, y, sizes, keep)
        try:
            with nogil:
                self._impl = new CEdgeGrid(rv, threads, wound, unmerged)
        except (RuntimeError, IndexError) as exc:
            raise ValueError(str(exc)) from exc

    def __dealloc__(self):
        if self._impl != NULL:
            del self._impl

    @property
    def unmerged(self):
        """Whether the grid is the union form (rings never merged)."""
        return bool(self._impl.union_form())
