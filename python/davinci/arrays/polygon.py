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
"""The per-polygon columns of a polygon layer.

THE GEOMETRY IS NOT HERE. A polygon layer holds one ragged vertex stream
on the Layer -- ``x``, ``y``, ``sizes`` -- and this table is the
per-polygon facts ABOUT those rings: who owns each one, how many
vertices it has, and whether every edge of it is axis-aligned.
"""

from __future__ import annotations

from davinci.arrays.edge import native_column


class PolygonArray:
    """Polygons, as columns. One row per polygon.

    The geometry itself is NOT here: a polygon layer holds one ragged
    vertex stream on the Layer, and `vertex_count` is what cuts it into
    rings. This table is the per-polygon facts about those rings.

    `ortho` and `ring` are each computed once per layer (see
    `Layer._build_polygon_facts`) because many checks want them and
    recomputing either per call is a vertex pass each time -- and ONLY
    WHEN FIRST READ: a layer whose consumers never ask (a boolean's
    operands, the reports) never pays the pass. On a read layer it was
    most of the read (the gf180 SRAM macro's metal1: 4.5 of 7.7 ms).
    The facts are derived from the LIVE layer that owns this array; one
    asked after that layer is gone or forgotten refuses rather than read
    vertices it no longer owns.
    """

    __slots__ = ("cell_trans_id", "vertex_count", "_ortho", "_ring",
                 "_facts")

    def __init__(self, cell_trans_id, vertex_count, ortho=None, ring=None):
        """Bind the polygon columns.

        Parameters
        ----------
        cell_trans_id : array
            uint32 owning variant per polygon.
        vertex_count : array
            uint32 vertices in this ring -- and therefore its edges too,
            since the ring closes implicitly.
        ortho : numpy.ndarray, optional
            Per polygon: is every edge axis-aligned. Filled in after the
            read; None until then.
        ring : numpy.ndarray, optional
            Per polygon: does this outline enclose a hole. Filled in
            after the read; None until then.

            NEITHER FORMAT HAS A HOLE RECORD. A polygon with one is
            written as a single closed outline with a CUT LINE stitched
            from the outer boundary to the inner, so the loop visits one
            vertex twice and comes back. That repeated vertex is the
            only marker there is, and it is what this column reports.

            IDENTIFICATION ONLY. The cut stays exactly where the file
            put it, every edge is kept, and nothing downstream behaves
            differently for a True. It is a fact about the shape, made
            available so that whatever wants it later does not have to
            re-derive it with a second vertex pass.
        """
        self.cell_trans_id = native_column(cell_trans_id)
        self.vertex_count = native_column(vertex_count)
        self._ortho = native_column(ortho)
        self._ring = native_column(ring)
        self._facts = None

    def defer_facts(self, compute) -> None:
        """Derive ``ortho`` and ``ring`` when one of them is first read.

        Parameters
        ----------
        compute : callable
            No arguments; returns ``(ortho, ring)``.
        """
        self._facts = compute

    def _settle(self) -> None:
        """Run a deferred derivation, once.

        Notes
        -----
        A column set by hand before the first read stays as it was set.
        """
        compute = self._facts
        if compute is None:
            return
        self._facts = None
        ortho, ring = compute()
        if self._ortho is None:
            self._ortho = native_column(ortho)
        if self._ring is None:
            self._ring = native_column(ring)

    @property
    def ortho(self):
        """Per polygon: is every edge axis-aligned.

        Returns
        -------
        numpy.ndarray or None
            bool per polygon, derived on first read.
        """
        self._settle()
        return self._ortho

    @ortho.setter
    def ortho(self, value) -> None:
        """Set the column by hand.

        Parameters
        ----------
        value : numpy.ndarray or None
            bool per polygon.
        """
        self._ortho = native_column(value)

    @property
    def ring(self):
        """Per polygon: does this outline enclose a hole.

        Returns
        -------
        numpy.ndarray or None
            bool per polygon, derived on first read.
        """
        self._settle()
        return self._ring

    @ring.setter
    def ring(self, value) -> None:
        """Set the column by hand.

        Parameters
        ----------
        value : numpy.ndarray or None
            bool per polygon.
        """
        self._ring = native_column(value)

    @property
    def size(self) -> int:
        """Polygon count.

        Returns
        -------
        int
            Rows in the array.
        """
        return int(self.vertex_count.shape[0])

    def __len__(self) -> int:
        """Row count.

        Returns
        -------
        int
            Rows in the array.
        """
        return self.size

    def __repr__(self) -> str:
        """One line: row count and whether the derived columns are there.

        Returns
        -------
        str
            The line.
        """
        # NEVER FORCES the deferred pass: a repr is not a consumer.
        derived = ("pending" if self._facts is not None
                   else "yes" if self._ortho is not None else "no")
        from davinci._kernel import facade_reduce

        rings = "-" if self._ring is None else str(facade_reduce(self._ring))
        return (f"<PolygonArray polygons={self.size} "
                f"derived={derived} with_holes={rings}>")
