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
"""The design's cells -- a structure of its own, updated by layer reads.

WHY THIS IS NOT PART OF A LAYER READ. Which cells exist, and which of them
carry geometry, is a fact about the DESIGN. A layer's arrays are a fact about
that layer. Returning a cell count from `read_layer` mixed the two, and made
a number that describes the design look like something the read produced.

So the cells live here, and a layer read UPDATES them: reading a layer sets
`with_geometry(layer, datatype)` for that layer. Read nothing and it is zero;
read metal1 and it answers for metal1.

Columns are numpy arrays over the engine's own cell table -- one row per
cell, addressed by cell id.
"""
from __future__ import annotations

from davinci._core import _ReadCells, _deferred_cells

__all__ = ["Cells"]

_DEFERRED = _deferred_cells


class Cells(_ReadCells):
    """The design's cell table.

        cells = layout.cells
        len(cells)                      -> how many cells the design has
        cells.name(0)                   -> that cell's name
        cells.local_polygons            -> per-cell local element counts
        cells.with_geometry(8, 0)       -> cells carrying geometry on metal1

    `local_polygons` and `local_vertices` are what the structural scan
    counted while walking the file -- LOCAL to each cell, not resolved
    through placements. A cell placed a thousand times still contributes one
    row here, which is the point: it is the design's structure, not its
    flattened extent.
    """

    __slots__ = ()

    def __init__(self, layout, names, local_polygons, local_vertices):
        """Bind the per-cell columns a layout read produced.

        Parameters
        ----------
        layout : Layout
            The layout these cells belong to; consulted for the counts
            that change as layers are read and forgotten.
        names : list of str
            Cell name per id.
        local_polygons, local_vertices : array
            Per-cell counts of what the cell holds ITSELF.
        """
        self._bind_cells(layout, names, local_polygons, local_vertices)

    def __reduce_ex__(self, protocol):
        """Preserve the layout and writable public columns when copied.

        Returns
        -------
        tuple
            Constructor and slot state for the requested export.
        """
        from davinci._kernel import _cell_export_state

        return _cell_export_state(self)

    def __len__(self) -> int:
        """Cell count.

        Returns
        -------
        int
            How many cells the layout has.
        """
        return self._cell_count()

    @property
    def size(self) -> int:
        """Cell count, as a property.

        Returns
        -------
        int
            The same number ``len()`` gives, for callers that read
            sizes off every object the same way.
        """
        return self._cell_count()

    def name(self, cell_id: int) -> str:
        """The name of one cell.

        Parameters
        ----------
        cell_id : int
            Cell index.

        Returns
        -------
        str
            Its name.
        """
        return self._export_name(cell_id)

    @property
    def names(self) -> list[str]:
        """Every cell name, by id.

        Returns
        -------
        list of str
            The live list, not a copy -- do not mutate it.
        """
        return self._export_names()

    @property
    def local_polygons(self):
        """Elements each cell holds ITSELF.

        Returns
        -------
        array
            Per-cell count.

        Notes
        -----
        LOCAL, not cumulative: what the cell owns directly, with
        nothing counted for the cells it places. Summing this over a
        subtree is not the flat count, because a placed cell
        contributes once per placement.
        """
        return self._export_counts(False)

    @property
    def local_vertices(self):
        """Vertices each cell holds ITSELF.

        Returns
        -------
        array
            Per-cell count, on the same local basis as
            :attr:`local_polygons`.
        """
        return self._export_counts(True)

    def with_geometry(self, layer: int, datatype: int = 0) -> int:
        """How many cells carry geometry on that layer.

        Parameters
        ----------
        layer : int
            Layer number.
        datatype : int, optional
            Datatype.

        Returns
        -------
        int
            Cell count.

        Notes
        -----
        Reports what the engine CURRENTLY HOLDS, not what it once
        decoded. Zero for a layer that was never read, and zero again
        after it is forgotten.
        """
        return self._layout._cells_with_geometry(layer, datatype)

    def with_labels(self, layer: int, texttype: int = 0) -> int:
        """How many cells carry labels on that text layer.

        Parameters
        ----------
        layer : int
            Layer number.
        texttype : int, optional
            Text type.

        Returns
        -------
        int
            Cell count, on the same live basis as
            :meth:`with_geometry`.
        """
        return self._layout._cells_with_labels(layer, texttype)

    def __repr__(self) -> str:
        """Cell count.

        Returns
        -------
        str
            One line.
        """
        return f"<davinci.Cells count={len(self)}>"
