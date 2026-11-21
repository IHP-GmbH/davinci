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
"""THE MEASUREMENT SCALARS, as one mixin beside the layer.

Three commands that reduce a layer to a NUMBER: the flat object count,
its hierarchical sibling, and the total perimeter. They live in their
own file for the same measured reason ``selects.py`` and
``builders.py`` do -- ``layer.py`` sits 21 lines under the battery's
3,500-line ceiling, and none of these is a select (no rows survive) or
a build (no rows are made).

THE TWO COUNTS ARE THE STORE'S OWN TWO NUMBERS. davinci keeps an
original layer's rows PER CELL and knows each cell's multiplicity in
the flat projection, which is exactly the reference's deep
representation: ``count`` is the flat projection's row count and
``hier_count`` the stored rows, each cell once. A generated layer is
flat by construction, so there the two agree -- which is also the
reference's answer for a flat layer.
"""

from __future__ import annotations

from davinci._command_bodies import unanswered

__all__ = ["MeasureMixin"]


class MeasureMixin:
    """The three scalar measurements, mixed into ``Layer``."""

    def count(self):
        """How many raw objects the FLAT projection holds.

        Returns
        -------
        int
            Polygons, edges, edge pairs or labels seen from the top
            cell -- each placement of a cell counting its rows again.

        Raises
        ------
        RuntimeError
            If the layout has released this layer's memory.

        Notes
        -----
        RAW OBJECTS, NOT MERGED REGIONS -- the reference's own words,
        so nothing here merges and overlapping rows count separately.

        NO FLATTENING HAPPENS. The number comes from the multiplicity
        totals the flatness machinery already keeps, which is what
        makes it exact AND cheap: a bug in the flattener cannot bend a
        count that never runs it.
        """
        self._check()
        raise unanswered("count")

    def hier_count(self):
        """How many raw objects there are with each cell counted ONCE.

        Returns
        -------
        int
            The stored rows: every cell's geometry once, however many
            times the cell is placed.

        Raises
        ------
        RuntimeError
            If the layout has released this layer's memory.

        Notes
        -----
        THE REFERENCE GIVES THIS NUMBER ONLY TO A DEEP LAYER and lets
        it equal ``count`` everywhere else. davinci's store is
        per-cell for an original layer -- the deep representation --
        so an original answers the deep number, and a generated layer,
        flat by construction, answers its flat count exactly as the
        reference's flat mode does. A high ``count`` over a low
        ``hier_count`` is the reference's own indicator of good
        hierarchical compression, and it reads the same here.
        """
        self._check()
        raise unanswered("hier_count")

    def is_edge_pairs(self):
        """Whether this layer holds EDGE-PAIR rows.

        Returns
        -------
        bool
            True for an edge-pair owner or reference.

        Raises
        ------
        RuntimeError
            If the layout has released this layer's memory.

        Notes
        -----
        THE REFERENCE SPELLS THIS ``edge_pairs?``, a name Python
        cannot form; the ``?`` drops exactly as ``is_empty?`` dropped
        it, and the ``is_`` prefix keeps a bool-answering name from
        reading like a getter for the pairs themselves.
        """
        self._check()
        raise unanswered("is_edge_pairs")

    def perimeter(self, *bounds):
        """The layer's total perimeter -- or the polygons whose fits.

        Parameters
        ----------
        *bounds : int or float or None, optional
            NO argument reduces the whole layer to one number. One or
            two are a window and this delegates to
            :meth:`with_perimeter`.

        Returns
        -------
        davinci.results.ScaledInteger or Layer
            The exact total in microns with no argument; the reference
            :meth:`with_perimeter` returns with a window.

        Raises
        ------
        TypeError
            If this layer is not polygons, or the call is neither
            zero, one nor two bounds.
        NotImplementedError
            If this layer has no layout to scale the total against.
        OverflowError
            If a ring's bracket cannot decide its rounding, or the
            total leaves int64.

        Notes
        -----
        TWO COMMANDS SHARE ONE NAME, exactly as :meth:`area` splits:
        the no-argument form is the reference's ``perimeter`` total
        and the windowed form its ``with_perimeter`` filter, told
        apart by arity because KLayout's decks spell both.

        ROUNDED PER ROW, THEN SUMMED -- the reference's composition,
        measured: two triangles of 27 313.71 dbu each total 54 628,
        not the grand-total round's 54 627. Each row's number is the
        once-rounded exact total ``with_perimeter`` measures.

        RAW ROWS, NOT MERGED, like :meth:`area`: the caller merges
        under the invariant, so an unmerged overlap counts both
        outlines -- the reference's raw mode, which is what every
        receiver on this path is.
        """
        raise unanswered("perimeter")
