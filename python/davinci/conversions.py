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
"""THE EDGE-PAIR CONVERSIONS, as one mixin beside the layer they belong to.

Three commands, and every one of them takes an EDGE-PAIR receiver -- a
distance check's answer -- and hands back one of the two kinds the
rest of the surface knows: ``polygons(e)`` an owning POLYGON layer,
``first_edges`` and ``second_edges`` an owning EDGE layer. They are the
reference's three ``EdgePairs`` accessors (``_drc_layer.rb``:
``polygons``, ``first_edges``, ``second_edges``), and 153 fences across
the three PDK repositories name them: ``co6_l1 = contact.enclosed(m1,
0.005).polygons(0.001)`` is the commonest deck shape there is after the
check itself.

THE MATH IS NOT HERE. The C++ kernel (``_kernel.pair_polygons``) is the
reference's normalisation, enlargement and hull compression, exact in
integers, pinned against 5,034 hand-built pairs through the reference's
own API. This file is the argument plumbing and the two carriers:
``polygons`` ends in ``_generated_layer`` like every other builder that
computes coordinates its input did not have, so its output is MERGED
under the engine's invariant (the caller merges the input, generation
merges the output), where the reference's region holds one raw polygon
per pair under merged semantics -- the same covered area, asked of
later; the edge commands end in ``Layer.from_edge_array`` with the
PAIR ROW as each edge's provenance.

AN EDGE FROM A PAIR HAS NO POLYGON. ``poly_id`` counts rows of the
owner ``edge_owner_id`` names, and for these layers that owner is the
edge-pair layer itself: a pair's two edges may come from two polygons
of two layers and the pair can outlive both, so the honest provenance
is the pair, and the report attributes every such edge to the top cell
exactly as it attributes the pairs.
"""

from __future__ import annotations


__all__ = ["EdgePairConversionMixin"]


def _host_width(cols, like, where):
    """int64 columns cast back to the run's width, refusing overflow.

    Parameters
    ----------
    cols : tuple of numpy.ndarray
        int64 columns.
    like : numpy.ndarray
        A column at the run's width.
    where : str
        The command, for the refusal.

    Returns
    -------
    tuple of numpy.ndarray
        The columns at ``like``'s dtype.

    Raises
    ------
    OverflowError
        If a value does not fit the width. An enlarged polygon can
        leave the int32 window its pairs were inside, and a silent wrap
        would put a coordinate on the far side of the layout.
    """
    from davinci._kernel import facade_column

    return tuple(facade_column(c, like.dtype) for c in cols)  # loop-ok: coordinates


class EdgePairConversionMixin:
    """The three edge-pair accessors, mixed into ``Layer``."""

    __slots__ = ()

    def _pair_columns(self, where, *, native_rows=False):
        """This receiver's pair columns and the rows they are.

        Returns
        -------
        tuple
            ``(array, rows)``: the ``EdgePairArray`` -- gathered for a
            reference -- and the int64 row of the ULTIMATE owner each
            pair is, which is the provenance an edge derived from it
            carries.

        Raises
        ------
        TypeError
            On a receiver that holds no edge pairs.
        """
        from davinci._kernel import facade_column, facade_sequence

        base = self.lay_type.removesuffix("_ref")
        if base != "edge_pair":
            raise TypeError(f"{where} takes an edge-pair layer, got {self.lay_type!r}")
        array = self.edge_pair_array
        rows = (facade_column(self.index_ref, "int64", _native=native_rows) if self.is_ref else
                facade_sequence(array.size, increment=True, _native=native_rows))
        return array, rows

    def polygons(self, e=0):
        """Each pair as the polygon between its two edges, enlarged by ``e``.

        Parameters
        ----------
        e : int or float or str, optional
            The enlargement in MICRONS, zero by default. Each edge is
            extended by it at both ends and moved outwards by it, so a
            pair with no area -- two coincident edges, a point, a pair
            sharing a line -- becomes a shape with some.

        Returns
        -------
        Layer
            A registered owning ``polygon`` layer, MERGED.

        Raises
        ------
        TypeError
            On a receiver that holds no edge pairs, or a non-numeric
            ``e``.
        OverflowError
            If an enlarged coordinate leaves the run's width.

        Notes
        -----
        THE REFERENCE'S SHAPE, EXACTLY: ``EdgePair::normalized`` puts
        the two edges antiparallel and the loop clockwise, the four
        endpoints are a hull, and a hull the compression leaves with
        fewer than three vertices is DROPPED -- so at ``e = 0`` a
        zero-area pair produces nothing, which is why the decks write
        ``.polygons(0.001)`` at every enclosure check. Measured, and
        pinned in ``testing/unit/data/polygons``.

        THE OUTPUT IS MERGED, the engine's invariant for a command that
        generates coordinates: two pairs at one corner overlap. The
        reference's region is one raw polygon per pair under merged
        semantics, so the covered area is the same and any later
        relation reads it the same way; only a raw row count differs.
        """
        from davinci import _kernel
        from davinci._port_p8_cmds import flat_owner, signed_distance
        from davinci.cpproute import generated_layer

        array, _ = self._pair_columns("polygons")
        dist = signed_distance(e, self._dbu())
        stream = _kernel.pair_polygons(
            (array.a_x1, array.a_y1, array.a_x2, array.a_y2),
            (array.b_x1, array.b_y1, array.b_x2, array.b_y2), dist)
        if stream is None:
            raise OverflowError("polygons: pair coordinates or enlargement outside the supported range")
        x, y = _host_width(stream[:2], array.a_x1, "polygons")
        sizes = _kernel.facade_column(stream[2], "int64")
        answer = generated_layer(self, (x, y, sizes))
        if answer is not None:
            return answer
        region = _kernel.Region.from_rings(0, x, y, sizes, merge=True)
        merged = flat_owner(self, *region.rings())
        merged._raw_rows = (x, y, sizes)
        merged._clean = True
        return merged

    def first_edges(self):
        """The first edge of every pair, as an edge layer.

        Returns
        -------
        Layer
            A registered owning ``edge`` layer, one row per pair, its
            ``poly_id`` the pair's row.

        Notes
        -----
        WHICH EDGE IS FIRST -- the pair's own order, as the reference
        hands it out (KLayout 0.30.9; decision 349). For a two-layer
        check it is the receiver's edge: ``a.separation(b,
        d).first_edges()`` are ``a``'s. For a one-layer check it is the
        edge the reference's box scanner reports first. Of two edges of
        ONE polygon (``width``, ``notch``, a ``space`` notch) that is the
        edge earlier in the polygon's stored order -- the outer contour,
        then the holes by edge count and then by their points; each
        contour from its lowest, then leftmost, vertex, the outer one
        clockwise -- when the polygon has at most 100 edges, and the
        scanner's sweep order above that (the boxes in bands by bottom,
        each band by left, the later one first); a hierarchical run picks
        it in the frame the polygon is held in, as the reference's deep
        mode does in the cell's frame. Of two polygons (``space``,
        ``isolated``) the polygon met first gives the first edge -- the
        reference's own choice there follows its local processor and
        may differ (any fixed pick is the rule for those pairs).
        :meth:`second_edges` is the other edge. One edge per pair, as
        0.30.9 yields (the DRC guide's sentence that ``first_edges``
        yields both edges of a symmetric pair does not describe it).
        """
        return self._pair_edges("first_edges", 0)

    def second_edges(self):
        """The second edge of every pair, as an edge layer.

        Returns
        -------
        Layer
            A registered owning ``edge`` layer, one row per pair.

        Notes
        -----
        See :meth:`first_edges` for which edge that is.
        """
        return self._pair_edges("second_edges", 1)

    def _both_edges(self):
        """Both edges of every pair as one registered owning edge layer.

        Returns
        -------
        Layer
            Two rows per pair, in pair order -- the first edge, then the
            second -- each row's ``poly_id`` the pair's row.

        Notes
        -----
        THE REFERENCE'S ``edges`` ON AN EDGE-PAIR COLLECTION, which
        "decomposes the edge pairs into single edges" in exactly this
        order (measured on 0.30.9: two pairs give first, second, first,
        second). It is the order-free spelling of a pair: a relation
        against it asks about EITHER edge, where
        ``interacting(first_edges()).interacting(second_edges())`` asks
        about one edge of each set (see :meth:`first_edges` for which
        edge is first). The two split columns are interleaved on the
        device; nothing runs per pair on the host.
        """
        return self._pair_edges("to_edges", 2)

    def _pair_edges(self, where, which):
        """One side of every pair as a registered owning edge layer.

        Parameters
        ----------
        where : str
            The command.
        which : int
            0 for the first edge, 1 for the second.

        Returns
        -------
        Layer
            The edge layer.
        """
        from davinci._kernel import _p8_pair_edge_array
        from davinci.layer import Layer

        array, rows = self._pair_columns(where, native_rows=True)
        return Layer.from_edge_array(self, _p8_pair_edge_array(array, rows, which))
