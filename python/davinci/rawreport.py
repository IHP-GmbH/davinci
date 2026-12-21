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
"""The raw mode and the report alias, as a mixin of :class:`Layer`.

Two commands that answer for the layer as a whole rather than for its
rows: ``raw()`` switches merged semantics off for this layer (and
``is_raw()`` says so), ``output()`` writes the layer into the run's
declared report. They lived in ``layer.py`` until 2026-09-16, when the
merged-semantics work took that module past the file cap; only their
text moved, for the line-ceiling reason the other mixins give.
"""

from __future__ import annotations

from davinci.writer.notes import DEFAULT as NOTES_DEFAULT


class RawReportMixin:
    """``raw``, ``is_raw`` and ``output`` -- see :class:`davinci.layer.Layer`."""

    __slots__ = ()

    def output(self, category=None, description=None, rows=None,
               notes=NOTES_DEFAULT, notes_format=None):
        """Write this layer into the run's declared report.

        Parameters
        ----------
        category : str, optional
            The rule identifier, e.g. ``"M1.1"``.
        description : str, optional
            The human-readable rule text.
        rows : array-like, optional
            Strictly ascending indices, to write a subset.
        notes : object, optional
            Text values written beside each marker's geometry -- see
            :mod:`davinci.writer.notes` for the forms. Left alone, a
            density result writes its measurements; ``None`` writes
            no text at all.
        notes_format : str, optional
            One line per marker from its row's values, filled in C++,
            e.g. ``"width %(distance).3f um at (%(left).3f, %(bottom).3f)"``
            -- the names it may use are in :mod:`davinci.writer.notes`.
            Given instead of ``notes``, never with it.

        Returns
        -------
        int
            How many items were written.

        Raises
        ------
        RuntimeError
            If no report has been declared for this run.

        Notes
        -----
        A COMPATIBILITY ALIAS, and deliberately nothing more. It is the
        RECEIVER-FIRST spelling every PDK deck already writes --
        ``m11_l1.output("M1.1", "min. metal1 width")`` -- bound to the
        report-first form the engine exposes,
        ``report.add_output(layer, category, description)``. Roughly a
        thousand deck call sites are written the first way.

        THE REPORT IS NOT AN ARGUMENT because a run declares one and
        every later output writes into it; :mod:`davinci.report` already
        says so, and keeps :func:`~davinci.report.current` for exactly
        this. Threading a report through every rule would be the shape
        the decks do not have.

        Every kind, subset and thread decision happens inside
        ``add_output``, which also refuses a layer of another layout.
        """
        from davinci.report import current

        report = current()
        if report is None:
            raise RuntimeError(
                "no report declared for this run -- call "
                "davinci.report(path, layout) before writing an output")
        if notes_format is None:
            return report.add_output(self, category=category,
                                     description=description, rows=rows,
                                     notes=notes)
        return report.add_output(self, category=category,
                                 description=description, rows=rows,
                                 notes=notes, notes_format=notes_format)

    def is_raw(self) -> bool:
        """Whether this layer's rows are read AS IS, unmerged.

        Returns
        -------
        bool
            True only on a layer :meth:`raw` made.

        Notes
        -----
        A CALL, not a property, because the reference spells it
        ``is_raw?`` -- a method -- and this engine already spells its
        two sibling queries ``is_empty()`` and ``is_edge_pairs()`` the
        same way.
        """
        return self._raw

    def raw(self):
        """This layer's rows as they were produced, to be read AS IS.

        Returns
        -------
        Layer
            On a generated polygon layer whose command merged its
            answer -- ``polygons``, ``extents``, ``corners``,
            ``extended`` -- an owning layer over the rows that command
            computed BEFORE that merge. On any other polygon or edge
            layer, a reference over all of its rows. Either way the
            result is RAW: every command reads its rows as they are.

        Raises
        ------
        TypeError
            On an edge-pair or text receiver, which the reference
            refuses too (``requires_edges_or_region``).

        Notes
        -----
        THE REFERENCE'S ``raw`` IS A MODE ON THE LAYER, not a
        derivation: ``merged_semantics = false`` on the region, after
        which overlapping polygons are "considered as is" -- each one
        alone in ``inside``, ``interacting``, ``with_area`` and every
        other per-polygon predicate, each sized on its own, each
        counted. This engine reads a polygon receiver the same way the
        reference does -- through its MERGED polygons, built once per
        layer (``_merged_view``) -- so the mode is what switches that
        off; and a generating command that merges its answer on the
        way out (the ruling in ``_generated_layer``) keeps the stream
        it merged, so this can hand the rows back as produced.

        WHAT RAW CHANGES DOWNSTREAM, on this layer only: ``sized`` sizes
        each row alone and leaves the results unmerged; ``corners``,
        ``with_angle`` and ``ongrid`` see each row's own corners;
        ``extents`` is one box per row; ``join`` keeps the state from
        its left operand, as ``+`` does there. Everything else answers
        as it does for any layer whose rows overlap -- the booleans and
        ``merged`` merge the operand, which is the same covered area
        the reference computes. The distance checks are REFUSED on a
        raw receiver or a raw other: the reference measures each raw
        polygon against itself and against the others, cut lines and
        inner edges included, and this engine has no such measurement.

        A DERIVED LAYER IS CLEAN AGAIN, measured on the reference:
        ``raw.inside(x)``, ``raw.sized(d)`` and ``raw & x`` all come
        back with merged semantics on, holding the rows the raw
        operation produced. So ``markers.raw().inside(nat)`` selects
        each marker alone and the selection is an ordinary reference.

        THE DECK CHAIN THIS EXISTS FOR is gf180's ``NAT.6``:
        ``nets(...).space(...).polygons(0.001).raw().inside(nat)``. Two
        space markers meeting at a corner overlap once enlarged, and
        merged they are one polygon straddling ``nat``'s edge and inside
        nothing; raw, the marker ``nat`` contains whole is found.
        Measured against KLayout 0.30.9 in ``test_cmd_raw.py``.
        """
        from davinci._port_p8_cmds import raw_layer

        return raw_layer(self)
