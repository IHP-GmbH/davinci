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
"""THE INTERACTION MAP: which stored polygons must be merged together.

Split out of ``layer.py`` on 2026-09-16, when the deep command surface
took that file past the style gate's 3500-line cap. It is a MOVE and
not a rewrite: every method is byte-identical to what it was, and it
reaches ``Layer`` the way the nine mixins beside it already do, so
``layer.polygon_interactions_array`` is the same attribute it was.

WHY THESE TEN. They are one subject and not a slice of several: the
pair table over stored rings, the lattice pairs an AREF stands for, the
per-pair realisation frames, the groups those pairs partition into, the
halo map a distance check walks, and the two cell lookups the partition
needs. None of them is a DRC command -- they are the map a command
CONSULTS -- which is why the command-surface gate lists every one of
them as plumbing rather than as an invented command.

The same split, for the same reason, as ``flatplan.py`` and
``flatweight.py`` before it.

EVERY TABLE IS THE C++ ROUTE'S (``davinci._port_p5_cmds``): the pairs,
the lattice pairs and the frames come from the hierarchy index's map, the
groups from its partition. General placements use native relative frames;
the orthogonal hierarchy index keeps its existing symbolic search.
"""

from __future__ import annotations


class InteractionMapMixin:
    """The interaction map, as it hangs off a polygon layer.

    Notes
    -----
    A MIXIN, AND THE OWNER OF ITS OWN FIVE SLOTS. Everything else it
    needs it reaches through ``_check``, ``_require``,
    ``_flatten_plan`` and ``size``, which belong to ``Layer``; the five
    caches below are the map itself, so they are declared here rather
    than on ``Layer``. Moving them with the methods is what keeps the
    composed class slot-only AND keeps every assignment visible to a
    static reader -- with the methods here and the slots there, pylint
    is right to call each assignment a non-slot write.
    """

    __slots__ = ("_interactions", "_lattice", "_pair_frame_map",
                 "_halo_map", "_groups")

    @property
    def polygon_interactions_array(self):
        """Which of this layer's polygons interact, as index pairs.

        Returns
        -------
        InteractionArray
            ``pid_1``/``pid_2``, both indexing this layer's own
            PolygonArray. EMPTY until :meth:`find_polygon_interactions`
            has run.

        Raises
        ------
        TypeError
            If this is not a polygon layer.

        Notes
        -----
        EMPTY IS THE HONEST ANSWER BEFORE A MERGE, not a reason to go
        and find out. Filling this walks the whole hierarchy, and a
        property that quietly did that would put a hierarchy walk
        behind an attribute access -- so the walk has a name and this
        reports what has been found.
        """
        self._check()
        self._require("polygon")
        if self._interactions is None:
            from davinci.arrays import InteractionArray
            from davinci._kernel import facade_sequence

            return InteractionArray(facade_sequence(0), facade_sequence(0))
        return self._interactions

    def find_polygon_interactions(self, halo=0):
        """Fill :attr:`polygon_interactions_array` -- the hierarchical merge's map.

        Parameters
        ----------
        halo : int, optional
            Candidate distance in dbu. Zero -- the default -- is the
            exact-contact map every merge and group reads. Above zero
            the answer is the HALO MAP: stored pairs whose boxes come
            within ``halo`` somewhere in the flat projection, the
            candidate tier the distance checks consume. A halo map is
            a SUPERSET by contract, so one built at a larger distance
            serves any smaller rule without a rebuild -- it is cached
            at the largest halo asked for, separately from the exact
            map, which never changes meaning.

        Returns
        -------
        InteractionArray
            The pairs, also cached on this layer.

        Raises
        ------
        TypeError
            If this is not a polygon layer, or if its rows are flat --
            no per-polygon columns, or generated rows whose variant
            column is a placeholder -- and so have no cells to walk.
        NotImplementedError
            When stored rows cannot be attributed to hierarchy cells.

        Notes
        -----
        WHAT IT ANSWERS: which stored polygons touch or overlap
        somewhere in the flat projection -- in one cell, or across any
        number of levels -- WITHOUT flattening and WITHOUT computing a
        union. It is the map a merge needs before it merges: which
        rings must be resolved together, and which may be left alone.

        Cached, because it is the same table for every question asked
        of this layer and the walk that builds it is the expensive part
        of a hierarchical merge. The walk is the C++ hierarchy index's
        (``_port_p5_cmds.interaction_map``).
        """
        self._check()
        self._require("polygon")
        # FLAT ROWS HAVE NO CELLS. A generated layer's variant column is a
        # zeroed placeholder (``flatness._generated``), and the walk would
        # read it as an attribution to cell zero; a flatten() answer is one.
        from davinci.flatness import _generated

        if self._polygon_array is None or _generated(self):
            raise TypeError(
                f"layer {self._layer}/{self._datatype} has no per-polygon "
                f"columns, so its rows cannot be attributed to cells -- a "
                f"flattened layer is already flat, and the interactions of "
                f"a flat layer are a plain self-interaction")
        halo = int(halo)
        if halo < 0:
            raise ValueError("halo must be a non-negative dbu distance")
        if halo:
            return self._find_halo_map(halo)
        if self._interactions is None:
            from davinci._port_p5_cmds import interaction_map

            native = interaction_map(self, halo)
            if native is None:
                raise _no_map(self, "find_polygon_interactions")
            from davinci._port_p5_cmds import PairTable, BufferTable

            pairs, lattice, frames = native
            self._interactions = PairTable(pairs)
            self._lattice = PairTable(lattice, lattice=True)
            self._pair_frame_map = BufferTable(frames)
        return self._interactions

    def _two_layer_halo_map(self, halo, side):
        """The halo map of a two-layer check's combined rows: subject against partner.

        Parameters
        ----------
        halo : int
            The check distance in dbu, positive.
        side : numpy.ndarray
            int64 0/1 per stored polygon: which layer the row came from.

        Returns
        -------
        tuple
            ``(ia, lat)`` -- the pairs and the lattice pairs, shaped as
            :meth:`_find_halo_map` caches them.

        Raises
        ------
        NotImplementedError
            On magnified placements, as :meth:`_find_halo_map`, and when
            the hierarchy index refuses the combined operand.

        Notes
        -----
        NOT CACHED, AND NOT A SUPERSET of the one-layer halo map: pairs
        of one side are kept only where their boxes touch, so this map
        answers a two-layer check and nothing else. The layer it hangs
        off is the throwaway combined operand, built per check, so a
        cache would never be read again.
        """
        from davinci._cppresolve import operand_plan
        from davinci import _kernel
        from davinci._port_p5_cmds import PairTable, host, interaction_map

        plan = operand_plan(self)
        if not _kernel.port_p5_unit_magnification(host(plan["ct_mag"])):
            raise NotImplementedError(
                f"layer {self._layer}/{self._datatype}: a halo map on a "
                f"design with magnified placements needs per-class "
                f"margins (a halo is a flat-space distance and a "
                f"magnified frame rescales it) -- not built yet")
        native = interaction_map(self, int(halo), side=side)
        if native is None:
            raise _no_map(self, "a two-layer halo map")
        return PairTable(native[0]), PairTable(native[1], lattice=True)

    def _find_halo_map(self, halo):
        """Build or reuse the halo candidate map at ``halo`` dbu.

        Notes
        -----
        A SEPARATE CACHE FROM THE EXACT MAP, deliberately: groups and
        the merge read the exact map, and a proximity pair leaking
        into it would group rings that never touch. The halo cache
        keeps the largest distance built so far and serves any
        smaller one as a superset -- the deck runs many rules over one
        map and each rule filters exactly (recorded doctrine).

        The native retained plan drops branches with no operand rows.
        Checks project bending rows and their neighbourhood before they
        reach this map. A direct halo query with retained magnification
        keeps its existing refusal: a flat distance cannot be measured
        unchanged in a magnified local frame.
        """
        from davinci._port_p5_cmds import interaction_map

        if self._halo_map is not None and self._halo_map[0] >= halo:
            return self._halo_map[1]
        native = interaction_map(self, halo)
        if native is not None:
            from davinci._port_p5_cmds import PairTable, BufferTable

            pairs, lattice, frames = native
            ia, lat = PairTable(pairs), PairTable(lattice, lattice=True)
            self._halo_map = (halo, ia, lat, BufferTable(frames))
            return ia
        from davinci._cppresolve import operand_plan
        from davinci import _kernel
        from davinci._port_p5_cmds import host

        plan = operand_plan(self)
        if not _kernel.port_p5_unit_magnification(host(plan["ct_mag"])):
            raise NotImplementedError(
                f"layer {self._layer}/{self._datatype}: a halo map on a "
                f"design with magnified placements needs per-class "
                f"margins (a halo is a flat-space distance and a "
                f"magnified frame rescales it) -- not built yet")
        raise _no_map(self, "a halo map")

    @property
    def lattice_interactions_array(self):
        """Which polygons interact across an ARRAY, and at what offset.

        Returns
        -------
        LatticeInteractionArray
            ``pid_1``/``pid_2``/``aref``/``dcol``/``drow``. EMPTY until
            :meth:`find_polygon_interactions` has run.

        Raises
        ------
        TypeError
            If this is not a polygon layer.

        Notes
        -----
        THE SECOND HALF OF THE SAME ANSWER. An array record describes a
        lattice of placements, so a ring meeting a ring one element over
        is a fact about the OFFSET rather than about any position -- one
        row here stands for every element the lattice has room for.
        Expanding it instead is what this exists to avoid.

        The pairs are ALSO in :attr:`polygon_interactions_array`,
        because the merge groups over stored indices and a lattice pair
        must land in one group like any other. This table adds where.
        """
        self._check()
        self._require("polygon")
        if self._lattice is None:
            from davinci.arrays import LatticeInteractionArray
            from davinci._kernel import facade_sequence

            return LatticeInteractionArray(*(facade_sequence(0) for _ in range(6)))
        return self._lattice

    @property
    def _pair_frames(self):
        """Per interaction pair, HOW its two rings actually meet.

        Returns
        -------
        dict or None
            ``ptr`` -- a CSR over :attr:`polygon_interactions_array`
            rows -- and, per realisation, the transform that carries
            ``pid_2``'s stored coordinates into ``pid_1``'s stored
            frame: ``angle``, ``mag``, ``mirror``, ``dx``, ``dy``.
            None until :meth:`find_polygon_interactions` has run.

        Notes
        -----
        A PAIR IS EXISTENTIAL; A FRAME IS A REALISATION. The pair table
        says two stored rings touch SOMEWHERE in the flat projection;
        this says where -- and there can be several rows per pair,
        because two placements can bring the same two rings together in
        genuinely different relative positions. Every consumer that
        must MEASURE a contact rather than merely know of it reads
        this: the contact classifier re-creates the meeting rings, and
        a check measures a candidate pair in each realisation it has.
        """
        self._check()
        self._require("polygon")
        return self._pair_frame_map

    @property
    def interaction_groups_csr(self):
        """One entry per merged polygon: which rings go into it.

        Returns
        -------
        dict or None
            ``group_ptr``/``members`` -- the partition;
            ``group_of`` -- the group of each stored ring;
            ``top_level`` -- the highest level the group reaches;
            plus the adjacency cast the pairs already were. None until
            :meth:`find_interaction_groups` has run.

        Raises
        ------
        TypeError
            If this is not a polygon layer.

        Notes
        -----
        EVERY RING IS IN EXACTLY ONE GROUP, the ones that touch nothing
        included -- a ring that merges with nothing is a merged polygon
        of one. So ``members`` is a permutation and a caller never has
        to ask whether an index is present.
        """
        self._check()
        self._require("polygon")
        return self._groups

    def find_interaction_groups(self):
        """Fill :attr:`interaction_groups_csr` from the interaction map.

        Returns
        -------
        dict
            The group CSR, also cached on this layer.

        Raises
        ------
        TypeError
            If this is not a polygon layer.

        Notes
        -----
        CALLED ONCE. The pairs are found first if they have not been --
        the group table is a reading of them, not a second search --
        and the connected-components pass then turns "these two touch"
        into "these N are one polygon".

        A RING THAT TOUCHES ITS OWN IMAGE cannot be merged in its own
        cell, so a lattice-touching group is raised, through the cell
        dominator tree, to where both images exist -- all of it in C++
        (``_port_p5_cmds.interaction_groups``).
        """
        self._check()
        self._require("polygon")
        if self._groups is None:
            from davinci._port_p5_cmds import interaction_groups, BufferTable

            self._groups = BufferTable(interaction_groups(self))
        return self._groups

    def _poly_cell(self, plan):
        """Owning CELL per stored polygon.

        Parameters
        ----------
        plan : dict
            The flatten plan.

        Returns
        -------
        numpy.ndarray
            int64 cell, indexed like the PolygonArray.

        Notes
        -----
        THROUGH ``cell_of``: a polygon carries a VARIANT id, and the two
        index spaces have different lengths.
        """
        from davinci import _kernel

        return _kernel.p7_take(plan["cell_of"], self._polygon_array.cell_trans_id)

    def _poly_level(self):
        """Hierarchy level per stored polygon.

        Returns
        -------
        numpy.ndarray
            int64 level, indexed like the PolygonArray.
        """
        from davinci import _kernel

        plan = self._flatten_plan()
        return _kernel.p7_take(plan["level"], self._poly_cell(plan))


def _no_map(layer, what):
    """The refusal of an interaction map the hierarchy index does not build.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The receiver.
    what : str
        The command or table asked for.

    Returns
    -------
    NotImplementedError
        To raise when the native map cannot attribute the stored rows.
    """
    return NotImplementedError(
        f"{what}: layer {layer._layer}/{layer._datatype} -- an interaction "
        f"map of a layer with unusable stored rows has no answer in this engine")
