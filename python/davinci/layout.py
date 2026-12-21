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
"""The user-facing Layout.

The C constructor does the reading: it probes the file and populates the
arrays -- cells, the as-is instance/AREF tables, the uniquified cell_trans,
the per-cell local bboxes, the max coordinate. This constructor takes the
DEDUPLICATED variant edge list the open emits as a by-product and derives
the GRAPH products everything downstream navigates by, in the compiled
graph interface (``_kernel``):

  * ``hier_depth``  -- per cell, the shallowest breadth-first level from
                       the chosen top, settled AT OPEN by one native pass
                       over the outgoing edges;
  * the REACHABLE cells -- settled at open by the same pass; when the top
                       does not reach every cell, the decoder is told to
                       skip the rest;
  * ``cell_graph``  -- a native CSR over cells, rows = referenced (child)
                       cell, columns = parent cell, built on FIRST ACCESS
                       from the kept edge list, because nothing the open
                       needs reads it.

It also settles WHICH top rules the run, at open and before anything else
can depend on the answer: one top in the file and it is used; several tops
and no choice given is a hard STOP -- the choice changes every downstream
answer, so it is the user's to make with ``Layout(path, top_cell="NAME")``.

And it settles whether the design is FLAT -- one cell, no instance
reference -- because the answer never changes after the read and every
operation that would otherwise consider hierarchy wants it as a
precondition rather than as its own re-derivation.
"""
from __future__ import annotations

from functools import cached_property

from davinci._kernel import PlacementMatrixSlot, ReadColumnSlot


__all__ = ["Layout", "design_is_flat"]


def design_is_flat(core):
    """Whether the design carries no hierarchy whatsoever.

    Parameters
    ----------
    core : davinci._core.Layout
        An opened layout. The CORE object, or anything forwarding
        ``cell_count`` and ``variant_edges`` to it -- ``Layout`` does,
        so both the wrapper and the core answer this.

    Returns
    -------
    bool
        True when the design holds exactly one cell AND no instance
        reference at all.

    Notes
    -----
    TWO INTEGER COMPARISONS AND NO WALK. Both operands are products the
    open already emitted: ``cell_count`` is the cell table's own size,
    and ``variant_edges`` hands out zero-copy views of the deduplicated
    edge list the emission loop dropped out as a by-product. Asking for
    them through the core uses the native edge count directly.

    The deduplication is sound for THIS question and no other. One pair
    per distinct relation cannot count instance references -- basilisk's
    8.38 M rows are ~600 entries -- but it can never turn a non-zero
    count into zero, so an empty list means no instance reference
    exists.

    Both halves are needed. Two cells that reference nothing are not
    flat, and one cell that places itself is not flat either. Counts are
    an index species: never coordinates, never widened (R1).
    """
    from davinci._core import Layout as CoreLayout, _read_design_flat

    if type(core) is Layout and "cell_count" not in vars(core) and "variant_edges" not in vars(core):
        core = core.core
    if type(core) is CoreLayout:
        return _read_design_flat(core)
    # External layout adapters supply the two scalar facts through their API.
    edges = core.variant_edges()
    return int(core.cell_count) == 1 and int(edges["ref_cell_trans_id"].size) == 0


def _hier_depth(child, parent, n, top_ids):
    """Shallowest BFS level of every cell from the chosen top, as uint8.

    Parameters
    ----------
    child, parent : numpy.ndarray
        int64 cell of each deduplicated variant edge, both ends.
    n : int
        Cell count.
    top_ids : list of int
        The top's cell ids.

    Returns
    -------
    numpy.ndarray
        uint8 depth per cell.

    Notes
    -----
    Unreached cells -- orphans, or cells outside the chosen top's
    subtree -- stay 0, which is the "unset" convention here rather than
    a claim that they sit at the top: the column is uint8 with no room
    for a sentinel.
    """
    from davinci._kernel import facade_graph_info

    return facade_graph_info(child, parent, n, top_ids)[3]


class Layout:
    """A layout, opened and graphed. See the module docstring.

    Everything the C layout offers -- ``read_layer``, ``cells``,
    ``instance_columns``, ``variant_edges``, ... -- passes through
    untouched; this class only adds ``cell_graph``, ``hier_depth``, the
    per-variant ``variant_matrix``, the settled ``top_cell`` and the
    ``is_flat`` decision.
    """

    hier_depth = ReadColumnSlot("_depth_column")
    variant_matrix = PlacementMatrixSlot()

    def __init__(self, path, top_cell=None):
        """Open a layout and settle its hierarchy.

        Parameters
        ----------
        path : str
            GDSII or OASIS file.
        top_cell : str, optional
            Which cell is the top. Required when the layout has more
            than one, because the top decides every downstream answer.

        Raises
        ------
        ValueError
            If ``top_cell`` names no cell of this layout.
        RuntimeError
            If the layout has several tops and none was chosen.

        Notes
        -----
        The cell graph is built from the DEDUPLICATED variant edge list
        the open emits as a by-product -- hundreds of entries, never
        the row tables. Basilisk is 8.38 M rows and 595 edges.

        Memory is FREED and RETURNED here: freeing is not returning.
        The C constructor's transients died inside it, and
        ``malloc_trim`` hands the arenas back to the OS so the open's
        peak does not linger as resident memory. No ``gc.collect()``:
        nothing here is in a reference cycle, and a full collection on
        every open cost more than the open itself (measured 2026-09-16).
        """
        from davinci._core import Layout as _CoreLayout, trim_memory
        from davinci._kernel import _open_layout_read, _open_placement_matrix, facade_graph_columns

        self.core = _CoreLayout(path)
        self._gtrans = None
        # the reference's extent, computed once (per global transformation)
        self._kextent = None
        edges = self.core._design_column_tokens("edges")
        child, parent = facade_graph_columns(
            self.core._variant_cells(_native=True), edges["ref_cell_trans_id"],
            edges["parent_cell_trans_id"], _native=True)
        self._read, self.top_cell, self.hier_depth, self._reachable = _open_layout_read(
            self.core, path, top_cell, child, parent)
        self.is_flat = self._read.flat
        self._connectivity = None
        self.variant_matrix = _open_placement_matrix(self.core)
        trim_memory()

    @cached_property
    def _top_ids(self):
        """Export the chosen IDs for callers that use the list interface.

        Returns
        -------
        list of int
            The chosen cells in file order.
        """
        return self._read.top_ids()

    def placed_points(self):
        """Count probe points multiplied by each cell's placement multiplicity.

        Returns
        -------
        int
            The exact integer total under the chosen top, over all probed
            layers. Native integer arithmetic keeps the result exact beyond
            float64's integer precision and beyond int64. No shapes are read
            or flattened; work is proportional to cells and cell-layer pairs.

        Raises
        ------
        OverflowError
            The placement tree cannot represent a cell's multiplicity.
        ValueError
            Probe counts and placement cells are inconsistent.
        """
        from davinci import _kernel
        from davinci._core import _probe_multiplicity
        from davinci.placement import layout_tree

        probe = getattr(self.core, "_probe_point_columns", self.core.probe_counts)
        counts = probe()
        facts = _probe_multiplicity(layout_tree(self.core))
        if facts["overflow"]:
            raise OverflowError("placement multiplicity exceeds the tree limit")
        return _kernel.facade_placed_points(
            counts["cell_offsets"], counts["points"], facts["multiplicity"])

    @property
    def extent(self):
        """The chosen top cell's box over every layer and text, in microns.

        Returns
        -------
        davinci.results.Box
            What the reference's DRC ``extent`` answers: the bounding box of
            everything the chosen top holds -- every layer, read or not, drawn
            or annotation, each text as its point, every placement and array
            -- empty for a top with nothing beneath it.

        Notes
        -----
        THE REFERENCE'S DEFINITION (decision 349), BY PROBING. The open
        already holds each cell's own box per layer, taken while it walked
        the file (a GDS boundary's points, a path's outline box, an OASIS
        record's box over its repetition, a text's point); this builds the
        top's box from them up the placements, by the reference's own rules
        (hierarchy/klayout_extent.cpp): a path's box with square ends even
        when round, a placement off the quarter turn or magnified carrying
        each layer's box by its four rounded corners, the displacement and an
        array's lattice added after. No layer is read, no shape is built, and
        the answer is the same before and after any read. O(cells +
        placements), computed once per layout.

        A DECK'S CHIP RECTANGLE: ``CHIP = layout.extent.to_polygon_set()
        .sized(0.0)``, wherever the deck takes it -- the same box on every
        run, whatever the deck reads, and the reference's density ratios
        divide by the same area. Under :meth:`global_transform` the box is
        carried by that transformation as the reference carries it (its
        corners in microns, rounded back to the database unit).
        """
        from davinci.results import Box

        if self._kextent is None or self._kextent[0] != self._gtrans:
            self._kextent = (self._gtrans, self._klayout_box())
        coords = self._kextent[1]
        # a box past 32 bits (a magnified placement) is answered at 64
        wide = self.core.coord_width == "int64" or (
            coords is not None and any(v < -2**31 or v > 2**31 - 1 for v in coords))  # loop-ok: four corners
        return Box(coords, self.core.dbu, 64 if wide else 32, source=(self.core, 0, 0))

    @property
    def file_extent(self):
        """The same box as :attr:`extent` (the 1.3.x name), in microns.

        Returns
        -------
        davinci.results.Box
            :attr:`extent`.
        """
        return self.extent

    def _klayout_box(self):
        """The reference's top-cell box in dbu (the union over chosen tops), or None.

        Returns
        -------
        tuple or None
            ``(x0, y0, x1, y1)``, carried by the global transformation when one
            is set.
        """
        from davinci.placement import layout_tree

        tree = layout_tree(self.core)
        box = None
        for top in self._top_ids:                    # loop-ok: the chosen tops (one in a run)
            one = tree.klayout_box(int(top))
            if one is None:
                continue
            box = one if box is None else _union_box(box, one)
        if box is None or not self._gtrans:
            return box
        return _global_box(box, self._gtrans, self.core.dbu)

    def _extent_from_cell_boxes(self):
        """Reduce cell boxes and labels without reading individual layers.

        Returns
        -------
        tuple or None or bool
            The chosen top's box over every layer and text of the file (one
            native walk of the cells' own boxes, carried up the quarter-turn
            placements), None for an empty design, or False for transforms
            requiring point projection. Not :attr:`extent`, which bounds the
            layers read (rulings 4 and 11).
        """
        from davinci._port_p8_cmds import cell_extent

        return cell_extent(self)

    def read_layer(self, layer, datatype=0):
        """Read one layer -- scoped, and under any global transform.

        Parameters
        ----------
        layer, datatype : int
            Which layer.

        Returns
        -------
        Layer
            The scoped read, transformed when :meth:`global_transform`
            set one. Its placed box widens :attr:`extent` (one native
            reduction over the read's rows).
        """
        from davinci import cpproute
        from davinci._kernel import _polygon_read_result
        got = self._read_scoped(layer, datatype)
        got = cpproute.CppLayer.adopt(got)
        self.core._invalidate_with(int(layer), int(datatype), "polygon", got)
        return _polygon_read_result(got, self._gtrans)

    def read_labels(self, layer, texttype=0):
        """Read one label layer, refusing under a global transform.

        Parameters
        ----------
        layer, texttype : int
            Which layer.

        Returns
        -------
        Layer
            The core's text layer.

        Raises
        ------
        NotImplementedError
            When a global transform is set: ``transformed`` has no
            text receiver yet, and silently returning untransformed
            labels beside transformed polygons would be the worst of
            the three options.
        """
        from davinci._kernel import _read_label_layer

        return _read_label_layer(self.core, layer, texttype, self._gtrans)

    def global_transform(self, rotation=None, magnification=None,
                         mirror=None, dx=None, dy=None):
        """Set -- or, bare, reset -- a transform every read applies.

        Parameters
        ----------
        rotation : int or float, optional
            Counter-clockwise degrees.
        magnification : int or float, optional
            The scale, positive.
        mirror : bool, optional
            Mirror at the x axis first.
        dx, dy : int or float, optional
            The displacement, microns, applied last.

        Returns
        -------
        None
            The reference's engine form answers nothing too.

        Notes
        -----
        THE REFERENCE'S SPEC LIST COMPOSES INTO ONE TRANSFORMATION and
        these keywords are its degrees of freedom, in the reference's
        own application order -- mirror, rotate, magnify, displace --
        so its worked example ``global_transform(shift(0, 100.um),
        rotate(90.0))`` is ``global_transform(rotation=90, dy=100)``
        here. ``mirror_y`` is ``mirror`` with 180 more degrees, the
        same identity the reference's own composition uses. A bare
        call RESETS, the reference's documented reading.

        IT APPLIES TO READS MADE AFTER IT, exactly as the reference's
        source object re-reads under its transform; layers already
        read keep the frame they were read in.
        """
        given = {"rotation": rotation, "magnification": magnification,
                 "mirror": mirror, "dx": dx, "dy": dy}
        live = {k: v for k, v in given.items()       # loop-ok: fixed
                if v is not None}
        self._gtrans = live or None

    def _read_scoped(self, layer, datatype=0):
        """Read one layer, scoped to the chosen top cell's subtree.

        Parameters
        ----------
        layer, datatype : int
            Which layer.

        Returns
        -------
        Layer
            The rows on that layer which belong to the chosen top --
            every row, when the top reaches every cell.

        Notes
        -----
        THE CORE READ IS NOT SCOPED, and this is why the wrapper defines
        this at all rather than forwarding it. `davinci._core.read_layer`
        takes a layer and a datatype and nothing else: it decodes every
        cell's shapes on that layer, whatever `top_cell=` said. On a
        single-top design that is the same answer, which is why the gap
        went unnoticed -- but on a file whose other tops are SIBLINGS of
        the chosen one rather than its descendants, it silently answers
        for the whole file.

        Reported from a real deck (2026-09-03): the IHP unit-test
        convention packs one cell per rule into a single GDS with ~38
        top cells, so a rule opening it with `top_cell="DEN.BND.1"` and
        counting `prBoundary` polygons got the WHOLE FILE's count and
        could never be right. Upstream KLayout scopes correctly through
        `source($input, $topcell)`, which is what settled this as an
        engine defect rather than a deck one.

        THE DECODER APPLIES THE SCOPE (``CoreLayout.set_read_scope``, set
        at open): a cell the chosen top does not reach is never decoded,
        so the core read already holds the subtree's rows alone and is
        returned as it is -- the original record, its facts settled over
        those rows only. On a GF180 chip read for one sub cell the whole
        file was decoded layer by layer, and the copy's ring facts were
        settled over every polygon of the file before the scope dropped
        most of them. The check below stays: a layer the core read before
        the scope was set (a direct ``CoreLayout`` use) still holds every
        cell's rows, and is cut to the subtree here as before.
        """
        got = self.core.read_layer(int(layer), int(datatype))
        return self._read.scoped_layer(self.core, got, layer, datatype)

    def netter(self):
        """A fresh netter -- the reference's own name for this.

        Returns
        -------
        davinci.connectivity.Connectivity
            Exactly what :meth:`connectivity` returns: the reference's
            ``netter`` "creates a new netter object", and
            ``connectivity()`` already does, so the name is an alias
            and not a second construction.
        """
        return self.connectivity()

    def connectivity(self):
        """A fresh netter for this layout -- the reference's ``netter``.

        Returns
        -------
        davinci.connectivity.Connectivity
            Empty: declare its pairs with ``connect(a, b)``, then ask
            ``nets(layer)`` or ``antenna_check(...)``.

        Notes
        -----
        FRESH EACH CALL, AND THE NEWEST IS THE DEFAULT. The reference
        has one implicit netter its global ``connect`` acts on and a
        ``netter`` call that makes another; the ported decks create
        one at the entrypoint and pass it to every rule, and one deck
        creates a second inside a rule and clears it -- which must not
        wipe the entrypoint's. So this makes a new object every time,
        and a bare ``layer.nets()`` resolves the most recent one, as
        the reference's bare ``layer.nets`` resolves its default.

        The layout keeps the newest strongly so that default outlives
        the statement that made it.
        """
        from davinci.connectivity import Connectivity

        self._connectivity = Connectivity(self)
        return self._connectivity

    # Everything else is the C layout's, untouched.
    @property
    def cell_graph(self):
        """The cell graph: rows are the referenced (child) cell, columns
        the parent -- a native CSR, built on first use.

        Returns
        -------
        object
            A compressed sparse row (CSR) matrix held in C++, shape
            ``(cell_count, cell_count)``, int64 edge multiplicities.

        Notes
        -----
        int64 data on purpose: the CSR SUMS duplicates, and several
        variant pairs can map to one cell pair -- uint8 ones summing to a
        multiple of 256 would erase a real edge (caught by the row-scale
        verification on 45d6/basilisk).
        """
        return self._read.cell_graph()

    def __getattr__(self, name):
        """Forward anything not defined here to the core layout.

        Parameters
        ----------
        name : str
            The attribute being looked up.

        Returns
        -------
        object
            The core layout's attribute.

        Notes
        -----
        This wrapper exists to add the cell graph and the top decision;
        everything else is the core object's, and forwarding keeps the
        two from drifting apart as the core grows.
        """
        return getattr(self.core, name)

    def __repr__(self):
        """Path, top cell, and the two graph sizes.

        Returns
        -------
        str
            One line naming what was opened and how big it is.
        """
        return (f"<davinci.Layout {self.core.path!r} top={self.top_cell!r} "
                f"cells={int(self.core.cell_count):,} "
                f"edges={int(self.cell_graph.nnz):,}>")


def _global_box(box, gtrans, units_per_micron):
    """A dbu box carried by a global transformation as the reference carries its extent.

    Parameters
    ----------
    box : tuple
        ``(x0, y0, x1, y1)`` in dbu.
    gtrans : dict
        :meth:`Layout.global_transform`'s keywords (rotation in degrees,
        magnification, mirror, dx and dy in microns).
    units_per_micron : int
        The layout's database units per micron.

    Returns
    -------
    tuple
        The carried box in dbu: the corners in microns through the
        transformation (two for a quarter turn, four otherwise), rounded back
        half away from zero -- the reference's ``extent`` under its
        ``global_transform``.
    """
    import math

    mag = float(gtrans.get("magnification", 1.0))
    rot = math.radians(float(gtrans.get("rotation", 0.0)))
    m_mag = -mag if gtrans.get("mirror") else mag
    s, c = math.sin(rot), math.cos(rot)
    dx, dy = float(gtrans.get("dx", 0.0)), float(gtrans.get("dy", 0.0))
    unit = 1.0 / units_per_micron
    x0, y0, x1, y1 = (v * unit for v in box)   # loop-ok: four corners
    corners = [(x0, y0), (x1, y1)]
    if abs(s * c) > 1e-10:
        corners += [(x0, y1), (x1, y0)]

    def rounded(v):
        """Half away from zero, then truncate (the reference's coordinate rounding).

        Parameters
        ----------
        v : float
            A coordinate in dbu.

        Returns
        -------
        int
            The rounded coordinate.
        """
        return int(v + 0.5) if v > 0 else int(v - 0.5)

    out = None
    for x, y in corners:                         # loop-ok: four corners
        px = rounded((c * x * abs(m_mag) - s * y * m_mag + dx) * units_per_micron)
        py = rounded((s * x * abs(m_mag) + c * y * m_mag + dy) * units_per_micron)
        out = (px, py, px, py) if out is None else _union_box(out, (px, py, px, py))
    return out


def _union_box(a, b):
    """The box of two dbu boxes (four comparisons, no reduction).

    Parameters
    ----------
    a, b : tuple
        ``(x0, y0, x1, y1)`` in dbu.

    Returns
    -------
    tuple
        The box covering both.
    """
    return (a[0] if a[0] < b[0] else b[0], a[1] if a[1] < b[1] else b[1],
            a[2] if a[2] > b[2] else b[2], a[3] if a[3] > b[3] else b[3])
