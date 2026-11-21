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
                       over the edge list (``facade_graph_info``);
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
    them again costs the two views, not a pass over anything.

    The deduplication is sound for THIS question and no other. One pair
    per distinct relation cannot count instance references -- basilisk's
    8.38 M rows are ~600 entries -- but it can never turn a non-zero
    count into zero, so an empty list means no instance reference
    exists.

    Both halves are needed. Two cells that reference nothing are not
    flat, and one cell that places itself is not flat either. Counts are
    an index species: never coordinates, never widened (R1).
    """
    edges = core.variant_edges()
    return (int(core.cell_count) == 1
            and int(edges["ref_cell_trans_id"].size) == 0)


def _refuse_cycles(path, core, n, child, parent):
    """Refuse a hierarchy in which a cell is placed inside its own subtree.

    Parameters
    ----------
    path : str
        The layout path, for the message.
    core : davinci._core.Layout
        The opened layout (for cell names).
    n : int
        Cell count.
    child, parent : numpy.ndarray
        int64 cell of each deduplicated variant edge, both ends.

    Raises
    ------
    RuntimeError
        Naming a cell on or below a cycle.

    Notes
    -----
    A cycle has no finite flattening. Left to the flatten it was refused
    only when a read happened to flatten -- after the time and memory of
    the reads before it -- and a per-cell or hierarchical read did not
    refuse it at all. KLayout refuses such a file when reading it.

    Kahn's peel, level by level: cells nothing still places are removed
    with their edges until none is left; a cell that never becomes free
    is on a cycle or below one. Each level is a few numpy calls over its
    frontier's edges, so the cost is O(edges) plus a call per hierarchy
    level -- microseconds on the open's hundreds of deduplicated edges.
    """
    from davinci._kernel import facade_graph_info

    stuck = facade_graph_info(child, parent, n)[1]
    if stuck.size:
        raise RuntimeError(
            f"{path}: cyclic cell hierarchy -- cell "
            f"{core.cells.name(int(stuck[0]))!r} is placed inside its own "
            f"subtree ({stuck.size} cell(s) on or below a cycle); a "
            "cyclic layout has no flattening and is refused")


def _decide_top(path, core, n, child, top_cell):
    """Settle which cell is the top, before anything depends on it.

    Parameters
    ----------
    path : str
        The layout path, for error messages.
    core : davinci._core.Layout
        The opened layout.
    n : int
        Cell count.
    child : numpy.ndarray
        int64 referenced cell per variant edge.
    top_cell : str or None
        An explicit choice, or None to derive one.

    Returns
    -------
    list of int
        The chosen top's cell ids.
    str or None
        Its name.

    Raises
    ------
    ValueError
        If the named cell is not in this layout.
    RuntimeError
        If the layout has several tops and none was chosen. It REFUSES
        rather than picking one: the top decides every downstream
        answer, so a silent choice would produce a complete, plausible,
        wrong report.

    Notes
    -----
    A top is a cell NOTHING references, derived from the same variant
    edges as the graph -- so GDS and OASIS get the same rule rather
    than each format's own notion of a top.
    """
    from davinci._kernel import facade_tops, facade_name_rows

    tops = facade_tops(child, n)
    cells = core.cells
    if top_cell is not None:
        wanted = str(top_cell)
        # VECTORIZED. The name table is already a python list, and a
        # scan calling cells.name() once per cell is O(cells) of
        # interpreted work on a design that can carry hundreds of
        # thousands of them. numpy compares the whole table at once.
        # ALL matches, not the first: duplicate cell names are legal and
        # the caller is told how many it hit.
        names = cells.names
        top_ids = facade_name_rows(names, wanted).tolist()
        if not top_ids:
            raise ValueError(
                f"{path}: top_cell {wanted!r} is not a cell of this "
                "layout")
        return top_ids, wanted
    if tops.size > 1:
        # loop-ok: fixed
        shown = ", ".join(cells.name(int(t)) for t in tops[:8])
        more = ", ..." if tops.size > 8 else ""
        raise RuntimeError(
            f"{path}: {tops.size} top cells ({shown}{more}) -- a "
            "multi-top layout needs an explicit choice, because the "
            "top decides every downstream answer. Reopen with "
            'Layout(path, top_cell="NAME").')
    top_ids = tops.tolist()
    return top_ids, (cells.name(int(tops[0])) if top_ids else None)


def _top_depths(child, parent, n, top_ids):
    """Shallowest level of every cell below the chosen top, -1 if unreached.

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
        int64 BFS depth per cell; -1 for a cell the top does not reach.

    Notes
    -----
    ONE BREADTH-FIRST PASS OVER THE EDGE LIST, a frontier per level: the
    edges are the open's deduplicated variant edges -- hundreds, not the
    row tables -- so this is microseconds of numpy. It replaced two
    sparse shortest-path calls, whose import alone was
    0.2 s of every open in a fresh process (the gf180 SRAM macro's whole
    open was 0.18 s of it, against KLayout's 0.023 s).
    """
    from davinci._kernel import facade_graph_info

    return facade_graph_info(child, parent, n, top_ids)[2]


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


def _height_levels(child, parent, n):
    """Each cell's height above the leaves: the longest placement path down.

    Parameters
    ----------
    child, parent : numpy.ndarray
        int64 cell ids, one pair per placement row (repeats allowed).
    n : int
        Cell count.

    Returns
    -------
    numpy.ndarray or None
        int64 per cell: 0 for a cell placing nothing, else one more than
        its highest child -- so every child sits strictly below its
        parent. None if the graph has a cycle (no height settles).

    Notes
    -----
    Relaxed over the DISTINCT edges, at most ``n`` rounds; each round is
    one gather and one scatter-max, so the cost is O(edges * depth).
    """
    from davinci._kernel import facade_graph_info

    answer = facade_graph_info(child, parent, n)
    return None if answer[1].size else answer[5]


def _maps_boxes_exactly(spec):
    """Whether a global transform maps a box onto the mapped design's box.

    Parameters
    ----------
    spec : dict
        The keywords :meth:`Layout.global_transform` recorded.

    Returns
    -------
    bool
        True for a quarter turn at unit magnification (any mirror and
        displacement): a signed permutation of the axes plus a shift,
        computed in integers. Any other rotation or a magnification
        rounds each point on its own, so only the mapped points give the
        mapped box.
    """
    turns = float(spec.get("rotation", 0.0)) / 90.0
    return (float(spec.get("magnification", 1.0)) == 1.0
            and turns == int(turns))


class Layout:
    """A layout, opened and graphed. See the module docstring.

    Everything the C layout offers -- ``read_layer``, ``cells``,
    ``instance_columns``, ``variant_edges``, ... -- passes through
    untouched; this class only adds ``cell_graph``, ``hier_depth``, the
    per-variant ``variant_matrix``, the settled ``top_cell`` and the
    ``is_flat`` decision.
    """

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
        from davinci._core import Layout as _CoreLayout
        from davinci._port_p5_cmds import column

        self.core = _CoreLayout(path)
        self._gtrans = None

        # The graph's raw material: the DEDUPLICATED variant edge list the
        # open emitted as a by-product -- ~hundreds of entries, never the
        # row tables (basilisk: 8.38M rows, 595 edges).
        ct = self.core.cell_trans_columns()["cell"]
        edges = self.core.variant_edges()
        from davinci._kernel import facade_graph_columns

        child, parent = facade_graph_columns(
            ct, edges["ref_cell_trans_id"], edges["parent_cell_trans_id"])
        n = int(self.core.cell_count)
        _refuse_cycles(path, self.core, n, child, parent)

        # FLATNESS, DECIDED AT READ. The answer cannot change afterwards
        # and it costs the two comparisons above -- both operands are
        # already in hand here -- so everything that would otherwise ask
        # about hierarchy reads it instead of re-deriving it per call.
        self.is_flat = design_is_flat(self.core)

        # THE GRAPH'S EDGES, kept; the native CSR itself is built on first
        # access (`cell_graph`), because nothing the open needs reads it
        # (it was deferred when building it still meant importing a sparse
        # package -- 0.2 s of a fresh open).
        self._graph_edges = (column(child), column(parent), n)
        self._cell_graph = None

        top_ids, self.top_cell = _decide_top(path, self.core, n,
                                             child, top_cell)
        self.hier_depth = _hier_depth(child, parent, n, top_ids)
        # WHICH CELLS THE CHOSEN TOP ACTUALLY REACHES, kept separately
        # from `hier_depth` because that one cannot answer the question:
        # it clips unreachable cells to 0, the same value the top itself
        # has. None when every cell is reachable, which is the ordinary
        # single-top design and the case that must cost nothing.
        from davinci._kernel import facade_graph_info, facade_reduce

        reach = facade_graph_info(child, parent, n, top_ids)[4]
        self._reachable = None if (facade_reduce(reach) == n or not top_ids) else reach
        if self._reachable is not None:
            # AND THE DECODER SKIPS THE CELLS IT DOES NOT REACH: a polygon
            # read decodes the chosen top's subtree alone (_read_scoped)
            self.core.set_read_scope(self._reachable)
        self._top_ids = top_ids
        # TOLD TO THE CORE, because a Layer reaches its layout as the
        # core object and not as this wrapper -- so this is the only
        # place the flatten plan can read the choice back. Without it a
        # plan over a multi-top testbench refuses the very layers the
        # read has just scoped to one of its tops.
        self.core.chosen_top_cells = top_ids
        # The most recently created connectivity, held strongly so a
        # bare `layer.nets()` can resolve it; see `connectivity()`.
        self._connectivity = None

        # The variant matrix, next to the graph (drc/transform.py):
        # exact ortho codes for every variant, compact float64 entries
        # for the non-orthogonal rows only. The run width is enforced
        # at apply time from the coordinate columns themselves.
        from davinci._port_p8_cmds import variant_matrix as build_variant_matrix
        # This matrix outlives every read; the variant columns it is built
        # from are copies, not views of vectors that grow with each read.
        self.variant_matrix = build_variant_matrix(
            self.core.cell_trans_columns())

        # Free -> RETURN (user rule: freeing is not returning). The C
        # constructor's transients died inside it; malloc_trim hands the
        # freed arenas back to the OS so the open's peak does not linger
        # as resident memory. The gc.collect() that used to sit between
        # the two freed nothing -- no cycle holds engine memory -- and
        # cost 28 ms per open in a fresh process, far more in a long one.
        from davinci._core import trim_memory
        trim_memory()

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
        from davinci.placement import layout_tree

        counts = self.core.probe_counts()
        facts = layout_tree(self.core).multiplicity_columns()
        if facts["overflow"]:
            raise OverflowError("placement multiplicity exceeds the tree limit")
        return _kernel.facade_placed_points(
            counts["cell_offsets"], counts["points"], facts["multiplicity"])

    @property
    def extent(self):
        """The placed bounding box of the whole design, in microns.

        Returns
        -------
        davinci.results.Box
            The chosen top's placed extent, or an empty Box when the
            design bounds nothing.

        Notes
        -----
        WHAT A CHIP EXTENT IS: every shape the design places, whatever
        layer it sits on -- texts included, each as its point. That is
        the part a layer union cannot answer --
        a deck can only union the layers it NAMES, so a die boundary on
        an annotation layer nobody named is simply missed, and every
        density ratio computed against it comes out too large. Reported
        from the GF180 deck (2026-09-03), whose `_chip_extent()` had no
        way to ask this question.

        Upstream KLayout spells it `extent` and decks write
        `CHIP = extent.sized(0.0)`, which is the spelling kept here.

        SCOPED TO THE CHOSEN TOP, like the read, because it is built
        from `read_layer` -- on a multi-top file
        `Layout(path, top_cell=X).extent` bounds X's subtree.

        NO LAYER IS READ on a design whose placements are all quarter
        turns at unit magnification -- every design of both PDK corpora:
        each cell's own box over all its layers and texts comes from one
        walk of
        the file (:meth:`_extent_from_cell_boxes`) and is carried up the
        placements to the chosen top. Reading every layer to take its
        box and forget it again cost 2.8-3.4 s on 33-58 MB designs, and
        the deck then read the same layers a second time.

        Otherwise IT READS. `CellRecord::total_bbox` would have answered
        this for free, but it is written only by the OASIS index path and
        is dead for GDS, so the extent is unioned from the layers the
        file carries instead. Layers read only to bound the design are
        forgotten again; layers already read are reused.

        UNDER A GLOBAL TRANSFORM it is the box of every placed vertex and
        text point mapped by that transform, as every read after
        :meth:`global_transform` is mapped. A quarter turn at unit
        magnification maps the untransformed box's corners exactly (a
        signed permutation plus a shift); any other transform maps each
        placed point with the same rounding a transformed read uses, so
        that case projects the design once.
        """
        from davinci.results import Box

        width = 64 if self.core.coord_width == "int64" else 32
        per_point = (self._gtrans is not None
                     and not _maps_boxes_exactly(self._gtrans))
        coords = False if per_point else self._extent_from_cell_boxes()
        if coords is False:
            coords = self._extent_from_reads(per_point)
        if coords is not None and self._gtrans is not None \
                and not per_point:
            coords = self._mapped_box(coords)
        # LAYER 0/0 IS THE IDENTITY A CHIP EXTENT GETS, because it
        # belongs to no drawn layer -- it is the whole design's
        # rectangle. Nothing downstream reads it: `output` files a
        # violation under its RULE name, and the boolean commands take
        # geometry from whatever layer they are handed.
        return Box(coords, self.core.dbu, width,
                   source=(self.core, 0, 0))

    def _extent_from_reads(self, per_point):
        """The chosen top's placed box, unioned over every layer read.

        Parameters
        ----------
        per_point : bool
            Map every placed point by the global transform before taking
            the box (a transform off the quarter turn or magnified); when
            False the box is the untransformed one.

        Returns
        -------
        tuple or None
            ``(lo_x, lo_y, hi_x, hi_y)`` in dbu, or None when the chosen
            top places nothing.

        Notes
        -----
        UNIONED OVER THE LAYERS THE FILE ACTUALLY CARRIES, which is the
        whole point: a deck can only union the layers it NAMES, so a die
        boundary on an annotation layer nobody named is missed.

        LABELS COUNT AS THEIR POINTS, as they do in the reference's cell
        box: the GF180 IO corner cell's cell-name texts sit at its
        origin, 65 um outside the drawn frame, and a box of its polygons
        alone (84,004 um2 against 125,428) put the metal2 coverage above
        the M2.4 limit the reference reports it under.

        A layer already read is bounded from its stored record -- reading
        it twice RAISES, the engine refuses a second handle onto one set
        of arrays; one read only to bound it is forgotten again, so asking
        for the extent does not quietly leave the whole design resident.
        Both are the core's UNSCOPED rows, so :meth:`_placed_rows_box`
        keeps only those the chosen top reaches.
        """
        boxes = []
        for lay, dt in self.core.layers:  # loop-ok: layers
            known = self.core.store.id_of(lay, dt, "polygon")
            if known is None:
                got = self.core.read_layer(int(lay), int(dt))
                if got.size:
                    x, y, sizes, _offsets = got.row_vertices()
                    boxes.append(self._placed_rows_box(
                        x, y, sizes, got.polygon_array.cell_trans_id,
                        per_point))
                self.core._forget(lay, dt, "polygon")
            else:
                held = self.core.store.base(known)
                boxes.append(self._placed_rows_box(
                    held.x, held.y, held.sizes,
                    held.polygon_array.cell_trans_id, per_point))
        for lay, texttype in self.core.label_layers:  # loop-ok: layers
            known = self.core.store.id_of(lay, texttype, "text")
            if known is None:
                labels = self.core.read_labels(lay, texttype).text_array
                boxes.append(self._placed_label_box(labels, per_point))
                self.core._forget(lay, texttype, "text")
            else:
                boxes.append(self._placed_label_box(
                    self.core.store.base(known).text_array, per_point))
        from davinci._kernel import facade_union_boxes

        return facade_union_boxes(boxes)

    def _extent_from_cell_boxes(self):
        """Reduce cell boxes and labels without reading individual layers.

        Returns
        -------
        tuple or None or bool
            Native extent, empty, or False for transforms requiring point projection.
        """
        from davinci._port_p8_cmds import cell_extent

        return cell_extent(self)

    def _placed_rows_box(self, x, y, sizes, variant, per_point):
        """The placed box of stored rows under the chosen top.

        Parameters
        ----------
        x, y : array-like
            The rows' vertices, each in its own cell's frame -- the
            core's UNSCOPED columns: every cell's rows, placed under the
            chosen top or not.
        sizes : array-like
            Vertices per row.
        variant : array-like
            Each row's cell-transform variant (its cell's identity one).
        per_point : bool
            Map every placed vertex by the global transform before
            taking the box; otherwise the untransformed box.

        Returns
        -------
        tuple or None
            ``(lo_x, lo_y, hi_x, hi_y)`` in dbu, or None when no row is
            placed under the chosen top.

        Notes
        -----
        WHY NOT THE COLUMNS' OWN MINIMA: on a hierarchical design a
        stored row is in its cell's frame, not where the cell sits. A
        block drawn around its own origin and placed millimetres away
        pulled the box back to that origin -- on a 13 x 5 mm test chip
        the density window grid then started 6.9 mm left of the die, and
        every window over the empty strip failed.

        ROWS OF CELLS THE CHOSEN TOP DOES NOT REACH ARE DROPPED FIRST.
        Under a sub-top the core's columns still hold the other cells'
        rows, and the projection a placement off the quarter turn takes
        refuses a row whose cell its composition never reaches -- a
        sub-top extent on such a design RAISED instead of answering.
        When the top reaches every cell nothing is copied; otherwise the
        kept rows are gathered once, transient.

        THE TOP'S OWN DEEP BOX: an owner layer is built over the columns
        (views when nothing was dropped) and bounded by the stored-space
        reduction -- each variant's local box, swept up the placement
        tree to the chosen top's identity variant. Nothing is flattened:
        the cost is one int64 owner id per vertex for the local scatter
        plus four coordinates per cell variant, transient. A placement
        turned off the quarter turn makes the reduction take one
        projection instead, exactly as a read's ``bbox`` does; so does
        ``per_point``, which maps the projected vertices.
        """
        from davinci._kernel import facade_column, facade_gather_rings, facade_scoped_rows
        from davinci._port_p8_cmds import bounds
        from davinci.placement import layout_tree

        if self._reachable is not None and len(sizes):
            keep = facade_scoped_rows(self._reachable,
                                      self.core.cell_trans_columns()["cell"], variant)
            x, y, sizes, _ = facade_gather_rings(x, y, sizes, keep)
            variant = facade_column(variant, rows=keep)
        if not len(sizes):
            return None
        from davinci._kernel import facade_offsets

        offsets = facade_offsets(sizes)
        tree = layout_tree(self.core)
        if not per_point:
            return tree.scalar_reduce(x, y, offsets[:-1], sizes, variant, "bbox")
        _, x, y = tree.expand(x, y, offsets[:-1], sizes, variant, host=True)
        return bounds(*self._mapped_points(x, y))

    def _placed_label_box(self, labels, per_point):
        """The placed box of a label layer's texts under the chosen top.

        Parameters
        ----------
        labels : davinci.arrays.TextArray
            A label layer's texts, each at its point in its own cell's
            frame, with that cell's identity variant -- every cell's.
        per_point : bool
            As for :meth:`_placed_rows_box`.

        Returns
        -------
        tuple or None
            ``(lo_x, lo_y, hi_x, hi_y)`` in dbu, or None when no text is
            placed under the chosen top.

        Notes
        -----
        A TEXT IS A POINT, so its texts are bounded as one-vertex rows
        over the label columns themselves by :meth:`_placed_rows_box`. A
        row's box is its vertex's box, which is the point; the sweep
        never reads a ring's edges. Transient cost: a 4 B vertex count
        and an 8 B offset per text, plus four coordinates per cell
        variant.
        """
        from davinci._kernel import facade_sequence

        count = int(labels.x.size)
        if count == 0:
            return None
        return self._placed_rows_box(labels.x, labels.y,
                                     facade_sequence(count, "uint32", value=1),
                                     labels.cell_trans_id, per_point)

    def _mapped_points(self, x, y):
        """Points mapped by the global transform, as a read maps them.

        Parameters
        ----------
        x, y : numpy.ndarray
            Placed coordinates under the chosen top, dbu.

        Returns
        -------
        tuple of numpy.ndarray
            The mapped columns at the run's coordinate width.

        Notes
        -----
        The same arithmetic and rounding as ``Layer.transformed`` --
        the displacement in dbu rounded half away from zero, then the
        C++ transform (``_kernel.facade_transform``) -- so a point
        lands where a transformed read puts the vertex it is.
        """
        from davinci._kernel import facade_transform
        from davinci._port_p8_cmds import signed_distance

        spec = self._gtrans or {}
        return facade_transform(
            x, y, float(spec.get("rotation", 0.0)),
            float(spec.get("magnification", 1.0)), bool(spec.get("mirror", False)),
            signed_distance(spec.get("dx", 0.0), self.core.dbu),
            signed_distance(spec.get("dy", 0.0), self.core.dbu))

    def _mapped_box(self, coords):
        """An untransformed box mapped by a quarter-turn global transform.

        Parameters
        ----------
        coords : tuple of int
            ``(lo_x, lo_y, hi_x, hi_y)`` in dbu under the chosen top.

        Returns
        -------
        tuple of int
            The box of the mapped points.

        Notes
        -----
        EXACT ONLY for what :func:`_maps_boxes_exactly` accepts: a
        quarter turn at unit magnification is a signed permutation of
        the axes plus a shift, so the extreme points map to the extreme
        points and the box of the four mapped corners is the box of the
        mapped design.
        """
        from davinci._kernel import facade_box_ring
        from davinci._port_p8_cmds import bounds

        x, y, _ = facade_box_ring(coords, self.core.coord_width)
        return bounds(*self._mapped_points(x, y))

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
            set one.
        """
        from davinci import cpproute

        got = self._read_scoped(layer, datatype)
        # THE C++ ROUTE ADOPTS THE READ: the same rows, plus the slot
        # its merged flat-engine handle is cached in, built by the
        # first routed command -- see davinci.cpproute. Its copies of
        # the read's views die with the read: forgetting the layer
        # invalidates the adopted layer as well.
        got = cpproute.CppLayer.adopt(got)
        self.core._invalidate_with(int(layer), int(datatype), "polygon",
                                   got)
        if self._gtrans is None or got.size == 0:
            return got
        # THE RAW READ STAYS REGISTERED behind the copy, exactly as an
        # untransformed read stays registered: one read per layer per
        # layout is the engine's contract either way, and the public
        # ``forget`` releases no owner (ruling 2026-08-26), so there is
        # nothing this wrapper could soundly drop here.
        from davinci._port_p8_cmds import transform_read

        return transform_read(got, self._gtrans)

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
        if self._gtrans is not None:
            raise NotImplementedError(
                "read_labels under a global_transform is not "
                "implemented: transformed has no text receiver yet, "
                "and labels that ignored the transform beside polygons "
                "that honoured it would misregister every text")
        return self.core.read_labels(int(layer), int(texttype))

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
        from davinci.layer import Layer, _gather_polygons

        got = self.core.read_layer(int(layer), int(datatype))
        if self._reachable is None or got.size == 0:
            return got
        from davinci._kernel import facade_scoped_rows

        variant_cell = self.core.cell_trans_columns()["cell"]
        poly_variant = got.polygon_array.cell_trans_id
        keep = facade_scoped_rows(self._reachable, variant_cell, poly_variant)
        if keep.size == poly_variant.size:
            return got
        # MATERIALIZED, NOT REFERENCED. `select` would answer the count
        # correctly and still be the wrong thing to hand back: a read
        # returns a `polygon` layer, and twelve methods -- multiplicity,
        # the flatten plan, the bbox walks -- take an owning one and
        # refuse a `polygon_ref`. A read that returned a reference would
        # trade a wrong number for a wrong type.
        ref = got.select(keep)
        x, y, sizes, _offsets = ref.row_vertices()
        out = Layer.from_vertices(
            int(layer), int(datatype), x, y, sizes,
            polygon_array=_gather_polygons(got.polygon_array, keep),
            layout=got.layout)
        # REGISTERED, so it has an identity of its own. Unregistered it
        # would have no `lay_id`, and anything deriving from it -- an
        # edge layer above all -- would fall back to resolving its owner
        # by layer and datatype, which finds the UNSCOPED original.
        #
        # DEEP ROWS, because that is what these are: stored-frame rows
        # with an honest variant column, registered non-original. A
        # bare non-original record reads as "already the flat
        # projection" (`flatness._generated`), and this one is NOT --
        # every router then took stored rows for flat ones, so a
        # multi-top read with shared subtrees answered count()=stored,
        # ratio 1.0, and ran flat kernels on unprojected rows (found
        # by the twintop regression, 2026-09-08).
        out._deep_rows = True
        out._register(got.layout.store, is_original=False)
        return out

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
        if self._cell_graph is None:
            from davinci import _kernel

            child, parent, n = self._graph_edges
            self._cell_graph = _kernel.PortP5CellGraph(child, parent, n)
        return self._cell_graph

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
