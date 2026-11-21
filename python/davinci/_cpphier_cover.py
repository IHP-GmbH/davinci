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
"""Booleans of an ABUTTING deep read at stored size: the cover route.

WHAT IT IS FOR. A standard-cell layer -- activ, implant, metal1 -- is a few
hundred stored rows placed tens of millions of times, and the rows of
neighbouring cells abut: on a 6 x 5.5 mm IHP block 20.2 M of activ's 22.8 M
images share an edge with a neighbour's. The merge audit
(``src/kernel/hier/merge_audit.hpp``) therefore cannot prove each row a
whole merged polygon, :mod:`davinci._cpphier` declines the read, and every
boolean on it merged all 22.8 M images flat first (two minutes per boolean
on that block).

A BOOLEAN NEEDS NO MERGE. The stored rows' images COVER the layer's point
set, overlapping and abutting as they may, and ``a - b`` is the union over
the images of ``image - b`` (``a & b`` likewise). An image whose interior
shares no area with ``b`` -- apart from it, or only touching it -- is its own
piece of ``a - b`` and adds nothing to ``a & b``; one inside ``b`` the
reverse. So a row whose images ALL lie on one side answers for every one of
them as it is stored, whatever its neighbours are.

A CUT SHARED BY EVERY IMAGE IS TAKEN IN THE CELL. A row cut by ``b`` is
usually cut by ``b``'s rows that its own cell draws (an implant over half a
tap), which lie on every image of the row. With ``o`` those rows of the
cell and ``q = row - o`` (in the cell's frame): when no image of ``q``
shares area with ``b``, then in every image ``row - b = q`` and
``row & b = row & o`` -- computed once, in the cell, and kept as rows of
it. Only the rows of cells where that fails are projected, merged and
taken flat, into the cover's flat PART.

THE COVER (:class:`HierCoverLayer`) is a small row table -- rows in their
cells' frames, each with the cell and the placement variant it is
projected through -- and that part, which may touch the rows' images.
Every command other than ``-`` / ``&`` reads its MERGED region (the rows'
images and the part merged together), built on first read. The
connectivity never builds it: a deep stack's C++ extraction places the
cover's stored rows itself (:meth:`HierCoverLayer.net_stored_rows`) and
answers the cover per placed copy; an all-flat stack reads the images
unmerged (:meth:`HierCoverLayer.net_rows`).

Memory: the table (the kept rows' vertices, 2 x the coordinate width each,
and 24 B a row); while relating, the partner's edge grid (16 B an edge)
and the index of the placements, released after; the flat rows' images.
Nothing per kept image.
"""
from __future__ import annotations

import numpy as np

from davinci import _cpphier as hier, _flatlog
from davinci.cpproute import CppLayer

__all__ = ["HierCoverLayer", "cover_boolean", "cover_takes", "near_flat_leg", "placed_partner_answer", "placed_partner_bits",
           "placed_partner_relate", "set_cover_enabled"]

#: The cover route's switch (False: an abutting read's booleans take the
#: flat route -- the A/B switch).
_COVER = [True]
#: Cuts taken in the row's cell (False: every cut row goes flat).
_IN_CELL = [True]
#: A partner made of deep reads related as its placed images, never merged
#: (False: its merged flat region, as before).
_STORED_PARTNER = [True]

#: An ISOLATED read's view relates its rows to the partner's placed images,
#: as a cover does, when its images are few beside a partner of deep reads
#: not merged yet (:func:`placed_partner_bits`; False: to the partner's
#: merged region -- the A/B switch) --
_SMALL_RECEIVER = [True]
#: -- the partner's placed images at least this many times the receiver's.
#: Below it the two are alike in size and the partner's merge is the
#: boolean's work either way (a merged partner never reads cut where its
#: own images meet, so fewer rows go flat). On greyhound_09 the pin layers are
#: drawn in the standard cells: Metal1.pin places 3.08 M images against
#: Metal1's 13.6 M (4.4 x), Metal2.pin 3.39 M against Metal2's 7.0 M (2.1 x).
SMALL_RECEIVER_SHARE = 2
#: Any audited read's view relates its rows to a partner not merged yet --
#: deep reads, or a cover answer -- through the partner's placed images
#: (:func:`placed_partner_relate`; False: to its merged region -- the A/B
#: switch) --
_PLACED_PARTIAL = [True]
#: -- when the partner places at least this many images. Below it the merge
#: is cheap and the merged region relates more rows: where the partner's own
#: images abut or overlap, the placed images read "cut" and the rows they
#: cross go flat, which the merged region does not. On caravel_180014fb's
#: core (GF180), ``comp & nplus`` against nplus's 200,683 placed images left
#: a flat part of 98,809 polygons, against 12,838 against nplus's merged
#: region, and every later selection of the answer reads that flat part
#: (PP.6 / NP.6).
#: The partners the placed route is for are far past the floor: greyhound_09's
#: Metal1 places 13.6 M images, a 6 x 5.5 mm IHP block's psd 6.8 M. A partner
#: of reads only is counted (O(stored rows)); any other partner keeps the
#: placed route.
PLACED_PARTNER_MIN_IMAGES = 1 << 20

#: The answer bits of ``relate_images``.
_INSIDE, _OUTSIDE = 1, 2


def set_cover_enabled(flag, in_cell=None, stored_partner=None, small_receiver=None, placed_partial=None):
    """Switch the cover route on or off (A/B runs and tests).

    Parameters
    ----------
    flag : bool
        True to answer booleans of abutting reads at stored size.
    in_cell : bool, optional
        Also switch the in-cell cut on or off (unchanged when omitted).
    stored_partner : bool, optional
        Also switch the stored partner on or off (unchanged when omitted).
    small_receiver : bool, optional
        Also switch the placed partner of a small isolated read on or off
        (:func:`placed_partner_bits`; unchanged when omitted).
    placed_partial : bool, optional
        Also switch the placed partner of any view on or off
        (:func:`placed_partner_relate`; unchanged when omitted).

    Returns
    -------
    bool
        The previous setting of the route.
    """
    was = _COVER[0]
    _COVER[0] = bool(flag)
    if in_cell is not None:
        _IN_CELL[0] = bool(in_cell)
    if stored_partner is not None:
        _STORED_PARTNER[0] = bool(stored_partner)
    if small_receiver is not None:
        _SMALL_RECEIVER[0] = bool(small_receiver)
    if placed_partial is not None:
        _PLACED_PARTIAL[0] = bool(placed_partial)
    return was


class _PlacedRings:
    """A partner as the placed images of its deep reads, never merged.

    Notes
    -----
    ``x``, ``y``, ``sizes``: one clockwise ring per placed image of every
    stored row of the reads (int64 sizes, vertices at the run's width) --
    the partner is their UNION; they may abut, overlap and nest. The relate
    reads them in its union form (``relate_images(unmerged=True)``), and a
    flat leg merges only the rings whose boxes meet its own polygons
    (:meth:`near`). Memory: the rings (2 x the width a vertex, 8 B a ring),
    while relating the edge grid (16 B an edge, read from the rings at
    their own width: no widened copy).
    """

    __slots__ = ("x", "y", "sizes", "_source")

    def __init__(self, sizes, x, y, source=None):
        """Hold a ring stream.

        Parameters
        ----------
        sizes, x, y : numpy.ndarray
            As :func:`_table_rings` answers them.
        """
        self.sizes, self.x, self.y = np.asarray(sizes, dtype=np.int64), np.asarray(x), np.asarray(y)
        self._source = source

    def near(self, like, mine):
        """The partner's merge where it can meet ``mine``: the rings whose boxes meet its polygons'.

        Parameters
        ----------
        like : Layer
            The layer whose key the region takes.
        mine : davinci._kernel.Region
            The flat leg's merged region.

        Returns
        -------
        davinci._kernel.Region
            The merge of the rings a box of ``mine`` meets. Exact for ``-``
            and ``&`` against ``mine``: a ring no such box meets shares no
            point with it.

        Notes
        -----
        The split's ``"near"`` form: the far rings are neither copied nor
        merged. (The plain split also answered them as polygons, one per
        ring -- on greyhound_09 every one of the 6.4 M placed gate images,
        to answer 19 flat rows, then dropped.) Work: one box per ring, the
        reached rings' merge; memory: 33 B a ring while it runs.
        """
        from davinci import _kernel
        from davinci.cpproute import _key

        source = like if self._source is None else self._source
        ticket = _flatlog.start(source, "rows reached by partner")
        region = _kernel.Region.split_spans_by_reach(_key(like), self.x, self.y, self.sizes, mine,
                                                     int(self.sizes.shape[0]), clockwise=True, op="near")
        if region is not None:
            _flatlog.finish(ticket, region)
        return region


# ------------------------------------------------------------ row tables


def _table(x, y, sizes, cell, owner):
    """A row table: rings in their cells' frames, contiguous.

    Parameters
    ----------
    x, y : numpy.ndarray
        Vertices, one width (the read's).
    sizes, cell, owner : numpy.ndarray
        int64 per row: vertex count, cell, placement variant.

    Returns
    -------
    dict
        The columns, ``starts`` added (int64 per row).
    """
    from davinci import _kernel

    sizes = np.asarray(sizes, dtype=np.int64)
    return {"x": np.ascontiguousarray(x), "y": np.ascontiguousarray(y), "sizes": sizes,
            "cell": np.asarray(cell, dtype=np.int64), "owner": np.asarray(owner, dtype=np.int64),
            "starts": _kernel.p7_starts(sizes)}


def _take(table, rows):
    """The rows ``rows`` of a table, as a table of their own.

    Parameters
    ----------
    table : dict
        A row table.
    rows : numpy.ndarray
        int64 row positions.

    Returns
    -------
    dict
        The sub-table (vertices gathered, O(their vertices)).
    """
    from davinci import _kernel

    return _kernel.p7_gather(table, rows)


def _joined_tables(first, second):
    """Two row tables, one after the other, at the first one's width.

    Parameters
    ----------
    first, second : dict
        Row tables.

    Returns
    -------
    dict
        The rows of both.
    """
    from davinci import _kernel

    wide = first["x"].dtype != np.int32
    return _table(_kernel.p7_concat((first["x"], second["x"]), wide=wide),
                  _kernel.p7_concat((first["y"], second["y"]), wide=wide),
                  _kernel.p7_concat((first["sizes"], second["sizes"])),
                  _kernel.p7_concat((first["cell"], second["cell"])),
                  _kernel.p7_concat((first["owner"], second["owner"])))


def _joined_streams(streams):
    """Concatenate ring-stream columns at their common coordinate width.

    Parameters
    ----------
    streams : sequence of tuple
        ``(sizes, x, y)`` per operand.

    Returns
    -------
    tuple
        Native ``(sizes, x, y)`` columns.
    """
    from davinci import _kernel

    width = np.result_type(*[s[1].dtype for s in streams])  # loop-ok: operand metadata
    return (_kernel.p7_concat([s[0] for s in streams]),  # loop-ok: operand columns
            _kernel.p7_concat([s[1] for s in streams], wide=width != np.int32),  # loop-ok: operands
            _kernel.p7_concat([s[2] for s in streams], wide=width != np.int32))  # loop-ok: operands


def _read_table(read):
    """Every stored row of a deep read, as a row table, or None.

    Parameters
    ----------
    read : Layer
        A product polygon read.

    Returns
    -------
    dict or None
        Its rows (the read's own columns, not copied); None when a row sits
        in a variant frame or the placements are not taken.
    """
    from davinci import _cpphier_tables
    from davinci.cpproute import _host

    core = read._layout
    codes = _cpphier_tables.variant_codes(core)
    tops = getattr(core, "chosen_top_cells", None)
    if not tops:
        return None
    rows = _cpphier_tables.driver_rows(read, "deep", codes, int(list(tops)[0]))
    if rows is None:
        return None
    owner = _host(object.__getattribute__(read, "_polygon_array").cell_trans_id)
    return _table(rows["x"], rows["y"], rows["sizes"], rows["cell"], np.asarray(owner))


def _table_rings(core, table):
    """Every image of a table's rows, placed flat, unmerged.

    Parameters
    ----------
    core : davinci._core.Layout
        The layout.
    table : dict
        A row table.
    log : bool, optional
        False when the whole cover build logs its final merged result.

    Returns
    -------
    tuple of numpy.ndarray
        ``(sizes, x, y)``: one ring per image, wound as the rows are.
    """
    from davinci.settings import settings
    from davinci.placement import _memory_box_bytes, layout_tree

    return layout_tree(core).project(table["x"], table["y"], table["starts"], table["sizes"],
                                     table["owner"], threads=int(settings.threads) if settings.threads is not None else 0,
                                     budget=_memory_box_bytes())


def _table_region(like, core, table, log=True):
    """A table's images, placed flat and merged.

    Parameters
    ----------
    like : Layer
        The layer whose key the region takes.
    core : davinci._core.Layout
        The layout.
    table : dict
        A row table.
    log : bool, optional
        False when the whole cover build logs its final merged result.

    Returns
    -------
    davinci._kernel.Region
        The merged region.
    """
    from davinci import _kernel
    from davinci.cpproute import _key, _sync_threads

    _sync_threads()
    if table["sizes"].size == 0:
        return _kernel.Region.empty(_key(like))
    ticket = _flatlog.start(like, "abutting / crossing rows", stored_rows=int(table["sizes"].size),
                            cells=int(core.cell_count)) if log else None
    sizes, x, y = _table_rings(core, table)
    region = _kernel.Region.from_spans(_key(like), x, y, sizes, clockwise=True)
    _flatlog.finish(ticket, region)
    return region


class _Relation:
    """What one boolean relates its rows through, built once: the placements' index and the partner's grids.

    Notes
    -----
    ``index``: a :class:`davinci._kernel.HierMergeAudit` over the
    receiver's rows -- the read's own audit when the receiver is a read
    (built already, so nothing more is held), else one built for this
    boolean (about 110 B a placement). ``grids``: one
    :class:`davinci._kernel.ImageRegion` per partner region (16 B an edge
    and about 12 B a bin). Both serve the rows' relate and then the in-cell
    pieces' (as query boxes on the same index), and go before the flat leg.
    """

    __slots__ = ("index", "grids")

    def __init__(self, index, grids):
        """Hold an index and its grids.

        Parameters
        ----------
        index : davinci._kernel.HierMergeAudit
            Over the receiver's rows.
        grids : list of davinci._kernel.ImageRegion
            One per partner region.
        """
        self.index, self.grids = index, grids


def _threads():
    """The run's thread count for the relate (0 = OpenMP's default).

    Returns
    -------
    int
        ``settings.threads``, or 0 when unset.
    """
    from davinci.settings import settings

    return int(settings.threads) if settings.threads is not None else 0


def _rows_index(core, table):
    """A placements' index over a table's rows, or None when the placements cannot be taken.

    Parameters
    ----------
    core : davinci._core.Layout
        The layout.
    table : dict
        A row table.
    log : bool, optional
        False when the whole cover build logs its final merged result.

    Returns
    -------
    davinci._kernel.HierMergeAudit or None
        Built for the caller (about 110 B a placement, whatever the rows).

    Raises
    ------
    ValueError, RuntimeError, TypeError
        What the index refuses.
    """
    from davinci import _kernel, _cpphier_tables

    placements = _cpphier_tables.placement_columns(core, _cpphier_tables.variant_codes(core))
    if placements is None or len(placements["tops"]) != 1:
        raise ValueError("placements not taken")
    rows = {key: table[key] for key in ("x", "y", "sizes", "cell")}  # loop-ok: four columns
    return _kernel.HierMergeAudit(placements, rows, threads=_threads(),
                                  placements=_cpphier_tables.placement_table(core, placements))


def _relation(core, table, regions, audit=None):
    """The index and grids a boolean relates ``table``'s rows through, or None (counted).

    Parameters
    ----------
    core : davinci._core.Layout
        The layout.
    table : dict
        A row table (not empty).
    regions : sequence
        The partner as the union of these (none empty): merged regions
        (``davinci._kernel.Region``, a join's leaves each merged on its
        own -- never merged together), or one :class:`_PlacedRings`.
    audit : davinci._kernel.HierMergeAudit, optional
        The receiver read's own audit, whose rows ARE the table's (the same
        read, in the same order): it is the index then, and none is built.

    Returns
    -------
    _Relation or None
        None when the placements or a region cannot be taken.
    """
    from davinci import _kernel

    threads = _threads()
    try:
        index = audit if audit is not None else _rows_index(core, table)
        # hulls and holes as rings of their own: no keyhole cut bends an
        # edge an image is related to; placed rings in the union form
        grids = [_kernel.ImageRegion(*_relation_rings(region), threads=threads, wound=True,
                                     unmerged=isinstance(region, _PlacedRings))
                 for region in regions]  # loop-ok: join leaves
    except (ValueError, RuntimeError, TypeError):
        hier._refuse(None, 'cover boolean: not related')
        return None
    return _Relation(index, grids)


def _related(relation, query_rows=None, query_boxes=None):
    """How each row's (or query box's) images lie against the union of the partner's regions.

    Parameters
    ----------
    relation : _Relation
        The index and grids.
    query_rows, query_boxes : numpy.ndarray, optional
        Boxes asked instead of whole rows (pieces of the rows, inside their
        rows' boxes): the row of each and its box, int64 ``(n, 4)``.

    Returns
    -------
    numpy.ndarray or None
        uint8 per row (per query): 1 when every image lies inside one of
        the regions, 2 when every image lies outside them all (touching at
        most), 4 when neither holds; 0 for a row no top places. None when
        the walk refuses (counted).

    Notes
    -----
    Per region the walk answers the OR over a row's images; a row inside
    one region in every image is inside the union, and one outside each
    region in every image is outside it. Anything else -- an image
    straddling two abutting regions included -- is left to the caller as
    cut (exact: it is then computed, not decided).

    A partner's PLACED images (the union form) are related with no local
    keys: this route's receivers (an active layer, a pin layer) hold a few
    rows a cell, and there the key -- its window's edges
    plus a winding count over the rings at one point -- cost more than the
    image tests it saved: keyed, greyhound_09's ``nactiv`` / ``pactiv``
    derivations took 1.4-1.7x the CPU of the same derivations unkeyed (8
    threads, three interleaved rounds). Against a merged region the key
    stays (one inside test, no ring scan).
    """
    threads = _threads()
    try:
        each = [relation.index.relate_to(grid, threads=threads, query_rows=query_rows,
                                         query_boxes=query_boxes, contexts=not grid.unmerged)
                for grid in relation.grids]  # loop-ok: join leaves
    except (ValueError, RuntimeError, TypeError):
        hier._refuse(None, 'cover boolean: not related')
        return None
    from davinci import _kernel

    return _kernel.p7_relation_union(each)


def _rows_related(core, table, regions, audit):
    """A boolean's relation and its rows' answer bits.

    Parameters
    ----------
    core : davinci._core.Layout
        The layout.
    table : dict
        The receiver's row table.
    regions : sequence
        The partner's regions (:func:`_relation`); one empty region for an
        empty partner.
    audit : davinci._kernel.HierMergeAudit or None
        The receiver read's own audit.

    Returns
    -------
    tuple
        ``(relation, bits)``: the :class:`_Relation` (None when nothing is
        related: an empty partner or table) and uint8 per row as
        :func:`_related` (every row outside an empty partner); ``bits`` None
        when the relate is refused (counted).
    """
    from davinci import _kernel

    if len(regions) == 1 and not isinstance(regions[0], _PlacedRings) and regions[0].is_empty():
        return None, _kernel.p7_byte_column(table["sizes"].shape[0], _OUTSIDE)
    if table["sizes"].size == 0:
        return None, _kernel.p7_byte_column(0, 0)
    relation = _relation(core, table, regions, audit)
    return relation, (None if relation is None else _related(relation))


def _table_boxes(table):
    """Each row's box in its cell's frame.

    Parameters
    ----------
    table : dict
        A row table (every row with at least one vertex).

    Returns
    -------
    numpy.ndarray
        int64 ``(rows, 4)``: x0, y0, x1, y1, closed.
    """
    from davinci import _kernel

    return _kernel.p7_ring_boxes(table["x"], table["y"], table["sizes"])


def _related_pieces(core, relation, pieces, of_row):
    """How the images of pieces of the receiver's rows lie against the partner.

    Parameters
    ----------
    core : davinci._core.Layout
        The layout.
    relation : _Relation
        The receiver's rows' index and the partner's grids.
    pieces : dict
        A row table: pieces in their rows' cells, each its row's images.
    of_row : numpy.ndarray
        int64 per piece: the receiver row (of the index) it is a piece of.

    Returns
    -------
    numpy.ndarray or None
        As :func:`_related`, per piece.

    Notes
    -----
    A piece lies inside its row (``row - partner``), so it is asked as a
    query box on the receiver's own index: no second index of the
    placements. Should a piece's box poke out of its row's (a vertex
    rounded onto a sloped edge), the pieces get an index of their own
    instead, with the same grids.
    """
    from davinci import _kernel

    boxes = _table_boxes(pieces)
    if _kernel.p7_boxes_contained(boxes, relation.index.row_boxes(), of_row):
        return _related(relation, of_row, boxes)
    try:
        index = _rows_index(core, pieces)
    except (ValueError, RuntimeError, TypeError):
        hier._refuse(None, 'cover boolean: not related')
        return None
    return _related(_Relation(index, relation.grids))


def _relation_rings(region):
    """The ring stream a partner is related through.

    Parameters
    ----------
    region : davinci._kernel.Region or _PlacedRings
        One part of the partner.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y, sizes)``: a merged region's hulls and holes as rings of
        their own, or the placed images.
    """
    if isinstance(region, _PlacedRings):
        return region.x, region.y, region.sizes
    return region.hull_and_hole_rings()


def _whole_read(leaf):
    """The deep read a partner leaf IS (all of it), or None.

    Parameters
    ----------
    leaf : Layer
        A partner leaf.

    Returns
    -------
    Layer or None
        The product read under a plain route layer, or the read itself,
        while it is a valid deep polygon read; None for anything else (a
        hierarchical answer keeps only some rows, a derived layer none).
    """
    if isinstance(leaf, hier.HierCppLayer):
        return None
    source = object.__getattribute__(leaf, "_source") if type(leaf) is CppLayer else leaf
    if source is None or not hier._still_valid(source) or not hier._deep_polygon_read(source):
        return None
    return source


def _placed_image_count(other):
    """How many images a partner of deep reads places, or None.

    Parameters
    ----------
    other : Layer
        The partner: a read, or a join of reads.

    Returns
    -------
    int or None
        Every leaf's flat row count, summed (each stored row's cell
        occurrences: O(stored rows), nothing is placed); None when a leaf is
        not a whole deep read or cannot be counted.
    """
    from davinci._cppcmds import _flat_row_count

    total = 0
    for leaf in _leaves(other):  # loop-ok: join leaves
        read = _whole_read(leaf)
        count = None if read is None else _flat_row_count(read)
        if count is None:
            return None
        total += count
    return total


def _stored_partner(layer, other):
    """The partner as its reads' placed images, when every leaf is a deep read; else None.

    Parameters
    ----------
    layer : Layer
        The receiver (its layout).
    other : Layer
        The partner: a read, or a join of reads.

    Returns
    -------
    list or None
        ``[_PlacedRings]`` (``[]`` when it holds no image); None when the
        switch is off, a leaf is no deep read of the receiver's layout, or
        every leaf already holds its merged region (then reading that costs
        nothing more).

    Notes
    -----
    WHY. A standard-cell implant is an abutting read too: merging all of
    psd (6.8 M images on a 6 x 5.5 mm IHP block) only to relate activ to it
    took most of a boolean's time, and the merge was never read again by
    the boolean. Placing its rows costs one ring per image and no merge.
    """
    if not _STORED_PARTNER[0]:
        return None
    reads = [_whole_read(leaf) for leaf in _leaves(other)]  # loop-ok: join leaves
    if not reads or any(read is None or read._layout is not layer._layout for read in reads):  # loop-ok: leaves
        return None
    from davinci.cpproute import _set_slot

    if all(_set_slot(leaf, "_handle") is not None for leaf in _leaves(other)):  # loop-ok: leaves
        return None
    streams = []
    for read in reads:  # loop-ok: join leaves
        table = _read_table(read)
        if table is None:
            return None
        if table["sizes"].size:
            streams.append(_table_rings(read._layout, table))
    if not streams:
        return []
    if len(streams) == 1:
        rings = _PlacedRings(*streams[0], source=other)
    else:
        sizes, x, y = _joined_streams(streams)
        rings = _PlacedRings(sizes, x, y, source=other)
    hier._ANSWERED["cover partner placed"] += 1
    return [rings]


# ------------------------------------------------------------ the in-cell cut


def _leaves(other):
    """The layers a partner is the union of: a join's leaves, or itself.

    Parameters
    ----------
    other : Layer
        The partner.

    Returns
    -------
    list of Layer
        The route join's leaves (:func:`davinci._cpphier._join_pieces`),
        the operands of a hierarchical join answer, each expanded the same
        way; ``[other]`` for anything else.
    """
    out = []
    for leaf in hier._join_pieces(other):  # loop-ok: join leaves
        joined = leaf._hjoin if isinstance(leaf, hier.HierCppLayer) else None
        if joined is None or leaf._hbase is None:
            out.append(leaf)
            continue
        for operand in joined:  # loop-ok: join operands
            out.extend(_leaves(operand))
    return out


def _leaf_rows(leaf):
    """Stored rows of a deep read that lie in a leaf in every image of their cells, or None.

    Parameters
    ----------
    leaf : Layer
        A partner leaf.

    Returns
    -------
    tuple or None
        ``(core, table)``: a deep read's every row (a route layer over the
        read, or the read), or the rows a hierarchical layer keeps (each a
        merged polygon of the layer in every image); None for anything
        else (a derived flat layer owns no cell's rows).
    """
    if isinstance(leaf, hier.HierCppLayer):
        if leaf._hbase is None or leaf._hjoin is not None:
            return None
        source, rows = leaf._hbase, leaf._hier_rows()
    elif type(leaf) is CppLayer:
        source, rows = object.__getattribute__(leaf, "_source"), None
    else:
        source, rows = leaf, None
    if source is None or not hier._still_valid(source) or not hier._deep_polygon_read(source):
        return None
    table = _read_table(source)
    if table is None:
        return None
    return source._layout, (table if rows is None else _take(table, rows))


def _partner_rows(other, core):
    """The stored rows of the deep reads ``other`` is made of (itself, or a join's leaves).

    Parameters
    ----------
    other : Layer
        The partner.
    core : davinci._core.Layout
        The receiver's layout.

    Returns
    -------
    dict or None
        One row table of those reads' rows (each a subset of ``other`` in
        every image of its cell); None when no leaf is such a read.
    """
    found = [_leaf_rows(leaf) for leaf in _leaves(other)]  # loop-ok: join leaves
    tables = [table for leaf_core, table in filter(None, found) if leaf_core is core]  # loop-ok: leaves
    if not tables:
        return None
    out = tables[0]
    for more in tables[1:]:  # loop-ok: join leaves
        out = _joined_tables(out, more)
    return out


def _cell_rings(like, table, rows):
    """Some rows of one cell, merged in the cell's frame, as a region.

    Parameters
    ----------
    like : Layer
        The layer whose key the region takes.
    table : dict
        A row table.
    rows : numpy.ndarray
        int64 rows, all of one cell.

    Returns
    -------
    davinci._kernel.Region
        Their merge.
    """
    from davinci import _kernel
    from davinci.cpproute import _key

    part = _take(table, rows)
    return _kernel.Region.from_rings(_key(like), part["x"].astype(np.int64),
                                     part["y"].astype(np.int64), part["sizes"])


def _piece_rows(region, cell, owner, width):
    """A cell-frame region's polygons as row-table columns, or None if one has a hole.

    Parameters
    ----------
    region : davinci._kernel.Region
        Pieces in the cell's frame.
    cell, owner : int
        The cell and the identity variant they are projected through.
    width : numpy.dtype
        The coordinate width of the table they join.

    Returns
    -------
    dict or None
        A row table of the pieces (hulls clockwise); None when a piece has
        a hole (a hole ring as a row of its own could be kept apart from
        its hull).
    """
    x, y, sizes = region.hull_and_hole_rings()
    if sizes.shape[0] != int(region.count()):
        return None
    from davinci import _kernel

    n = sizes.shape[0]
    return _table(x.astype(width), y.astype(width), sizes, _kernel.p7_constant(n, cell),
                  _kernel.p7_constant(n, owner))


def _cut_in_cells(like, table, cut, partner, op):
    """The cut rows' answer in each cell from the partner rows that cell owns.

    Parameters
    ----------
    like : Layer
        The receiver (its key).
    table : dict
        The receiver's row table.
    cut : numpy.ndarray
        int64 rows cut by the partner.
    partner : dict
        The partner's own rows (:func:`_partner_rows`).
    op : {"and", "not"}
        The boolean.

    Returns
    -------
    davinci._kernel.P7CellCuts
        Native attempted rows, their difference pieces and cell answers.
        The query table is verified through the original placement index;
        resolution gathers only answers whose difference images lie apart.

    Notes
    -----
    ROW BY ROW, so a row inside its cell's own implant (``q`` empty) is
    answered even when another cut row of the cell is not -- on a partner
    related as its placed images, where overlapping images leave edges
    inside the union, such rows read "cut". O(cut rows) small booleans in
    the cells' frames.
    """
    from davinci import _kernel
    from davinci.cpproute import _key

    return _kernel.P7CellCuts(_key(like), table, cut, partner, op)


def _resolve_in_cells(like, core, table, cut, other, relation, op):
    """The cut rows answered in their cells, and those that still go flat.

    Parameters
    ----------
    like : Layer
        The receiver.
    core : davinci._core.Layout
        The layout.
    table : dict
        The receiver's row table.
    cut : numpy.ndarray
        int64 rows cut by the partner.
    other : Layer
        The partner.
    relation : _Relation or None
        The table's index and the partner's grids (None only when nothing
        is cut).
    op : {"and", "not"}
        The boolean.

    Returns
    -------
    tuple
        ``(pieces, flat)``: a row table of the answers taken in cells (or
        None), and the int64 cut rows that go flat.
    """
    from davinci import _kernel

    partner = _partner_rows(other, core) if (_IN_CELL[0] and cut.size and relation is not None) else None
    if partner is None:
        return None, cut
    tried = _cut_in_cells(like, table, cut, partner, op)
    if not tried:
        return None, cut
    qs = tried.queries
    bits = (_related_pieces(core, relation, qs, tried.of_row) if qs["sizes"].size
            else _kernel.p7_byte_column(0, 0))
    return (None, cut) if bits is None else tried.resolve(bits)


# ------------------------------------------------------------ the boolean


def _cover_operands(layer):
    """The layout, row table and flat part a boolean of ``layer`` starts from.

    Parameters
    ----------
    layer : CppLayer
        The receiver.

    Returns
    -------
    tuple or None
        ``(core, table, part, audit)`` for a cover answer (``audit`` None),
        or for a plain route layer over a deep read whose rows abut (every
        stored row, no part, and the read's own audit, whose index is over
        exactly those rows); None for anything else.
    """
    if isinstance(layer, HierCoverLayer):
        if layer._ctable is None:
            return None
        return layer._ccore, layer._ctable, layer._cpart, None
    if type(layer) is not CppLayer or not hier._still_valid(layer):
        return None
    source = object.__getattribute__(layer, "_source")
    if source is None:
        return None
    audit = hier.audit_entry(source)
    if audit is None or not audit.abutting:
        return None
    table = _read_table(source)
    return None if table is None else (source._layout, table, None, audit.impl)


def _flat_leg(like, core, table, part, regions, op):
    """The flat rows' images and the part so far, merged, taking the boolean flat.

    Parameters
    ----------
    like : Layer
        The receiver (its key and identity).
    core : davinci._core.Layout
        The layout.
    table : dict
        The rows that go flat now.
    part : Layer or None
        The cover's flat part so far.
    regions : sequence
        The partner as the union of these merged regions (one for ``and``),
        or one :class:`_PlacedRings`.
    op : {"and", "not"}
        The boolean.

    Returns
    -------
    CppLayer or None
        The new flat part (its pieces, with their merged view when it
        differs); None when there is nothing flat. ``a - (b + c)`` is taken
        as ``(a - b) - c``, so the leaves are never merged together; placed
        rings are merged only where their boxes meet the flat leg's.
    """
    from davinci._cppcmds import _boolean_of
    from davinci.cpproute import region_of

    mine = _table_region(like, core, table) if table["sizes"].size else None
    if part is not None:
        held = region_of(part)
        mine = held if mine is None else mine.boolean(held, "or")
    if mine is None:
        return None
    if isinstance(regions[-1], _PlacedRings):
        # the partner's images merged only where they can meet the flat leg
        pieces, merged = _boolean_of(mine, regions[-1].near(like, mine), op)
        return CppLayer.born("polygon", like, pieces, merged)
    for region in regions[:-1]:  # loop-ok: join leaves
        mine = mine.boolean(region, "not")
    pieces, merged = _boolean_of(mine, regions[-1], op)
    return CppLayer.born("polygon", like, pieces, merged)


def _partner_regions(other, op):
    """The merged regions whose union is the partner, or None.

    Parameters
    ----------
    other : Layer
        The partner.
    op : {"and", "not"}
        The boolean.

    Returns
    -------
    list of davinci._kernel.Region or None
        For ``not`` against a join, each leaf's own merged region, the
        empty ones left out (a leaf that is a read keeps its merge, so a
        later boolean against it pays none); otherwise the partner's merged
        region alone. An empty list for an empty partner; None when a
        region cannot be read.
    """
    from davinci.cpproute import region_of

    leaves = _leaves(other) if op == "not" else [other]
    try:
        regions = [region_of(leaf) for leaf in leaves]  # loop-ok: join leaves
    except NotImplementedError:
        return None
    return [region for region in regions if not region.is_empty()]  # loop-ok: leaves


def _usable_partner(layer, other):
    """Whether ``other`` is a polygon layer of ``layer``'s layout the route can take.

    Parameters
    ----------
    layer, other : Layer
        The operands.

    Returns
    -------
    bool
        True for a non-raw polygon layer of the same layout.
    """
    from davinci._cppops import _kind, _raw

    return _kind(other) == "polygon" and not _raw(other) \
        and object.__getattribute__(other, "_layout") is layer._layout


def _small_beside_partner(layer, other):
    """Whether an isolated read is small beside a partner of unmerged deep reads.

    Parameters
    ----------
    layer : CppLayer
        The receiver, a plain route layer over a deep read.
    other : Layer
        The partner.

    Returns
    -------
    bool
        True when the receiver's audit is built and isolated, every partner
        leaf is a deep read of its layout, not all of them hold their merge,
        and they place at least :data:`SMALL_RECEIVER_SHARE` times the
        receiver's images. Counted from the stored rows (each row's cell
        occurrences): O(stored rows), nothing is placed.
    """
    from davinci._cppcmds import _flat_row_count
    from davinci._cppheld import lent_region
    from davinci.cpproute import _set_slot

    if not (_SMALL_RECEIVER[0] and _STORED_PARTNER[0]) or type(layer) is not CppLayer \
            or not hier._still_valid(layer) or not _usable_partner(layer, other):
        return False
    source = object.__getattribute__(layer, "_source")
    audit = None if source is None else hier.audit_entry(source)
    if audit is None or audit.abutting:
        return False
    leaves = _leaves(other)
    reads = [_whole_read(leaf) for leaf in leaves]  # loop-ok: join leaves
    if not reads or any(read is None or read._layout is not layer._layout for read in reads):  # loop-ok: leaves
        return False
    if all(_set_slot(leaf, "_handle") is not None or lent_region(leaf, touch=False) is not None
           for leaf in leaves):  # loop-ok: leaves
        return False  # the partner's merge is held or lent: reading it costs nothing more
    counts = [_flat_row_count(read) for read in reads]  # loop-ok: join leaves
    if any(count is None for count in counts):  # loop-ok: leaves
        return False
    from davinci import _kernel

    mine = _kernel.p7_row_count(audit.mult, audit.cells)
    return mine * SMALL_RECEIVER_SHARE <= sum(counts)


def placed_partner_bits(layer, other):
    """How an isolated read's rows lie against large reads not merged yet, without their merge, or None.

    Parameters
    ----------
    layer : CppLayer
        The receiver, a plain route layer over a deep read (its view's
        boolean asks).
    other : Layer
        The partner.

    Returns
    -------
    numpy.ndarray or None
        uint8 per stored row of the read (the audit's rows, in its order):
        1 when every image lies inside ``other``, 2 when every image lies
        outside it, 4 otherwise -- related to the partner's PLACED images,
        never merged; a row the union form reads cut that its own cell's
        partner rows cover whole answers 1. None when the receiver is not
        small beside such a partner (:func:`_small_beside_partner`), the
        partner holds no image, or the relate is refused: the view relates
        its rows to the partner's merged region as before.

    Notes
    -----
    WHY. The view's boolean relates the rows to the partner's MERGED
    region, and that merge is the whole partner's cost however little of
    it the receiver meets: on greyhound_09 (deep) the pin table's
    ``metal1_pin - metal1_drw`` -- 603 stored pin rows in the standard
    cells, 3.08 M images, against 13.6 M metal1 images -- spent 111 of 188 s
    merging metal1. Placing the partner's rows costs one ring per image and
    no merge; the rows that go flat take their boolean the route's way, and
    the near path merges only the partner rows they reach.

    EXACT: an edge of the partner's union form inside the union (where its
    images abut or overlap) makes the images it crosses read "cut", never
    inside or outside wrongly; such a row goes flat unless its cell's own
    partner rows cover it, which they then do in every image (``row - o``
    empty, ``o`` those rows in the cell's frame). The answer keeps the
    view's form, so the checks that follow read its rows hierarchically.
    Memory: the placed rings (2 x the coordinate width a vertex, 8 B a
    ring) and their edge grid (16 B an edge) while relating; 1 B a row
    after.
    """
    from davinci import _kernel

    if not _small_beside_partner(layer, other):
        return None
    regions = _stored_partner(layer, other)
    source = object.__getattribute__(layer, "_source")
    table = _read_table(source) if regions else None
    if table is None or table["sizes"].size == 0:
        return None
    core = source._layout
    relation, bits = _rows_related(core, table, regions, hier.audit_entry(source).impl)
    del relation  # its grids go before the flat leg
    if bits is None:
        return None
    cut = _kernel.p7_bit_rows(bits, 4)
    partner = _partner_rows(other, core) if (_IN_CELL[0] and cut.size) else None
    if partner is not None:
        covered = _cut_in_cells(layer, table, cut, partner, "not").covered()
        bits = _kernel.p7_covered_bits(bits, covered)
        hier._ANSWERED["rows covered in their cells"] += len(covered)
    hier._ANSWERED["small read related to placed images"] += 1
    return bits


def _placed_images(layer, other):
    """``other`` as its placed images, while it is not merged, or None.

    Parameters
    ----------
    layer : Layer
        The receiver (its layout).
    other : Layer
        The partner.

    Returns
    -------
    _PlacedRings or None
        For a partner whose every leaf is a deep read, their images
        (:func:`_stored_partner`); for a cover answer, its kept rows'
        images and its flat part's polygons (hulls clockwise, holes
        counter-clockwise: one union). None when the merge is held or lent
        (reading it costs nothing more), the partner holds no image, or it
        is neither.
    """
    from davinci._cppheld import lent_region
    from davinci.cpproute import region_of

    if not isinstance(other, HierCoverLayer):
        if all(lent_region(leaf, touch=False) is not None for leaf in _leaves(other)):  # loop-ok: leaves
            return None
        regions = _stored_partner(layer, other)
        return regions[0] if regions else None
    if other._ctable is None or not hier._still_valid(other) or other._ccore is not layer._layout \
            or hier._HANDLE_SLOT.__get__(other, CppLayer) is not None \
            or lent_region(other, touch=False) is not None:
        return None
    streams = []
    if other._ctable["sizes"].size:
        streams.append(_table_rings(other._ccore, other._ctable))
    if other._cpart is not None:
        held = region_of(other._cpart)
        if not held.is_empty():
            x, y, sizes = held.hull_and_hole_rings()
            streams.append((sizes, x, y))
    if not streams:
        return None
    hier._ANSWERED["cover partner placed"] += 1
    return _PlacedRings(*_joined_streams(streams), source=other)


def placed_partner_relate(view, other):
    """How a view's rows lie against ``other``'s placed images, never merged, or None.

    Parameters
    ----------
    view : HierCppLayer
        The receiver's hierarchical view (its audit's kept rows and flat
        part).
    other : Layer
        The partner.

    Returns
    -------
    tuple or None
        ``(bits, rings)``: uint8 per row of the view's audit (1 inside,
        2 outside, 4 neither; 0 for a row not asked), related in the union
        form to the partner's placed images (:func:`_placed_images`), which
        come back for the flat part's boolean (:func:`near_flat_leg`). None
        when its switch or the partial booleans' is off
        (``davinci._cpphier.set_partial_enabled``), the partner is not such
        a layer or its merge is already held, it is reads placing fewer than
        :data:`PLACED_PARTNER_MIN_IMAGES` images, or the relate is refused:
        the caller relates to the merged region as before.

    Notes
    -----
    WHY. Relating a contact layer to the poly or active it lies on merged
    the WHOLE partner first, and on greyhound_09 (deep) that merge was most
    of the boolean: about seven eighths of ``cont_sq & nactiv``, against a
    tenth for the relate. Placing the images costs one ring each and no
    merge (under a hundredth of that merge there); the union form's edge
    grid is built in parallel, and the walk
    answers a standard cell's own contacts once per local context
    (``hier/image_relation.hpp``), so it does not test every image.

    EXACT: an edge of the union form inside the union (where images abut
    or overlap) makes the images it crosses read "cut", never inside or
    outside wrongly; a cut row goes flat with its twin group, and the flat
    part's boolean reads the union of the images that can meet it -- the
    partner on a neighbourhood of every point of the part. Memory: the
    placed rings (2 x the coordinate width a vertex, 8 B a ring) and their
    edge grid (16 B an edge, 4 B per ring-bin entry) while relating;
    nothing is kept.
    """
    if not (_PLACED_PARTIAL[0] and _STORED_PARTNER[0] and hier._PARTIAL[0]) or not _usable_partner(view, other):
        return None
    images = _placed_image_count(other)
    if images is not None and images < PLACED_PARTNER_MIN_IMAGES:
        hier._refuse(view, 'placed partner: few images, merged')
        return None
    rings = _placed_images(view, other)
    if rings is None:
        return None
    audit = view._haudit
    keep = audit.native.mask(view._hier_rows())
    try:
        bits = audit.impl.relate_images(rings.x, rings.y, rings.sizes, keep, threads=_threads(),
                                        wound=True, unmerged=True)
    except ValueError:
        hier._refuse(view, 'placed partner: not related')
        return None
    return bits, rings


def near_flat_leg(like, part, rings, op):
    """A flat part's boolean against a partner's placed images, merging only those that can meet it.

    Parameters
    ----------
    like : Layer
        The receiver (its key and identity).
    part : Layer
        The flat part (the rows that went flat, merged, and the view's own).
    rings : _PlacedRings
        The partner's placed images.
    op : {"and", "not"}
        The boolean.

    Returns
    -------
    CppLayer
        Its pieces, with their merged view when it differs. Exact
        (:meth:`_PlacedRings.near`).
    """
    from davinci._cppcmds import _boolean_of
    from davinci.cpproute import region_of

    mine = region_of(part)
    pieces, merged = _boolean_of(mine, rings.near(like, mine), op)
    return CppLayer.born("polygon", like, pieces, merged)


def _all_outside_answer(view, op, bits):
    """The answer when every row of a view lies outside the partner and nothing is flat, or None.

    Parameters
    ----------
    view : HierCppLayer
        The receiver's view.
    op : {"and", "not"}
        The boolean.
    bits : numpy.ndarray
        uint8 per row of its audit (:func:`placed_partner_relate`).

    Returns
    -------
    HierCppLayer or None
        For ``not`` the receiver's own rows over its own whole region, for
        ``and`` no row -- the partner unread, as the disjoint answer gives
        them; None when a row is not wholly outside or a flat part exists.
    """
    from davinci import _kernel

    if view._hpart is not None or not _kernel.p7_all_outside(bits, view._hier_rows()):
        return None
    view._haudit.flat_partials = 0
    hier._ANSWERED["__and__" if op == "and" else "__sub__"] += 1
    if op == "not":
        return hier.HierCppLayer.over(view, view._hbase, view._hrows, view._haudit, whole=view._hwhole)
    return view._hier_subset(_kernel.p7_constant(0, 0), None)


def placed_partner_answer(layer, view, other, op):
    """``layer & other`` / ``layer - other`` with ``other`` related as its placed images, or None.

    Parameters
    ----------
    layer : CppLayer
        The receiver.
    view : HierCppLayer
        Its hierarchical view.
    other : Layer
        The partner.
    op : {"and", "not"}
        The boolean.

    Returns
    -------
    HierCppLayer or None
        A small isolated read's rows related to large reads
        (:func:`placed_partner_bits`), else any view's to a partner not
        merged yet (:func:`placed_partner_relate`); every row outside and
        nothing flat answers at once (:func:`_all_outside_answer`), anything
        else is the view's partial answer, its flat part against the images
        near it. None when neither applies or most images would go flat
        (the attempt is not counted towards the partial booleans' give-up):
        the caller relates to the merged region.
    """
    bits, rings = placed_partner_bits(layer, other), None
    if bits is None:
        got = placed_partner_relate(view, other)
        if got is None:
            return None
        bits, rings = got
    answer = _all_outside_answer(view, op, bits)
    if answer is None:
        answer = view._hier_partial(other, op, None, bits=bits, near=rings)
    if answer is not None and rings is not None:
        hier._ANSWERED["partial against placed images"] += 1
    return answer


def cover_takes(layer, other):
    """Whether :func:`cover_boolean` reads a boolean of ``layer`` and ``other``.

    Parameters
    ----------
    layer : Layer
        The receiver, as the route holds it.
    other : Layer
        The second operand.

    Returns
    -------
    bool
        True when the cover route is on, ``other`` is a polygon layer it can
        take and ``layer`` is a cover answer or a route layer over a read
        whose rows abut -- :func:`_cover_operands`' tests, without reading
        the row table. The cover route may still refuse the pair later
        (most of it going flat).

    Notes
    -----
    The C++ route asks it for a read whose flat region an earlier command
    built (``davinci._cppcmds._answered_in_cells``): the lift then answers
    such a pair in the cover route's place. Cost: the read's audit, which
    the boolean reads anyway.
    """
    if not (hier._ENABLED[0] and _COVER[0]) or not _usable_partner(layer, other):
        return False
    if isinstance(layer, HierCoverLayer):
        return layer._ctable is not None
    if type(layer) is not CppLayer or not hier._still_valid(layer):
        return False
    source = object.__getattribute__(layer, "_source")
    if source is None:
        return False
    audit = hier.audit_entry(source)
    return audit is not None and bool(audit.abutting)


def cover_boolean(layer, other, op):
    """``layer - other`` / ``layer & other`` for an abutting read or a cover, or None.

    Parameters
    ----------
    layer : CppLayer
        The receiver.
    other : Layer
        The second operand.
    op : str
        The route's boolean word.

    Returns
    -------
    HierCoverLayer or None
        The rows whose images all lie outside ``other`` (``not``) or all
        inside it (``and``) kept stored, cut rows answered in their cells
        where the cut is the cell's own, the rest taken flat into the part;
        None when the cover route does not apply or would send more than
        :data:`davinci._cpphier.MAX_FLAT_SHARE` of the images flat (the
        flat route answers, counted).

    Notes
    -----
    EXACT: a kept row's every image is wholly one piece of the answer or
    wholly none of it; a cell's answer holds in every image of the cell
    (see the module notes); the flat rows and part answer themselves.
    """
    from davinci import _kernel
    from davinci.cpproute import _key
    from davinci.placement import layout_tree

    if op not in ("not", "and") or not (hier._ENABLED[0] and _COVER[0]):
        return None
    start = _cover_operands(layer)
    if start is None or not _usable_partner(layer, other):
        return None
    core, table, part, audit = start
    regions = _stored_partner(layer, other)
    if regions is None:
        regions = _partner_regions(other, op)
    if regions is None:
        return None
    if not regions:
        regions = [_kernel.Region.empty(_key(layer))]
    relation, bits = _rows_related(core, table, regions, audit)
    if bits is None:
        return None
    stay = _INSIDE if op == "and" else _OUTSIDE
    cut = _kernel.p7_bit_rows(bits, 4)
    pieces, flat = _resolve_in_cells(layer, core, table, cut, other, relation, op)
    del relation  # its grids (and an index built for it) go before the flat leg
    if _kernel.p7_flat_share_exceeded(layout_tree(core).multiplicity(), table["cell"],
                                      flat, hier.MAX_FLAT_SHARE):
        hier._refuse(layer, "cover boolean: most goes flat")
        return None
    kept = _take(table, _kernel.p7_bit_rows(bits, stay))
    if pieces is not None:
        kept = _joined_tables(kept, pieces)
    hier._ANSWERED["cover " + op] += 1
    hier._ANSWERED["cover rows flat"] += int(flat.size)
    hier._ANSWERED["cover rows in cells"] += int(cut.size - flat.size)
    return HierCoverLayer.over(layer, core, kept,
                               _flat_leg(layer, core, _take(table, flat), part, regions, op))


class HierCoverLayer(CppLayer):
    """A boolean's answer on an abutting read: a row table kept, and a flat part.

    Notes
    -----
    ``_ccore`` is the layout, ``_ctable`` the rows kept (in their cells'
    frames, with the variant each is projected through; read rows and
    pieces answered in their cells), ``_cpart`` the flat part (a route
    layer, or None). The layer's point set is the union of the rows' images
    and the part; they may abut and overlap. The route's ``_handle`` -- the
    MERGED region every other command reads -- is built on its first read.
    The table is the cover's own, so the read it came from may be forgotten.
    """

    __slots__ = ("_ccore", "_ctable", "_cpart")

    @classmethod
    def over(cls, like, core, table, part):
        """A cover over a row table and a flat part.

        Parameters
        ----------
        like : Layer
            The layer whose identity it takes.
        core : davinci._core.Layout
            The layout.
        table : dict
            The rows kept.
        part : Layer or None
            The flat part.

        Returns
        -------
        HierCoverLayer
            The layer, its merged region not built.
        """
        obj = cls.born("polygon", like, None, None)
        for name, value in (("_ccore", core), ("_ctable", table), ("_cpart", part)):  # loop-ok: three
            object.__setattr__(obj, name, value)
        return obj

    @property
    def _handle(self):
        """The merged region, built from the rows and the part on first read.

        Returns
        -------
        davinci._kernel.Region or None
            The region; None once the layer is forgotten.
        """
        got = hier._HANDLE_SLOT.__get__(self, CppLayer)
        if got is None and self._ctable is not None:
            ticket = _flatlog.start(self, "abutting / crossing rows",
                                    stored_rows=int(self._ctable["sizes"].size), cells=int(self._ccore.cell_count))
            got = self._cover_region()
            _flatlog.finish(ticket, got)
            hier._HANDLE_SLOT.__set__(self, got)
        return got

    @_handle.setter
    def _handle(self, value):
        """Set the route's handle slot.

        Parameters
        ----------
        value : davinci._kernel.Region or None
            The region, or None to forget it.
        """
        hier._HANDLE_SLOT.__set__(self, value)

    def _cover_region(self):
        """The rows' images and the part, merged together.

        Returns
        -------
        davinci._kernel.Region
            The merged region. A true merge: the two may abut.
        """
        from davinci.cpproute import region_of

        mine = _table_region(self, self._ccore, self._ctable, log=False)
        if self._cpart is None:
            return mine
        held = region_of(self._cpart)
        if held.is_empty():
            return mine
        return held if mine.is_empty() else mine.boolean(held, "or")

    def _cpp_hollow(self):
        """Whether this layer holds only route geometry (no product columns).

        Returns
        -------
        bool
            True while the cover holds its rows: it is a route answer, read
            flat by every product reader. Asked without building the merged
            region (the route's own test reads the handle, which here would
            merge every image).
        """
        if self._ctable is not None:
            return True
        return CppLayer._cpp_hollow(self)

    def net_stored_rows(self, top_variant):
        """The cover as stored rows with their variants, for the C++ net extraction.

        Parameters
        ----------
        top_variant : int
            The top cell's identity variant: the part's rows, already flat,
            are attributed to it (placed exactly once, as they are).

        Returns
        -------
        tuple of numpy.ndarray
            ``(x, y, starts, sizes, variants)`` -- the kept rows in their
            cells' frames, then the part's rows (holes keyholed into their
            hulls), one width (the table's; int64 when a part vertex would
            not fit it); int64 starts and sizes, uint32 variants -- what
            :meth:`davinci._core.PlacementTree.expand` reads.

        Notes
        -----
        WHY NOT THE IMAGES. Two rows sharing a point conduct, so the images
        and the part make the nets their merge makes; the extraction places
        the rows itself and releases the placed copies after its join, so
        neither the merged region nor a second copy of the images is ever
        held. Memory: the kept rows' vertices are the table's own (no copy
        when there is no part); the part's rows are copied once at the
        table's width.
        """
        from davinci import _kernel

        table = self._ctable
        if self._cpart is not None and not self._cpart.is_empty():
            px, py, psizes = CppLayer.adopt(self._cpart)._cpp_stream()
            n = np.asarray(psizes).shape[0]
            part = _table(np.asarray(px), np.asarray(py), psizes,
                          _kernel.p7_constant(n, 0), _kernel.p7_constant(n, top_variant))
            if _kernel.p7_stream_needs_wide(part["x"], part["y"], table["x"].dtype == np.int64):
                table = _table(table["x"].astype(np.int64), table["y"].astype(np.int64),
                               table["sizes"], table["cell"], table["owner"])
            table = _joined_tables(table, part)
        return (table["x"], table["y"], table["starts"], table["sizes"],
                table["owner"].astype(np.uint32))

    def net_rows(self):
        """The layer the connectivity reads: every image and the part's pieces, unmerged.

        Returns
        -------
        CppLayer
            A route layer whose rows are the images and pieces as they are
            (they may overlap: two rows sharing a point conduct), its
            merged view this layer's region, built when read.
        """
        from davinci import _kernel
        from davinci.cpproute import _key

        streams = [_table_rings(self._ccore, self._ctable)]
        if self._cpart is not None:
            x, y, sizes = CppLayer.adopt(self._cpart)._cpp_stream()
            streams.append((sizes, x, y))
        sizes, x, y = _joined_streams(streams)
        rows = _kernel.Region.from_rings(_key(self), x, y, sizes, merge=False)
        return CppLayer.born("polygon", self, rows, False)

    def is_empty(self):
        """Whether the layer holds no area, read from the rows when it can be.

        Returns
        -------
        bool
            True when no row has a placed image of positive area and the
            part is empty.
        """
        from davinci.placement import layout_tree

        if self._ctable is None or _handle_built(self):
            return CppLayer.is_empty(self)
        table = self._ctable
        from davinci import _kernel

        if _kernel.p7_has_placed_area(table, layout_tree(self._ccore).multiplicity()):
            return False
        return self._cpart is None or self._cpart.is_empty()

    def _invalidate(self):
        """Forget this layer.

        Returns
        -------
        None
            Nothing; the layer answers nothing afterwards.
        """
        for name in ("_ccore", "_ctable", "_cpart"):  # loop-ok: three slots
            object.__setattr__(self, name, None)
        CppLayer._invalidate(self)

    def forget(self):
        """Release this layer; one whose merged region was never built goes as it is.

        Returns
        -------
        bool or None
            True for a layer released without its merged region; None for
            a kept view; otherwise the route's ``forget``.
        """
        from davinci.layer import _kept_view

        self._check()
        if _kept_view(self):
            hier.defer_forget(self)
            return None
        if not _handle_built(self):
            self._invalidate()
            return True
        return CppLayer.forget(self)


def _row_area2(table):
    """Twice each row's signed area (shoelace), int64.

    Parameters
    ----------
    table : dict
        A row table.
    log : bool, optional
        False when the whole cover build logs its final merged result.

    Returns
    -------
    numpy.ndarray
        int64 per row; 0 for a degenerate row.
    """
    from davinci import _kernel

    return _kernel.p7_signed_areas(table)


def _handle_built(layer):
    """Whether a cover's merged region has been built.

    Parameters
    ----------
    layer : HierCoverLayer
        The layer.

    Returns
    -------
    bool
        True once the route's handle slot holds the region.
    """
    return hier._HANDLE_SLOT.__get__(layer, CppLayer) is not None


_flatlog.wrap_classes((HierCoverLayer,))
