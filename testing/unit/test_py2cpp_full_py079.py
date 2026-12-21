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
"""The cover route's relate and partner selection against the reference bodies (67173255).

Every body of this package routes between compiled calls and stays interface: ``_related`` asks
the index once per partner grid (one per join leaf) and unites the answers natively;
``_rows_related`` and ``_related_pieces`` choose the index; ``_table_boxes`` is one native call;
``_relation_rings`` picks a region's rings; ``_whole_read``, ``_placed_image_count``,
``_stored_partner`` and ``_leaves`` read the partner's Python layer state (its join leaves, its
reads, their held merges). Each body is compared with its 67173255 body, copied verbatim, on the
abutting block, the tangled partner (abutting, overlapping, nested and holed images) and the
butted taps (pieces cut in their cells), against merged and placed partners, reads, joins of reads
and derived layers; the public booleans answer the same with the reference bodies in place.
"""
import numpy as np
import pytest

from davinci import _cpphier as hier, _cpphier_cover as cover, _kernel
from davinci.cpproute import CppLayer, region_of
from test_cpphier_cover import (ACTIV, CASES, NSDB, NWELL, PSD, _block, _cpp_route, _ours, _open,  # noqa: F401
                                _tangled)

pytestmark = pytest.mark.host


def base_related(relation, query_rows=None, query_boxes=None):
    """``_related`` at 67173255, verbatim."""
    threads = cover._threads()
    try:
        each = [relation.index.relate_to(grid, threads=threads, query_rows=query_rows,
                                         query_boxes=query_boxes, contexts=not grid.unmerged)
                for grid in relation.grids]  # loop-ok: join leaves
    except (ValueError, RuntimeError, TypeError):
        hier._refuse(None, 'cover boolean: not related')
        return None
    return _kernel.p7_relation_union(each)


def base_rows_related(core, table, regions, audit):
    """``_rows_related`` at 67173255, verbatim (its relate by the reference body)."""
    if len(regions) == 1 and not isinstance(regions[0], cover._PlacedRings) and regions[0].is_empty():
        return None, _kernel.p7_byte_column(table["sizes"].shape[0], cover._OUTSIDE)
    if table["sizes"].size == 0:
        return None, _kernel.p7_byte_column(0, 0)
    relation = cover._relation(core, table, regions, audit)
    return relation, (None if relation is None else base_related(relation))


def base_table_boxes(table):
    """``_table_boxes`` at 67173255, verbatim."""
    return _kernel.p7_ring_boxes(table["x"], table["y"], table["sizes"])


def base_related_pieces(core, relation, pieces, of_row):
    """``_related_pieces`` at 67173255, verbatim (its relate by the reference body)."""
    boxes = base_table_boxes(pieces)
    if _kernel.p7_boxes_contained(boxes, relation.index.row_boxes(), of_row):
        return base_related(relation, of_row, boxes)
    try:
        index = cover._rows_index(core, pieces)
    except (ValueError, RuntimeError, TypeError):
        hier._refuse(None, 'cover boolean: not related')
        return None
    return base_related(cover._Relation(index, relation.grids))


def base_relation_rings(region):
    """``_relation_rings`` at 67173255, verbatim."""
    if isinstance(region, cover._PlacedRings):
        return region.x, region.y, region.sizes
    return region.hull_and_hole_rings()


def base_whole_read(leaf):
    """``_whole_read`` at 67173255, verbatim."""
    if isinstance(leaf, hier.HierCppLayer):
        return None
    source = object.__getattribute__(leaf, "_source") if type(leaf) is CppLayer else leaf
    if source is None or not hier._still_valid(source) or not hier._deep_polygon_read(source):
        return None
    return source


def base_placed_image_count(other):
    """``_placed_image_count`` at 67173255, verbatim (leaves and reads by the reference bodies)."""
    from davinci._cppcmds import _flat_row_count

    total = 0
    for leaf in base_leaves(other):  # loop-ok: join leaves
        read = base_whole_read(leaf)
        count = None if read is None else _flat_row_count(read)
        if count is None:
            return None
        total += count
    return total


def base_stored_partner(layer, other):
    """``_stored_partner`` at 67173255, verbatim (leaves and reads by the reference bodies)."""
    if not cover._STORED_PARTNER[0]:
        return None
    reads = [base_whole_read(leaf) for leaf in base_leaves(other)]  # loop-ok: join leaves
    if not reads or any(read is None or read._layout is not layer._layout for read in reads):  # loop-ok: leaves
        return None
    from davinci.cpproute import _set_slot

    if all(_set_slot(leaf, "_handle") is not None for leaf in base_leaves(other)):  # loop-ok: leaves
        return None
    streams = []
    for read in reads:  # loop-ok: join leaves
        table = cover._read_table(read)
        if table is None:
            return None
        if table["sizes"].size:
            streams.append(cover._table_rings(read._layout, table))
    if not streams:
        return []
    if len(streams) == 1:
        rings = cover._PlacedRings(*streams[0], source=other)
    else:
        sizes, x, y = cover._joined_streams(streams)
        rings = cover._PlacedRings(sizes, x, y, source=other)
    hier._ANSWERED["cover partner placed"] += 1
    return [rings]


def base_leaves(other):
    """``_leaves`` at 67173255, verbatim."""
    out = []
    for leaf in hier._join_pieces(other):  # loop-ok: join leaves
        joined = leaf._hjoin if isinstance(leaf, hier.HierCppLayer) else None
        if joined is None or leaf._hbase is None:
            out.append(leaf)
            continue
        for operand in joined:  # loop-ok: join operands
            out.extend(base_leaves(operand))
    return out


def listed(column):
    array = np.asarray(column)
    return str(array.dtype), array.tolist()


def rings_of(found):
    """A list of placed rings (or None) as comparable columns."""
    if found is None:
        return None
    return [(listed(r.sizes), listed(r.x), listed(r.y), id(r._source)) for r in found]  # loop-ok: leaves


def partners(reads):
    """The partners a cover boolean meets: reads, a join of reads, a chained join, derived layers."""
    return {"read": reads[PSD], "join": reads[PSD].join(reads[NSDB]),
            "chain": reads[PSD].join(reads[NSDB]).join(reads[NWELL]),
            "sized": reads[PSD].sized(0.01), "and": reads[PSD] & reads[NWELL], "empty": reads[NWELL] - reads[NWELL]}


@pytest.mark.parametrize("fixture", ["block", "tangled"])
def test_partner_selection_matches_the_reference(tmp_path, fixture):
    path = str(tmp_path / "layout.gds")
    (_block(path, inv_well=True) if fixture == "block" else _tangled(path))
    _layout, reads = _open(path)
    for name, other in partners(reads).items():  # loop-ok: the partners
        assert [id(x) for x in cover._leaves(other)] == [id(x) for x in base_leaves(other)], name
        for leaf in cover._leaves(other):  # loop-ok: join leaves
            assert cover._whole_read(leaf) is base_whole_read(leaf), name
        assert cover._placed_image_count(other) == base_placed_image_count(other), name
        assert rings_of(cover._stored_partner(reads[ACTIV], other)) == \
            rings_of(base_stored_partner(reads[ACTIV], other)), name


@pytest.mark.parametrize("fixture", ["block", "tangled"])
@pytest.mark.parametrize("form", ["merged", "placed", "empty"])
def test_the_rows_relate_as_the_reference(tmp_path, fixture, form):
    path = str(tmp_path / "layout.gds")
    (_block(path, inv_well=True) if fixture == "block" else _tangled(path))
    _layout, reads = _open(path)
    receiver, other = reads[ACTIV], reads[PSD].join(reads[NSDB])
    core, table, _part, audit = cover._cover_operands(receiver)
    if form == "merged":
        regions = [region_of(leaf) for leaf in cover._leaves(other)]  # loop-ok: join leaves
    elif form == "placed":
        regions = cover._stored_partner(receiver, other)
        assert regions and isinstance(regions[0], cover._PlacedRings)
    else:
        regions = [_kernel.Region.empty(0)]
    for region in regions:  # loop-ok: join leaves
        got, want = cover._relation_rings(region), base_relation_rings(region)
        assert [listed(c) for c in got] == [listed(c) for c in want]  # loop-ok: three columns
    relation, bits = cover._rows_related(core, table, regions, audit)
    want_relation, want_bits = base_rows_related(core, table, regions, audit)
    assert listed(bits) == listed(want_bits)
    assert (relation is None) == (want_relation is None)
    assert listed(cover._table_boxes(table)) == listed(base_table_boxes(table))
    if relation is not None:
        assert listed(cover._related(relation)) == listed(base_related(relation))


@pytest.mark.parametrize("op", ["and", "not"])
@pytest.mark.parametrize("partner", ["read", "join"])
def test_the_pieces_relate_as_the_reference(tmp_path, op, partner):
    path = str(tmp_path / "block.gds")
    _block(path, butted=1000)  # the taps' own implant cuts them: pieces answered in the cells
    _layout, reads = _open(path)
    receiver = reads[ACTIV]
    other = reads[PSD] if partner == "read" else reads[PSD].join(reads[NSDB])
    core, table, _part, audit = cover._cover_operands(receiver)
    regions = cover._stored_partner(receiver, other)
    relation, bits = cover._rows_related(core, table, regions, audit)
    cut = _kernel.p7_bit_rows(bits, 4)
    tried = cover._cut_in_cells(receiver, table, cut, cover._partner_rows(other, core), op)
    assert tried and tried.queries["sizes"].size
    got = cover._related_pieces(core, relation, tried.queries, tried.of_row)
    assert listed(got) == listed(base_related_pieces(core, relation, tried.queries, tried.of_row))
    # a piece poking out of its row's box gets an index of its own, with the same grids
    pieces = dict(tried.queries)
    of_row = np.zeros_like(np.asarray(tried.of_row))
    assert listed(cover._related_pieces(core, relation, pieces, of_row)) == \
        listed(base_related_pieces(core, relation, pieces, of_row))


@pytest.mark.parametrize("fixture", ["block", "tangled", "butted"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_the_booleans_answer_as_with_the_reference_bodies(tmp_path, monkeypatch, case, fixture):
    path = str(tmp_path / "layout.gds")
    if fixture == "block":
        _block(path, inv_well=True)
    elif fixture == "tangled":
        _tangled(path)
    else:
        _block(path, butted=1000)
    ours, _theirs = CASES[case]

    def run():
        _layout, reads = _open(path)
        got = ours(reads)
        return type(got).__name__, _ours(got)

    with monkeypatch.context() as patch:
        for name, body in (("_related", base_related), ("_rows_related", base_rows_related),
                           ("_table_boxes", base_table_boxes), ("_related_pieces", base_related_pieces),
                           ("_relation_rings", base_relation_rings), ("_whole_read", base_whole_read),
                           ("_placed_image_count", base_placed_image_count),
                           ("_stored_partner", base_stored_partner), ("_leaves", base_leaves)):  # loop-ok
            patch.setattr(cover, name, body)
        want = run()
    assert run() == want
