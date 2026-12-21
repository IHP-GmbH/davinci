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
"""The cover route's in-cell cut, operands and flat leg against the reference bodies (67173255).

``_cell_rings`` and ``_piece_rows`` had no caller at 67173255 (the cut is taken in the cells by
the native ``P7CellCuts``) and cast engine columns in NumPy: they are gone. The other bodies route
between compiled calls and stay interface: ``_leaf_rows`` and ``_partner_rows`` read the partner's
reads (one native gather per hierarchical leaf, one native concatenation per further leaf),
``_cut_in_cells`` is one native call, ``_resolve_in_cells`` and ``_cover_operands`` choose between
them, ``_flat_leg`` takes one native boolean per partner leaf. Each body is compared with its
67173255 body, copied verbatim, on the abutting block, the tangled partner and the butted taps
(cut rows answered in their cells), with the partner related as its placed images or merged, the
in-cell cut on and off; the public booleans answer the same, kept rows and flat part alike, with
the reference bodies in place.
"""
import numpy as np
import pytest

from davinci import _cpphier as hier, _cpphier_cover as cover, _kernel
from davinci.cpproute import CppLayer
from test_cpphier_cover import (ACTIV, CASES, NSDB, NWELL, PSD, _block, _cpp_route, _ours, _open,  # noqa: F401
                                _tangled)

pytestmark = pytest.mark.host


def base_leaf_rows(leaf):
    """``_leaf_rows`` at 67173255, verbatim."""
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
    table = cover._read_table(source)
    if table is None:
        return None
    return source._layout, (table if rows is None else cover._take(table, rows))


def base_partner_rows(other, core):
    """``_partner_rows`` at 67173255, verbatim (its leaves' rows by the reference body)."""
    found = [base_leaf_rows(leaf) for leaf in cover._leaves(other)]  # loop-ok: join leaves
    tables = [table for leaf_core, table in filter(None, found) if leaf_core is core]  # loop-ok: leaves
    if not tables:
        return None
    out = tables[0]
    for more in tables[1:]:  # loop-ok: join leaves
        out = cover._joined_tables(out, more)
    return out


def base_cut_in_cells(like, table, cut, partner, op):
    """``_cut_in_cells`` at 67173255, verbatim."""
    from davinci.cpproute import _key

    return _kernel.P7CellCuts(_key(like), table, cut, partner, op)


def base_resolve_in_cells(like, core, table, cut, other, relation, op):
    """``_resolve_in_cells`` at 67173255, verbatim (its rows and cut by the reference bodies)."""
    partner = base_partner_rows(other, core) if (cover._IN_CELL[0] and cut.size and relation is not None) else None
    if partner is None:
        return None, cut
    tried = base_cut_in_cells(like, table, cut, partner, op)
    if not tried:
        return None, cut
    qs = tried.queries
    bits = (cover._related_pieces(core, relation, qs, tried.of_row) if qs["sizes"].size
            else _kernel.p7_byte_column(0, 0))
    return (None, cut) if bits is None else tried.resolve(bits)


def base_cover_operands(layer):
    """``_cover_operands`` at 67173255, verbatim."""
    if isinstance(layer, cover.HierCoverLayer):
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
    table = cover._read_table(source)
    return None if table is None else (source._layout, table, None, audit.impl)


def base_flat_leg(like, core, table, part, regions, op):
    """``_flat_leg`` at 67173255, verbatim."""
    from davinci._cppcmds import _boolean_of
    from davinci.cpproute import region_of

    mine = cover._table_region(like, core, table) if table["sizes"].size else None
    if part is not None:
        held = region_of(part)
        mine = held if mine is None else mine.boolean(held, "or")
    if mine is None:
        return None
    if isinstance(regions[-1], cover._PlacedRings):
        # the partner's images merged only where they can meet the flat leg
        pieces, merged = _boolean_of(mine, regions[-1].near(like, mine), op)
        return CppLayer.born("polygon", like, pieces, merged)
    for region in regions[:-1]:  # loop-ok: join leaves
        mine = mine.boolean(region, "not")
    pieces, merged = _boolean_of(mine, regions[-1], op)
    return CppLayer.born("polygon", like, pieces, merged)


def listed(column):
    array = np.asarray(column)
    return str(array.dtype), array.tolist()


def table_of(table):
    return None if table is None else {key: listed(value) for key, value in table.items()}  # loop-ok: columns


def written(path, fixture):
    if fixture == "block":
        _block(path, inv_well=True)
    elif fixture == "tangled":
        _tangled(path)
    else:
        _block(path, butted=1000)


@pytest.mark.parametrize("fixture", ["block", "tangled", "butted"])
def test_operands_and_partner_rows_match_the_reference(tmp_path, fixture):
    path = str(tmp_path / "layout.gds")
    written(path, fixture)
    _layout, reads = _open(path)
    answer = reads[ACTIV] - reads[PSD]
    layers = {"read": reads[ACTIV], "partner read": reads[PSD], "join": reads[PSD].join(reads[NSDB]),
              "chain": reads[PSD].join(reads[NSDB]).join(reads[NWELL]), "cover": answer,
              "derived": reads[PSD].sized(0.01), "view": hier.hier_view(reads[NSDB])}
    core = reads[ACTIV]._layout
    for name, layer in layers.items():  # loop-ok: the layers
        if layer is None:
            continue
        got, want = cover._cover_operands(layer), base_cover_operands(layer)
        assert (got is None) == (want is None), name
        if want is not None:
            assert got[0] is want[0] and got[2] is want[2], name
            assert table_of(got[1]) == table_of(want[1]), name
            assert (got[3] is None) == (want[3] is None), name
        for leaf in cover._leaves(layer):  # loop-ok: join leaves
            got, want = cover._leaf_rows(leaf), base_leaf_rows(leaf)
            assert (got is None) == (want is None), name
            if want is not None:
                assert got[0] is want[0] and table_of(got[1]) == table_of(want[1]), name
        assert table_of(cover._partner_rows(layer, core)) == table_of(base_partner_rows(layer, core)), name
    assert isinstance(answer, cover.HierCoverLayer)
    answer.forget()
    assert cover._cover_operands(answer) is None and base_cover_operands(answer) is None


@pytest.mark.parametrize("op", ["and", "not"])
@pytest.mark.parametrize("partner", ["read", "join"])
@pytest.mark.parametrize("in_cell", [True, False])
def test_the_cut_resolves_as_the_reference(tmp_path, op, partner, in_cell):
    path = str(tmp_path / "block.gds")
    _block(path, butted=1000)
    _layout, reads = _open(path)
    receiver = reads[ACTIV]
    other = reads[PSD] if partner == "read" else reads[PSD].join(reads[NSDB])
    core, table, _part, audit = cover._cover_operands(receiver)
    regions = cover._stored_partner(receiver, other)
    relation, bits = cover._rows_related(core, table, regions, audit)
    cut = _kernel.p7_bit_rows(bits, 4)
    assert cut.size
    cover.set_cover_enabled(True, in_cell=in_cell)
    try:
        got_pieces, got_flat = cover._resolve_in_cells(receiver, core, table, cut, other, relation, op)
        want_pieces, want_flat = base_resolve_in_cells(receiver, core, table, cut, other, relation, op)
        none_pieces, none_flat = cover._resolve_in_cells(receiver, core, table, cut, other, None, op)
    finally:
        cover.set_cover_enabled(True, in_cell=True)
    assert table_of(got_pieces) == table_of(want_pieces)
    assert listed(got_flat) == listed(want_flat)
    assert (want_pieces is not None) == in_cell
    assert none_pieces is None and none_flat is cut
    tried = cover._cut_in_cells(receiver, table, cut, cover._partner_rows(other, core), op)
    want = base_cut_in_cells(receiver, table, cut, base_partner_rows(other, core), op)
    assert len(tried) == len(want) and listed(tried.of_row) == listed(want.of_row)
    assert table_of(tried.queries) == table_of(want.queries)
    assert listed(tried.covered()) == listed(want.covered())


def cover_parts(layer):
    """A boolean's answer, its kept rows and its flat part, as comparable values."""
    if not isinstance(layer, cover.HierCoverLayer):
        return type(layer).__name__, _ours(layer)
    part = None if layer._cpart is None else _ours(layer._cpart)
    return type(layer).__name__, table_of(layer._ctable), part, _ours(layer)


@pytest.mark.parametrize("fixture", ["block", "tangled", "butted"])
@pytest.mark.parametrize("stored", [True, False])
@pytest.mark.parametrize("case", sorted(CASES))
def test_the_booleans_answer_as_with_the_reference_bodies(tmp_path, monkeypatch, case, stored, fixture):
    path = str(tmp_path / "layout.gds")
    written(path, fixture)
    ours, _theirs = CASES[case]

    def run():
        cover.set_cover_enabled(True, stored_partner=stored)
        try:
            _layout, reads = _open(path)
            return cover_parts(ours(reads))
        finally:
            cover.set_cover_enabled(True, stored_partner=True)

    with monkeypatch.context() as patch:
        for name, body in (("_leaf_rows", base_leaf_rows), ("_partner_rows", base_partner_rows),
                           ("_cut_in_cells", base_cut_in_cells), ("_resolve_in_cells", base_resolve_in_cells),
                           ("_cover_operands", base_cover_operands), ("_flat_leg", base_flat_leg)):  # loop-ok
            patch.setattr(cover, name, body)
        want = run()
    assert run() == want
