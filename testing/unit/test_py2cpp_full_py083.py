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
"""The cover boolean and the cover layer against the reference bodies (67173255).

``HierCoverLayer.net_stored_rows`` hands the cover's stored rows to the net extraction: it widened
an int32 table beside a part past int32 and cast the variants to uint32 in NumPy; both casts now
run natively (``port_netstack_int64``, ``port_netstack_uint32``: astype's answers, one pass each,
for every value that fits; a variant outside uint32, which astype wrapped, is refused by name).
``cover_boolean``, ``over``, the lazily built ``_handle``, ``_cover_region``, ``_cpp_hollow`` and
``net_rows`` route between compiled calls and stay interface. Each body is compared with its
67173255 body, copied verbatim: the stored rows of covers with and without a flat part, int32 and
int64 tables, a part past int32 (the widening), a variant past uint32 (refused); the rows the
connectivity reads; the nets of the wired block; and the public booleans with the reference
bodies in place, the native casts seen to run.
"""
import numpy as np
import pytest

from davinci import _cpphier as hier, _cpphier_cover as cover, _kernel
from davinci.cpproute import CppLayer, _key
from test_cpphier_cover import (ACTIV, CASES, NWELL, PSD, _block, _cpp_route, _nets_of, _ours, _open,  # noqa: F401
                                _tangled, _wired)
from test_py2cpp_full_py078 import base_joined_tables, base_table

pytestmark = pytest.mark.host


def base_net_stored_rows(self, top_variant):
    """``HierCoverLayer.net_stored_rows`` at 67173255, verbatim (its tables built by the reference bodies)."""
    table = self._ctable
    if self._cpart is not None and not self._cpart.is_empty():
        px, py, psizes = CppLayer.adopt(self._cpart)._cpp_stream()
        n = np.asarray(psizes).shape[0]
        part = base_table(np.asarray(px), np.asarray(py), psizes,
                          _kernel.p7_constant(n, 0), _kernel.p7_constant(n, top_variant))
        if _kernel.p7_stream_needs_wide(part["x"], part["y"], table["x"].dtype == np.int64):
            table = base_table(table["x"].astype(np.int64), table["y"].astype(np.int64),
                               table["sizes"], table["cell"], table["owner"])
        table = base_joined_tables(table, part)
    return (table["x"], table["y"], table["starts"], table["sizes"],
            table["owner"].astype(np.uint32))


def base_net_rows(self):
    """``HierCoverLayer.net_rows`` at 67173255, verbatim."""
    streams = [cover._table_rings(self._ccore, self._ctable)]
    if self._cpart is not None:
        x, y, sizes = CppLayer.adopt(self._cpart)._cpp_stream()
        streams.append((sizes, x, y))
    sizes, x, y = cover._joined_streams(streams)
    rows = _kernel.Region.from_rings(_key(self), x, y, sizes, merge=False)
    return CppLayer.born("polygon", self, rows, False)


def base_cover_region(self):
    """``HierCoverLayer._cover_region`` at 67173255, verbatim."""
    from davinci.cpproute import region_of

    mine = cover._table_region(self, self._ccore, self._ctable, log=False)
    if self._cpart is None:
        return mine
    held = region_of(self._cpart)
    if held.is_empty():
        return mine
    return held if mine.is_empty() else mine.boolean(held, "or")


def base_cover_boolean(layer, other, op):
    """``cover_boolean`` at 67173255, verbatim."""
    from davinci.placement import layout_tree

    if op not in ("not", "and") or not (hier._ENABLED[0] and cover._COVER[0]):
        return None
    start = cover._cover_operands(layer)
    if start is None or not cover._usable_partner(layer, other):
        return None
    core, table, part, audit = start
    regions = cover._stored_partner(layer, other)
    if regions is None:
        regions = cover._partner_regions(other, op)
    if regions is None:
        return None
    if not regions:
        regions = [_kernel.Region.empty(_key(layer))]
    relation, bits = cover._rows_related(core, table, regions, audit)
    if bits is None:
        return None
    stay = cover._INSIDE if op == "and" else cover._OUTSIDE
    cut = _kernel.p7_bit_rows(bits, 4)
    pieces, flat = cover._resolve_in_cells(layer, core, table, cut, other, relation, op)
    del relation  # its grids (and an index built for it) go before the flat leg
    if _kernel.p7_flat_share_exceeded(layout_tree(core).multiplicity(), table["cell"],
                                      flat, hier.MAX_FLAT_SHARE):
        hier._refuse(layer, "cover boolean: most goes flat")
        return None
    kept = cover._take(table, _kernel.p7_bit_rows(bits, stay))
    if pieces is not None:
        kept = cover._joined_tables(kept, pieces)
    hier._ANSWERED["cover " + op] += 1
    hier._ANSWERED["cover rows flat"] += int(flat.size)
    hier._ANSWERED["cover rows in cells"] += int(cut.size - flat.size)
    return cover.HierCoverLayer.over(layer, core, kept,
                                     cover._flat_leg(layer, core, cover._take(table, flat), part, regions, op))


def listed(column):
    array = np.asarray(column)
    return str(array.dtype), array.tolist()


def box_part(like, x0, y0, x1, y1):
    """A flat part of one box, at any coordinate."""
    x = np.array([x0, x0, x1, x1], dtype=np.int64)
    y = np.array([y0, y1, y1, y0], dtype=np.int64)
    return CppLayer.born("polygon", like, _kernel.Region.from_rings(_key(like), x, y, np.array([4], dtype=np.int64)))


def covers(reads):
    """Covers with a part and without one, int32 and int64 tables, a part past int32, a wrapping variant."""
    answer = reads[ACTIV] - reads[PSD]
    assert isinstance(answer, cover.HierCoverLayer) and answer._cpart is not None
    core, table = answer._ccore, answer._ctable
    wide = cover._table(table["x"].astype(np.int64), table["y"].astype(np.int64), table["sizes"],
                        table["cell"], table["owner"])
    wrapped = cover._table(table["x"], table["y"], table["sizes"], table["cell"],
                           np.asarray(table["owner"]) + (1 << 32))
    return {"answer": answer,
            "no part": cover.HierCoverLayer.over(answer, core, table, None),
            "wide": cover.HierCoverLayer.over(answer, core, wide, answer._cpart),
            "past int32": cover.HierCoverLayer.over(answer, core, table, box_part(answer, 0, 0, 3 << 30, 100)),
            "past int32, wide": cover.HierCoverLayer.over(answer, core, wide, box_part(answer, 0, 0, 3 << 30, 100)),
            "empty part": cover.HierCoverLayer.over(answer, core, table, answer - answer),
            "wrapped variant": cover.HierCoverLayer.over(answer, core, wrapped, answer._cpart)}


@pytest.mark.parametrize("fixture", ["block", "tangled"])
def test_the_stored_rows_match_the_reference(tmp_path, monkeypatch, fixture):
    path = str(tmp_path / "layout.gds")
    (_block(path, butted=1000) if fixture == "block" else _tangled(path))
    _layout, reads = _open(path)
    native, calls = _kernel.port_netstack_uint32, []
    monkeypatch.setattr(_kernel, "port_netstack_uint32", lambda values, **kw: calls.append(1) or native(values, **kw))
    for name, layer in covers(reads).items():  # loop-ok: the covers
        before = len(calls)
        if name == "wrapped variant":
            # astype wrapped a variant past uint32; the native cast refuses it, naming the column
            with pytest.raises(OverflowError, match="^owner holds a value outside uint32$"):
                layer.net_stored_rows(7)
            assert len(calls) == before + 1, name
            continue
        got, want = layer.net_stored_rows(7), base_net_stored_rows(layer, 7)
        assert [listed(c) for c in got] == [listed(c) for c in want], name  # loop-ok: five columns
        assert len(calls) == before + 1, name
        assert got[0].dtype == (np.int64 if "past int32" in name or name.endswith("wide") else got[0].dtype)
        if layer._cpart is None:
            assert got[0] is layer._ctable["x"], name  # no part: the table's own vertices


@pytest.mark.parametrize("fixture", ["block", "tangled"])
def test_the_net_rows_and_region_match_the_reference(tmp_path, fixture):
    path = str(tmp_path / "layout.gds")
    (_block(path, butted=1000) if fixture == "block" else _tangled(path))
    _layout, reads = _open(path)
    for name, layer in covers(reads).items():  # loop-ok: the covers
        if name.startswith("past int32") or name == "wrapped variant":
            continue  # a synthetic part or variant the flat merge does not read
        assert _ours(layer.net_rows()) == _ours(base_net_rows(layer)), name
        got, want = layer._cover_region(), base_cover_region(layer)
        assert [listed(c) for c in got.rings()] == [listed(c) for c in want.rings()], name  # loop-ok: three
        assert layer._cpp_hollow()


@pytest.mark.parametrize("cover_on", [True, False])
def test_the_nets_match_the_reference(tmp_path, monkeypatch, cover_on):
    path = str(tmp_path / "wired.gds")
    _wired(path)
    with monkeypatch.context() as patch:
        patch.setattr(cover.HierCoverLayer, "net_stored_rows", base_net_stored_rows)
        patch.setattr(cover.HierCoverLayer, "net_rows", base_net_rows)
        want, _n = _nets_of(path, cover_on)
    got, n_activ = _nets_of(path, cover_on)
    cover.set_cover_enabled(True)
    assert got == want
    assert isinstance(n_activ, cover.HierCoverLayer) == cover_on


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
        patch.setattr(cover, "cover_boolean", base_cover_boolean)
        patch.setattr(cover.HierCoverLayer, "_cover_region", base_cover_region)
        want = run()
    assert run() == want


def test_the_cover_layer_state_matches_the_reference(tmp_path):
    path = str(tmp_path / "block.gds")
    _block(path, butted=1000)
    _layout, reads = _open(path)
    for op in ("and", "not"):  # loop-ok: both booleans
        got = cover.cover_boolean(reads[ACTIV], reads[NWELL], op)
        want = base_cover_boolean(reads[ACTIV], reads[NWELL], op)
        assert type(got) is type(want)
        if isinstance(want, cover.HierCoverLayer):
            assert {k: listed(v) for k, v in got._ctable.items()} == {k: listed(v) for k, v in want._ctable.items()}
            assert hier._HANDLE_SLOT.__get__(got, CppLayer) is None  # the merged region not built
            assert _ours(got) == _ours(want)
            assert hier._HANDLE_SLOT.__get__(got, CppLayer) is not None  # built on its first read
    assert cover.cover_boolean(reads[ACTIV], reads[NWELL], "or") is None
    assert base_cover_boolean(reads[ACTIV], reads[NWELL], "or") is None
