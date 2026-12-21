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
"""The cover route's row tables and placed partners against the reference bodies (67173255).

``_table`` normalises a row table's columns and ``_PlacedRings`` a partner's ring sizes. Their
int64 casts now run natively (``port_netstack_int64``: the input itself when it is int64 already,
one native widening pass otherwise) where the base cast in NumPy. The joins of tables and streams,
the read's table, the placed images, the merged region, the placements' index and the relation
route between compiled calls and stay interface. Each body is compared with its 67173255 body,
copied verbatim, on int32 and int64 vertices; uint32, int32 and int64 counts, cells and owners;
lists; empty tables; the int32 and uint32 limits; and refused columns (same error, same order).
A uint64 cell or owner past int64, which the base's cast wrapped, is refused naming its column.
The public booleans of the cover tests answer the same with the reference bodies in place, and the
native cast is seen to run.
"""
import numpy as np
import pytest

from davinci import _cpphier, _cpphier_cover as cover, _kernel
from test_cpphier_cover import (CASES, _block, _cpp_route, _ours, _open, _tangled)  # noqa: F401 -- the route fixture

pytestmark = pytest.mark.host


def base_table(x, y, sizes, cell, owner):
    """``_table`` at 67173255, verbatim."""
    sizes = np.asarray(sizes, dtype=np.int64)
    return {"x": np.ascontiguousarray(x), "y": np.ascontiguousarray(y), "sizes": sizes,
            "cell": np.asarray(cell, dtype=np.int64), "owner": np.asarray(owner, dtype=np.int64),
            "starts": _kernel.p7_starts(sizes)}


def base_placed_rings_init(self, sizes, x, y, source=None):
    """``_PlacedRings.__init__`` at 67173255, verbatim."""
    self.sizes, self.x, self.y = np.asarray(sizes, dtype=np.int64), np.asarray(x), np.asarray(y)
    self._source = source


def base_read_table(read):
    """``_read_table`` at 67173255, verbatim (its table built by the reference body)."""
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
    return base_table(rows["x"], rows["y"], rows["sizes"], rows["cell"], np.asarray(owner))


def base_joined_tables(first, second):
    """``_joined_tables`` at 67173255, verbatim (its table built by the reference body)."""
    wide = first["x"].dtype != np.int32
    return base_table(_kernel.p7_concat((first["x"], second["x"]), wide=wide),
                      _kernel.p7_concat((first["y"], second["y"]), wide=wide),
                      _kernel.p7_concat((first["sizes"], second["sizes"])),
                      _kernel.p7_concat((first["cell"], second["cell"])),
                      _kernel.p7_concat((first["owner"], second["owner"])))


def same_column(got, want):
    """Equal values and dtype, and a copy exactly where the reference copies."""
    assert got.dtype == want.dtype and got.shape == want.shape
    assert got.tolist() == want.tolist()


def same_table(got, want, inputs=None):
    assert sorted(got) == sorted(want)
    for key in want:  # loop-ok: six columns
        same_column(got[key], want[key])
    for key, value in (inputs or {}).items():  # loop-ok: the inputs
        assert (got[key] is value) == (want[key] is value), key


def columns(xy, counts, rows=3):
    """A small table's inputs: ``rows`` boxes at the vertex width ``xy`` and the counts ``counts``."""
    boxes = np.array([[i * 10, 0, i * 10 + 5, 5] for i in range(rows)], dtype=np.int64).reshape(-1, 4)
    x, y, sizes = _kernel.p7_box_rings(boxes)
    return (np.asarray(x).astype(xy), np.asarray(y).astype(xy), np.asarray(sizes).astype(counts),
            np.arange(rows, dtype=counts), np.arange(rows, dtype=counts) + 2)


@pytest.mark.parametrize("xy", [np.int32, np.int64])
@pytest.mark.parametrize("counts", [np.uint32, np.int32, np.int64, np.uint8])
@pytest.mark.parametrize("rows", [0, 1, 3])
def test_a_table_matches_the_reference(xy, counts, rows):
    x, y, sizes, cell, owner = columns(xy, counts, rows)
    inputs = {"x": x, "y": y, "sizes": sizes, "cell": cell, "owner": owner}
    same_table(cover._table(x, y, sizes, cell, owner), base_table(x, y, sizes, cell, owner), inputs)


def test_a_table_at_the_limits_and_from_lists():
    lo, hi = np.iinfo(np.int32).min, np.iinfo(np.int32).max
    x = np.array([lo, lo, hi, hi], dtype=np.int32)
    y = np.array([lo, hi, hi, lo], dtype=np.int32)
    owner = np.array([np.iinfo(np.uint32).max], dtype=np.uint32)
    same_table(cover._table(x, y, [4], [0], owner), base_table(x, y, [4], [0], owner))
    assert cover._table(x, y, [4], [0], owner)["owner"].tolist() == [2**32 - 1]
    past = np.array([2**63 + 5], dtype=np.uint64)  # the base's cast wrapped it to a negative id
    with pytest.raises(OverflowError, match="^cell holds a value outside int64$"):
        cover._table(x, y, (4,), past, past)
    with pytest.raises(OverflowError, match="^owner holds a value outside int64$"):
        cover._table(x, y, (4,), [0], past)
    top = np.array([2**63 - 1], dtype=np.uint64)
    same_table(cover._table(x, y, (4,), top, top), base_table(x, y, (4,), top, top))
    strided = np.arange(8, dtype=np.int64)[::2]
    same_table(cover._table(x, y, [4], strided[:1], strided[1:2]),
               base_table(x, y, [4], strided[:1], strided[1:2]))


@pytest.mark.parametrize("bad", ["sizes", "cell", "owner"])
def test_a_refused_column_fails_as_the_reference(bad):
    x, y, sizes, cell, owner = columns(np.int32, np.int64, 2)
    args = {"x": x, "y": y, "sizes": sizes, "cell": cell, "owner": owner}
    args[bad] = ["a", "b"]
    with pytest.raises(Exception) as want:
        base_table(**args)
    with pytest.raises(type(want.value)) as got:
        cover._table(**args)
    assert str(got.value) == str(want.value)


def test_negative_counts_fail_as_the_reference():
    x, y, sizes, cell, owner = columns(np.int32, np.int64, 2)
    sizes = np.array([5, -1], dtype=np.int64)
    with pytest.raises(Exception) as want:
        base_table(x, y, sizes, cell, owner)
    with pytest.raises(type(want.value)) as got:
        cover._table(x, y, sizes, cell, owner)
    assert str(got.value) == str(want.value)


@pytest.mark.parametrize("counts", [np.uint32, np.int32, np.int64])
def test_placed_rings_match_the_reference(counts):
    x, y, sizes, _cell, _owner = columns(np.int32, counts, 3)
    got = cover._PlacedRings(sizes, x, y, source="partner")
    want = cover._PlacedRings.__new__(cover._PlacedRings)
    base_placed_rings_init(want, sizes, x, y, source="partner")
    for key in ("sizes", "x", "y"):  # loop-ok: three columns
        same_column(getattr(got, key), getattr(want, key))
    assert (got.sizes is sizes) == (want.sizes is sizes)
    assert got.x is x and got.y is y and got._source == "partner"
    listed = cover._PlacedRings([4, 4, 4], x, y)
    same_column(listed.sizes, np.asarray([4, 4, 4], dtype=np.int64))


@pytest.mark.parametrize("xy", [np.int32, np.int64])
def test_joined_tables_match_the_reference(xy):
    first = cover._table(*columns(xy, np.int64, 2))
    second = cover._table(*columns(np.int32, np.uint32, 3))
    same_table(cover._joined_tables(first, second), base_joined_tables(first, second))
    streams = [(t["sizes"], t["x"], t["y"]) for t in (first, second)]  # loop-ok: two
    got = cover._joined_streams(streams)
    width = np.result_type(*[s[1].dtype for s in streams])  # loop-ok: operand metadata
    want = (_kernel.p7_concat([s[0] for s in streams]),  # loop-ok: operand columns
            _kernel.p7_concat([s[1] for s in streams], wide=width != np.int32),  # loop-ok: operands
            _kernel.p7_concat([s[2] for s in streams], wide=width != np.int32))  # loop-ok: operands
    for g, w in zip(got, want):  # loop-ok: three columns
        same_column(g, w)


@pytest.mark.parametrize("key", [(1, 0), (14, 0), (7, 21), (31, 0)])
def test_the_read_table_matches_the_reference(tmp_path, key):
    path = str(tmp_path / "tangled.gds")
    _tangled(path)
    _layout, reads = _open(path)
    got, want = cover._read_table(reads[key]), base_read_table(reads[key])
    assert (got is None) == (want is None)
    if want is not None:
        same_table(got, want)
        assert got["owner"].dtype == np.int64


@pytest.mark.parametrize("fixture", ["block", "tangled"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_the_booleans_answer_as_with_the_reference_bodies(tmp_path, monkeypatch, case, fixture):
    path = str(tmp_path / "layout.gds")
    if fixture == "block":
        _block(path, inv_well=True)  # every case answers as a cover (test_cpphier_cover)
    else:
        _tangled(path)  # the partner related as its placed images
    ours, _theirs = CASES[case]

    def run():
        _layout, reads = _open(path)
        got = ours(reads)
        return type(got).__name__, _ours(got)

    with monkeypatch.context() as patch:
        patch.setattr(cover, "_table", base_table)
        patch.setattr(cover._PlacedRings, "__init__", base_placed_rings_init)
        want = run()
    native, calls = _kernel.port_netstack_int64, []

    def counted(*args, **kwargs):
        calls.append(1)
        return native(*args, **kwargs)

    monkeypatch.setattr(_kernel, "port_netstack_int64", counted)
    placed = _cpphier.route_counts()["hier"].get("cover partner placed", 0)
    assert run() == want
    assert calls, "the native cast did not run"
    if fixture == "block":
        assert want[0] == "HierCoverLayer"
    elif want[0] == "HierCoverLayer":
        assert _cpphier.route_counts()["hier"].get("cover partner placed", 0) > placed
