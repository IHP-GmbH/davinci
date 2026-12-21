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
"""Frame resolution, retained halo maps and source admission."""
from types import SimpleNamespace

import numpy as np
import pytest

import _gdsgen as g
from davinci import _cppresolve, _kernel
from davinci.placement import host_plan
from test_py2cpp_full_py052 import box, cpu, layout  # noqa: F401

pytestmark = pytest.mark.host


def _rows(layer):
    x, y, counts, offsets = layer._host_row_vertices()
    return [np.column_stack((x[i:i + n], y[i:i + n])).astype(np.int64) for n, i in zip(counts, offsets)]


def _expected(layer, dx, dy, d, mirror):
    """Project the one child occurrence and group boxes touching at the supplied halo."""
    plan = host_plan(layer._layout)
    top = plan["top"]
    cells = plan["cell_of"][layer.polygon_array.cell_trans_id]
    rings = _rows(layer)
    images = []
    for ring, cell in zip(rings, cells):
        if cell == top:
            images.append(ring)
        elif mirror:
            # Quarter turn after reflection swaps x and y. Reverse the reflected contour.
            images.append(ring[::-1, ::-1] + [dx, dy])
        else:
            images.append(ring + [dx, dy])
    pairs = []
    groups = list(range(len(rings)))
    for b, right in enumerate(images):
        for a, left in enumerate(images[:b]):
            if np.all(np.maximum(left.min(0), right.min(0)) <= np.minimum(left.max(0), right.max(0)) + d):
                pairs.append((a, b))
                old, new = max(groups[a], groups[b]), min(groups[a], groups[b])
                groups = [new if group == old else group for group in groups]
    arrived, moved = [], []
    for group in sorted(set(groups)):
        ids = [i for i, v in enumerate(groups) if v == group]
        frame = top if any(cells[i] == top for i in ids) else cells[ids[0]]
        for i in ids:
            item = (rings[i] if cells[i] == frame else images[i], frame, i)
            (arrived if cells[i] == frame else moved).append(item)
    ordered = arrived + moved
    coords = np.concatenate([r for r, _, _ in ordered]) if ordered else np.empty((0, 2), np.int64)
    meta = ([len(r) for r, _, _ in ordered], [c for _, c, _ in ordered], [i for _, _, i in ordered])
    return sorted(pairs), (coords[:, 0].astype(layer.x.dtype), coords[:, 1].astype(layer.y.dtype),
                           *(np.asarray(col, dtype=np.int64) for col in meta))


@pytest.mark.parametrize("d", [0, 1, 4])
@pytest.mark.parametrize("scene", ["empty", "one", "duplicates", "mirror"])
def test_halo_and_resolve(tmp_path, d, scene):
    mirror = scene == "mirror"
    leaf = box(2, 1, 1, 3, 3) if scene == "empty" else box(1, 1, 1, 3, 3)
    top = g.sref("LEAF", 10, 2, angle=90 if mirror else 0, reflect=mirror)
    if scene in ("duplicates", "mirror"):
        top += box(1, 14, 4, 20, 8) * 2
    opened = layout(tmp_path, leaf, top)
    source = (opened if mirror else opened.core).read_layer(1, 0)
    expected_pairs, expected = _expected(source, 10, 2, d, mirror)
    first, second, lattice = _cppresolve.halo_pairs(source, d, exact=(d == 0))
    assert first.dtype == second.dtype == lattice.dtype == np.int64
    assert list(zip(first.tolist(), second.tolist())) == expected_pairs
    assert lattice.shape == (0, 3)
    for owned in (False, True):
        answer = _cppresolve.resolved(source, d, owned=owned)
        assert answer is not None
        for i, (field, want) in enumerate(zip(answer, expected)):
            if owned:
                assert isinstance(field, _kernel._PinnedColumn)
                field = field.export()
            assert field.dtype == want.dtype and field.flags.writeable == (not owned or i < 2)
            np.testing.assert_array_equal(field, want)


def test_retained_branches_and_check_sources(tmp_path):
    leaf = box(1, 0, 0, 4, 3)
    top = g.sref("LEAF", 100, 0, angle=45) + box(2, 0, 0, 3, 4)
    scene = layout(tmp_path, leaf, top)
    bent, regular = scene.read_layer(1), scene.read_layer(2)
    for read in (bent, regular):
        assert _cppresolve.check_source(read) is read._source
        assert _cppresolve.check_source(read._source) is read._source
    assert _cppresolve.check_source(1) is None and _cppresolve.check_source(None) is None
    for read, expected in ((bent, False), (regular, True)):
        public = _cppresolve.operand_plan(read)
        pinned = _cppresolve.operand_plan(read, owned=True)
        assert public["_regular"] is pinned["_regular"] is expected
        host = host_plan(read._layout)
        keep = np.isin(host["s_ref_cell"], host["cell_of"][read.polygon_array.cell_trans_id])
        for key in ("s_ref_cell", "s_parent", "s_dx", "s_dy", "s_ref_ct"):
            np.testing.assert_array_equal(public[key], host[key][keep])
            np.testing.assert_array_equal(pinned[key].export(), public[key])
    assert not _cppresolve.operand_plan(regular, bent)["_regular"]
    assert _cppresolve.halo_pairs(bent, 0) is None and _cppresolve.resolved(bent, 1) is None
    pairs = _cppresolve.halo_pairs(regular, 0)
    assert [p.shape for p in pairs] == [(0,), (0,), (0, 3)]
    assert _cppresolve.resolved(regular, 0)[4].tolist() == [0]


def test_absent_and_first_error(monkeypatch):
    assert _cppresolve.resolved(object(), -1) is None
    assert _cppresolve.resolved(SimpleNamespace(_layout=None), 0) is None
    with pytest.raises(ValueError) as exc:
        _cppresolve.resolved(object(), "invalid")
    assert type(exc.value) is ValueError and str(exc.value) == "invalid literal for int() with base 10: 'invalid'"
    x = np.zeros(1, np.int32)
    layer = SimpleNamespace(_layout=object(), polygon_array=SimpleNamespace(cell_trans_id=[2]),
                            _host_row_vertices=lambda: (x, x, [1], np.array([0, 1])))
    monkeypatch.setattr(_cppresolve, "operand_plan", lambda *a, **kw: dict(vq=[0], vm=[0], cell_of=[0]))
    monkeypatch.setattr(_cppresolve, "halo_pairs", lambda *a, **kw: ([1], [], []))
    with pytest.raises(IndexError) as exc:
        _cppresolve.resolved(layer, 0)
    assert type(exc.value) is IndexError and str(exc.value) == "row outside column"
