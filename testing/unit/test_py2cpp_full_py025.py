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
"""Flatten's one-call copy of the projected columns into engine storage."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

import _gdsgen
import _layoutgen
from davinci import _kernel, _port_p8_cmds as commands
from davinci.layout import Layout
from davinci.settings import settings

pytestmark = pytest.mark.host

SQUARE = [(0, 0), (1000, 0), (1000, 1000), (0, 1000)]


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


# ------------------------------------------------- the 67173255 body, as the oracle

def old_flatten_layer(layer):
    from davinci.placement import _memory_box_bytes, layout_tree

    layer._check()
    if layer._lay_type not in ("polygon", "polygon_ref"):
        raise TypeError("flatten() needs a polygon layer")
    x, y, sizes, offsets = layer._host_row_vertices()
    sources = None
    if not commands.is_flat_rows(layer):
        tree = layout_tree(layer._layout)
        projected = tree.expand(
            x, y, offsets[:-1], sizes, layer.polygon_array.cell_trans_id,
            threads=settings.threads or 1, host=True,
            with_source=layer._props is not None, budget=_memory_box_bytes())
        sizes, x, y = projected[:3]
        sources = projected[3] if len(projected) == 4 else None
        x, y, sizes = (_kernel.facade_column(c) for c in (x, y, sizes))
    out = commands.flat_owner(layer, x, y, sizes)
    out._props = _kernel.facade_props(layer._props, sources)
    commands.retain_read_lifetime(out)
    return out


# ------------------------------------------------- real layouts

@pytest.fixture(scope="module")
def layouts(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("py025"))
    child = _gdsgen.structure("CHILD", _gdsgen.boundary(1, 0, SQUARE))

    def row(n):
        return b"".join(_gdsgen.boundary(1, 0, [(x + 4000 * i, y) for x, y in SQUARE]) for i in range(n))
    placed = _gdsgen.sref("CHILD", 100_000, 0) + _gdsgen.sref("CHILD", 200_000, 0)
    files = {
        "flat": _gdsgen.structure("FLAT", row(3)),
        "deep": child + _gdsgen.structure("TOP", b"".join(
            _gdsgen.sref("CHILD", 9000 * i, 0) for i in range(10))),
        "above": child + _gdsgen.structure("TOP", row(18) + placed),
    }
    return {name: _layoutgen.write(os.path.join(root, f"{name}.gds"), _gdsgen.library(cells))
            for name, cells in files.items()}


def rings(layer):
    x, y, sizes, _ = layer._host_row_vertices()
    return [np.asarray(column) for column in (x, y, sizes)]


@pytest.mark.parametrize("name", ["flat", "deep", "above"])
def test_flatten_answers_as_the_old_body(layouts, name):
    layer = Layout(layouts[name]).read_layer(1, 0)
    new, old = commands.flatten_layer(layer), old_flatten_layer(layer)
    assert new.size == old.size
    for got, want in zip(rings(new), rings(old)):
        assert got.dtype == want.dtype and np.array_equal(got, want)


def test_flatten_keeps_the_coordinate_width_and_the_row_count(layouts):
    layer = Layout(layouts["deep"]).read_layer(1, 0)
    flat = commands.flatten_layer(layer)
    x, y, sizes = rings(flat)
    assert flat.size == 10 and x.dtype == y.dtype == layer._host_row_vertices()[0].dtype
    assert sizes.tolist() == [4] * 10


def test_flatten_refuses_a_non_polygon_layer(layouts):
    layer = SimpleNamespace(_check=lambda: None, _lay_type="edge")
    with pytest.raises(TypeError, match=r"flatten\(\) needs a polygon layer"):
        commands.flatten_layer(layer)


# ------------------------------------------------- owned columns

@pytest.mark.parametrize("dtype", ["int32", "int64", "uint8", "uint32", "bool"])
def test_own_columns_keep_the_type_and_the_values(dtype):
    base = (np.arange(12) % 2 if dtype == "bool" else np.arange(12)).astype(dtype)
    columns = [base, base[::2], base[:0]]
    got = _kernel.flat_own_columns(*columns)
    assert len(got) == 3
    for column, want in zip(got, columns):
        old = _kernel.facade_column(want)
        assert column.dtype == old.dtype == want.dtype and np.array_equal(column, want)
    assert _kernel.flat_own_columns() == ()


def test_own_columns_do_not_alias_the_input():
    source = np.arange(8, dtype=np.int32)
    (copy,) = _kernel.flat_own_columns(source)
    source[:] = 0
    assert copy.tolist() == list(range(8))
