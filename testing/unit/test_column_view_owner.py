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
"""A column view keeps the engine memory it views alive.

A read layer's columns are zero-copy views of the engine's buffers. A
bare view taken from one -- ``layer.x`` held after the layer and its
layout are dropped -- used to keep nothing alive: the layout freed its
database and the view read whatever the heap put there next. The view now
holds the memory's owner through its ``base``, so it reads the values it
was taken with for as long as it lives.
"""

import gc
import weakref

import klayout.db as kdb
import numpy as np
import pytest

import davinci


def _write(tmp_path, squares):
    """``squares`` unit boxes on 1/0, and one on 2/0, in one cell."""
    ly = kdb.Layout()
    ly.dbu = 0.001
    top = ly.create_cell("TOP")
    for i in range(squares):
        top.shapes(ly.layer(1, 0)).insert(
            kdb.Box(i * 400, 2000, i * 400 + 190, 2190))
    top.shapes(ly.layer(2, 0)).insert(kdb.Box(0, 0, 10, 10))
    path = str(tmp_path / f"views_{squares}.gds")
    ly.write(path)
    return path


def _bases(view):
    """Every object reachable from ``view`` through its holders.

    An array's ``base``, a memoryview's ``obj`` (the exporter), the
    exporter's ``owner`` (a read layer's LayerMemory), and that owner's
    ``memory``: the chain a view holds its memory through.
    """
    seen, at = [], view
    while at is not None and len(seen) < 16:
        seen.append(at)
        step = None
        for name in ("base", "obj", "owner", "memory"):
            step = getattr(at, name, None)
            if step is not None:
                break
        at = step
    return seen


@pytest.mark.parametrize("squares", [1, 200])
def test_a_view_outlives_its_layer_and_layout(tmp_path, squares):
    """Drop the layer and the layout, collect, allocate, read the view.

    Before the views held their memory this read heap garbage -- on one
    square, x ``[215839340, 0, 851570089, ...]`` for ``[0, 0, 190, 190]``
    and a ring size of 89 for 4.
    """
    path = _write(tmp_path, squares)
    layout = davinci.Layout(path)
    layer = layout.read_layer(1, 0)
    # The TYPE only: holding the owner itself would keep it alive.
    owner_type = type(layer.layout.memory)
    core = weakref.ref(layer.layout)
    views = [np.asarray(column) for column in (layer.x, layer.y, layer.sizes)]
    kept = [np.array(view, copy=True) for view in views]
    del layer, layout
    gc.collect()
    assert core() is None, "the layout outlived its last holder"
    # The heap hands freed blocks to the next allocations of their size.
    churn = [np.full(n, -7, dtype=np.int64) for n in range(1, 2000)]
    churn += [bytes(n) for n in range(1, 2000)]
    for view, before in zip(views, kept):
        assert np.array_equal(view, before), "the view's values changed"
        assert any(isinstance(obj, owner_type) for obj in _bases(view)), \
            "the memory's owner is not reachable from the view"
    del churn


def test_the_variant_columns_survive_a_later_read(tmp_path):
    """Take the variant table, read more layers, allocate, read it again.

    A layer read interns the identity variant of every cell it finds
    content in, so the variant registry grows and its vectors reallocate.
    The database stays alive, but the block a view of the old vector held
    is freed: before the table was copied, all 721 ``mag`` entries of the
    held view below read the churn's 12345.0 after the registry grew to
    1201 variants.
    """
    ly = kdb.Layout()
    ly.dbu = 0.001
    top = ly.create_cell("TOP")
    # 600 cells placed R90, their content spread over five layers, so each
    # later read adds the identity variants of its own cells.
    for c in range(600):
        cell = ly.create_cell(f"C{c}")
        cell.shapes(ly.layer(1 + c % 5, 0)).insert(kdb.Box(0, 0, 100, 100))
        top.insert(kdb.CellInstArray(cell.cell_index(),
                                     kdb.Trans(kdb.Trans.R90, c * 1000, 0)))
    path = str(tmp_path / "variants_grow.gds")
    ly.write(path)

    layout = davinci.Layout(path)
    core = layout.core
    first = layout.read_layer(1, 0)
    held = core.cell_trans_columns()
    kept = {k: np.array(v, copy=True) for k, v in held.items()}
    later = [layout.read_layer(k, 0) for k in range(2, 6)]
    grown = core.cell_trans_columns()
    assert len(grown["mag"]) > len(held["mag"]), \
        "the later reads added no variant; the case tests nothing"
    churn = [np.full(n, 12345.0) for n in range(1, 4000)]
    for key, before in kept.items():
        assert np.array_equal(held[key], before), \
            f"the held {key} column changed when the registry grew"
        # The grown table starts with the held one: variants are appended.
        assert np.array_equal(grown[key][:len(before)], before)
    del churn, first, later
