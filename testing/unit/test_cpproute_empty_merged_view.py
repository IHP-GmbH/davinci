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
"""The merged view of an EMPTY route layer, once its rows are read.

On the C++ route ``merged()`` answers a view over the receiver's merged
region and builds its rows (the merged polygons) only when they are
first read. The merge of an empty layer is the layer itself, and building
the view's rows copied every slot of that answer onto the view -- among
them the receiver's ``_mview``, which IS the view. The view became its own
merged-view owner, and the next selection of the receiver walked that
owner chain without end: ``RecursionError`` in ``_cpp_view_owner``.

Seen on two GF180 unit layouts (drc_bjt, dualgate), a serial full-deck run
on the C++ route: PL.11, ``v5_xtor.not_interacting(dualgate | otp_mk)``,
after an earlier rule had read the rows of ``v5_xtor.merged()``.
"""

import klayout.db as kdb
import pytest

import davinci
from davinci import cpproute


@pytest.fixture
def cpp_route():
    """The C++ route for one test, whatever the session's route is."""
    try:
        yield
    finally:
        pass


def _write(tmp_path):
    """Layer 2/0 holds two boxes; layer 1/0 holds nothing at all."""
    ly = kdb.Layout()
    ly.dbu = 0.001
    top = ly.create_cell("TOP")
    top.shapes(ly.layer(2, 0)).insert(kdb.Box(0, 0, 100, 100))
    top.shapes(ly.layer(2, 0)).insert(kdb.Box(300, 0, 400, 100))
    ly.layer(1, 0)
    path = str(tmp_path / "empty_view.gds")
    ly.write(path)
    return path


def _slot(layer, name):
    """A slot read without materialising anything."""
    try:
        return object.__getattribute__(layer, name)
    except AttributeError:
        return None


def test_an_empty_layers_view_is_not_its_own_owner(tmp_path, cpp_route):
    """Read the rows of ``empty.merged()``, then select from ``empty``.

    Before the fix the view's ``_mview`` was the view itself after its rows
    were read, and the selection raised RecursionError.
    """
    layout = davinci.Layout(_write(tmp_path))
    empty = layout.read_layer(1, 0)
    other = layout.read_layer(2, 0)
    view = empty.merged()
    assert isinstance(view, cpproute.CppLayer), \
        "the route answered no native merged view; the case tests nothing"
    assert int(view.sizes.numel() if hasattr(view.sizes, "numel")
               else len(view.sizes)) == 0          # reads the view's rows
    assert int(empty.not_interacting(other).size) == 0
    assert int(empty.interacting(other).size) == 0
    assert int(other.not_interacting(view).size) == 2
    assert _slot(view, "_mview") is not view


@pytest.mark.parametrize("command", [
    "inside", "interacting", "not_interacting", "not_outside", "outside"])
def test_keyword_selector_reads_deferred_merged_facts(tmp_path, cpp_route, command):
    """Native keyword selections retain their owner's facts through GC."""
    import gc
    import weakref

    drawing = kdb.Layout()
    drawing.dbu = 0.001
    top = drawing.create_cell("TOP")
    top.shapes(drawing.layer(1, 0)).insert(kdb.Box(0, 0, 100, 100))
    top.shapes(drawing.layer(1, 0)).insert(kdb.Box(300, 0, 400, 100))
    top.shapes(drawing.layer(2, 0)).insert(kdb.Box(-10, -10, 110, 110))
    path = str(tmp_path / "keyword_facts.gds")
    drawing.write(path)
    layout = davinci.Layout(path)
    first, second = layout.read_layer(1, 0), layout.read_layer(2, 0)
    result = getattr(first, command)(other=second)
    owner = _slot(first, "_mview")
    assert isinstance(owner, cpproute.CppLayer)
    owner_ref = weakref.ref(owner)
    del owner
    gc.collect()
    assert int(result.size) == 1
    assert result.polygon_array.ortho.tolist() == [True]
    assert result.polygon_array.ring.tolist() == [False]
    del result, first
    gc.collect()
    assert owner_ref() is None


def test_hollow_polygon_facts_survive_materialisation(tmp_path, cpp_route):
    """A generated polygon also transfers facts away from its temporary owner."""
    import gc

    layout = davinci.Layout(_write(tmp_path))
    result = layout.read_layer(2, 0).sized(0.01)
    assert isinstance(result, cpproute.CppLayer) and result._cpp_hollow()
    columns = result.polygon_array
    gc.collect()
    assert columns.ortho.tolist() == [True, True]
    assert columns.ring.tolist() == [False, False]
