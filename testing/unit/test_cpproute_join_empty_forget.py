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
"""A join with an empty layer outlives its operand's ``forget()`` (the C++ route, deep).

The route answers ``x.join(empty)`` of a deep READ in O(1), over the read's
own rows. For a GENERATED ``x`` (here the lift's answer to ``a & b``) the
same short-cut would view ``x``'s columns, which ``x.forget()`` releases:
the join's next reader raised "has been forgotten". The join of a
generated layer must be a layer of its own.

A 4 x 4 array of one cell (layer 1 and 2 squares overlapping, layer 9
absent), with the deep pair's floor and the lift's copy count at 0 so this
small layout takes the deep forms.

THE HOST IS THEIR SUBJECT (the C++ route computes on the host).
"""

import pytest

import davinci
import davinci._cppcmds as cppcmds
from davinci import _cppresolve
from davinci.settings import settings

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def _deep_cpp_route(monkeypatch):
    """Deep, on a CPU run, the deep forms' floors at 0.

    Yields
    ------
    None
        Nothing; the session's mode and device afterwards.
    """
    before = (settings.mode, settings.device)
    settings.mode, settings.device = "deep", "cpu"
    monkeypatch.setattr(cppcmds, "_DEEP_PAIR_FLAT_FLOOR", 0)
    monkeypatch.setattr(_cppresolve, "LIFT_MIN_COPIES", 0)
    yield
    settings.mode, settings.device = before


def _layout(path):
    """Write the 4 x 4 array of the module docstring and open it.

    Parameters
    ----------
    path : str
        The GDS file to write.

    Returns
    -------
    tuple of Layer
        Layers 1/0, 2/0 and the absent 9/0, read.
    """
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.dbu = 0.001
    leaf = layout.create_cell("L")
    leaf.shapes(layout.layer(1, 0)).insert(kdb.Box(0, 0, 1000, 1000))
    leaf.shapes(layout.layer(2, 0)).insert(kdb.Box(500, 500, 1500, 1500))
    top = layout.create_cell("TOP")
    top.insert(kdb.CellInstArray(leaf.cell_index(), kdb.Trans(),
                                 kdb.Vector(3000, 0), kdb.Vector(0, 3000), 4, 4))
    layout.write(path)
    opened = davinci.Layout(path)
    return tuple(opened.read_layer(n, 0) for n in (1, 2, 9))  # loop-ok: three layers


def _area(layer):
    """The layer's area in dbu^2, as an int."""
    return int(layer.area().value)


def test_forgetting_a_generated_operand_keeps_its_join(tmp_path):
    """x = a & b; y = x.join(empty); x.forget(): y still answers x's area."""
    a, b, empty = _layout(str(tmp_path / "array.gds"))
    assert cppcmds._deep_pair_wanted(a, b), "the fixture's pair takes the deep form"
    x = a & b
    y = x.join(empty)
    want = _area(x)
    assert want == 16 * 500 * 500
    x.forget()
    assert _area(y) == want


def test_a_read_joined_to_an_empty_layer_is_the_read(tmp_path):
    """y = a.join(empty) keeps a's rows; forgetting y leaves a whole."""
    a, _b, empty = _layout(str(tmp_path / "array.gds"))
    y = a.join(empty)
    assert _area(y) == _area(a) == 16 * 1000 * 1000
    y.forget()
    assert _area(a) == 16 * 1000 * 1000
