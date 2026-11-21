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
"""A join of two deep reads stays in their cells, so the boolean over it stays deep.

``a.join(b)`` of two deep reads (or of a deep read and an empty layer) is
both sides' stored rows, each in its own cell's frame -- 1.2.0's rule
(``_deep_pair_wanted(..., empty_ok=True)``). Answered as the route's flat rows
instead, the ``-`` after it merged the whole join flat (the IHP cont table's
``act_nsram.join(activ_mask) - digibnd_drw``). The deep pair's floor and the
lift's copy count are 0 so this small layout takes the deep forms; every
answer is checked against KLayout.
"""

import klayout.db as kdb
import pytest

import davinci
import davinci._cppcmds as cppcmds
from davinci import _cppresolve, _port_p2_cmds
from davinci.settings import settings

pytestmark = pytest.mark.host

KEYS = ((1, 0), (2, 0), (3, 0), (9, 0))


@pytest.fixture(autouse=True)
def _deep_cpp_route(monkeypatch):
    """Deep, on a CPU run, the deep forms' floors at 0."""
    monkeypatch.setattr(settings, "mode", "deep")
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(cppcmds, "_DEEP_PAIR_FLAT_FLOOR", 0)
    monkeypatch.setattr(_cppresolve, "LIFT_MIN_COPIES", 0)


def _write(path):
    """A leaf with three layers placed 4 x 4; 9/0 is absent."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    leaf = layout.create_cell("L")
    leaf.shapes(layout.layer(1, 0)).insert(kdb.Box(0, 0, 1000, 1000))
    leaf.shapes(layout.layer(2, 0)).insert(kdb.Box(800, 0, 1800, 600))
    leaf.shapes(layout.layer(3, 0)).insert(kdb.Box(900, 300, 1200, 1300))
    top = layout.create_cell("TOP")
    top.insert(kdb.CellInstArray(leaf.cell_index(), kdb.Trans(), kdb.Vector(3000, 0), kdb.Vector(0, 3000), 4, 4))
    layout.write(path)
    return path


def _klayout(path):
    """KLayout's flat regions of the four layers; the layout is returned too, kept alive beside them."""
    layout = kdb.Layout()
    layout.read(path)
    top = layout.top_cell()
    return layout, [kdb.Region(top.begin_shapes_rec(layout.layer(*key))) for key in KEYS]


def _flat_area(layer):
    return int(layer.area().value)


def _reads(path):
    layout = davinci.Layout(path)
    return [layout.read_layer(*key) for key in KEYS]


def test_a_join_of_deep_reads_keeps_their_cells(tmp_path):
    """The join holds both reads' stored rows (not the placed ones); its area is KLayout's."""
    path = _write(str(tmp_path / "array.gds"))
    a, b, _c, _nothing = _reads(path)
    joined = a.join(b)
    owner = joined._source
    assert owner is not None and owner._deep_rows, "the join was answered flat"
    assert owner.size == 2
    _kl, (ka, kb, _kc, _kn) = _klayout(path)
    assert _flat_area(joined) == (ka + kb).merged().area()


def test_a_deep_read_joined_to_an_empty_layer_is_the_read(tmp_path):
    """The join with an absent layer is the read's own stored rows."""
    path = _write(str(tmp_path / "array.gds"))
    a, _b, _c, nothing = _reads(path)
    joined = a.join(nothing)
    assert joined._source is not None and joined._source.size == 1
    _kl, regions = _klayout(path)
    assert _flat_area(joined) == regions[0].area()


def test_the_deep_join_takes_nothing_from_the_preserved_builders(tmp_path):
    """The join stays deep and the boolean over it is KLayout's area."""
    path = _write(str(tmp_path / "array.gds"))
    a, b, c, _nothing = _reads(path)
    joined = a.join(b)
    assert joined._source is not None and joined._source._deep_rows
    _kl, (ka, kb, kc, _kn) = _klayout(path)
    assert _flat_area(joined - c) == ((ka + kb) - kc).area()


def test_the_boolean_over_a_deep_join_stays_in_the_cells(tmp_path, monkeypatch):
    """``a.join(b) - c`` takes no flat boolean of the join; KLayout's area, piece for piece."""
    path = _write(str(tmp_path / "array.gds"))
    a, b, c, _nothing = _reads(path)

    def refused(*_args, **_kwargs):
        raise AssertionError("the join's flat merged region reached the boolean")

    monkeypatch.setattr(_port_p2_cmds, "_boolean_operands", refused)
    cut = a.join(b) - c
    _kl, (ka, kb, kc, _kn) = _klayout(path)
    assert _flat_area(cut) == ((ka + kb) - kc).area()
