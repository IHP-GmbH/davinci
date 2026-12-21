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
"""Exact edge generation conventions against the in-process module."""

import klayout.db as db
import numpy as np
import pytest

import davinci
from davinci import _kernel
from davinci.cpproute import route_counts
from hiercorpus.compare import snapshot, kl_snapshot

pytestmark = [pytest.mark.host]


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("command,args,klargs", [
    ("extended", (0.01, 0.02, 0.03, 0.04), (10, 20, 30, 40, False)),
    ("extended_in", (0.02,), (20,)),
    ("extended_out", (0.02,), (20,)),
])
def test_sloped_extrusion_rounds_the_combined_offset(tmp_path, monkeypatch, width, command, args, klargs):
    """True-length normals and tangent components round together once."""
    from davinci.arrays import EdgeArray
    from davinci._command_bodies.builders import PolygonBuildMixin

    layout = db.Layout()
    layout.dbu = 0.001
    layout.create_cell("TOP")
    path = tmp_path / "edges.gds"
    layout.write(str(path))
    owner = davinci.Layout(str(path)).read_layer(1, 0)
    values = np.array([[0, 0, 13, 17], [3000, 0, 4200, 173],
                       [-100, -100, -99, -99], [6000, 0, 6003, 4]], dtype=f"int{width}")
    # The run width of this generated carrier follows its coordinate buffer.
    source = davinci.Layer.from_vertices(1, 0, values[:, 0], values[:, 1],
                                         np.array([4]), layout=owner.layout)
    edges = davinci.Layer.from_edge_array(source, EdgeArray(np.arange(4), *values.T))
    want = getattr(db.Edges([db.Edge(*map(int, row)) for row in values]), command)(*klargs)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("preserved generator executed")

    monkeypatch.setattr(PolygonBuildMixin, command, forbidden)
    before = route_counts()["cpp"].get(command, 0)
    got = getattr(edges, command)(*args)
    assert route_counts()["cpp"].get(command, 0) > before
    assert snapshot(got, properties=False, merged=True) == kl_snapshot(want, merged=True)


@pytest.mark.parametrize("width", [32, 64])
def test_symmetric_sides_keep_the_pairs_own_order(width):
    """The split hands a pair out as it holds it, symmetric or not (decision 349).

    The reference's ``first_edges`` does no lesser / greater normalization:
    a pair its width check made is in its box scanner's order -- the top of
    a box first, as the engine's check makes it -- and a pair built by hand
    keeps the order it was built in.
    """
    values = np.array([[100, 200, 100, 0, 0, 0, 0, 200, 1],
                       [400, 0, 0, 0, 0, 100, 400, 100, 1],
                       [100, 0, 100, 200, 0, 200, 0, 0, 0]], dtype=f"int{width}")
    first = _kernel.port_p1_pairs(tuple(values.T), side=0, width=width)
    second = _kernel.port_p1_pairs(tuple(values.T), side=1, width=width)
    for row, box in enumerate([db.Box(0, 0, 100, 200), db.Box(0, 0, 400, 100)]):
        pair = db.Region(box).width_check(150)
        want = kl_snapshot(pair.first_edges())[1] + kl_snapshot(pair.second_edges())[1]
        got = [tuple(int(c[row]) for c in columns[1:]) for columns in (first, second)]
        assert sorted(got) == sorted(want)
        assert got == [tuple(values[row, :4]), tuple(values[row, 4:8])]
    # The reference's own width pair of the box: its top edge first
    pair = db.Region(db.Box(0, 0, 400, 100)).width_check(150)
    assert kl_snapshot(pair.first_edges())[1] == [(0, 100, 400, 100)]
    assert tuple(int(c[1]) for c in first[1:]) == (400, 0, 0, 0)
    assert tuple(int(c[2]) for c in first[1:]) == tuple(values[2, :4])


@pytest.mark.parametrize("width,shift", [(32, 2**30), (64, 2**54 + 1)])
def test_extrusion_keeps_integer_origin_bits(width, shift):
    """Normalizing a short edge never converts its large origin to a float."""
    edges = [[0, 0, 13, 17], [-7, 3, 1200, 173]]
    values = np.array(edges, dtype=f"int{width}") + shift
    result = _kernel.port_p1_edges((np.arange(2), *values.T), 2, (10, 20, 30, 40), width=width)
    offset = 0
    for edge, count in zip(edges, result[2]):
        want = db.Edges([db.Edge(*edge)]).extended(10, 20, 30, 40, False)
        got = db.Region(db.Polygon([db.Point(int(x) - shift, int(y) - shift)
                                   for x, y in zip(result[0][offset:offset + count],
                                                   result[1][offset:offset + count])]))
        assert (got ^ want).is_empty()
        offset += int(count)
