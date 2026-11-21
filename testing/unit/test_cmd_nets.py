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
"""``nets`` -- the partition, and the net column that carries it.

THE STANDARD IS THE CONSTRUCTION. ``_cmdnets`` places every way two
shapes can be one net and every way they cannot, and writes the
partition down before any engine runs; the first class asserts the
extraction reproduces it exactly, as a partition rather than as a
numbering. The second class pins what the net column does under every
kind of command -- a select keeps it, ``merged`` keeps it, a builder
drops it -- which is the design decision the whole subsystem rests on.
"""

import numpy as np
import pytest

import _cmdnets as cn


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    """The stack, connected, once per module."""
    layout = cn.opened(str(tmp_path_factory.mktemp("nets")))
    c, w, t, v = cn.connected(layout)
    return layout, c, w, t, v


def _ids(layer):
    return layer.net_ids.tolist()


class TestThePartition:
    """Six nets, exactly the ones the construction says."""

    def test_the_extraction_reproduces_the_constructed_partition(self, stack):
        _layout, c, w, t, v = stack
        got = cn.partition(_ids(c.nets(w)), _ids(c.nets(t)), _ids(c.nets(v)))
        assert got == cn.EXPECTED
        assert len(got) == 6

    def test_an_edge_a_corner_and_an_overlap_each_join(self, stack):
        _layout, c, w, _t, _v = stack
        ids = _ids(c.nets(w))
        assert ids[6] == ids[7], "a shared edge"
        assert ids[2] == ids[3], "a shared corner"
        assert ids[4] == ids[5], "a shared area"

    def test_a_gap_does_not_join(self, stack):
        _layout, c, w, _t, _v = stack
        ids = _ids(c.nets(w))
        assert ids[8] != ids[9]
        assert ids[0] != ids[2], "0.4 um apart with no strap"

    def test_a_strap_on_another_layer_joins_two_wires(self, stack):
        _layout, c, w, t, _v = stack
        assert _ids(c.nets(w))[0] == _ids(c.nets(w))[1] == _ids(c.nets(t))[0]

    def test_a_net_crosses_three_layers_transitively(self, stack):
        _layout, c, w, t, v = stack
        assert _ids(c.nets(w))[8] == _ids(c.nets(v))[0] == _ids(c.nets(t))[1]

    def test_ids_are_dense_and_one_space_for_the_stack(self, stack):
        _layout, c, w, t, v = stack
        every = set(_ids(c.nets(w))) | set(_ids(c.nets(t))) | set(_ids(c.nets(v)))
        assert every == set(range(6))
        assert np.asarray(c.nets(w).net_ids).dtype == np.int64  # numpy on a CPU run's C++ route


class TestTheCarrier:
    """What the net column does under every kind of command."""

    def test_nets_is_a_reference_over_every_row(self, stack):
        _layout, c, w, _t, _v = stack
        wn = c.nets(w)
        assert wn.is_ref and wn.lay_type == "polygon_ref"
        assert wn.size == w.size == 10
        assert wn.index_ref.tolist() == list(range(10))
        assert np.asarray(wn.net_ids).size == 10
        assert wn.x is w.x

    def test_the_deck_spelling_and_the_reference_spelling_agree(self, stack):
        _layout, c, w, _t, _v = stack
        assert _ids(w.nets()) == _ids(c.nets(w)) == _ids(w.nets(c))

    def test_a_select_keeps_the_ids_of_the_rows_it_keeps(self, stack):
        _layout, c, w, _t, _v = stack
        wn = c.nets(w)
        ids = _ids(wn)
        # the seven 1 um^2 boxes: rows 3..9
        big = wn.raw().with_area(0.9, 1.1)      # the rows as drawn
        assert big.index_ref.tolist() == [3, 4, 5, 6, 7, 8, 9]
        assert _ids(big) == ids[3:10]
        # a select of that select stays one hop and keeps composing
        two = big.select(np.array([1, 4]))
        assert two.index_ref.tolist() == [4, 7]
        assert _ids(two) == [ids[4], ids[7]]

    def test_the_relations_keep_the_ids_too(self, stack):
        _layout, c, w, t, _v = stack
        wn = c.nets(w)
        touched = wn.raw().interacting(t)       # the rows as drawn
        assert touched.index_ref.tolist() == [0, 1]
        assert _ids(touched) == [_ids(wn)[0], _ids(wn)[1]]

    def test_merged_keeps_the_ids_one_per_merged_ring(self, stack):
        _layout, c, w, _t, _v = stack
        wn = c.nets(w)
        merged = wn.merged()
        assert merged.lay_type == "polygon" and not merged.is_ref
        assert merged.net_ids is not None
        assert len(merged.net_ids) == merged.size
        assert set(_ids(merged)) == set(_ids(wn))
        # the ring that unions w4 and w5 carries their net, and the
        # two rows that shared an edge became one ring with theirs
        boxes = {}
        for row in range(merged.size):                       # loop-ok: fixed
            pts = merged.vertices_of(row)
            key = (int(pts[:, 0].min()), int(pts[:, 1].min()),
                   int(pts[:, 0].max()), int(pts[:, 1].max()))
            boxes[key] = int(merged.net_ids[row])
        assert boxes[(5000, 0, 6500, 1500)] == _ids(wn)[4]
        assert boxes[(8000, 0, 10000, 1000)] == _ids(wn)[6]
        # and the two touching at a corner are one ring too
        assert boxes[(0, 1600, 3000, 3000)] == _ids(wn)[2]
        assert merged.size == 7

    def test_a_merged_select_keeps_the_ids(self, stack):
        _layout, c, w, _t, _v = stack
        wn = c.nets(w)
        part = wn.raw().with_area(0.9, 1.1).merged()
        assert part.net_ids is not None and len(part.net_ids) == part.size
        assert set(_ids(part)) == set(_ids(wn)[3:10])

    def test_a_select_reads_the_merged_rings_and_carries_their_ids(self, stack):
        _layout, c, w, _t, _v = stack
        wn = c.nets(w)
        # EVERY COMMAND READS THE MERGED POLYGONS: once w4~w5, w6~w7 and
        # w2~w3 are one ring each, the rings of 1 um^2 are w8 and w9,
        # and each carries its own net.
        got = wn.with_area(0.9, 1.1)
        assert got.size == 2
        assert set(_ids(got)) == {_ids(wn)[8], _ids(wn)[9]}

    def test_every_builder_drops_the_ids(self, stack):
        _layout, c, w, t, _v = stack
        wn = c.nets(w)
        assert (wn & t).net_ids is None
        assert (wn - t).net_ids is None
        assert (wn | t).net_ids is None
        assert wn.sized(0.01).net_ids is None
        assert wn.extents().net_ids is None
        assert wn.join(t).net_ids is None
        assert wn.join(wn.with_area(0.9, 1.1)).net_ids is None

    def test_nets_of_a_reference_carries_the_ids_on_its_own_rows(self, stack):
        layout, _c, w, t, v = stack
        big = w.raw().with_area(0.9, 1.1)       # the rows as drawn
        c = layout.connectivity()
        c.connect(big, v)
        c.connect(v, t)
        got = c.nets(big)
        assert got.size == 7 and got.index_ref.tolist() == [3, 4, 5, 6, 7, 8, 9]
        ids = _ids(got)
        assert ids[1] == ids[2] and ids[3] == ids[4], "w4~w5 and w6~w7"
        assert len({ids[0], ids[1], ids[3], ids[5], ids[6]}) == 5
        assert ids[5] == _ids(c.nets(t))[1] == _ids(c.nets(v))[0], "w8~v0~t1"
