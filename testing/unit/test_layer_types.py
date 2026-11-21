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
"""The three Layer types that are not polygons.

``lay_type`` says what a Layer holds and it is the only thing that
decides which of its accessors answer. Everything else in the suite
reads polygons, because that is what the reader produces -- so ``edge``
and ``edge_pair`` had no test at all, and ``text`` only what
``read_labels`` gave it in passing.

EDGE AND EDGE_PAIR LAYERS ARE CONSTRUCTED, not read. ``to_edges`` now
produces the first kind; the second remains the output shape a width or
space check will have. Building either directly still pins the type
discipline independently of whichever command fills it.

AN EDGE LAYER NOW DERIVES NOTHING. It used to build ``edge_info`` in
its constructor; that went on 2026-08-22 with the rest of EdgeInfo,
so an edge Layer is its columns and its type and no more.

The `text` layer IS read, by ``read_labels``, and 63/0 read there and
63/0 read by ``read_layer`` are two different layers with two sets of
tables. That is asserted here because it is surprising and because
forgetting one must leave the other alone.
"""

import numpy as np
import pytest

from davinci.arrays import EdgeArray, EdgePairArray
from davinci.layer import LAYER_TYPES, Layer


def edge_layer(n=3, dtype=np.int32, layer=20, datatype=0):
    """An edge Layer over ``n`` horizontal segments.

    Parameters
    ----------
    n : int, optional
        Edge count.
    dtype : numpy.dtype, optional
        Coordinate width.
    layer, datatype : int, optional
        The layer number.

    Returns
    -------
    Layer
        ``lay_type == "edge"``.
    """
    x1 = np.arange(n, dtype=dtype) * 10
    y1 = np.zeros(n, dtype=dtype)
    return Layer("edge", layer, datatype,
                 edge_array=EdgeArray(np.arange(n, dtype=np.int64),
                                      x1, y1, x1 + 5, y1))


def pair_layer(n=2, dtype=np.int32):
    """An edge-pair Layer over ``n`` pairs.

    Parameters
    ----------
    n : int, optional
        Pair count.
    dtype : numpy.dtype, optional
        Coordinate width.

    Returns
    -------
    Layer
        ``lay_type == "edge_pair"``.
    """
    z = np.zeros(n, dtype=dtype)
    return Layer("edge_pair", 30, 0,
                 edge_pair_array=EdgePairArray(z, z, z + 5, z,
                                               z, z + 9, z + 5, z + 9))


class TestLayerType:
    """``lay_type`` is checked at construction, not at first use."""

    def test_the_four_base_kinds_come_first(self):
        assert LAYER_TYPES[:4] == ("polygon", "edge", "edge_pair", "text")

    def test_every_base_kind_carries_a_ref(self):
        # The rule the *_ref extension introduced: each base kind has a
        # "<kind>_ref" companion and the tuple holds nothing else. Stated
        # as the rule, not as a longer literal, so adding a fifth kind
        # fails here for the right reason.
        base = LAYER_TYPES[:4]
        for kind in base:                            # loop-ok: fixed
            assert kind + "_ref" in LAYER_TYPES
        assert len(LAYER_TYPES) == 2 * len(base)

    @pytest.mark.parametrize("bad", ["polygons", "Edge", "", "region"])
    def test_an_unknown_type_refuses(self, bad):
        with pytest.raises(ValueError, match="lay_type must be one of"):
            Layer(bad, 1, 0)

    def test_the_message_lists_the_legal_ones(self):
        with pytest.raises(ValueError) as caught:
            Layer("region", 1, 0)
        for name in LAYER_TYPES:                     # loop-ok: fixed
            assert name in str(caught.value)


class TestEdgeLayer:
    """A layer of segments."""

    def test_it_reports_its_type_and_size(self):
        got = edge_layer(3)
        assert got.lay_type == "edge"
        assert got.size == 3 and len(got) == 3

    def test_coord_dtype_comes_from_the_edges(self):
        assert edge_layer(dtype=np.int32).coord_dtype == np.int32
        assert edge_layer(dtype=np.int64).coord_dtype == np.int64

    def test_it_is_not_a_polygon_layer(self):
        with pytest.raises(TypeError):
            edge_layer()._require("polygon")

    def test_repr_names_the_type(self):
        assert "edge" in repr(edge_layer())


class TestEdgePairLayer:
    """A two-edge check's output."""

    def test_it_reports_its_type_and_size(self):
        got = pair_layer(2)
        assert got.lay_type == "edge_pair"
        assert got.size == 2 and len(got) == 2

    def test_coord_dtype_comes_from_the_first_column(self):
        assert pair_layer(dtype=np.int32).coord_dtype == np.int32
        assert pair_layer(dtype=np.int64).coord_dtype == np.int64

    def test_it_is_not_a_polygon_layer(self):
        with pytest.raises(TypeError):
            pair_layer()._require("polygon")

    def test_repr_names_the_type(self):
        assert "edge_pair" in repr(pair_layer())


class TestTextLayer:
    """Labels, read by ``read_labels``."""

    def test_it_reads_the_labels(self, opened):
        got = opened("labels").read_labels(63, 0)
        assert got.lay_type == "text"
        assert got.size == 2
        assert sorted(got.text_array.text) == ["VDD", "VSS"]

    def test_coord_dtype_comes_from_the_text_array(self, opened):
        got = opened("labels").read_labels(63, 0)
        assert got.coord_dtype == np.int32

    def test_a_second_text_layer_is_separate(self, opened):
        got = opened("labels").read_labels(64, 2)
        assert got.size == 1 and got.text_array.text == ["OTHER"]

    def test_texts_and_polygons_on_one_number_are_two_layers(self, opened):
        """63/0 read twice is two layers with two sets of tables.

        Surprising enough to pin: releasing one must leave the other
        alone, and a caller that expected one object would see a
        release silently not happen.
        """
        layout = opened("labels")
        texts = layout.read_labels(63, 0)
        shapes = layout.read_layer(63, 0)
        assert texts is not shapes
        assert texts.lay_type == "text" and shapes.lay_type == "polygon"
        assert layout._forget(63, 0, "text") is True
        assert texts.valid is False
        assert shapes.valid is True
        assert shapes.size >= 1

    def test_it_is_not_a_polygon_layer(self, opened):
        with pytest.raises(TypeError):
            opened("labels").read_labels(63, 0)._require("polygon")

    def test_an_absent_text_layer_is_empty(self, opened):
        assert opened("labels").read_labels(99, 0).size == 0


class TestHierDepthWithoutATop:
    """``_hier_depth`` when nothing is a top, and when something is."""

    @staticmethod
    def _edges(child, parent):
        return (np.asarray(child, dtype=np.int64),
                np.asarray(parent, dtype=np.int64))

    def test_no_tops_gives_all_zero(self):
        """Unreachable from a fixture: the probe refuses first.

        A layout where every cell is referenced is cyclic, and the
        reader stops at "no top-level structure found" before a depth
        is ever asked for. The branch still has to be right: no top
        means no depth, all zero, at the column's own width.
        """
        from davinci.layout import _hier_depth
        got = _hier_depth(*self._edges([], []), 3, [])
        assert got.tolist() == [0, 0, 0]
        assert got.dtype == np.uint8

    def test_a_real_top_gives_real_depths(self):
        from davinci.layout import _hier_depth
        # child -> parent: 1 under 0, 2 under 1
        assert _hier_depth(*self._edges([1, 2], [0, 1]), 3,
                           [0]).tolist() == [0, 1, 2]

    def test_the_shallowest_path_wins(self):
        """2 hangs under 0 directly AND under 1: its BFS depth is 1."""
        from davinci.layout import _hier_depth
        assert _hier_depth(*self._edges([1, 2, 2], [0, 1, 0]), 3,
                           [0]).tolist() == [0, 1, 1]

    def test_an_unreachable_cell_stays_at_zero(self):
        """Infinite distance is stored as 0, not as 255.

        A cell nothing places is not "infinitely deep"; it is outside
        the run, and the depth column is uint8 with no room for a
        sentinel.
        """
        from davinci.layout import _hier_depth
        assert _hier_depth(*self._edges([1], [0]), 3,
                           [0]).tolist() == [0, 1, 0]
