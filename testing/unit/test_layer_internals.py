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
"""The flat weighting inside ``layer.py``, and its refusals.

``test_layer.py`` drives the Layer through its public surface. What is
here is the layer BELOW that: the multiplicity totals, the per-cell
area weight, the deep box walk's product, the type refusal and the
empty flatten.

WHERE THE FRACTIONAL MAGNIFICATION COMES IN. ``multiplicity_totals``
has two branches -- an exact integer one and a float one for weights
that are not whole -- and only a fractional magnification reaches the
second. No fixture had one until ``frac_mag``, which is also the
regression for the plan casting magnification to int64: at int64 a 0.5
placement weighs 0 and simply vanishes from the total.
"""

import numpy as np
import pytest

import davinci.layer as L


class TestMultiplicityTotals:
    """Flat count and doubled area, without flattening."""

    def test_integer_weights_take_the_exact_path(self, opened):
        """Whole magnifications stay in int64 end to end.

        The float branch rounds once; the integer branch cannot, and a
        corpus large enough to overflow a 53-bit mantissa is the
        reason the two are separate.
        """
        layer = opened("hier").read_layer(8, 0)
        count, area2 = layer.multiplicity_totals()
        assert isinstance(count, int) and isinstance(area2, int)
        assert count > 0 and area2 > 0

    def test_a_fractional_magnification_is_exact_too(self, opened):
        """The regression for the plan's int64 cast.

        A 1000x1000 leaf placed at 1.0, 0.5 and 0.25 covers
        1,000,000 + 250,000 + 62,500 = 1,312,500 dbu^2. Cast to int64
        the two scaled placements weigh 0 and the answer is 1,000,000
        -- right-looking, and 24% low.
        """
        layer = opened("frac_mag").read_layer(7, 0)
        count, area2 = layer.multiplicity_totals()
        assert count == 3
        assert area2 == 2 * 1_312_500

    def test_the_count_ignores_magnification(self, opened):
        """Three placements are three polygons whatever their size.

        ``multiplicity`` is PER CELL and counts placements of the cell
        -- FLEAF three times, FTOP once, so it sums to four. The
        totals count POLYGONS, and only FLEAF owns one. The two are
        different questions and the numbers differ; conflating them is
        how multiplicity_totals came to index a per-cell vector with a
        variant id.
        """
        layer = opened("frac_mag").read_layer(7, 0)
        assert layer.multiplicity_totals()[0] == 3
        assert layer.multiplicity.tolist() == [3, 1]

    def test_multiplicity_is_cached(self, opened):
        layer = opened("frac_mag").read_layer(7, 0)
        first = layer.multiplicity
        assert layer.multiplicity is first


class TestFlatAreaWeight:
    """Per-cell area weight: multiplicity, weighted by mag squared."""

    def test_area_scales_with_the_square(self, opened):
        """A half-size placement covers a QUARTER of the area.

        The weight is mag**2 and not mag, which is the second of the
        two defects multiplicity_totals had.
        """
        plan = opened("frac_mag").read_layer(7, 0)._flatten_plan()
        weight = L.flat_area_weight(plan)
        assert np.asarray(weight).dtype == np.float64
        assert float(weight.sum()) == pytest.approx(1.0 + 1.3125)

    def test_the_top_weighs_one(self, opened):
        plan = opened("hier").read_layer(8, 0)._flatten_plan()
        assert float(L.flat_area_weight(plan)[plan["top"]]) == 1.0

    def test_it_agrees_with_multiplicity_where_nothing_scales(self,
                                                              opened):
        """With every magnification 1, weight IS multiplicity."""
        plan = opened("flat").read_layer(1, 0)._flatten_plan()
        weight = L.flat_area_weight(plan)
        mult = L.flat_multiplicity(plan)
        assert weight.tolist() == [float(v) for v in mult.tolist()]


class TestDeepBoxPasses:
    """The public product of the deep bounding-box walk."""

    def test_the_whole_walk_agrees_with_itself(self, opened):
        """The public product of the walk's two static passes, end to end.

        Every occupied variant's deep box must contain its own local
        box -- the walk only ever grows a box by pushing children in.
        """
        layer = opened("hier").read_layer(8, 0)
        local = layer.local_bbox_array
        deep = layer.deep_bbox_array
        assert deep.size == local.size
        for v in range(local.size):                  # loop-ok: fixed
            lb, sb = local.of(v), deep.of(v)
            if lb is None:
                continue
            assert sb is not None
            assert sb[0] <= lb[0] and sb[1] <= lb[1]
            assert sb[2] >= lb[2] and sb[3] >= lb[3]


class TestRequire:
    """What a Layer says when asked for the wrong thing."""

    def test_a_polygon_layer_refuses_to_be_read_as_edges(self, opened):
        """The edges of a polygon layer are its backing store.

        Handing them over would let a check run on outlines without
        saying so, which is why this is a refusal with prose rather
        than an empty result.
        """
        layer = opened("hier").read_layer(8, 0)
        with pytest.raises(TypeError, match="backing store"):
            layer._require("edge")

    def test_the_message_points_at_the_alternative(self, opened):
        layer = opened("hier").read_layer(8, 0)
        with pytest.raises(TypeError, match="vertices_of"):
            layer._require("edge")

    def test_the_right_type_passes(self, opened):
        assert opened("hier").read_layer(8, 0)._require("polygon") is None

    def test_another_mismatch_names_both_types(self, opened):
        layer = opened("hier").read_layer(8, 0)
        with pytest.raises(TypeError):
            layer._require("text")


class TestEmptyFlatten:
    """A layer whose cells own nothing still answers."""

    def test_an_empty_layer_flattens_to_nothing(self, opened):
        """``read_layer`` on an absent layer, then flatten.

        The composition returns None and the flatten must produce an
        empty LAYER -- the same class a read returns -- rather than
        raise or hand back a bare tuple.
        """
        layer = opened("hier").read_layer(99, 0)
        assert layer.size == 0
        flat = layer.flatten()
        assert flat.lay_type == "polygon"
        assert flat.size == 0
        assert flat.x.shape[0] == 0 and flat.y.shape[0] == 0

    def test_a_populated_layer_flattens_to_a_layer(self, opened):
        layer = opened("frac_mag").read_layer(7, 0)
        flat = layer.flatten()
        assert flat.lay_type == "polygon"
        assert flat.size == layer.multiplicity_totals()[0] == 3
