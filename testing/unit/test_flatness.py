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
"""The flatness ratio, and the router every flat command goes through.

    flatness_ratio  =  stored rows / the rows the flat projection holds

Strictly above ``settings.flat_ratio_force_flattening`` a layer is
FLATTENED and the flat command runs on the flattened rows; at or below
it the command refuses, because no deep variant of any command exists.

WHY THE FIXTURES ARE ARITHMETIC, not geometry. Every design here is
built so its ratio is an exact rational this file can name -- 1/10,
9/10, 19/20 -- because the router's whole behaviour is one comparison
against a threshold and the interesting cases are the two sides of it.
A fixture whose ratio were 0.8734 would test the same code and prove
nothing about the boundary.

    flat      one cell, three squares        3/3   = 1.0
    deep      one square placed ten times    1/10  = 0.1
    at_limit  8 drawn + 1 placed twice       9/10  = 0.9   -- REFUSED
    above     18 drawn + 1 placed twice     19/20  = 0.95  -- flattens

``at_limit`` sits exactly ON the default threshold, which is the case a
strict comparison and a loose one disagree about, and the ruling is that
the threshold is a floor the ratio must clear.
"""

import os

import numpy as np

import pytest

from davinci.layer import Layer
from davinci.layout import Layout
from davinci.settings import settings

SQUARE = [(0, 0), (1000, 0), (1000, 1000), (0, 1000)]


def _shifted(pts, dx):
    """The same ring, moved along x.

    Parameters
    ----------
    pts : list of tuple
        Ring vertices.
    dx : int
        Shift in database units.

    Returns
    -------
    list of tuple
        The moved ring.
    """
    return [(x + dx, y) for x, y in pts]


def _row(n):
    """`n` squares in a row, none of them touching."""
    import _gdsgen

    return b"".join(_gdsgen.boundary(1, 0, _shifted(SQUARE, 4000 * i))
                    for i in range(n))


@pytest.fixture(scope="module")
def designs(tmp_path_factory):
    """Four designs whose ratios are exact rationals.

    Parameters
    ----------
    tmp_path_factory : pytest fixture
        Temporary directory factory.

    Returns
    -------
    dict
        Fixture name to written path.
    """
    import _gdsgen
    import _layoutgen

    root = str(tmp_path_factory.mktemp("flatness"))
    child = _gdsgen.structure("CHILD", _gdsgen.boundary(1, 0, SQUARE))
    # CLEAR OF THE DRAWN ROW, which runs to x = 69,000 at its widest.
    # A placed copy landing on a drawn square would merge with it, and
    # the twenty-ring assertion below would read nineteen.
    placed = (_gdsgen.sref("CHILD", 100_000, 0)
              + _gdsgen.sref("CHILD", 200_000, 0))
    files = {
        "flat": _gdsgen.structure("FLAT", _row(3)),
        "deep": child + _gdsgen.structure(
            "TOP", b"".join(_gdsgen.sref("CHILD", 9000 * i, 0)
                            for i in range(10))),
        "at_limit": child + _gdsgen.structure("TOP", _row(8) + placed),
        "above": child + _gdsgen.structure("TOP", _row(18) + placed),
        "labels": _gdsgen.structure(
            "FLAT", _gdsgen.text(2, 0, 0, 0, "A")
            + _gdsgen.text(2, 0, 5000, 0, "B")),
    }
    return {name: _layoutgen.write(os.path.join(root, f"{name}.gds"),
                                   _gdsgen.library(cells))
            for name, cells in files.items()}


@pytest.fixture
def open_layer(designs):
    """Open one design and read its polygon layer.

    Parameters
    ----------
    designs : dict
        The built fixtures.

    Returns
    -------
    callable
        ``open_layer(name) -> (Layout, Layer)``. Both are kept alive:
        a Layer views memory its Layout owns.
    """
    held = []

    def get(name, layer=1, datatype=0):
        lay = Layout(designs[name])
        src = lay.read_layer(layer, datatype)
        held.append((lay, src))
        return lay, src

    return get


@pytest.fixture
def threshold():
    """Set the threshold for one test and restore it afterwards.

    Returns
    -------
    callable
        ``threshold(value)`` sets it.
    """
    was = settings.flat_ratio_force_flattening
    yield lambda v: setattr(settings, "flat_ratio_force_flattening", v)
    settings.flat_ratio_force_flattening = was


class TestTheRatio:
    """What the number is, on each shape of design."""

    def test_a_flat_design_is_exactly_one(self, open_layer):
        """Stored IS the projection, so the ratio is 1.0 and not 0.999."""
        _, src = open_layer("flat")
        assert src.size == 3
        assert src.flatness_ratio == 1.0

    def test_a_reused_cell_divides_the_ratio_by_its_placements(
            self, open_layer):
        """One square placed ten times: one stored row, ten projected."""
        _, src = open_layer("deep")
        assert src.size == 1
        assert src.flatness_ratio == pytest.approx(0.1)

    def test_a_mostly_flat_design_lands_just_under_one(self, open_layer):
        """18 drawn plus 1 placed twice: 19 stored, 20 projected."""
        _, src = open_layer("above")
        assert src.size == 19
        assert src.flatness_ratio == pytest.approx(0.95)

    def test_the_denominator_is_the_projection_count(self, open_layer):
        """The ratio is not an independent calculation.

        It is ``size`` over the count half of ``multiplicity_totals``,
        and asserting that keeps one answer rather than two that have to
        agree.
        """
        _, src = open_layer("above")
        count, _ = src.multiplicity_totals()
        assert count == 20
        assert src.flatness_ratio == src.size / count

    def test_an_empty_layer_is_one(self, open_layer):
        """Nothing to project is already projected.

        Zero over zero is the only case where the definition needs a
        ruling, and refusing an empty layer as "deep" would be absurd.
        """
        _, src = open_layer("flat")
        empty = Layer.from_rings(src, np.zeros(0, dtype=np.int32),
                                 np.zeros(0, dtype=np.int32),
                                 np.zeros(0, dtype=np.int64))
        assert empty.size == 0
        assert empty.flatness_ratio == 1.0

    def test_it_is_cached_on_the_layer(self, open_layer):
        """Asked once per command, and it cannot change."""
        _, src = open_layer("deep")
        assert src._flat_ratio is None
        got = src.flatness_ratio
        assert src._flat_ratio == got
        assert src.flatness_ratio is src._flat_ratio


class TestTheFastPasses:
    """What the cheap answers cost, asserted by dispatch not by timing.

    A stopwatch cannot tell "no plan was built" from "the plan was cheap
    on a three-polygon fixture", and it would go green on the day the
    fast pass stopped happening. The plan is cached on the layer, so its
    absence afterwards IS the evidence.
    """

    def test_a_flat_layout_builds_no_plan(self, open_layer):
        """``design_is_flat`` is two integer comparisons and no walk.

        On a 1.47 M-row flat corpus subject the general path costs
        126 ms for an answer that is 1.0 by definition, 92 ms of it a
        ``shoelace2`` computing an area the ratio never asks for.
        """
        _, src = open_layer("flat")
        assert src.flatness_ratio == 1.0
        assert src._plan is None

    def test_a_generated_layer_builds_no_plan_either(self, open_layer):
        """It owns its rows, so it has no cell to be placed in."""
        _, src = open_layer("deep")
        gen = Layer.from_rings(src, np.asarray(src.x[:4]).copy(),
                               np.asarray(src.y[:4]).copy(),
                               np.array([4], dtype=np.int64))
        assert gen.flatness_ratio == 1.0
        assert gen._plan is None

    def test_a_generated_layer_is_not_read_as_cell_zero(self, open_layer):
        """The variant column of a generated layer is ZEROED.

        Taking that zero for "the top cell" would multiply its rows by
        whatever cell 0 happens to be placed -- ten, on this fixture --
        and the layer would report a ratio of 0.1 and be refused. The
        registry's ``is_original`` flag is what tells the two apart.
        """
        _, src = open_layer("deep")
        assert src.flatness_ratio == pytest.approx(0.1)
        gen = Layer.from_rings(src, np.asarray(src.x[:4]).copy(),
                               np.asarray(src.y[:4]).copy(),
                               np.array([4], dtype=np.int64))
        assert gen.flatness_ratio == 1.0
        assert gen.merge_route == "flat"

    def test_the_plan_is_cached(self, open_layer):
        """It was rebuilt at each of the eight sites that ask for one."""
        _, src = open_layer("deep")
        first = src._flatten_plan()
        assert src._flatten_plan() is first

    def test_invalidation_drops_both_caches(self, open_layer):
        """A stale plan would outlive the tables it describes.

        Through ``_invalidate``, not ``forget``: an owning layer's
        arrays are never released while references may name its rows --
        ``forget`` is a no-op on one -- so invalidation is the path that
        actually drops a plan.
        """
        _, src = open_layer("deep")
        assert src.flatness_ratio == pytest.approx(0.1)
        src._flatten_plan()
        assert src._plan is not None and src._flat_ratio is not None
        src._invalidate()
        assert src._plan is None and src._flat_ratio is None


class TestTheRouter:
    """One comparison, and the two sides of it."""

    def test_a_flat_design_routes_flat(self, open_layer):
        """The common case, and it must cost nothing."""
        _, src = open_layer("flat")
        assert src.merge_route == "flat"

    def test_a_deep_design_routes_deep(self, open_layer):
        """The route the refusal used to stand in for. A stored owner
        below the threshold now names the deep route; the REFUSAL
        remains for callers that declare no deep variant, and the test
        below still pins its message."""
        _, src = open_layer("deep")
        assert src.merge_route == "deep"

    def test_the_refusal_names_the_ratio_it_refused_on(self, open_layer):
        """The gate this replaces said only "carries hierarchy".

        That is equally true of a design at 0.99 and one at 0.001, and
        told the caller nothing about which they had.
        """
        from davinci import flatness

        _, src = open_layer("deep")
        with pytest.raises(NotImplementedError) as excinfo:
            flatness.route(src)
        message = str(excinfo.value)
        assert "0.1" in message
        assert "0.9" in message
        assert "1 stored rows project to 10" in message

    def test_a_mostly_flat_design_is_no_longer_refused(self, open_layer):
        """The whole point of routing on a ratio.

        The old gate refused this design exactly as hard as ``deep``,
        though flattening it costs one extra row in twenty.
        """
        _, src = open_layer("above")
        assert src.merge_route == "flat"

    def test_the_threshold_is_a_floor_the_ratio_must_clear(
            self, open_layer):
        """0.9 at a threshold of 0.9 is REFUSED, not admitted.

        The comparison is strict, so a design exactly at the limit is
        deep. Stated here because it is the one case a reader would
        otherwise have to derive from the source.
        """
        _, src = open_layer("at_limit")
        assert src.flatness_ratio == pytest.approx(0.9)
        assert src.merge_route == "deep"

    def test_the_setting_moves_the_boundary(self, open_layer, threshold):
        """Both directions, on the same layer."""
        _, src = open_layer("at_limit")
        threshold(0.89)
        assert src.merge_route == "flat"
        threshold(0.95)
        assert src.merge_route == "deep"

    def test_a_deep_design_can_be_admitted_by_lowering_it(
            self, open_layer, threshold):
        """The escape hatch the refusal names, and it works."""
        _, src = open_layer("deep")
        threshold(0.05)
        assert src.merge_route == "flat"


class TestTheSetting:
    """``settings.flat_ratio_force_flattening`` and its band."""

    def test_the_default_is_nine_tenths(self):
        """The user's number, and it is not derived from anything."""
        assert settings.flat_ratio_force_flattening == 0.9

    @pytest.mark.parametrize("value", [0.0, 0.5, 0.9, 0.999])
    def test_the_band_is_accepted(self, value, threshold):
        """Zero flattens anything; anything under one is a real bound."""
        threshold(value)
        assert settings.flat_ratio_force_flattening == value

    @pytest.mark.parametrize("value", [1.0, 1.5, -0.1, float("inf")])
    def test_a_threshold_of_one_or_more_is_refused(self, value, threshold):
        """A ratio never exceeds 1.0.

        A threshold there would refuse every layer including a fully
        flat one, which is not a setting anyone means -- so it is
        refused rather than obeyed.
        """
        with pytest.raises(ValueError, match="0.0, 1.0"):
            threshold(value)

    @pytest.mark.parametrize("value", [None, object(), [0.5]])
    def test_a_non_number_is_refused(self, value, threshold):
        """As a ValueError naming the band, never a TypeError from
        deep inside a comparison.

        A numeric STRING is accepted, because ``float`` reads it and
        every other numeric setting in this class coerces the same way.
        """
        with pytest.raises(ValueError):
            threshold(value)

    def test_a_numeric_string_is_read(self, threshold):
        """The coercion the class already uses everywhere else."""
        threshold("0.75")
        assert settings.flat_ratio_force_flattening == 0.75


class TestAsFlat:
    """What a command actually receives."""

    def test_a_flat_layer_is_returned_unchanged(self, open_layer):
        """IDENTITY, not an equal copy.

        Flattening a layer that is already flat would double its memory
        for no answer, and this is the common case by a wide margin.
        """
        _, src = open_layer("flat")
        assert src.as_flat() is src

    def test_a_mostly_flat_layer_is_flattened(self, open_layer):
        """And the flattened rows ARE the projection it predicted."""
        _, src = open_layer("above")
        flat = src.as_flat()
        assert flat is not src
        assert flat.size == 20
        assert flat.flatness_ratio == 1.0

    def test_a_deep_layer_refuses_before_touching_a_vertex(
            self, open_layer):
        """The route is decided first, so no flatten is ever started.
        ``as_flat`` is the FLAT projection by definition, so it keeps
        the refusal however much of the surface grows deep forms."""
        _, src = open_layer("deep")
        with pytest.raises(NotImplementedError, match="no deep variant"):
            src.as_flat()

    def test_the_flattened_view_is_built_once(self, open_layer):
        """A deck that runs twenty commands flattens once.

        Group 4 measured the same disease under a different name: the
        merge was not cached, and seven of its twelve losing baselines
        were a merge divided by nothing.
        """
        _, src = open_layer("above")
        assert src.as_flat() is src.as_flat()

    def test_the_flattened_view_can_be_selected_from(self, open_layer):
        """It REGISTERS, and that is not decoration.

        A select builds a reference, and a reference resolves through
        the layout's store -- so an unregistered flat copy would make
        every routed select raise instead of answering.
        """
        _, src = open_layer("above")
        assert src.with_area(0.0, 2.0).size == 20

    def test_a_REFERENCE_cannot_be_flattened(self, open_layer):
        """And it refuses rather than renumbering rows silently.

        A reference names row POSITIONS in an array the flatten would
        replace. Position 3 of the stored rows and position 3 of the
        flattened rows are different polygons, so a flatten under a
        reference would answer about geometry nobody asked for.

        The rows chosen here are the eighteen drawn IN THE TOP CELL,
        whose own projection is eighteen -- a ratio of exactly 1.0, past
        the threshold, so the ROUTE admits the reference and this
        refusal is the one that fires rather than the deep one.

        The child's row is stored FIRST, so those eighteen are rows
        1..18 and not 0..17. Taking 0..17 instead picks up the child's
        row, which projects twice, and the reference measures 18/19 --
        which is still past the threshold and still refused, but for
        arithmetic this test would then be asserting by accident.
        """
        _, src = open_layer("above")
        sel = src.select(np.arange(1, 19, dtype=np.int64))
        assert sel.size == 18
        assert sel.flatness_ratio == 1.0
        with pytest.raises(NotImplementedError, match="cannot be flattened"):
            sel.as_flat()

    def test_the_merge_runs_on_the_flattened_rows(self, open_layer):
        """End to end: a near-flat design merges to its flat answer.

        The twenty projected squares are pairwise disjoint except for
        the two placed copies, which sit 100 um apart -- so nothing
        merges and twenty rings come back. What is asserted is that the
        merge saw TWENTY rows and not the nineteen the layer stores.
        """
        _, src = open_layer("above")
        assert src.merged().size == 20


class TestEveryReceiverKind:
    """``multiplicity_totals`` answers for all of them, or says why not."""

    def test_a_polygon_layer_answers_a_count_and_an_area(self, open_layer):
        """Three unit squares of 1000 dbu: doubled area 3 x 2e6."""
        _, src = open_layer("flat")
        assert src.multiplicity_totals() == (3, 6_000_000)

    def test_a_polygon_reference_answers_for_the_rows_it_names(
            self, open_layer):
        """A reference's rows sit in its base's frames, so the variant
        behind reference row i is the one behind base row index_ref[i].
        """
        _, src = open_layer("above")
        sel = src.select(np.array([0, 18], dtype=np.int64))
        # Row 0 is drawn at the top and counts once; row 18 is the
        # child's own square, placed twice.
        assert sel.multiplicity_totals()[0] == 3
        assert sel.flatness_ratio == pytest.approx(2 / 3)

    def test_an_edge_layer_answers_a_count_and_NO_area(self, open_layer):
        """None, not zero. Zero is an area, and reporting one for a kind
        that has none is the sort of plausible wrong number nobody
        checks."""
        _, src = open_layer("flat")
        edges = src.to_edges()
        assert edges.multiplicity_totals() == (12, None)
        assert edges.flatness_ratio == 1.0

    def test_an_edge_reference_resolves_through_its_polygon_base(
            self, open_layer):
        """``select_edges`` names rows of the IMPLICIT edge stream over
        stored polygons, so each edge row is attributed through the
        polygon that owns it."""
        _, src = open_layer("deep")
        er = src.select_edges(np.array([0, 1], dtype=np.int64))
        assert er.lay_type == "edge_ref"
        assert er.multiplicity_totals() == (20, None)
        assert er.flatness_ratio == pytest.approx(0.1)

    def test_a_text_layer_answers_a_count_and_no_area(self, designs):
        """A label has a position and no extent."""
        lay = Layout(designs["labels"])
        labels = lay.read_labels(2, 0)
        assert labels.lay_type == "text"
        assert labels.multiplicity_totals() == (2, None)
        assert labels.flatness_ratio == 1.0

    @staticmethod
    def _pairs(n, dtype=np.int32):
        """``n`` edge pairs as a column block."""
        from davinci.arrays import EdgePairArray

        z = np.arange(n, dtype=dtype) * 100
        return EdgePairArray(z, z, z + 5, z, z, z + 9, z + 5, z + 9)

    def test_an_edge_pair_layer_answers_a_count_and_no_area(self):
        """A pair has no area and no variant: the flat count is the stored
        count, with no plan and no walk -- a detached owner has no
        layout to walk in the first place."""
        pair = Layer("edge_pair", 1, 0, edge_pair_array=self._pairs(4))
        assert pair.multiplicity_totals() == (4, None)
        assert pair.flatness_ratio == 1.0

    def test_a_generated_edge_pair_layer_is_flat_by_construction(
            self, open_layer):
        """Registered over a DEEP layout, an edge-pair layer is still
        flat: a two-edge check ran on rows that were already the flat
        projection, so the pairs carry no variant to project."""
        lay, src = open_layer("deep")
        pair = Layer.from_edge_pairs(src, self._pairs(3))
        assert pair.lay_type == "edge_pair"
        assert pair.multiplicity_totals() == (3, None)
        assert pair.flatness_ratio == 1.0
        assert pair.merge_route if False else pair.as_flat() is pair

    def test_an_edge_pair_reference_resolves_through_its_base(
            self, open_layer):
        lay, src = open_layer("deep")
        pair = Layer.from_edge_pairs(src, self._pairs(5))
        ref = pair.select(np.array([1, 3], dtype=np.int64))
        assert ref.lay_type == "edge_pair_ref"
        assert ref.size == 2
        assert ref.multiplicity_totals() == (2, None)
        assert ref.flatness_ratio == 1.0
        assert ref.as_flat() is ref

    def test_an_edge_pair_layer_routes_flat_below_the_threshold_design(
            self, open_layer, threshold):
        """The design behind it would be REFUSED as a polygon receiver;
        the pairs a check produced on its flattened rows are not,
        because their ratio is 1.0 by construction."""
        lay, src = open_layer("deep")
        with pytest.raises(NotImplementedError, match="no deep variant"):
            src.as_flat()
        pair = Layer.from_edge_pairs(src, self._pairs(2))
        assert pair.as_flat() is pair

    def test_a_layer_with_no_cell_attribution_refuses(self, open_layer):
        """Guessing is worse than refusing.

        A polygon layer that views a hierarchical layout but carries no
        per-polygon columns could have its rows anywhere in the tree,
        and ``size`` would be a plausible wrong answer.
        """
        lay, src = open_layer("deep")
        blind = Layer("polygon", 1, 0, layout=lay.core)
        blind._x, blind._y, blind._sizes = src.x, src.y, src.sizes
        blind._build_polygon_facts()
        with pytest.raises(TypeError, match="already flat"):
            blind.multiplicity_totals()
