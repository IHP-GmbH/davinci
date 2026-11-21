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
"""``area`` -- the whole-layer exact integer total, and its two guards.

The answers come from ``data/area/klayout_0_30_9.json``, one projection
of the corpus KLayout 0.30.9 was measured on. Its eight-ring case is
built to reject two plausible wrong implementations outright: two rings
of half a dbu each total 0 and not 1, so the floor is PER ROW; and two
overlapping rings total 200 and not 150, so nothing is merged.

The rows a layout encoder cannot carry -- a present row with no
vertices, a ring at the signed limit, a total that reaches 2**63 -- are
built in memory here, because that is the only place they exist.
"""

from fractions import Fraction

import numpy as np
import pytest

import _scalarcases as sc
from davinci.layer import Layer
from davinci.results import ScaledInteger

ORACLE = sc.load("area")
LAYOUTS = ORACLE["layouts"]
DBU = ORACLE["dbu_per_um"]
SIDE = 1 << 29
FAR = 1 << 40
I64_MIN, I64_MAX = -(1 << 63), (1 << 63) - 1


def _squares(count, side, origin=FAR):
    """``count`` identical axis-aligned squares stacked at one origin.

    Parameters
    ----------
    count : int
        How many rings.
    side : int
        Side length in dbu.
    origin : int, optional
        Lower-left corner, shared by every ring.

    Returns
    -------
    list
        Ring vertex lists.
    """
    ring = [(origin, origin), (origin, origin + side),
            (origin + side, origin + side), (origin + side, origin)]
    return [list(ring) for _ in range(count)]


class TestCommittedLayouts:
    """Every measured layout, in the container it was measured in."""

    @pytest.mark.parametrize("record", LAYOUTS,
                             ids=[r["file"] for r in LAYOUTS])
    def test_total_matches_the_stored_answer(self, record, tmp_path,
                                             dv_device):
        """The reduction reproduces KLayout 0.30.9's total exactly."""
        layer = sc.source(ORACLE, record, str(tmp_path))
        # THE STORED TOTAL IS THE RAW SUM -- the reference's raw mode,
        # every row counted alone -- which is the raw() view's here.
        assert layer.raw().area().record() == record["answers"]["polygon"]

    @pytest.mark.parametrize("record", LAYOUTS,
                             ids=[r["file"] for r in LAYOUTS])
    def test_structural_counts_are_what_was_written(self, record, tmp_path):
        """The decoder found the rows and vertices the fixture wrote."""
        layer = sc.source(ORACLE, record, str(tmp_path))
        assert layer.size == record["polygon_count"]
        assert int(np.asarray(layer.sizes).sum()) == record["vertex_count"]

    def test_both_containers_agree(self, tmp_path):
        """One design, two decoders, one total."""
        totals = {record["format"]:
                  sc.source(ORACLE, record, str(tmp_path)).area().value
                  for record in LAYOUTS if record["file"].startswith("case.")}
        assert set(totals) == {"oasis", "gds"}
        assert len(set(totals.values())) == 1

    def test_the_fixture_is_the_projection_it_claims(self):
        """The three sibling fixtures cite one manifest digest."""
        digests = {command: sc.load(command)["source"]["manifest_sha256"]
                   for command in ("area", "bbox", "is_empty")}
        assert len(set(digests.values())) == 1
        assert ORACLE["variants"] == ["area@full_polygon_select"]


class TestRowSemantics:
    """What the eight-ring case was built to pin down."""

    def test_each_row_floors_before_the_sum(self, tmp_path):
        """Two half-dbu rings total zero, not one."""
        rows = {row["tag"]: int(row["area_dbu2"])
                for row in ORACLE["row_values"]}
        assert rows["odd_half_a"] == 0 and rows["odd_half_b_reverse"] == 0
        halves = sc.registered([[(10, 0), (10, 1), (11, 0)],
                                [(20, 0), (21, 0), (20, 1)]])
        assert halves.area().value == 0

    def test_winding_does_not_change_the_magnitude(self):
        """The same ring written both ways reports the same area."""
        forward = sc.registered([[(0, 0), (0, 4), (6, 4), (6, 0)]])
        reverse = sc.registered([[(0, 0), (6, 0), (6, 4), (0, 4)]])
        assert forward.area().value == reverse.area().value == 24

    def test_overlapping_rows_are_counted_once_and_twice_raw(self):
        """The area is the MERGED polygons' (the reference's
        ``merged_semantics``: 150 for these two boxes); ``raw()`` reads
        the rows as drawn and counts the overlap twice."""
        both = sc.registered([[(70, 0), (70, 10), (80, 10), (80, 0)],
                              [(75, 0), (75, 10), (85, 10), (85, 0)]])
        assert both.area().value == 150
        assert both.raw().area().value == 200

    def test_a_stitched_hole_nets_its_hole(self, tmp_path):
        """A cut-line donut needs no hole record to lose its hole."""
        rows = {row["tag"]: int(row["area_dbu2"])
                for row in ORACLE["row_values"]}
        assert rows["stitched_hole"] == 20 * 20 - 4 * 4

    def test_the_case_total_is_the_sum_of_its_rows(self):
        """The recorded rows add up to the recorded total, exactly."""
        rows = sum(int(row["area_dbu2"]) for row in ORACLE["row_values"])
        answer = sc.case_record(ORACLE)["answers"]["polygon"]
        assert str(rows) == answer["value_dbu2"]


class TestReceivers:
    """Owner, reference, select of select, and the empty reference."""

    def test_every_receiver_shape_matches(self, tmp_path, dv_device):
        """Each fixture receiver reduces to its stored total."""
        owner = sc.source(ORACLE, sc.case_record(ORACLE), str(tmp_path))
        for fact, layer in sc.receivers(owner, ORACLE):  # loop-ok: fixed
            want = fact["answers"]["area@full_polygon_select"]
            assert layer.raw().area().record() == want, fact["name"]

    def test_a_select_of_a_select_stays_one_hop(self, tmp_path):
        """Composition happens at construction, not at reduction."""
        owner = sc.source(ORACLE, sc.case_record(ORACLE), str(tmp_path))
        built = dict((fact["name"], layer)
                     for fact, layer in sc.receivers(owner, ORACLE))
        chained = built["select_of_select"]
        assert chained.index_ref.tolist() == [1, 7]

    def test_reducing_does_not_disturb_the_reference(self, tmp_path):
        """The index survives the reduction unchanged."""
        owner = sc.source(ORACLE, sc.case_record(ORACLE), str(tmp_path))
        ref = owner.select([1, 4, 7])
        before = ref.index_ref.tolist()
        ref.area()
        assert ref.index_ref.tolist() == before


class TestInMemoryRows:
    """The rows no encoder can write, and their exact answers."""

    def test_a_present_row_with_no_vertices_has_no_area(self):
        """Area zero, and the LAYER is still not empty."""
        layer = sc.registered([[]])
        assert layer.area().value == 0
        assert layer.size == 1 and not layer.is_empty()

    def test_an_empty_row_leaves_its_neighbours_alone(self):
        """The ring before an empty one keeps its own closing edge."""
        rings = [[(2, 0), (0, 3), (4, 3)], [], [(10, 0), (10, 5), (16, 0)]]
        assert sc.registered(rings).area().value == 6 + 0 + 15
        assert sc.registered(rings[:1] + rings[2:]).area().value == 21

    @pytest.mark.parametrize("ring", [[(7, -9)], [(0, 0), (3, 0), (9, 0)],
                                      [(0, 0), (3, 0), (3, 0), (9, 0)]],
                             ids=["point", "collinear", "repeated"])
    def test_degenerate_rings_have_zero_area(self, ring):
        """A row with no extent is zero, not an error."""
        assert sc.registered([ring]).area().value == 0

    def test_an_empty_layer_is_an_exact_zero(self):
        """No rows reduces through the same path, to zero."""
        answer = sc.registered([]).area()
        assert answer.value == 0 and answer.dimension == 2


class TestOverflowGuards:
    """R3c per ring, and INT64_MAX for the total. Both raise."""

    def test_a_near_limit_total_is_computed_exactly(self, dv_device):
        """31 rings of 2**58 each: a positive answer, not a refusal."""
        layer = sc.registered(_squares(31, SIDE), dtype=np.int64)
        assert str(layer.area().value) == ORACLE["deferred"]["safe_area_total"]

    def test_one_more_row_overflows_the_total(self):
        """The 32nd row reaches 2**63 and the sum refuses."""
        rows = ORACLE["deferred"]["overflow_area_row_count"]
        layer = sc.registered(_squares(rows, SIDE), dtype=np.int64)
        with pytest.raises(OverflowError, match="total area"):
            layer.area()

    def test_one_ring_can_exceed_the_budget_alone(self):
        """4 * 2 * (2**30)**2 is 2**63, so the RING is refused."""
        layer = sc.registered(_squares(1, 1 << 30), dtype=np.int64)
        with pytest.raises(OverflowError, match="budget"):
            layer.area()

    def test_a_signed_span_raises_before_it_is_subtracted(self):
        """A ring reaching both int64 limits has no computable extent."""
        layer = sc.registered([[(I64_MIN + 1, 0), (I64_MIN + 1, 4),
                                (I64_MAX, 4), (I64_MAX, 0)]],
                              dtype=np.int64)
        with pytest.raises(OverflowError, match="ring extent"):
            layer.area()

    def test_the_cheap_certificate_and_the_walk_agree(self):
        """A far-apart pair fails the global bound and still reduces."""
        rings = [[(-FAR, 0), (-FAR, 4), (-FAR + 6, 4), (-FAR + 6, 0)],
                 [(FAR, 0), (FAR, 5), (FAR + 6, 0)]]
        layer = sc.registered(rings, dtype=np.int64)
        assert layer.area().value == 24 + 15


class TestSurface:
    """The public shape, its arity split, and every refusal."""

    def test_no_argument_returns_a_scaled_integer(self, tmp_path):
        """The reduction, not a layer and not a float."""
        layer = sc.source(ORACLE, sc.case_record(ORACLE), str(tmp_path))
        answer = layer.raw().area()       # the stored total is the raw sum
        assert isinstance(answer, ScaledInteger)
        assert answer.dimension == 2 and answer.dbu == DBU
        assert answer.microns == Fraction(answer.value, DBU ** 2)
        assert str(answer) == "0.000763"

    @pytest.mark.parametrize("bounds", [(0.0, 1.0), (0.000024,), (0.0, None)],
                             ids=["window", "exact", "open"])
    def test_arguments_delegate_to_with_area(self, bounds, tmp_path):
        """A windowed call is the FILTER and still returns a layer."""
        layer = sc.source(ORACLE, sc.case_record(ORACLE), str(tmp_path))
        selected = layer.area(*bounds)
        assert isinstance(selected, Layer)
        assert selected.lay_type == "polygon_ref"
        assert selected.index_ref.tolist() == \
            layer.with_area(*bounds).index_ref.tolist()

    def test_three_bounds_are_refused(self):
        """The filter's own arity check still applies."""
        with pytest.raises(TypeError, match="one bound"):
            sc.registered([[(0, 0), (0, 4), (6, 4), (6, 0)]]).area(0, 1, 2)

    def test_an_edge_receiver_is_refused(self):
        """Area is not defined on edges, and says which kinds it takes."""
        with pytest.raises(TypeError, match="area reduces a polygon layer"):
            sc.edge_owner([(0, 0, 1, 1)]).area()

    def test_a_detached_layer_has_no_scale(self):
        """Without a layout there is no dbu to report the total in."""
        layer = Layer.from_vertices(55, 0, np.asarray([0, 0, 6, 6], np.int32),
                                    np.asarray([0, 4, 4, 0], np.int32),
                                    np.asarray([4], np.int64))
        with pytest.raises(NotImplementedError, match="no layout"):
            layer.area()

    def test_a_forgotten_reference_refuses_before_reducing(self, tmp_path):
        """The liveness check runs first, as it does everywhere else."""
        owner = sc.source(ORACLE, sc.case_record(ORACLE), str(tmp_path))
        ref = owner.select([0, 1])
        ref.forget()
        with pytest.raises(RuntimeError, match="forgotten"):
            ref.area()


class TestAnInfiniteBoundIsAnOpenOne:
    """`float("inf")` is the open bound docs/SYNTAX.md gives.

    Added 2026-09-04 from the GF180 regression, where
    `res_mk.area(15_000.001, float("inf"))` raised `ValueError: Invalid
    literal for Fraction: 'inf'` and took the whole hres, lres and pres
    tables with it -- three tables, every rule reporting `exception`.
    The bound reached the exact conversion as a number, and
    `Fraction(str(inf))` is `Fraction("inf")`.

    Two deck sites had already been rewritten to `None` around it, with
    the failure recorded in the comment; the engine is what was wrong.
    """

    def test_it_selects_what_the_open_bound_selects(self):
        rows = sc.registered([[(0, 0), (0, 40), (60, 40), (60, 0)],
                              [(100, 0), (100, 2), (102, 2), (102, 0)]])
        big = 1.0 / (DBU * DBU)
        assert (rows.area(big, float("inf")).size
                == rows.area(big, None).size == 2)

    def test_the_lower_bound_opens_too(self):
        rows = sc.registered([[(0, 0), (0, 40), (60, 40), (60, 0)]])
        assert rows.with_area(float("-inf"), 1e9).size == 1

    def test_an_edge_length_bound_opens_the_same_way(self):
        rows = sc.registered([[(0, 0), (0, 40), (60, 40), (60, 0)]])
        edges = rows.to_edges()
        assert (edges.with_length(0.001, float("inf")).size
                == edges.with_length(0.001, None).size == 4)

    def test_the_exact_form_refuses_it(self):
        """`with_area(inf)` is not a window; opening both ends would
        select every row and read as an answer."""
        rows = sc.registered([[(0, 0), (0, 40), (60, 40), (60, 0)]])
        with pytest.raises(ValueError, match="not an open bound"):
            rows.with_area(float("inf"))

    def test_a_finite_bound_is_untouched(self):
        """The normalisation must not reach an ordinary number."""
        rows = sc.registered([[(0, 0), (0, 40), (60, 40), (60, 0)],
                              [(100, 0), (100, 2), (102, 2), (102, 0)]])
        # 2400 dbu**2 and 4 dbu**2 at dbu=1000, so a floor of ten
        # dbu**2 (1e-5 um**2) keeps the big row alone.
        assert rows.area(1e-5, 1.0).size == 1
