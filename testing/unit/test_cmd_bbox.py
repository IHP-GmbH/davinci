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
"""``bbox`` on BOTH receivers -- polygon vertices and edge endpoints.

One command, two variants, one answer: the box of a polygon layer and
the box of the edges derived from it are the same four numbers, and the
fixture asserts that rather than assuming it.

The edge side is the half that can be got wrong quietly. Reducing only
first endpoints loses x=0 of ``(6,0) -> (0,0)``; reducing only second
endpoints loses x=105 of ``(105,-3) -> (90,-3)``; both mistakes still
produce a plausible box. The three-row owner here is built so each one
changes the answer.

NO ARITHMETIC IS PART OF THIS COMMAND. The corners are coordinates that
were already in the columns, so the int64 rows reaching INT64_MIN+1 and
INT64_MAX come back exactly -- a box that a width-native subtraction
could not even express.
"""

import numpy as np
import pytest

import _scalarcases as sc
from davinci.layer import Layer
from davinci.results import Box

ORACLE = sc.load("bbox")
LAYOUTS = ORACLE["layouts"]
EDGES = ORACLE["edge_receivers"]
DBU = ORACLE["dbu_per_um"]
I64_MIN, I64_MAX = -(1 << 63), (1 << 63) - 1
B64 = 1 << 33

# The three-row owner of the S6 edge pattern. Its extremes need BOTH
# endpoint columns: x=0 is an endpoint, x=105 is a start.
THREE = ((6, 0, 0, 0), (40, 20, 60, 20), (105, -3, 90, -3))


def _reversed(rows):
    """The same undirected edges, written the other way round.

    Parameters
    ----------
    rows : sequence of tuple
        ``(x1, y1, x2, y2)`` per edge.

    Returns
    -------
    list
        The rows with their endpoints swapped.
    """
    return [(x2, y2, x1, y1) for x1, y1, x2, y2 in rows]


class TestCommittedLayouts:
    """Every measured layout, on both receivers."""

    @pytest.mark.parametrize("record", LAYOUTS,
                             ids=[r["file"] for r in LAYOUTS])
    def test_polygon_box_matches_the_stored_answer(self, record, tmp_path,
                                                   dv_device):
        """VAR 2 reproduces KLayout 0.30.9's box exactly."""
        layer = sc.source(ORACLE, record, str(tmp_path))
        assert layer.bbox.record() == record["answers"]["polygon"]

    @pytest.mark.parametrize("record", LAYOUTS,
                             ids=[r["file"] for r in LAYOUTS])
    def test_edge_box_matches_the_stored_answer(self, record, tmp_path,
                                                dv_device):
        """VAR 3 reproduces the same box from the derived edges."""
        layer = sc.source(ORACLE, record, str(tmp_path))
        assert layer.to_edges().bbox.record() == record["answers"]["edges"]

    @pytest.mark.parametrize("record", LAYOUTS,
                             ids=[r["file"] for r in LAYOUTS])
    def test_the_two_receivers_agree(self, record, tmp_path):
        """A layer and its edges bound the same region."""
        layer = sc.source(ORACLE, record, str(tmp_path))
        assert layer.bbox == layer.to_edges().bbox

    def test_both_containers_agree(self, tmp_path):
        """One design, two decoders, one box."""
        boxes = {record["format"]:
                 sc.source(ORACLE, record, str(tmp_path)).bbox
                 for record in LAYOUTS if record["file"].startswith("case.")}
        assert set(boxes) == {"oasis", "gds"}
        assert boxes["oasis"] == boxes["gds"]

    def test_the_width_follows_the_run_not_the_file_name(self, tmp_path):
        """int64 only where the coordinates need it."""
        widths = {record["file"]:
                  sc.source(ORACLE, record, str(tmp_path)).bbox.coord_width
                  for record in LAYOUTS}
        assert widths["int64.oas"] == 64
        assert all(widths[name] == 32
                   for name in widths if name != "int64.oas")


class TestReceivers:
    """Owner, reference, select of select, and the empty reference."""

    def test_every_polygon_receiver_matches(self, tmp_path, dv_device):
        """Each fixture receiver bounds exactly its own rows."""
        owner = sc.source(ORACLE, sc.case_record(ORACLE), str(tmp_path))
        for fact, layer in sc.receivers(owner, ORACLE):  # loop-ok: fixed
            want = fact["answers"]["bbox@full_polygon_select"]
            assert layer.bbox.record() == want, fact["name"]

    def test_implicit_edge_reference(self, tmp_path, dv_device):
        """select_edges over a polygon owner, with no edge array built."""
        owner = sc.source(ORACLE, sc.case_record(ORACLE), str(tmp_path))
        ref = owner.select_edges(EDGES["implicit_owner_rows"])
        assert ref.lay_type == "edge_ref"
        assert ref.bbox.record() == EDGES["implicit_bbox"]

    def test_implicit_reference_through_a_polygon_reference(self, tmp_path):
        """Two hops resolve to the same ultimate edge rows, and one box."""
        owner = sc.source(ORACLE, sc.case_record(ORACLE), str(tmp_path))
        two = (owner.select(EDGES["implicit_ref_polygon_rows"])
               .select_edges(EDGES["implicit_ref_local_rows"]))
        assert two.index_ref.tolist() == EDGES["implicit_owner_rows"]
        assert two.bbox.record() == EDGES["implicit_bbox"]

    def test_generated_owner_and_its_references(self, tmp_path, dv_device):
        """A materialised EdgeArray answers like the implicit rows."""
        owner = sc.source(ORACLE, sc.case_record(ORACLE), str(tmp_path))
        built = owner.raw().to_edges()      # the rows as drawn
        assert built.size == sc.case_record(ORACLE)["implicit_edge_count"]
        assert built.bbox.record() == EDGES["generated_bbox"]
        ref = built.select(EDGES["generated_owner_rows"])
        assert ref.bbox.record() == EDGES["generated_bbox"]

    def test_selecting_from_an_edge_reference_stays_one_hop(self, tmp_path):
        """Positions in the reference map to ultimate rows at construction."""
        owner = sc.source(ORACLE, sc.case_record(ORACLE), str(tmp_path))
        ref = owner.raw().to_edges().select(EDGES["generated_owner_rows"])
        narrowed = ref.select(EDGES["generated_select_positions"])
        assert narrowed.index_ref.tolist() == \
            EDGES["generated_select_ultimate_rows"]
        assert narrowed.bbox.record() == EDGES["generated_select_bbox"]

    def test_the_implicit_reference_narrows_the_same_way(self, tmp_path):
        """The implicit and generated edge spaces are one row space."""
        owner = sc.source(ORACLE, sc.case_record(ORACLE), str(tmp_path))
        ref = owner.select_edges(EDGES["implicit_owner_rows"])
        narrowed = ref.select(EDGES["generated_select_positions"])
        assert narrowed.bbox.record() == EDGES["generated_select_bbox"]


class TestEdgeOwners:
    """Directed edges, built in memory, where both endpoints matter."""

    def test_both_endpoint_columns_are_reduced(self, dv_device):
        """Either column alone loses one extreme of this owner."""
        assert sc.edge_owner(THREE).bbox.coords_dbu == (0, -3, 105, 20)

    def test_direction_does_not_change_the_answer(self):
        """Reversing every edge bounds the same region."""
        assert (sc.edge_owner(_reversed(THREE)).bbox
                == sc.edge_owner(THREE).bbox)

    def test_a_zero_length_edge_is_a_point_box(self):
        """Degenerate, and still a real box rather than an empty one."""
        box = sc.edge_owner([(500, -7, 500, -7)]).bbox
        assert not box.empty and box.coords_dbu == (500, -7, 500, -7)

    def test_an_edge_owner_with_no_rows_is_empty(self):
        """No rows, no box -- and the run's width is still reported."""
        box = sc.edge_owner([]).bbox
        assert box.empty and box.coords_dbu is None and box.coord_width == 64

    def test_int64_endpoints_are_copied_exactly(self, dv_device):
        """The S6 int64 owner, corner for corner."""
        rows = [(-B64, -4, -B64 + 9, 12), (B64 + 7, 20, B64, -5)]
        box = sc.edge_owner(rows).bbox
        assert box.coords_dbu == (-B64, -5, B64 + 7, 20)
        assert box.coord_width == 64

    def test_the_signed_extremes_survive(self):
        """A span no int64 subtraction could express is still a box."""
        box = sc.edge_owner([(I64_MIN + 1, 0, I64_MAX, 5)]).bbox
        assert box.coords_dbu == (I64_MIN + 1, 0, I64_MAX, 5)
        assert box.width.value == I64_MAX - I64_MIN - 1


class TestInMemoryRows:
    """Geometric emptiness against object emptiness."""

    def test_a_layer_with_no_rows_has_no_box(self):
        """The empty state, reached through the ordinary path."""
        box = sc.registered([]).bbox
        assert box.empty and box.coords_dbu is None

    def test_a_present_row_with_no_vertices_has_no_box(self):
        """An empty BOX and a non-empty LAYER are different answers."""
        layer = sc.registered([[]])
        assert layer.bbox.empty and not layer.is_empty()

    def test_a_point_row_is_a_point_box(self):
        """Zero area, and a real box at that point."""
        assert sc.registered([[(7, -9)]]).bbox.coords_dbu == (7, -9, 7, -9)

    def test_a_collinear_row_keeps_its_extent(self):
        """No area, but a real box -- as KLayout 0.30.9 reports it."""
        rows = [[(0, 2), (4, 2), (9, 2)]]
        assert sc.registered(rows).bbox.coords_dbu == (0, 2, 9, 2)

    def test_an_empty_row_does_not_hide_a_real_one(self):
        """A row with no vertices contributes nothing, not a sentinel."""
        rows = [[], [(7, -9)]]
        assert sc.registered(rows).bbox.coords_dbu == (7, -9, 7, -9)

    def test_int64_polygon_extremes_are_copied_exactly(self):
        """A ring at both signed limits bounds, even where area refuses."""
        rows = [[(I64_MIN + 1, 0), (I64_MIN + 1, 4), (I64_MAX, 4),
                 (I64_MAX, 0)]]
        layer = sc.registered(rows, dtype=np.int64)
        assert layer.bbox.coords_dbu == (I64_MIN + 1, 0, I64_MAX, 4)
        with pytest.raises(OverflowError):
            layer.area()


class TestSurface:
    """The public shape and every refusal."""

    def test_bbox_is_a_property(self, tmp_path):
        """The decks read it without parentheses, so it must be one."""
        assert isinstance(Layer.__dict__["bbox"], property)
        layer = sc.source(ORACLE, sc.case_record(ORACLE), str(tmp_path))
        assert isinstance(layer.bbox, Box)
        with pytest.raises(TypeError, match="not callable"):
            layer.bbox()

    def test_an_edge_pair_kind_would_be_refused(self):
        """The accepted kinds are named in the refusal, not implied."""
        layer = sc.registered([[(0, 0), (0, 4), (6, 4), (6, 0)]])
        layer._lay_type = "text"
        with pytest.raises(TypeError,
                           match="bbox reduces a polygon or edge layer"):
            layer.bbox

    def test_a_detached_layer_has_no_scale(self):
        """Corners are dimensional, so they need the run's dbu."""
        layer = Layer.from_vertices(55, 0, np.asarray([0, 0, 6, 6], np.int32),
                                    np.asarray([0, 4, 4, 0], np.int32),
                                    np.asarray([4], np.int64))
        with pytest.raises(NotImplementedError, match="no layout"):
            layer.bbox

    def test_a_forgotten_reference_refuses_before_reducing(self, tmp_path):
        """The liveness check runs first, as it does everywhere else."""
        owner = sc.source(ORACLE, sc.case_record(ORACLE), str(tmp_path))
        ref = owner.select([0, 1])
        ref.forget()
        with pytest.raises(RuntimeError, match="forgotten"):
            ref.bbox

    def test_the_deck_accessors_read_as_microns(self, tmp_path):
        """``chip_bbox.width`` and ``.height``, exactly and as decimals."""
        layer = sc.source(ORACLE, sc.case_record(ORACLE), str(tmp_path))
        box = layer.bbox
        assert str(box.width) == "0.105" and str(box.height) == "0.023"
        assert str(box) == "(0,-0.003;0.105,0.02)"
        assert box.left.value == 0 and box.top.value == 20
