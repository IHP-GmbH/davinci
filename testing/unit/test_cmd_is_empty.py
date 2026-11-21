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
"""``is_empty`` -- whether there are ROWS, and nothing about geometry.

KLayout spells it ``is_empty?``, which Python cannot; the decks write
``seal_l_l1.is_empty()``, so it is a method without the question mark.

The command is one comparison, and the whole risk is answering a
different question. A row with no vertices, a point row and a collinear
row all have zero area and an empty bounding box, and every one of them
makes the layer NOT empty -- confirmed against KLayout 0.30.9, which
reports ``count=1, is_empty?=false, area=0`` for a one-vertex polygon.
So the tests below poison ``row_vertices`` and demand the answer
anyway: consulting a coordinate to decide this is the defect.
"""

import numpy as np
import pytest

import _scalarcases as sc
from davinci.layer import Layer

ORACLE = sc.load("is_empty")
LAYOUTS = ORACLE["layouts"]
RING = [(0, 0), (0, 4), (6, 4), (6, 0)]


class TestCommittedLayouts:
    """Every measured layout, in the container it was measured in."""

    @pytest.mark.parametrize("record", LAYOUTS,
                             ids=[r["file"] for r in LAYOUTS])
    def test_matches_the_stored_answer(self, record, tmp_path, dv_device):
        """The predicate reproduces KLayout 0.30.9's answer."""
        layer = sc.source(ORACLE, record, str(tmp_path))
        got = {"kind": "bool", "value": layer.is_empty()}
        assert got == record["answers"]["polygon"]

    def test_both_containers_agree(self, tmp_path):
        """One design, two decoders, one answer."""
        answers = {record["format"]:
                   sc.source(ORACLE, record, str(tmp_path)).is_empty()
                   for record in LAYOUTS if record["file"].startswith("case.")}
        assert answers == {"oasis": False, "gds": False}

    def test_an_absent_layer_is_not_a_failed_load(self, tmp_path):
        """``empty.oas`` has a populated guard layer and no source."""
        record = sc.case_record(ORACLE, "empty.oas")
        layer = sc.source(ORACLE, record, str(tmp_path))
        assert layer.is_empty() and layer.size == 0
        assert record["guard_rings"] and not record["source_rings"]


class TestReceivers:
    """Owner, reference, select of select, and the empty reference."""

    def test_every_receiver_shape_matches(self, tmp_path, dv_device):
        """A reference counts its own rows, not the owner's."""
        owner = sc.source(ORACLE, sc.case_record(ORACLE), str(tmp_path))
        for fact, layer in sc.receivers(owner, ORACLE):  # loop-ok: fixed
            want = fact["answers"]["is_empty?@full_polygon_select"]
            got = {"kind": "bool", "value": layer.is_empty()}
            assert got == want, fact["name"]

    def test_an_empty_reference_into_a_full_owner_is_empty(self, tmp_path):
        """The reference's own row count is the whole answer."""
        owner = sc.source(ORACLE, sc.case_record(ORACLE), str(tmp_path))
        assert not owner.is_empty()
        assert owner.select([]).is_empty()


class TestObjectNotGeometry:
    """Zero area is not emptiness, and no coordinate is read."""

    @pytest.mark.parametrize("rings,expected", [
        ([], True),
        ([[]], False),
        ([[(7, -9)]], False),
        ([[(0, 2), (4, 2), (9, 2)]], False),
        ([[], []], False),
    ], ids=["no rows", "one empty row", "point", "collinear", "two empty"])
    def test_row_count_decides(self, rings, expected):
        """Present rows make a layer non-empty whatever they contain."""
        assert sc.registered(rings).is_empty() is expected

    def test_a_zero_area_layer_is_not_an_empty_one(self):
        """Three answers, three questions, one layer."""
        layer = sc.registered([[(0, 2), (4, 2), (9, 2)]])
        assert layer.area().value == 0
        assert not layer.bbox.empty
        assert not layer.is_empty()

    def test_no_vertex_is_consulted(self, monkeypatch, tmp_path):
        """Poisoning the vertex stream must not change the answer."""
        owner = sc.registered([RING, [(9, 9)]])
        ref = owner.select([1])

        def poisoned(self):
            raise AssertionError("is_empty read vertices")

        monkeypatch.setattr(Layer, "row_vertices", poisoned)
        assert not owner.is_empty() and not ref.is_empty()
        assert sc.registered([]).is_empty()


class TestSurface:
    """The public shape and every refusal."""

    def test_is_empty_is_a_method(self):
        """A property would hand a deck a bool it then calls."""
        assert callable(Layer.__dict__["is_empty"])
        assert not isinstance(Layer.__dict__["is_empty"], property)
        assert sc.registered([]).is_empty() is True

    def test_the_result_is_a_plain_bool(self):
        """Not a tensor, not numpy -- ``if layer.is_empty():`` must work."""
        assert type(sc.registered([]).is_empty()) is bool

    def test_an_edge_receiver_is_refused(self):
        """Out of this group's matrix, and the refusal says so."""
        with pytest.raises(TypeError,
                           match="is_empty reduces a polygon layer"):
            sc.edge_owner([(0, 0, 1, 1)]).is_empty()

    def test_a_detached_layer_still_answers(self):
        """No dbu is needed for a question with no dimension."""
        layer = Layer.from_vertices(55, 0, np.asarray([0, 0, 6, 6], np.int32),
                                    np.asarray([0, 4, 4, 0], np.int32),
                                    np.asarray([4], np.int64))
        assert layer.is_empty() is False

    def test_a_forgotten_reference_refuses(self, tmp_path):
        """Liveness first, even for a question the metadata could answer."""
        owner = sc.source(ORACLE, sc.case_record(ORACLE), str(tmp_path))
        ref = owner.select([0, 1])
        ref.forget()
        with pytest.raises(RuntimeError, match="forgotten"):
            ref.is_empty()
