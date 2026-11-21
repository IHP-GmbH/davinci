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
"""The corpus's flattened edge comparison: interaction step and directed NOT step."""

import klayout.db as db
import pytest

from hiercorpus.compare import (DISTANCE_CHECKS, _directed_difference, _FlatPair,
                                _interaction_difference)

pytestmark = [pytest.mark.host]


def E(*xy):
    return db.Edge(*xy)


def P(first, second, symmetric=False):
    return db.EdgePair(first, second, symmetric)


def both_steps(kind, a, b):
    return _interaction_difference(kind, _FlatPair(a, b)) or _directed_difference(kind, a, b)


def test_identical_and_fragmented_edges_agree():
    whole = [E(0, 0, 400, 0)]
    pieces = [E(0, 0, 150, 0), E(150, 0, 400, 0)]
    assert both_steps("edge", whole, pieces) is None


def test_a_reversed_edge_fails_only_the_directed_step():
    a, b = [E(0, 0, 400, 0)], [E(400, 0, 0, 0)]
    assert _interaction_difference("edge", _FlatPair(a, b)) is None
    # The two sides land in different direction classes: each class reports
    # the side it holds, so the first class reached names one of them.
    reason = _directed_difference("edge", a, b)
    assert reason and "length 400" in reason


def test_a_segment_at_the_other_end_fails_although_it_touches_a_neighbour():
    # A square's start segments against its end segments: each start segment
    # touches the previous edge's end segment at their shared corner.
    ring = [(0, 0), (0, 400), (400, 400), (400, 0)]
    edges = [(ring[k], ring[(k + 1) % 4]) for k in range(4)]

    def segment(p, q, at_start):
        (x1, y1), (x2, y2) = p, q
        ux, uy = (x2 - x1) // 400, (y2 - y1) // 400
        if at_start:
            return E(x1, y1, x1 + 50 * ux, y1 + 50 * uy)
        return E(x2 - 50 * ux, y2 - 50 * uy, x2, y2)

    a = [segment(p, q, True) for p, q in edges]
    b = [segment(p, q, False) for p, q in edges]
    assert _interaction_difference("edge", _FlatPair(a, b)) is None
    reason = _directed_difference("edge", a, b)
    assert reason and "engine-only length 0 " not in reason and "reference-only length 0 " not in reason


@pytest.mark.parametrize("shift,equal", [(1, True), (2, False)])
def test_the_edge_tolerance_is_one_dbu(shift, equal):
    a, b = [E(0, 0, 0, 50 + shift)], [E(0, 0, 0, 50)]
    assert (_directed_difference("edge", a, b) is None) == equal
    a, b = [E(0, shift, 100, shift)], [E(0, 0, 100, 0)]
    assert (_directed_difference("edge", a, b) is None) == equal


def test_asymmetric_pairs_keep_first_and_second_apart():
    f, s = E(0, 0, 100, 0), E(100, 50, 0, 50)
    assert _directed_difference("edge_pair", [P(f, s)], [P(f, s)]) is None
    assert "(first," in _directed_difference("edge_pair", [P(f, s)], [P(s, f)])


def test_symmetric_pairs_compare_their_two_edges_unordered():
    f, s = E(0, 0, 100, 0), E(100, 50, 0, 50)
    assert _directed_difference("edge_pair", [P(f, s, True)], [P(s, f, True)]) is None


def test_distance_checks_are_judged_by_interaction_only():
    assert {"width", "space", "isolated", "notch", "separation", "sep",
            "overlap", "enclosing", "enclosed"} == set(DISTANCE_CHECKS)
    assert "with_distance" not in DISTANCE_CHECKS and "first_edges" not in DISTANCE_CHECKS
