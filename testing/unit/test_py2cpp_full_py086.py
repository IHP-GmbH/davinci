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
"""The two-layer check's choice of receiver rows against the reference body, and its scaling."""
import numpy as np
import pytest

from davinci import _cppchecks, _kernel
from davinci.settings import settings
from test_py2cpp_full_py085 import (KEY, FEW, octagon, rect, ref_near_partner, region, row_of_boxes,
                                    same_region)

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)


def raw(rings):
    """Rows as held: unmerged, duplicates kept."""
    xs = np.array([p[0] for r in rings for p in r], dtype=np.int64)
    ys = np.array([p[1] for r in rings for p in r], dtype=np.int64)
    sizes = np.array([len(r) for r in rings], dtype=np.int64)
    return _kernel.Region.from_rings(KEY, xs, ys, sizes, merge=False)


def ref_reached(rows, partner, few, reach, sloped_reach, whole_clusters):
    """The reference body of the row choice in ``_cpp_receiver`` (0 many, 1 most, 2 some)."""
    count = rows.count()
    if partner.count() * few > count:
        return 0, None
    reached = rows.rows_in_reach(partner, reach, count // 2, whole_clusters=whole_clusters,
                                 sloped_reach=sloped_reach)
    if 2 * len(reached) > count:
        return 1, None
    return 2, reached


def same_answer(got, want):
    assert got[0] == want[0]
    if want[1] is None:
        assert got[1] is None
    else:
        assert got[1].dtype == want[1].dtype and got[1].shape == want[1].shape
        np.testing.assert_array_equal(got[1], want[1])


NEAR_THREE = [rect(3150, 0, 3250, 100)]
FOUR_APART = [rect(1150, 0, 1250, 100), rect(3150, 0, 3250, 100), rect(9150, 0, 9250, 100),
              rect(20150, 0, 20250, 100)]
CASES = {
    "some": (row_of_boxes(40), NEAR_THREE, 16, 100, 100, True, 2),
    "some_not_clusters": (row_of_boxes(40), NEAR_THREE, 16, 100, 100, False, 2),
    "sloped_reach": (row_of_boxes(40), [octagon(3500, 50, 40, 15)], 16, 100, 400, False, 2),
    "sloped_default": (row_of_boxes(40), [octagon(3200, 50, 40, 15)], 16, 100, -1, True, 2),
    "duplicates": (row_of_boxes(40) + row_of_boxes(40), NEAR_THREE, 16, 100, 100, True, 2),
    "duplicate_rows_most": (row_of_boxes(4) * 5, [rect(0, 0, 3100, 100)], 16, 100, 100, True, 1),
    "many_partners": (row_of_boxes(40), FOUR_APART, 16, 100, 100, True, 0),
    "partner_share_is_exact": (row_of_boxes(64), FOUR_APART, 16, 100, 100, True, 2),
    "partner_share_just_past": (row_of_boxes(63), FOUR_APART, 16, 100, 100, True, 0),
    "ask_always": (row_of_boxes(40), FOUR_APART, 0, 100, 100, True, 2),
    "most_reached": (row_of_boxes(40), [rect(0, 0, 30000, 100)], 16, 100, 100, True, 1),
    "exactly_half": (row_of_boxes(40), [rect(0, 0, 19100, 100)], 16, 100, 100, True, 2),
    "just_past_half": (row_of_boxes(40), [rect(0, 0, 20100, 100)], 16, 100, 100, True, 1),
    "no_row_reached": (row_of_boxes(40), [rect(500000, 0, 500100, 100)], 16, 100, 100, True, 2),
    "int32_edge": ([rect((1 << 31) - 120, 0, (1 << 31) - 20, 100)] + row_of_boxes(39, -(1 << 31)),
                   [rect((1 << 31) - 10, 0, (1 << 31) + 90, 100)], 16, 100, 100, False, 2),
}


@pytest.mark.parametrize("name", list(CASES))
def test_the_row_choice_matches_the_reference(name):
    rings, partner_rings, few, reach, sloped, whole, state = CASES[name]
    rows, partner = raw(rings), region(partner_rings)
    want = ref_reached(rows, partner, few, reach, sloped, whole)
    assert want[0] == state
    same_answer(_kernel.distance_reached_rows(rows, partner, few, reach, sloped, whole), want)


@pytest.mark.parametrize("few", [0, 1, 16, 1 << 40])
@pytest.mark.parametrize("whole", [True, False])
def test_the_row_choice_follows_the_share_and_the_clusters(few, whole):
    rows, partner = raw(row_of_boxes(64)), region(FOUR_APART)
    same_answer(_kernel.distance_reached_rows(rows, partner, few, 100, 100, whole),
                ref_reached(rows, partner, few, 100, 100, whole))


def outcome(call):
    try:
        return "ok", call()
    except Exception as exc:  # the answer or the refusal, whichever it is
        return type(exc), str(exc)


def test_empty_rows_and_an_empty_partner():
    empty = _kernel.Region.empty(KEY)
    rows, partner = raw(row_of_boxes(8)), region(NEAR_THREE)
    for few in (0, FEW):  # loop-ok: two settings
        for first, second in ((empty, partner), (rows, empty)):  # loop-ok: two operand pairs
            want = outcome(lambda: ref_reached(first, second, few, 100, 100, True))
            got = outcome(lambda: _kernel.distance_reached_rows(first, second, few, 100, 100, True))
            assert got[0] == want[0]
            if want[0] == "ok":
                same_answer(got[1], want[1])
            else:
                assert got[1] == want[1]


def test_a_negative_reach_is_refused_only_once_the_partner_is_few():
    rows = raw(row_of_boxes(40))
    with pytest.raises(ValueError) as want:
        ref_reached(rows, region(NEAR_THREE), FEW, -1, -1, True)
    with pytest.raises(ValueError) as got:
        _kernel.distance_reached_rows(rows, region(NEAR_THREE), FEW, -1, -1, True)
    assert str(got.value) == str(want.value)
    # two faults: many partners and a negative reach -- the base never asked
    many = region(FOUR_APART)
    assert ref_reached(rows, many, 1 << 20, -1, -1, True) == (0, None)
    assert _kernel.distance_reached_rows(rows, many, 1 << 20, -1, -1, True) == (0, None)


def test_a_forgotten_handle_reads_as_the_base_did():
    partner = region(NEAR_THREE)
    with pytest.raises(AttributeError) as want:
        None.count()
    with pytest.raises(AttributeError) as got:
        _kernel.distance_reached_rows(None, partner, FEW, 100, 100, True)
    assert str(got.value) == str(want.value)
    with pytest.raises(TypeError):
        _kernel.distance_reached_rows(partner, None, FEW, 100, 100, True)


def test_the_near_partner_selection_of_unmerged_and_duplicated_receivers():
    rings = row_of_boxes(40) + row_of_boxes(40)
    for receiver in (raw(rings), region(rings), raw(row_of_boxes(40))):  # loop-ok: three carriers
        partner = region(NEAR_THREE)
        got = _cppchecks._near_partner(receiver, partner, 100, 100)
        want = ref_near_partner(receiver, partner, 100, 100)
        assert (got is receiver) == (want is receiver)
        same_region(got, want)
