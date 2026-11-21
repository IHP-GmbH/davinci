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
"""Ring identity (``in_`` / ``not_in``) and ordered-subset rows over whole columns.

The argument's rings are sorted once by value and each subject ring is looked
up by binary search; checked against klayout.db's ``in_`` / ``not_in`` on raw
regions (cyclic starts, repeated values, holes, near misses) and, for the
ordered-subset positions, against a selection's own rows.
"""

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import _kernel


@pytest.fixture(autouse=True)
def native(monkeypatch):
    """The compiled route, one thread."""
    monkeypatch.setattr(davinci.settings, "threads", 1)


def _raw(rings, width=64):
    """An unmerged region over rings given as point lists."""
    return _kernel.Region.from_rings(
        1, np.array([p[0] for r in rings for p in r], dtype=f"int{width}"),
        np.array([p[1] for r in rings for p in r], dtype=f"int{width}"),
        np.array([len(r) for r in rings], dtype=np.int64), merge=False)


SQUARE = [(0, 0), (0, 10), (10, 10), (10, 0)]
L_SHAPE = [(100, 0), (100, 30), (110, 30), (110, 10), (130, 10), (130, 0)]


def _rotated(ring, k):
    return ring[k:] + ring[:k]


SUBJECT = [SQUARE, _rotated(SQUARE, 2), L_SHAPE, _rotated(L_SHAPE, 3),
           [(0, 0), (0, 11), (10, 11), (10, 0)],            # a near miss
           [(500, 0), (500, 5), (505, 5), (505, 0)], SQUARE]   # absent; a third copy
ARGUMENT = [_rotated(SQUARE, 1), _rotated(L_SHAPE, 5), _rotated(L_SHAPE, 1)]


def _polygons(rings):
    return [kdb.Polygon([kdb.Point(*p) for p in ring]) for ring in rings]


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("negate", [False, True])
def test_identity_equals_klayout(width, negate):
    """Cyclic starts match, multiplicity is the subject's, near misses do not."""
    got = _kernel.port_p2_identity(_raw(SUBJECT, width), _raw(ARGUMENT, width), negate)
    a, b = kdb.Region(), kdb.Region()
    for polygon in _polygons(SUBJECT):  # loop-ok: fixture
        a.insert(polygon)
    for polygon in _polygons(ARGUMENT):  # loop-ok: fixture
        b.insert(polygon)
    a.merged_semantics = b.merged_semantics = False
    want = (a.not_in(b) if negate else a.in_(b)).count()
    assert len(got) == want
    assert got.tolist() == ([4, 5] if negate else [0, 1, 2, 3, 6])


def test_identity_of_empty_operands():
    """An empty argument matches nothing; an empty subject answers nothing."""
    empty = _raw([])
    assert _kernel.port_p2_identity(_raw(SUBJECT), empty, False).tolist() == []
    assert len(_kernel.port_p2_identity(_raw(SUBJECT), empty, True)) == len(SUBJECT)
    assert _kernel.port_p2_identity(empty, _raw(ARGUMENT), False).tolist() == []


def test_selected_rows_follow_duplicates_in_order():
    """Rings of one value are named in order, each once, first unused first.

    Rows 2 and 3 are one value (the same ring from another start), so a
    selection of row 3 names row 2: equal values are interchangeable rows.
    """
    source = _raw(SUBJECT)
    picked = source.select([0, 1, 3, 6])
    assert _kernel.port_p2_selected_rows(source, picked).tolist() == [0, 1, 2, 6]
    picked = source.select([0, 1, 2, 3, 6])
    assert _kernel.port_p2_selected_rows(source, picked).tolist() == [0, 1, 2, 3, 6]
    with pytest.raises(ValueError, match="ordered subset"):
        _kernel.port_p2_selected_rows(source, _raw([[(900, 0), (900, 1), (901, 1), (901, 0)]]))


def test_identity_scales_with_the_columns():
    """N and 10 N rows of repeated values answer by value, not by pairs."""
    for n in (1000, 10000):  # loop-ok: two sizes
        rings = [_rotated([(10 * (i % 7), 0), (10 * (i % 7), 5), (10 * (i % 7) + 5, 5), (10 * (i % 7) + 5, 0)], i % 4)
                 for i in range(n)]
        got = _kernel.port_p2_identity(_raw(rings), _raw(rings[:3]), False)
        assert len(got) == sum(1 for i in range(n) if i % 7 < 3)
