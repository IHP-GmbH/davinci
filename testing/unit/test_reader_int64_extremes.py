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
"""The OASIS reader at the edge of int64: a file is read exactly or refused.

OASIS states coordinates as integers of any size, and a placement, an
array step or a run of point-list deltas ADDS them. Every value in the
file can fit int64 while their sum does not: a shape at 2**62 placed at
2**62, an array of 2**20 copies 2**50 apart, two deltas of 3 * 2**61. The
reader used to add them in plain int64 -- undefined behaviour, and in
practice a wrapped coordinate on the far side of the plane that the rest
of the run took as real (UBSan at the index's ``shifted_bbox`` and the
repetition products, and the run's extent at -2**63).

Such a file is now REFUSED when it is opened (OverflowError), because the
geometry index reads every record and every placement at open with
checked arithmetic. A file whose sums fit, however far out, still opens.
"""

import pytest

import _oasisgen as oas
import davinci

# THE READER IS THE HOST: opening a file is C++ on the cpu in every run.
pytestmark = pytest.mark.host

B62 = 1 << 62


def _write(tmp_path, name, body):
    """Write an OASIS file of `body` (everything between START and END)."""
    path = tmp_path / name
    path.write_bytes(oas.assemble(body))
    return str(path)


def _leaf_and_top(top_body):
    """LEAF (a 2**20 square at the top right of 2**62) and TOP holding `top_body`."""
    return (oas.cell(name="LEAF")
            + oas.rectangle(1, 0, B62 - (1 << 20), B62 - (1 << 20), 1 << 20, 1 << 20)
            + oas.cell(name="TOP") + top_body)


class TestASumPastInt64IsRefused:
    """Each way a file's coordinates add up past int64 is refused at open."""

    def test_a_placement(self, tmp_path):
        # The leaf's corner at 2**62, placed at x = 2**62: 2**63.
        path = _write(tmp_path, "placed.oas", _leaf_and_top(
            oas.placement(name="LEAF", x=B62, y=0)))
        with pytest.raises(OverflowError, match="does not fit int64"):
            davinci.Layout(path)

    def test_an_array(self, tmp_path):
        # (2**20 - 1) copies 2**50 apart: ~2**70.
        body = (oas.cell(name="LEAF") + oas.rectangle(1, 0, 0, 0, 10, 10)
                + oas.cell(name="TOP")
                + oas.placement(name="LEAF", rep=oas.repetition(
                    1, nx=1 << 20, ny=2, dx=1 << 50, dy=10)))
        with pytest.raises(OverflowError, match="does not fit int64"):
            davinci.Layout(_write(tmp_path, "array.oas", body))

    def test_a_point_list(self, tmp_path):
        # Two deltas of 3 * 2**61, each inside int64, summing to 3 * 2**62.
        body = (oas.cell(name="TOP")
                + oas.polygon(1, 0, [(0, 0), (3 << 61, 0), (6 << 61, 10)]))
        with pytest.raises(OverflowError, match="does not fit int64"):
            davinci.Layout(_write(tmp_path, "points.oas", body))


class TestASumInsideInt64StillOpens:
    """The checks refuse nothing that fits."""

    def test_far_out_but_inside(self, tmp_path):
        # The leaf at 2**62 placed at -2**62: the square lands just below 0.
        path = _write(tmp_path, "inside.oas", _leaf_and_top(
            oas.placement(name="LEAF", x=-B62, y=-B62)))
        layout = davinci.Layout(path)
        assert layout.read_layer(1, 0).size == 1

    def test_the_lowest_int64_coordinate(self, tmp_path):
        # A corner at exactly -2**63, which has no int64 negation: the
        # probe's width decision took |x| of it (undefined behaviour).
        body = (oas.cell(name="LEAF") + oas.rectangle(1, 0, -B62, 0, 10, 10)
                + oas.cell(name="TOP")
                + oas.placement(name="LEAF", x=-B62, y=0))
        davinci.Layout(_write(tmp_path, "lowest.oas", body))
