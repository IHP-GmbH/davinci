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
"""``enclosed`` -- the flat command battery: the cost of the receiver inside the other layer by less than the value.

WHAT THIS FILE IS. One of the per-command files this suite discovers by
glob, a calibrated wall/RSS bound for one command on the group's corpus
tiled 20 x 20 -- 14,800 rings in one flat cell, every violation class
400 times over -- through ``_pair_batch.PairCheck``, which inherits the
oracle half from the unit suite's ``_flatoracle.PairOracle``.

THE COST HALF. The correctness replay this file used to carry moved
to ``testing/unit/test_flatoracle_enclosed.py`` on 2026-09-04 (user
directive). What is left is the wall and RSS bound alone.
"""

import pytest

import _pair_batch as pb


CHECK = pb.PairCheck("enclosed", tuple(f'layer_{v}_0' for v in list(range(21, 31)) + [110]), 1094.8, 0.5)


@pytest.fixture(scope="module")
def subject(tmp_path_factory):
    """The at-scale subject, written once for this module."""
    root = tmp_path_factory.mktemp("g7enclosed")
    return pb.write_case(str(root / "perf.gds"))


class TestTheCommand:
    """The cost at scale."""

    def test_it_stays_inside_its_budget(self, subject):
        import davinci

        layout = davinci.Layout(subject)
        a = layout.read_layer(*pb.A_LAYER).merged()
        b = layout.read_layer(*pb.B_LAYER).merged()
        got = CHECK.assert_cost(lambda: b.enclosed(a, 0.5), "enclosed at scale")
        assert got.lay_type == "edge_pair"
        assert got.size == 2400
