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
"""``nets`` and ``connect`` -- the flat command matrix: the partition, replayed.

THE STORED ANSWER IS KLAYOUT 0.30.9's OWN PARTITION, pulled from its
extraction with ``shapes_of_net`` per net and layer -- the exact path
``Region#nets`` delivers shapes through -- for eleven layers of one
case: the touch, comb and overlap probes on their own layer, the
strapped stack the property-constrained checks run on, and the antenna
stack. Each net is compared as its row count, doubled area and box.

ONE DECLARED DIVERGENCE, and it is a representation: the reference
breaks a 42-vertex comb into eleven rows for its hierarchical
processing where davinci keeps the one row it read. Same net, same
area, same box; ``_flatdivergence`` carries the adjudication.
"""

import pytest

import _cmdconn as cc

ORACLE = cc.load("nets")
COMB_DAVINCI_ROWS = 1
COMB_KLAYOUT_ROWS = 11


def _comb(records):
    """The comb net's record: the one WT net past thirty vertices of area."""
    hits = [r for r in records if r["bbox"][2] - r["bbox"][0] == 5000
            and r["bbox"][3] - r["bbox"][1] == 3000]
    assert len(hits) == 1
    return hits[0]


@pytest.fixture(scope="module", params=cc.CONTAINERS)
def case(request, tmp_path_factory):
    """The case in one container, opened once per module, with its stack."""
    root = tmp_path_factory.mktemp("nets" + request.param)
    return cc.receivers(ORACLE, cc.opened(ORACLE, str(root), request.param))


class TestTheCommand:
    """The stored partition, replayed on every layer."""

    def test_the_matrix_is_covered(self):
        assert ORACLE["command"] == "nets"
        assert ORACLE["klayout"] == "0.30.9"
        assert len(ORACLE["digest"]) == 64
        assert set(ORACLE["nets"]) == set(ORACLE["layers"])
        assert len(ORACLE["connects"]) == 10

    @pytest.mark.parametrize("name", sorted(ORACLE["layers"]))
    def test_the_partition_replays(self, case, name):
        got = cc.net_records(case["connectivity"].nets(case[name.lower()]))
        want = cc.stored_nets(ORACLE, name)
        if name == "WT":
            comb = _comb(want)
            assert comb["rows"] == COMB_KLAYOUT_ROWS
            assert _comb(got)["rows"] == COMB_DAVINCI_ROWS
            comb["rows"] = COMB_DAVINCI_ROWS
            want.sort(key=str)
            got.sort(key=str)
        assert got == want, name
        assert len(got) == len(ORACLE["nets"][name])
