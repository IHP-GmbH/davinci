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
"""A two-layer check of a joined layer through the layer, down each of its three row choices."""
import _cmdpairs as cp
import _gdsgen as gds
import pytest

import davinci
from davinci import _cppchecks, _kernel, cpproute
from davinci.settings import settings

pytestmark = pytest.mark.host

D = 100


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def layout_of(tmp_path, rows, partner):
    """The file of rows on layers 1 and 2 (alternating) and the partner on layer 3."""
    body = b"".join(gds.boundary(1 + k % 2, 0, ring) for k, ring in enumerate(rows))
    body += b"".join(gds.boundary(3, 0, ring) for ring in partner)
    path = tmp_path / "scene.gds"
    path.write_bytes(gds.library(gds.structure("TOP", body)))
    return str(path)


def check(path, *options):
    """``l1.join(l2).separation(l3, D dbu)`` and the join; the states the receiver's row choice took."""
    states = []
    original = _kernel.distance_reached_rows

    def spy(*args):
        answer = original(*args)
        states.append(answer[0])
        return answer

    layout = davinci.Layout(path)  # a layer is read once per layout
    first, second, partner = (layout.read_layer(n, 0) for n in (1, 2, 3))  # loop-ok: three layers
    joined = first.join(second)
    _kernel.distance_reached_rows = spy
    try:
        fallbacks = sum(cpproute.route_counts()["fallback"].values())
        answer = joined.separation(partner, D / 1000.0, *options)
        assert sum(cpproute.route_counts()["fallback"].values()) == fallbacks
    finally:
        _kernel.distance_reached_rows = original
    # the join's rows are merged alone only when some rows were reached; else the whole merge is kept
    assert (object.__getattribute__(joined, "_mhandle") is False) == (states == [2])
    return cp.pairs_of(answer), states


ROWS = [rect(1000 * i, 0, 1000 * i + 100, 100) for i in range(20)]
ABOVE_THREE = [rect(3050, 150, 3350, 250)]
ABOVE_THIRTEEN = [rect(0, 150, 12100, 250)]
FOUR_PARTNERS = [rect(1050 + 1000 * k, 150, 1350 + 1000 * k, 250) for k in range(0, 8, 2)]


def test_some_rows_reached_merge_only_those(tmp_path):
    path = layout_of(tmp_path, ROWS, ABOVE_THREE)
    pairs, states = check(path)
    assert states == [2] and pairs
    # every marker lies along the one polygon the partner reaches
    assert all(2900 <= row[k] <= 3450 for row in pairs for k in (0, 2, 5, 7))


def test_most_rows_reached_with_the_clusters_off_read_the_whole_merge(tmp_path):
    path = layout_of(tmp_path, ROWS, ABOVE_THIRTEEN)
    pairs, states = check(path)
    assert states == [1] and pairs


@pytest.mark.parametrize("scene", ["some", "most", "many"])
@pytest.mark.parametrize("options", [(), ("whole_edges",)], ids=["near", "whole_edges"])
def test_every_row_choice_answers_the_whole_merges_pairs(tmp_path, monkeypatch, scene, options):
    partner = {"some": ABOVE_THREE, "most": ABOVE_THIRTEEN, "many": FOUR_PARTNERS}[scene]
    path = layout_of(tmp_path, ROWS, partner)
    kept = tuple(getattr(davinci, name) for name in options)
    pairs, states = check(path, *kept)
    assert len(states) == 1
    want_state = {"some": 2, "most": 1, "many": 0}[scene]
    assert states == [want_state]
    # the same scene with every receiver row merged: nothing asked, the whole merge read
    monkeypatch.setattr(_cppchecks.CppChecksMixin, "_few_partners", 1 << 40)
    whole, whole_states = check(path, *kept)
    assert whole_states == [0]
    assert pairs == whole and pairs
