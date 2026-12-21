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
"""The read gate's request, the deferred edge classes of an angle filter."""

from itertools import chain, combinations

import pytest

from davinci import _cpphier as hier, _kernel
from test_py2cpp_full_py042 import rectangle
from test_py2cpp_full_py048 import cpu, outcome, same, view_of  # noqa: F401 - cpu is an autouse fixture

pytestmark = pytest.mark.host


# ---------------------------------------- the 67173255 bodies, as the oracle

def ref_request(mode):
    if mode.startswith("fuzz:"):
        return "fuzz", mode[5:], False
    return mode, "0", True


def ref_key(layer, datatype):
    return (int(layer) << 16) | int(datatype)


def ref_axes(axes, selector, negate):
    if selector is None or not (selector[2] and selector[3]) or selector[0] not in (0.0, 90.0):
        return None
    axis = frozenset("h" if selector[0] == 0.0 else "v")
    return axes - axis if negate else axes & axis


# ------------------------------------------------------------------ the request

@pytest.mark.parametrize("mode", [
    "constants", "probe", "probe_neighbour_checks", "force_flat", "force_hier", "fuzz:0", "fuzz:1", "fuzz:-2",
    "fuzz:" + "9" * 5000, "fuzz:", "fuzz", "fuzz:fuzz:3", "Fuzz:1", "", " fuzz:1", "fuzz:é", "probeé"])
def test_route_request_matches_the_stored_body(mode):
    same(outcome(_kernel.hier_route_request, mode), outcome(ref_request, mode))


@pytest.mark.parametrize("mode", [None, 5, b"fuzz:1", ["fuzz:1"]])
def test_route_request_refuses_what_the_body_refused(mode):
    same(outcome(_kernel.hier_route_request, mode), outcome(ref_request, mode))


@pytest.mark.parametrize("layer", [0, 1, 7, 255, 65535, 65536, 1 << 31, 1 << 40, -1, True, 2.9, "3", " 4 ", None, "x"])
@pytest.mark.parametrize("datatype", [0, 1, 65535, 65536, -1, 1 << 70, 2.0, "5", None])
def test_route_key_matches_the_stored_body(layer, datatype):
    got, want = outcome(_kernel.hier_route_key, layer, datatype), outcome(ref_key, layer, datatype)
    same(got, want)
    if got[0] == "value":
        assert type(got[1]) is int


# ------------------------------------------------------------- the edge classes

CLASSES = [frozenset(c) for c in chain.from_iterable(combinations("hv", n) for n in range(3))]
SELECTORS = [None, (0.0, 0.0, True, True), (90.0, 90.0, True, True), (-0.0, -0.0, True, True),
             (45.0, 45.0, True, True), (-45.0, -45.0, True, True), (0.0, 0.0, False, True),
             (0.0, 0.0, True, False), (0.0, 10.0, True, False), (90.0, 90.0, False, False), (0.0, 0.0, 1, 1)]


@pytest.mark.parametrize("axes", CLASSES)
@pytest.mark.parametrize("selector", SELECTORS)
@pytest.mark.parametrize("negate", [False, True])
def test_edge_axes_match_the_stored_body(axes, selector, negate):
    got = _kernel.hier_edge_axes(axes, selector, negate)
    want = ref_axes(axes, selector, negate)
    assert got == want and type(got) is type(want)


def test_edge_axes_keep_other_class_sets_on_the_bodys_algebra():
    selector = (0.0, 0.0, True, True)
    for axes in (frozenset("hvx"), frozenset("x"), set("hv")):
        for negate in (False, True):
            assert _kernel.hier_edge_axes(axes, selector, negate) == ref_axes(axes, selector, negate)


def test_angle_filters_narrow_the_deferred_edges_of_a_stored_view(tmp_path):
    view = view_of(tmp_path, "edges.gds", [rectangle(), rectangle(20, 0, 30, 5)])
    assert view is not None and view._hier_usable()
    edges = view.to_edges()
    assert type(edges) is hier.HierCppEdges and edges._eaxes == frozenset("hv")
    for call, want in (("with_angle", "h"), ("without_angle", "v")):
        answered = hier._ANSWERED[call]
        got = getattr(edges, call)(0, True)
        assert type(got) is hier.HierCppEdges and got._eaxes == frozenset(want)
        assert hier._ANSWERED[call] == answered + 1
    both = edges.without_angle(0, True).without_angle(90, True)
    assert type(both) is hier.HierCppEdges and both._eaxes == frozenset() and both._esrc is view
    assert [name for name, _ in both._esteps] == ["without_angle", "without_angle"]
    assert edges.with_angle(90, True)._eaxes == frozenset("v")
