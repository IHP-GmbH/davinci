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
"""The edge-pair length filter on a CPU run.

The deck chain that reaches it on a CPU run is held to its frozen answer.
"""

import numpy as np
import pytest

pytestmark = pytest.mark.host


@pytest.mark.parametrize("route", ["cpp"])
def test_the_deck_chain_on_a_cpu_run_is_the_1_2_0_answer(request, tmp_path, route):
    # GF180 CO.6a: `metal1.width(d).with_length(l, None, both=True).to_edges()`;
    # release 1.2.0's answer is frozen in data/frozen/test_edgefilter_host.json
    import _gdsgen as g
    import _layoutgen
    from _frozen import Frozen

    import davinci
    from davinci.settings import settings

    def box(x0, y0, x1, y1):
        return g.boundary(1, 0, [(x0, y0), (x0, y1), (x1, y1), (x1, y0)])

    cell = (box(0, 0, 300, 2000) + box(1000, 0, 1250, 300) + box(2000, 0, 2200, 900)
            + g.boundary(1, 0, [(3000, 0), (3000, 1000), (3200, 1200), (3200, 0)]))
    path = _layoutgen.write(str(tmp_path / "w.gds"), g.library(g.structure("TOP", cell)))
    before = settings.device
    try:
        settings.device = "cpu"
        m1 = davinci.Layout(path).read_layer(1, 0)
        pairs = m1.width(0.34).with_length(0.24, None, both=True)
        edges = pairs.to_edges().edge_array
        got = (int(pairs.size), sorted(zip(*[np.asarray(c).tolist() for c in (  # loop-ok: four
            edges.x1, edges.y1, edges.x2, edges.y2)])))
    finally:
        settings.device = before
    assert got[0] > 0
    got, want = Frozen(__file__).expect(request, got, route=route)
    assert got == want
