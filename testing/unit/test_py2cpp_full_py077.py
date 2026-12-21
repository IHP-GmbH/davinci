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
"""The deferred join's near carrier against the reference body (67173255).

The carrier is one native near join (``P7NearJoin``) fed the waiting operands' streams; the image
gathers it once took in Python (``_gathered_images``, ``_touching_images``) had no caller left at
67173255 and are gone. The carrier's pairs are compared with the reference body, copied verbatim
(test_py2cpp_full_py075), for every metric, plain and sloped, on chains of one and three layers,
with the operand exports pinned and not.
"""
import pytest

import davinci
from davinci import _cpphier_join, _kernel
from test_cpphier_partial import _pairs
from test_port_p7_near_join import _route  # noqa: F401 -- its autouse route fixture applies here
from test_py2cpp_full_py075 import base_near_carrier, operands, outcome

pytestmark = pytest.mark.host


@pytest.mark.parametrize("metric", ["euclidean", "square", "projection"])
@pytest.mark.parametrize("sloped", [True, False])
@pytest.mark.parametrize("extra", [1, 3])
@pytest.mark.parametrize("budget", [0, 1 << 62])
def test_the_near_carrier_matches_the_reference(tmp_path, monkeypatch, metric, sloped, extra, budget):
    def run():
        joined, partner = operands(tmp_path, sloped, extra)
        return outcome(lambda: _pairs(joined.separation(partner, 0.35, metric=getattr(davinci, metric))))

    with monkeypatch.context() as patch:
        patch.setattr(_cpphier_join._DeferredHierJoin, "_near_carrier", base_near_carrier)
        want = run()
    monkeypatch.setattr(_kernel, "_cache_memory_share", lambda share: budget)
    assert run() == want
    assert want and not isinstance(want[0], type)


def test_the_python_image_gathers_are_gone():
    for name in ("_gathered_images", "_touching_images"):  # loop-ok: two names
        assert not hasattr(_cpphier_join._DeferredHierJoin, name)
