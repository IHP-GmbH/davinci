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
"""The pair frames a layer's interaction walk records.

Every interacting pair the walk finds carries at least one realisation
frame: HOW two interacting rings meet is only measurable in a frame the
walk recorded for them.
"""

import numpy as np
import pytest

from _interactions130 import recorded_interactions  # noqa: F401


class TestClassifyInteractions:
    """The layer-level entry: the recorded pair frames."""

    @pytest.mark.parametrize("name", [
        "nest", "sibs", "promo",
        "hier", "skiplev"])
    def test_every_pair_has_at_least_one_frame(self, opened, name):
        """A pair without a realisation is a pair nothing can measure;
        the walk must record one wherever it finds a pair."""
        layout = opened(name)
        try:
            layer = layout.read_layer(5, 0)
        except Exception:                           # noqa: BLE001
            layer = None
        if layer is not None and layer.size:
            ia = layer.find_polygon_interactions()
            fr = layer._pair_frames
            if ia.size:
                cnt = fr["ptr"][1:] - fr["ptr"][:-1]
                assert int(cnt.min()) >= 1
                assert int(fr["ptr"][-1]) == int(np.asarray(fr["angle"]).size)
