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
"""Preserved profile export assembly for native-cache differential tests."""

import numpy as _np


def assemble(cache, wanted, settings_key, reaches, cost, seconds):
    """Combine cached columns using the original array implementation."""
    present = [k for k in wanted
               if cache[(k, settings_key)] is not None]
    entries = [cache[(k, settings_key)] for k in present]
    counts = [len(e["lc_cell"]) for e in entries]
    out = {
        "keys": _np.asarray(present, dtype=_np.uint32),
        "reaches": _np.asarray(reaches, dtype=_np.int64),
        "iso_flat_polygons": _np.asarray(
            [e["iso_flat_polygons"] for e in entries], dtype=_np.uint64).reshape(
                len(entries), len(reaches)),
        "unit_saving": _np.asarray(
            [e["unit_saving"] for e in entries], dtype=_np.uint64).reshape(
                len(entries), len(reaches)),
        "lc_offsets": _np.concatenate(
            [[0], _np.cumsum(counts, dtype=_np.uint64)]).astype(_np.uint64),
    }
    for name in ("lc_cell", "lc_gap", "lc_class", "lc_sub_polygons"):
        out[name] = (_np.concatenate([e[name] for e in entries])
                     if entries else _np.empty(0))
    out.update(cost)
    out["seconds"] = seconds
    return out
