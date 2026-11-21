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
"""Layouts at grids that are and are not a power of ten, for the report
coordinate tests (``testing/tools/test_lyrdb2layout_dbu.py``).

One cell, ``TOP``, with a few polygons on layer 1/0 whose vertices sit on
odd database units -- one unit from the origin, negative, and far out --
so a coordinate printed with too few digits, or read back by truncation,
moves. The same shapes at every grid; only the units per micron change.

Kept apart from the test so the stored KLayout answers
(``data/report_dbu/klayout_0_30_9.json``) are made from exactly these
bytes. Nothing here imports davinci.
"""

import _gdsgen as g
import _oasisgen as o

#: Units per micron. 1000 and 200 are the decks' grids (a power of ten,
#: and 2^3 * 5^2); 4000, 8000 and 1024 have a finite decimal expansion
#: longer than their own digit count; 3000 (a 1/3 nm grid) and 7000 (1/7
#: nm) have none at all.
UNITS = (1000, 200, 4000, 8000, 1024, 3000, 7000)

#: The polygons on layer 1/0, as vertex lists in database units.
SHAPES = (
    [(1, 3), (4, 3), (4, 7), (1, 7)],
    [(-5, 11), (13, 17), (2, -9)],
    [(123457, -98761), (123460, -98761), (123460, -98750), (123457, -98750)],
    [(-1, -2), (-1, 5), (6, 5), (6, -2)],
)


def layout_bytes(units_per_micron, fmt):
    """The layout at one grid.

    Parameters
    ----------
    units_per_micron : int
        Database units per micron.
    fmt : str
        ``"gds"`` or ``"oas"``.

    Returns
    -------
    bytes
        The file.
    """
    if fmt == "gds":
        body = b"".join(g.boundary(1, 0, list(ring)) for ring in SHAPES)
        return g.library(g.structure("TOP", body),
                         user_per_db=1.0 / units_per_micron,
                         metres_per_db=1e-6 / units_per_micron)
    body = b"".join(o.polygon(1, 0, list(ring), kind=4) for ring in SHAPES)
    return o.assemble(o.cell(name="TOP") + o.record(o.XYABSOLUTE) + body,
                      unit=units_per_micron)
