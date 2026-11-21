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
"""The README's first rule deck: five rules on examples/example.gds.

Run it from this folder (``cd examples && python quick_start.py``). It reads
``example.gds`` (metal1 on 8/0, via1 on 19/0) and writes ``drc.lyrdb``, with
exactly one marker under each of the five rules; open the report in KLayout's
marker browser. Every command here runs in the C++ engine, so it needs only
NumPy.
"""
import davinci
from davinci.report import report

layout = davinci.Layout("example.gds")           # or a .oas file
rep = report("drc.lyrdb", layout, "example run")

m1 = layout.read_layer(8, 0).merged()
via = layout.read_layer(19, 0).merged()

m1.width(0.23).output("M1.1", "Min metal1 width 0.23 um")
m1.space(0.23, davinci.euclidian).output("M1.2", "Min metal1 space 0.23 um")
m1.with_bbox_max(0.0, 0.5).output("M1.4", "Min metal1 island size 0.5 um")
via.enclosed(m1, 0.06).output("V1.3", "Min metal1 enclosure of via 0.06 um")

# booleans compose like any other command: via1 with no metal1 under it
(via - m1).output("V1.1", "Via1 outside metal1")

rep.save()
