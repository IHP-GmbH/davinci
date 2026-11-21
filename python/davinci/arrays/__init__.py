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
"""The column blocks a Layer hands out. One class, one file.

    bbox         BBoxArray       per-variant bounding boxes
    polygon      PolygonArray    per-polygon facts about the rings
    interaction  InteractionArray  which polygons touch which
    lattice_interaction
                 LatticeInteractionArray  ... and across which array,
                                 at what index offset
    edge         EdgeArray       an edge layer's segments
    edge_pair    EdgePairArray   a two-edge check's output
    text         TextArray       labels

WHAT THEY HAVE IN COMMON, and why they are together: each is columns and
nothing else. They hold no geometry of their own beyond what was handed
to them, they compute nothing, and NONE OF THEM IMPORTS NUMPY -- a
column's length is ``shape[0]`` whatever produced it, so these
classes work over engine views and over numpy arrays without knowing which
they were given.

They were carved out of ``layer.py`` when it had outgrown holding both
the container and every shape of column the container can carry.

Imported EAGERLY: there is no library behind them, so a script that only
reads a layout pays nothing for having them.
"""

from davinci.arrays.bbox import BBoxArray
from davinci.arrays.edge import EdgeArray
from davinci.arrays.edge_pair import EdgePairArray
from davinci.arrays.interaction import InteractionArray
from davinci.arrays.lattice_interaction import LatticeInteractionArray
from davinci.arrays.polygon import PolygonArray
from davinci.arrays.text import TextArray

__all__ = ["PolygonArray", "EdgeArray", "EdgePairArray",
           "TextArray", "BBoxArray", "InteractionArray",
           "LatticeInteractionArray"]
