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
"""In-process deep Region oracle. No external layout or DRC executable runs."""

import klayout.db as db

ALIASES = dict(and_="and_", or_="or_", not_="not_", andnot="andnot",
               sep="separation_check", separation="separation_check",
               width="width_check", space="space_check", notch="notch_check",
               isolated="isolated_check", enclosing="enclosing_check",
               enclosed="enclosed_check", overlap="overlap_check", ongrid="grid_check",
               bbox_aspect_ratio="with_bbox_aspect_ratio", area_ratio="with_area_ratio",
               move="moved", snap="snapped", to_edges="edges",
               find_polygon_interactions="merged", find_interaction_groups="merged",
               merge_interaction_groups="merged")


class Oracle:
    """Keep the layout and DeepShapeStore alive for every derived result."""

    def __init__(self, path):
        self.layout = db.Layout()
        self.layout.read(str(path))
        self.store = db.DeepShapeStore()
        # Disable heuristic polygon decomposition: marker identities matter.
        self.store.max_vertex_count = 0
        self.store.max_area_ratio = 0
        self.store.threads = 4

    def region(self, number):
        iterator = self.layout.top_cell().begin_shapes_rec(self.layout.layer(number, 0))
        return db.Region(iterator, self.store)

    def run(self, command):
        a, b = self.region(1), self.region(8)
        assert a.is_deep(), "oracle must use a DeepShapeStore, even for empty layers"
        if command.target in ("edge", "edge_both"):
            a = a.edges()
            if command.target == "edge_both":
                b = b.edges()
        elif command.target == "pair":
            a = a.width_check(150)
        name = ALIASES.get(command.oracle, command.oracle)
        args = ((b,) if command.other else ()) + command.klargs
        if name in ("area", "perimeter"):
            from davinci.results import ScaledInteger
            return ScaledInteger(int(getattr(a, name)()), 2 if name == "area" else 1, 1000).record()
        if name in ("rotate", "rotated", "scaled", "transformed"):
            params = {"rotate": (1, 90, False, 0, 0), "rotated": (1, 90, False, 0, 0),
                      "scaled": (1.5, 0, False, 0, 0), "transformed": (1, 90, True, 17, -19)}
            return a.transformed(db.ICplxTrans(*params[name]))
        if name.startswith("without_"):
            name = "with_" + name[len("without_"):]
            return getattr(a, name)(*args, True)
        if name.startswith("with_"):
            return getattr(a, name)(*args, False)
        if name == "corners":
            return a.corners(command.klargs[0], command.klargs[0], 1)
        return getattr(a, name)(*args)
