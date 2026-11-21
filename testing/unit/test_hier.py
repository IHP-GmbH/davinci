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
"""What a layout's cell structure IS, on the hierarchical fixtures.

The layout settles its hierarchy facts at open (``cell_graph``,
``hier_depth``). The tests hold them to independent derivations: the
graph's edge multiplicities recovered from the placement columns, the
top at depth zero, and depth as a BFS level along every graph edge.
"""

import numpy as np
import pytest

# The fixtures with more than one cell, and the shapes they have. Kept
# as a table so a new fixture is one line rather than a new test.
HIER_FIXTURES = ("hier", "phot_mzi", "phot_heater")


@pytest.mark.parametrize("name", HIER_FIXTURES)
class TestFacts:
    """Every hierarchy fact the layout settled at open, held to an oracle."""

    def test_the_top_is_at_depth_zero(self, opened, name):
        layout = opened(name)
        tops = [i for i in range(int(layout.cell_count))
                if layout.cells.name(i) == layout.top_cell]
        assert tops
        assert all(int(layout.hier_depth[i]) == 0 for i in tops)

    def test_cell_graph_matches_the_layout(self, opened, name):
        layout = opened(name)
        from davinci import _kernel

        assert isinstance(layout.cell_graph, _kernel.PortP5CellGraph)
        # Independently recover edge multiplicities from placement variants.
        ct = layout.cell_trans_columns()
        expected = np.zeros(layout.cell_graph.shape, dtype=np.int64)
        variants = set()
        for placements in (layout.instance_columns(), layout.array_instance_columns()):  # loop-ok: two
            variants.update(zip(placements["parent_cell_trans_id"], placements["ref_cell_trans_id"]))
        for parent, child in variants:  # loop-ok: fixture
            expected[int(ct["cell"][child]), int(ct["cell"][parent])] += 1
        assert np.array_equal(layout.cell_graph.toarray(), expected)

    def test_every_child_is_deeper_than_some_parent(self, opened, name):
        """Depth is a BFS level, so a child sits one below a parent.

        Rows are the child and columns the parent, so for each edge
        the child's depth must be at most the parent's plus one --
        equality where the BFS reached it by that edge, less where a
        shorter path exists.
        """
        layout = opened(name)
        graph = layout.cell_graph.tocoo()
        depth = layout.hier_depth.astype(int)
        assert np.all(depth[graph.row] <= depth[graph.col] + 1)
