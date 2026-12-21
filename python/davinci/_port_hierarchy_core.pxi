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
"""Projection of an audited read through its live placement tree."""


def _hier_project_columns(PlacementTree tree not None, tuple columns, int threads, budget):
    """Project admitted stored rows and return F0 handles for the join reader."""
    from davinci._kernel import _P3Column
    held = tree._held()
    if len(columns) != 5 or not all(type(field) is _P3Column for field in columns):
        columns = _deep_ring_inputs(*columns, "project")
    budget = None if budget is None else int(budget)
    return _project_columns(tree._tree[0], columns, NULL, None, threads, budget, True, False, False, None, True)
