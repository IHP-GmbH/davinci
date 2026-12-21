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
# Private placement endpoint for the two P2 projection commands.
from ._kernel cimport _PinnedColumn
from libcpp.memory cimport unique_ptr

cdef extern from "../kernel/port/p2/placement_projection.hpp" namespace "davinci::port::p2":
    cppclass P2ProjectedColumns "davinci::port::p2::ProjectedColumns":
        TypedSpan sizes, x, y, source
    cppclass PlacementProjection:
        PlacementProjection(const PlacementTreeC&, const TypedSpan&, const TypedSpan&,
                            const TypedSpan&, const TypedSpan&, const TypedSpan&, int) except +
        double extent_bound() noexcept
        uint64_t ring_total() noexcept
        uint64_t vertex_total() noexcept
        P2ProjectedColumns fill(cpp_bool, int) except +


cdef tuple _p2_tree_projection(const PlacementTreeC& tree, _PinnedColumn x, _PinnedColumn y,
                               _PinnedColumn start, _PinnedColumn size, _PinnedColumn owner,
                               bint with_source, int threads, budget):
    limits = None if budget is None else {"budget": int(budget), "ring_columns": 2 if with_source else 1}
    threads = _thread_count(threads)
    cdef unique_ptr[PlacementProjection] plan
    # The layout's placement tables remain borrowed while the native workers run.
    plan.reset(new PlacementProjection(tree, x.span, y.span, start.span, size.span, owner.span, threads))
    if limits is not None:
        _check_projection(plan.get().extent_bound(), plan.get().ring_total(), plan.get().vertex_total(), 8, limits)
    cdef P2ProjectedColumns columns = plan.get().fill(with_source, threads)
    out = (numpy_column_v1(None, columns.sizes), numpy_column_v1(None, columns.x),
           numpy_column_v1(None, columns.y))
    if with_source:
        return out + (numpy_column_v1(None, columns.source),)
    return out


def _p2_predicate_projection(PlacementTree tree not None, tuple columns, budget):
    """Return the placed rings and source indices at the stored coordinate width."""
    held = tree._held()
    return _project_columns(tree._tree[0], columns, NULL, None, 1, budget, False, True, False, None, True)
