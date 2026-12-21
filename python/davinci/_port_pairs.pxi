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
# Bindings of the distance command's native decisions (src/kernel/port/commands/distance.cpp).


def distance_near_partner(Region region not None, Region partner not None, int64_t reach,
                          int64_t sloped_reach, int64_t few_partners):
    """The polygons of ``region`` a partner's grown edge boxes reach, whole, or ``region`` itself."""
    cdef unique_ptr[CPolygonSet] kept
    with nogil:
        kept = dist_near_partner(region._impl.get()[0], partner._impl.get()[0], reach,
                                 sloped_reach, few_partners)
    if kept.get() == NULL:
        return region
    return region._subset(move(kept))


def distance_reached_rows(Region rows, Region partner not None, int64_t few_partners, int64_t reach,
                          int64_t sloped_reach, bint whole_clusters):
    """``(0, None)``: many partners; ``(1, None)``: most rows reached; ``(2, rows)``: the reached rows."""
    cdef vector[int64_t] reached
    cdef DistReached state
    if rows is None:
        raise AttributeError("'NoneType' object has no attribute 'count'")
    with nogil:
        state = dist_reached_rows(rows._impl.get()[0], partner._impl.get()[0], few_partners, reach,
                                  sloped_reach, whole_clusters, reached)
    return <int>state, (_audit_words(reached, False) if state == DistReached.Some else None)


def distance_appended_pairs(first, second, array):
    """``(first, second)`` row tables followed by the rows of an edge-pair answer, both ``(n, 4)`` int64."""
    cdef PairRows pairs = _p8_packed_pair_owner(array)
    if pairs is None:
        theirs = hier_pair_columns(array, False)
        return (p7_concat((first, theirs[0]), width=4), p7_concat((second, theirs[1]), width=4))
    cdef list pending = []
    cdef _HierColumn a = _p7_table_column(first, 4, "concatenated column dimensions differ", pending)
    if pending:
        _p7_finish(pending)
    pending = []
    cdef _HierColumn b = _p7_table_column(second, 4, "concatenated column dimensions differ", pending)
    if pending:
        _p7_finish(pending)
    cdef CP4PairView view = pairs._coords.view()
    cdef P7PairTables out
    with nogil:
        out = dist_appended_pair_rows(a.native.words(), a.count // 4, b.native.words(), b.count // 4, view)
    return _p7_matrix(out.first, False, 4), _p7_matrix(out.second, False, 4)


def distance_owned_pairs(array, tile):
    """The rows of an edge-pair answer whose first edge's midpoint lies in the half-open tile, ``(n, 4)`` each."""
    cdef PairRows pairs = _p8_packed_pair_owner(array)
    if pairs is None:
        first, second = hier_pair_columns(array, False)
        return p7_owned_pairs(first, second, tile)
    cdef list pending = []
    cdef _HierColumn t = _p7_word(tile, pending)
    if t.count != 4:
        raise ValueError("pair rows or tile dimensions differ")
    if pending:
        _p7_finish(pending)
    cdef CP4PairView view = pairs._coords.view()
    cdef P7PairTables out
    with nogil:
        out = dist_owned_pair_rows(view, t.native.words())
    return _p7_matrix(out.first, False, 4), _p7_matrix(out.second, False, 4)
