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
# Binding of the two-operand boolean's gates and exact split (src/kernel/port/commands/boolean.cpp).


cdef tuple _boolean_regions(Region mine, Region theirs, str op):
    cdef int32_t code = 0
    if op == "and":
        code = 1
    elif op == "not":
        code = 2
    elif op == "or":
        code = 3
    elif op == "xor":
        code = 4
    cdef CPolygonSet* me = mine._impl.get()
    cdef CPolygonSet* it = theirs._impl.get()
    cdef BoolPieces out
    cdef BoolTake take
    with nogil:
        take = BoolCommand.answer(me[0], it[0], code, out)
    if take == BoolTake.Mine:
        return mine, None
    if take == BoolTake.Theirs:
        return theirs, None
    if take == BoolTake.Unknown:
        raise ValueError(f"unknown boolean {op!r}")
    pieces = Region.wrap(move(out.pieces), mine.layer_key)
    if out.merged.get() == NULL:
        return pieces, None
    return pieces, Region.wrap(move(out.merged), mine.layer_key)


def _operand_boolean_of(mine, theirs, op):
    # Two merged regions and a text word take the native gates; anything else is answered by the operands'
    # own methods, as before.
    if type(mine) is Region and type(theirs) is Region and type(op) is str:
        return _boolean_regions(<Region>mine, <Region>theirs, <str>op)
    if mine.is_empty():
        return (mine if op in ("and", "not") else theirs), None
    if theirs.is_empty():
        return (theirs if op == "and" else mine), None
    return mine.boolean_split(theirs, op)


cdef bint _parted_number(object value):
    return type(value) in (int, float) and -9.0e18 < value < 9.0e18


def _operand_parted_gate(mine, theirs, least):
    # The larger operand first, with its polygon count, or None: a union is kept as parts only past its gates.
    # Two regions and a count (or None, parts switched off) take the native gates; anything else is asked
    # its own methods.
    cdef PartedGate picked
    cdef CPolygonSet* me
    cdef CPolygonSet* it
    cdef bint enabled = least is not None
    cdef int64_t floor = 0
    cdef int64_t whole_count = 0
    if type(mine) is Region and type(theirs) is Region and (not enabled or type(least) is int and _parted_number(least)):
        if enabled:
            floor = least
        me = (<Region>mine)._impl.get()
        it = (<Region>theirs)._impl.get()
        with nogil:
            picked = BoolCommand.parted_gate(me[0], it[0], enabled, floor, whole_count)
        if picked == PartedGate.Declined:
            return None
        return (mine, theirs, whole_count) if picked == PartedGate.MineWhole else (theirs, mine, whole_count)
    if least is None or mine.is_empty() or theirs.is_empty():
        return None
    whole, other = (mine, theirs) if int(mine.count()) >= int(theirs.count()) else (theirs, mine)
    total = int(whole.count())
    if total < least or not whole.is_rectilinear() or not other.is_rectilinear():
        return None
    return whole, other, total


def _operand_parted_overlap(whole, other, share, total):
    # (True, the intersection or None when empty) for a union worth keeping as parts, else None.
    cdef PartedOverlap state
    cdef unique_ptr[CPolygonSet] overlap
    cdef double fraction
    cdef int64_t count
    cdef CPolygonSet* big
    cdef CPolygonSet* little
    if type(whole) is Region and type(other) is Region and _parted_number(share):
        big = (<Region>whole)._impl.get()
        little = (<Region>other)._impl.get()
        fraction = share
        count = total
        with nogil:
            state = BoolCommand.parted_overlap(big[0], little[0], fraction, count, overlap)
        if state == PartedOverlap.TooNear or state == PartedOverlap.Unexportable:
            return None
        if state == PartedOverlap.Disjoint:
            return True, None
        return True, Region.wrap(move(overlap), (<Region>other).layer_key)
    rows = whole.rows_near(other)
    if int(rows.shape[0]) > total * share:
        return None
    near = whole.select(rows)
    del rows
    pieces, merged = other.boolean_split(near, "and")
    del near
    joined = pieces if merged is None else merged
    del pieces, merged
    empty = joined.is_empty()
    if not whole.exportable() or not other.exportable():
        return None
    return True, (None if empty else joined)
