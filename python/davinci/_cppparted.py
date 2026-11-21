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
"""A union on the C++ route kept as parts until a command needs its polygons.

WHAT IT IS FOR. The density table's ``(drawn | filler) - slit`` unites a
metal's drawn polygons with its fill squares and then reads only the
result's area and its density windows. On basilisk's Metal1 -- 10,273,794
merged drawn polygons, 545,992 fill squares -- the union took 121 s and
+3.95 GB at its peak (laptop, 12 threads): the power mesh's box covers every
fill square, so the mesh (16.9 M vertices) and all the squares were one
cluster and one exact union, though only 13,907 squares touch the mesh.
Uniting only the touching parts was measured too: the mesh is still in it,
102 s and +3.9 GB.

THE PARTS. Every additive reading of a union is

    reading(A | B) = reading(A) + reading(B) - reading(A & B)

exactly -- the area, and twice the area inside every density window
(``Region.window_areas``, an integral over each region's boundary) -- and
``A & B`` is ``A_near & B``, A_near the polygons of A whose box meets a
polygon box of B (``Region.rows_near``): no other polygon of A shares a
point with B. With B -- fill squares -- as the intersection's first operand,
its rectangles are sorted against A_near's edges (``sort_rectangle_pieces``):
one inside or apart is answered as it stands, and only one an edge crosses
is clipped, against the edges near it. The layer holds A and B (the
operands' own regions, not copies) and ``A & B``.

WHAT IS ANSWERED FROM THE PARTS: ``area()``, ``with_density`` /
``without_density`` and ``- x`` with x empty (the same layer, as the
route's empty-operand path answers it). Every other read -- the rows, the
merged region as another command's operand, a materialisation -- settles
the layer first: the union is computed exactly as the route computes it
(``_boolean_of`` of the operands in their order), so whatever is read is
today's answer.

ONLY WHERE IT IS EXACT AND PAYS. Both operands rectilinear (every window
reading is then an exact integer per part, so the parts' sum is the
union's own, with no rounding of a sloped edge's share, and the
intersection's crossings land on the grid), A holding at least
``_PARTED_MIN`` polygons, and at most a quarter of A's polygons near B.

AND ONLY WHERE MEMORY BINDS: the parts are slower than the union at once.
On basilisk's Metal1 (laptop, 12 threads, one process, interleaved) the
union took 120 s and ``A_near & B`` alone 153 s -- the squares are sorted
against the mesh one by one -- so a union is parted only when the run has
a memory ceiling (``settings.max_memory_gb``) and the union's estimated
peak, :data:`_UNION_PEAK_SHARE` times its operands' bytes
(``_cppheld.region_bytes``), would not fit the headroom left under it.
There the union's +4.0 to +5.1 GB peak (2.3 GB of operands) became +1.1 GB.

Memory: ``A & B`` (about 200 B per polygon and 16 B per vertex), while A and
B are held by their operands anyway; transiently 2 B per polygon of A and a
box grid over B (32 B per polygon) to find A_near, a copy of A_near, and
the intersection's indexes of A_near's boxes and edges (32 B per polygon,
40 B per edge of a polygon of more than 64).
"""

from davinci.cpproute import CppLayer

#: A union is kept as parts only when its larger operand holds at least
#: this many polygons; smaller unions are computed at once. A switch for
#: tests (0 parts every union that qualifies otherwise) and A/B runs (None
#: parts none).
_PARTED_MIN = 1 << 16

#: The most of A that may lie near B, as a share: past it the parts hold
#: nearly a copy of A anyway.
_NEAR_SHARE = 0.25

#: A union's peak above its operands, as a multiple of the operands' bytes:
#: basilisk's Metal1 union rose +3.95 to +5.13 GB over 2.29 GB of operands
#: (1.7 to 2.2 times), bounded here with room.
_UNION_PEAK_SHARE = 2.5

#: Part a qualifying union only when it would not fit under the run's
#: memory ceiling (module notes). False parts every one that qualifies
#: otherwise -- the switch for tests and A/B runs.
_ONLY_WHEN_MEMORY_BINDS = True

#: The route's own handle slots, which :class:`PartedUnion` settles.
_HANDLE_SLOT = CppLayer.__dict__["_handle"]
_MHANDLE_SLOT = CppLayer.__dict__["_mhandle"]


class _PartedRegion:
    """The additive readings of ``A | B`` from its parts.

    Parameters
    ----------
    whole, other : davinci._kernel.Region
        A and B, merged.
    terms : list of tuple
        ``(region, sign)``: the parts beside A and B -- ``A & B`` with -1;
        empty when A and B share no area.

    Notes
    -----
    What :class:`davinci._cppcmds._RegionMeasure` and ``area()`` read of a
    region: its box, its exact area, twice its area per window. Each is
    A's plus B's plus the signed terms (module notes); None from any part
    is None, and the caller then settles the union.
    """

    __slots__ = ("whole", "other", "terms")

    def __init__(self, whole, other, terms):
        """Hold the parts.

        Parameters
        ----------
        whole, other : davinci._kernel.Region
            A and B.
        terms : list of tuple
            The signed parts beside them.
        """
        self.whole, self.other, self.terms = whole, other, terms

    def _signed(self):
        """Every part with its sign, A and B first.

        Returns
        -------
        list of tuple
            ``(region, sign)``.
        """
        return [(self.whole, 1), (self.other, 1)] + list(self.terms)

    def bbox(self):
        """The union's box: A's and B's together.

        Returns
        -------
        tuple
            ``(lo_x, lo_y, hi_x, hi_y)`` in dbu (neither operand is empty).
        """
        a, b = self.whole.bbox(), self.other.bbox()
        return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))

    def exact_area(self):
        """The union's exact area, square dbu.

        Returns
        -------
        int or None
            The signed sum of the parts' areas; None when a part cannot say.
        """
        from davinci import _kernel

        return _kernel.p7_signed_area(self._signed())

    def window_areas(self, origin, count, size, step):
        """Twice the union's area inside every window of a grid.

        Parameters
        ----------
        origin, count, size, step : tuple
            As ``Region.window_areas``.

        Returns
        -------
        numpy.ndarray or None
            int64 ``(nx, ny)``: the signed sum of the parts' grids; None
            when a part cannot measure the grid.
        """
        from davinci import _kernel

        return _kernel.p7_signed_windows(self._signed(), origin, count, size, step)


def _union_fits(whole, other):
    """Whether the union at once is expected to fit under the run's memory ceiling.

    Parameters
    ----------
    whole, other : davinci._kernel.Region
        The operands, merged.

    Returns
    -------
    bool
        True with no ceiling set, or when :data:`_UNION_PEAK_SHARE` times
        the operands' bytes is within ``settings.memory_headroom()``.
        O(polygons) for the byte counts.
    """
    from davinci._cppheld import region_bytes
    from davinci.settings import settings

    headroom = settings.memory_headroom()
    if headroom is None:
        return True
    return _UNION_PEAK_SHARE * (region_bytes(whole) + region_bytes(other)) <= headroom


def parted_union(layer, name, mine, theirs):
    """``layer | other`` as a :class:`PartedUnion`, or None to compute it now.

    Parameters
    ----------
    layer : CppLayer
        The receiver.
    name : str
        The command, for the route's count.
    mine, theirs : davinci._kernel.Region
        The two operands' merged regions, in the command's order.

    Returns
    -------
    PartedUnion or None
        The parted answer; None when the union does not qualify (see the
        module notes) or a part's polygons cannot be stitched, and the
        caller computes it as before.
    """
    from davinci.cpproute import count_route

    if _PARTED_MIN is None or mine.is_empty() or theirs.is_empty():
        return None
    whole, other = (mine, theirs) if int(mine.count()) >= int(theirs.count()) else (theirs, mine)
    total = int(whole.count())
    if total < _PARTED_MIN or not whole.is_rectilinear() or not other.is_rectilinear():
        return None
    if _ONLY_WHEN_MEMORY_BINDS and _union_fits(whole, other):
        return None
    rows = whole.rows_near(other)
    if int(rows.shape[0]) > total * _NEAR_SHARE:
        return None
    # A & B is (A_near) & B: B first, so its rectangles are sorted against
    # A_near's edges -- inside or apart answered as they stand, only those
    # an edge crosses clipped, each against the edges near it
    near = whole.select(rows)
    del rows
    pieces, merged = other.boolean_split(near, "and")
    del near
    overlap = pieces if merged is None else merged
    del pieces, merged
    terms = [] if overlap.is_empty() else [(overlap, -1)]
    if not whole.exportable() or not other.exportable():
        return None
    count_route(name)
    return PartedUnion.over(layer, (mine, theirs), _PartedRegion(whole, other, terms))


class PartedUnion(CppLayer):
    """A route union kept as its parts (module notes) until settled.

    Notes
    -----
    ``_pops`` is the union's operands' merged regions in the command's
    order, ``_pparts`` the :class:`_PartedRegion` and ``_pflat`` whether
    the settled rows are the union's merged view (an empty operand
    subtracted from the union reads them so) rather than its pieces. All
    three are None once settled or forgotten.
    """

    __slots__ = ("_pops", "_pparts", "_pflat")

    @classmethod
    def over(cls, like, operands, parts, flat=False):
        """A parted union.

        Parameters
        ----------
        like : Layer
            The layer whose identity (layer, datatype, layout) it takes.
        operands : tuple
            The operands' merged regions, in the command's order.
        parts : _PartedRegion
            The parts.
        flat : bool, optional
            True when the settled rows are the union's merged view.

        Returns
        -------
        PartedUnion
            The layer, its union not computed.
        """
        obj = cls.born("polygon", like, None, None)
        for slot, value in (("_pops", operands), ("_pparts", parts), ("_pflat", flat)):  # loop-ok: three
            object.__setattr__(obj, slot, value)
        return obj

    @property
    def _handle(self):
        """The union's rows, computed on first read.

        Returns
        -------
        davinci._kernel.Region or None
            The pieces (or, for ``_pflat``, the merged view); None once
            forgotten.
        """
        self._parted_settle()
        return _HANDLE_SLOT.__get__(self, CppLayer)

    @_handle.setter
    def _handle(self, value):
        """Set the route's handle slot.

        Parameters
        ----------
        value : davinci._kernel.Region or None
            The rows, or None to forget them.
        """
        _HANDLE_SLOT.__set__(self, value)

    @property
    def _mhandle(self):
        """The union's merged view where it differs from its rows.

        Returns
        -------
        davinci._kernel.Region or None
            The view, or None when the rows are their own.
        """
        self._parted_settle()
        return _MHANDLE_SLOT.__get__(self, CppLayer)

    @_mhandle.setter
    def _mhandle(self, value):
        """Set the route's merged-handle slot.

        Parameters
        ----------
        value : davinci._kernel.Region or None
            The view, or None.
        """
        _MHANDLE_SLOT.__set__(self, value)

    def _parted_settle(self):
        """Become today's union of the operands, once.

        Raises
        ------
        NotImplementedError
            When the union's polygons cannot be stitched, as the route's
            answer raises it (never seen: the parts were stitched).

        Notes
        -----
        The parts go first, so a read during the union cannot settle again.
        """
        operands = object.__getattribute__(self, "_pops")
        if operands is None:
            return
        flat = object.__getattribute__(self, "_pflat")
        for slot in ("_pops", "_pparts", "_pflat"):  # loop-ok: three
            object.__setattr__(self, slot, None)
        from davinci._cppcmds import _boolean_of, _stitchable

        pieces, merged = _boolean_of(*operands, "or")
        if flat:
            pieces, merged = (pieces if merged is None else merged), None
        _HANDLE_SLOT.__set__(self, _stitchable("__or__", pieces))
        _MHANDLE_SLOT.__set__(self, merged)

    def _cpp_hollow(self):
        """A parted union is hollow: its geometry is the route's.

        Returns
        -------
        bool
            True while parted or holding its handle.
        """
        if object.__getattribute__(self, "_pops") is not None:
            return True
        return CppLayer._cpp_hollow(self)

    def _invalidate(self):
        """Drop the parts, then the handles, as any route layer forgets.

        Notes
        -----
        The parts go first, so the handles' setters cannot settle a union
        that is being forgotten.
        """
        for slot in ("_pops", "_pparts", "_pflat"):  # loop-ok: three
            object.__setattr__(self, slot, None)
        CppLayer._invalidate(self)

    def area(self, *bounds):
        """The union's area from its parts, as the route's ``area()`` answers it.

        Parameters
        ----------
        *bounds
            A filter; with one the union is settled and the route answers.

        Returns
        -------
        ScaledInteger
            The exact area.
        """
        from davinci import _cppcmds

        parts = object.__getattribute__(self, "_pparts")
        if parts is None or bounds or not _cppcmds._AREA_FROM_REGION:
            return CppLayer.area(self, *bounds)
        total = parts.exact_area()
        if total is None:
            return CppLayer.area(self)
        from davinci.cpproute import count_route
        from davinci.results import ScaledInteger

        count_route("area")
        return ScaledInteger(total, 2, self._dbu())

    def _cpp_density(self, inverse, args, kwargs):
        """One density scan, every window measured from the parts.

        Parameters
        ----------
        inverse : bool
            True for ``without_density``.
        args, kwargs : tuple, dict
            The command's bounds and options.

        Returns
        -------
        Layer
            The route's answer (:meth:`CppCommandsMixin._cpp_density`).
        """
        from davinci._port_p6_cmds import density_scan
        return density_scan(self, args, kwargs, inverse)

    def _cpp_boolean(self, other, name):
        """``self - x`` with x empty is this union again, still parted.

        Parameters
        ----------
        other : Layer
            The second operand.
        name : str
            The command.

        Returns
        -------
        Layer
            For a subtraction of an empty polygon layer, a parted union
            whose rows are this union's merged view -- what the route's
            empty-operand path answers; otherwise the route's answer, the
            union settled first.
        """
        from davinci._cppops import _BOOLEANS, _kind, _raw
        from davinci.cpproute import count_route, region_of

        parts = object.__getattribute__(self, "_pparts")
        if parts is not None and _BOOLEANS[name] == "not" and _kind(other) == "polygon" \
                and not _raw(other):
            try:
                theirs = region_of(other)
            except NotImplementedError:
                theirs = None
            if theirs is not None and theirs.is_empty():
                count_route(name)
                return PartedUnion.over(self, object.__getattribute__(self, "_pops"), parts, flat=True)
        return CppLayer._cpp_boolean(self, other, name)
