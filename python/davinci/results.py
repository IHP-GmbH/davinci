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
"""What a command returns when it does NOT return a layer.

``area``, ``bbox`` and ``is_empty`` reduce a whole layer to a value. A
bool needs no carrier; the other two do, and they need the same one
twice over -- an exact number in the FILE's units, and a box whose
corners are coordinates at the run's width.

TWO INVARIANTS HOLD IN BOTH, and they are why these are classes rather
than tuples.

INTEGERS, AND THE SCALE BESIDE THEM (R1). A dimensional answer is an
integer numerator in ``dbu**dimension`` plus the dbu scale, never a
float: dividing at the boundary would round the one number the caller
came for, and a deck's ``a / b * 100`` wants the ratio exactly, which
:meth:`ScaledInteger.__truediv__` gives as a ``Fraction``.

EMPTY IS A STATE, NOT A ZERO. An empty layer has no bounding box, and
the point box at the origin is a real answer that a different layer
really gives. :class:`Box` stores the distinction and refuses to hand
out a corner it does not have -- the same rule ``BBoxArray.has``
follows, for the same reason.
"""

from __future__ import annotations

from fractions import Fraction

__all__ = ["Box", "ScaledInteger"]

# Which record key names the numerator, per dimension. The campaign's
# canonical record spells the squared one ``value_dbu2``, so the key is
# data rather than an f-string that could drift from the fixtures.
_VALUE_KEY = {1: "value_dbu", 2: "value_dbu2"}


def decimal_text(value, scale):
    """``value / scale`` as an EXACT string, never a rounded one.

    Parameters
    ----------
    value : int
        Numerator.
    scale : int
        Positive denominator.

    Returns
    -------
    str
        The exact decimal when the quotient terminates, otherwise the
        exact reduced fraction ``n/d``.

    Notes
    -----
    NO FLOAT AND NO ROUNDING, which is the whole point of carrying the
    scale rather than dividing at the boundary. A quotient terminates
    exactly when its reduced denominator divides a power of ten, and
    ``d <= 2**d.bit_length()`` bounds the power that has to be tried, so
    the test is one modulo rather than a factorization loop.

    A NON-TERMINATING quotient prints as ``n/d`` rather than as digits
    that stop somewhere. A dbu scale is a power of ten in every layout
    anyone writes, so this is the branch that never runs -- and it is
    here because a silently truncated decimal is the failure it would
    otherwise be.
    """
    ratio = Fraction(value, scale)
    num, den = ratio.numerator, ratio.denominator
    places = den.bit_length()
    reach = 10 ** places
    if reach % den:
        return f"{num}/{den}"
    whole, frac = divmod(abs(num) * (reach // den), reach)
    sign = "-" if num < 0 else ""
    if not frac:
        return f"{sign}{whole}"
    return f"{sign}{whole}.{str(frac).zfill(places).rstrip('0')}"


def _as_fraction(other):
    """One comparison operand as an EXACT fraction, or None.

    Parameters
    ----------
    other : ScaledInteger or int or float or Fraction
        The right-hand side of a comparison.

    Returns
    -------
    fractions.Fraction or None
        The exact value in microns to the operand's own dimension, or
        None when the operand is not a number this can compare against.

    Notes
    -----
    A FLOAT CONVERTS EXACTLY. ``Fraction(0.1)`` is the binary value the
    literal really is, not a re-rounding of it, so a deck comparing a
    scaled integer against a rule value written in microns gets the
    comparison its own literal asked for and nothing is rounded here.
    R1 forbids a float REACHING a predicate as geometry; it does not
    forbid answering a caller who wrote one.
    """
    if isinstance(other, ScaledInteger):
        return other.microns
    if isinstance(other, (int, Fraction)) and not isinstance(other, bool):
        return Fraction(other)
    if isinstance(other, float):
        return Fraction(other)
    return None


class ScaledInteger:
    """An exact dimensional value: an integer in dbu, and the scale.

        total = layer.area()            # a ScaledInteger, dimension 2
        total.value                     # int, square DBU -- exact
        total.microns                   # Fraction, square microns -- exact
        poly.area() / chip.area()       # Fraction -- the deck's ratio

    Never a float, and never divided on the way out. ``area`` is the
    reason: a layer's total in square microns is ``value / dbu**2``,
    which is rarely a representable float, and every deck use of it is
    a RATIO where the scale cancels anyway.
    """

    __slots__ = ("_value", "_dimension", "_dbu")

    def __init__(self, value, dimension, dbu):
        """Bind an integer numerator to its dimension and dbu scale.

        Parameters
        ----------
        value : int
            The numerator, in ``dbu**dimension``.
        dimension : int
            1 for a length, 2 for an area.
        dbu : int
            Database units per micron, positive.

        Raises
        ------
        TypeError
            If the value or the dbu is not a plain integer -- a float
            numerator is the defect this class exists to prevent.
        ValueError
            If the dbu is not positive, or the dimension is not 1 or 2.
        """
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(
                f"a scaled value is an integer count of dbu**{dimension}, "
                f"not {type(value).__name__}")
        if isinstance(dbu, bool) or not isinstance(dbu, int):
            raise TypeError(f"dbu must be an integer, not "
                            f"{type(dbu).__name__}")
        if dbu <= 0:
            raise ValueError(f"dbu must be positive, got {dbu}")
        if dimension not in _VALUE_KEY:
            raise ValueError(f"dimension must be 1 or 2, got {dimension!r}")
        self._value, self._dimension, self._dbu = value, dimension, dbu

    @property
    def value(self) -> int:
        """The exact numerator, in ``dbu**dimension``.

        Returns
        -------
        int
            The integer the reduction actually produced.
        """
        return self._value

    @property
    def dimension(self) -> int:
        """1 for a length, 2 for an area.

        Returns
        -------
        int
            The power the dbu scale is raised to.
        """
        return self._dimension

    @property
    def dbu(self) -> int:
        """Database units per micron.

        Returns
        -------
        int
            The run's scale.
        """
        return self._dbu

    @property
    def scale(self) -> int:
        """``dbu ** dimension`` -- the denominator.

        Returns
        -------
        int
            What :attr:`value` is counted in.
        """
        return self._dbu ** self._dimension

    @property
    def microns(self) -> Fraction:
        """The value in microns to this dimension, EXACTLY.

        Returns
        -------
        fractions.Fraction
            ``value / dbu**dimension``, unrounded.
        """
        return Fraction(self._value, self.scale)

    def record(self) -> dict:
        """The canonical JSON record for this value.

        Returns
        -------
        dict
            ``kind``, ``dimension``, the dimension's value key as a
            base-ten STRING, and ``dbu_per_um`` as one too.

        Notes
        -----
        BASE-TEN STRINGS so an int64 never passes through a JSON
        double. The dimension and the schema kind stay native, because
        neither is a coordinate species and both are small.
        """
        return {"kind": "scaled_integer", "dimension": self._dimension,
                _VALUE_KEY[self._dimension]: str(self._value),
                "dbu_per_um": str(self._dbu)}

    def __eq__(self, other):
        """Exact equality against another scaled value or a number.

        Parameters
        ----------
        other : object
            The right-hand side.

        Returns
        -------
        bool or NotImplemented
            Whether the two are the same value in microns.
        """
        rhs = _as_fraction(other)
        return NotImplemented if rhs is None else self.microns == rhs

    def __lt__(self, other):
        """Exact ``<`` against another scaled value or a number.

        Parameters
        ----------
        other : object
            The right-hand side.

        Returns
        -------
        bool or NotImplemented
            The comparison in microns.
        """
        rhs = _as_fraction(other)
        return NotImplemented if rhs is None else self.microns < rhs

    def __le__(self, other):
        """Exact ``<=`` against another scaled value or a number.

        Parameters
        ----------
        other : object
            The right-hand side.

        Returns
        -------
        bool or NotImplemented
            The comparison in microns.
        """
        rhs = _as_fraction(other)
        return NotImplemented if rhs is None else self.microns <= rhs

    def __gt__(self, other):
        """Exact ``>`` against another scaled value or a number.

        Parameters
        ----------
        other : object
            The right-hand side.

        Returns
        -------
        bool or NotImplemented
            The comparison in microns.
        """
        rhs = _as_fraction(other)
        return NotImplemented if rhs is None else self.microns > rhs

    def __ge__(self, other):
        """Exact ``>=`` against another scaled value or a number.

        Parameters
        ----------
        other : object
            The right-hand side.

        Returns
        -------
        bool or NotImplemented
            The comparison in microns.
        """
        rhs = _as_fraction(other)
        return NotImplemented if rhs is None else self.microns >= rhs

    def __hash__(self):
        """Hash the exact micron value.

        Returns
        -------
        int
            Equal values hash equally, including across dbu scales.
        """
        return hash(self.microns)

    def __bool__(self):
        """Whether the value is non-zero.

        Returns
        -------
        bool
            ``value != 0``.
        """
        return self._value != 0

    def __truediv__(self, other):
        """The EXACT ratio, as a fraction rather than a float.

        Parameters
        ----------
        other : ScaledInteger or int or float or Fraction
            The denominator.

        Returns
        -------
        fractions.Fraction or NotImplemented
            ``self / other``, unrounded.

        Raises
        ------
        ZeroDivisionError
            If the denominator is zero.

        Notes
        -----
        THE DECK'S RATIO, KEPT EXACT. ``(poly.area() / chip.area()) *
        100`` is what these values are for, and the dbu scale cancels
        when the two dimensions match -- so the answer is a rational
        number and there is no reason to round it into a float first.
        """
        rhs = _as_fraction(other)
        if rhs is None:
            return NotImplemented
        if rhs == 0:
            raise ZeroDivisionError("division by a zero scaled value")
        return self.microns / rhs

    def __str__(self):
        """The exact value in microns, as a decimal.

        Returns
        -------
        str
            Exact digits -- see :func:`decimal_text`.
        """
        return decimal_text(self._value, self.scale)

    def __repr__(self):
        """The value, its dimension and its scale.

        Returns
        -------
        str
            One line.
        """
        unit = "um" if self._dimension == 1 else f"um{self._dimension}"
        return (f"<davinci.ScaledInteger {self} {unit} "
                f"value={self._value} dbu={self._dbu}>")


# What each declared coordinate width can hold. The width is a fact
# about the RUN, so a box carries it even when it is empty and has no
# corner to measure it against.
_WIDTH_RANGE = {32: (-(1 << 31), (1 << 31) - 1),
                64: (-(1 << 63), (1 << 63) - 1)}


def _integer(value):
    """One corner, or a refusal naming what it should have been.

    Parameters
    ----------
    value : object
        A candidate coordinate.

    Returns
    -------
    int
        The value, unchanged.

    Raises
    ------
    TypeError
        If it is not a plain integer. A bool is not a coordinate, and a
        float is the defect this refuses by name.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"box corners are integer dbu, not {type(value).__name__} -- "
            f"a float coordinate would put a float upstream of every "
            f"predicate built on this box")
    return value


def _checked_corners(coords, coord_width):
    """Validate one box payload and return it as plain integers.

    Parameters
    ----------
    coords : sequence
        Four corners, ``(x_ll, y_ll, x_ur, y_ur)`` in dbu.
    coord_width : int
        32 or 64.

    Returns
    -------
    tuple of int
        The four corners.

    Raises
    ------
    TypeError
        If any corner is not a plain integer -- a float coordinate is
        the defect this refuses, and a bool is not a coordinate.
    ValueError
        If there are not four of them, one does not fit the declared
        width, or the box is inverted. An inverted payload is the
        SENTINEL an empty reduction leaves behind, and letting one in
        as a public box is exactly the confusion :attr:`Box.empty`
        exists to prevent.
    """
    got = tuple(coords)
    if len(got) != 4:
        raise ValueError(f"a box takes four corners, got {len(got)}")
    x_ll, y_ll, x_ur, y_ur = got
    _integer(x_ll), _integer(y_ll), _integer(x_ur), _integer(y_ur)
    low, high = _WIDTH_RANGE[coord_width]
    if min(x_ll, y_ll) < low or max(x_ur, y_ur) > high:
        raise ValueError(f"a box corner lies outside int{coord_width}")
    if x_ll > x_ur or y_ll > y_ur:
        raise ValueError(
            "an inverted box is the empty reduction's sentinel, not a "
            "box -- pass coords=None for an empty box")
    return got


def _host_box_ring(coords, width):
    """One box as a stored ring, in numpy.

    Parameters
    ----------
    coords : tuple of int or None
        ``(x_ll, y_ll, x_ur, y_ur)`` in dbu, or None for an empty box.
    width : int
        The run's coordinate width, 32 or 64.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y, sizes)``: four vertices and ``[4]``, or three empty columns.

    Notes
    -----
    THE STORE'S WINDING (``_kernel.facade_box_ring``): the corners
    lower-left, lower-right, upper-right, upper-left (counter-clockwise),
    reversed whenever twice the ring's signed area is positive, so material
    lies to the right as in a ring read from a file; a degenerate box (zero
    area) stays as emitted. Every deck's setup builds the chip extent
    through this (``layout.extent.to_polygon_set()``). Memory: four
    vertices.
    """
    from davinci._kernel import facade_box_ring

    return facade_box_ring(coords, "int64" if width == 64 else "int32")


def _rectangle_layer(source, coords, width):
    """One box, as a registered owning polygon layer.

    Parameters
    ----------
    source : tuple
        ``(layout, layer, datatype)`` the layer is registered against
        and takes its identity from.
    coords : tuple of int or None
        ``(x_ll, y_ll, x_ur, y_ur)`` in dbu, or None for an empty box.
    width : int
        The run's coordinate width, 32 or 64.

    Returns
    -------
    davinci.layer.Layer
        A ``lay_type="polygon"`` owner holding one rectangle, or no
        row at all when the box is empty.

    Notes
    -----
    THE SAME CARRIER EVERY GENERATED LAYER USES -- one ring in the
    store's winding (:func:`_host_box_ring`) and a registration at
    birth, exactly as ``Layer.from_rings`` does it.
    Written out here rather than routed through that classmethod
    because a box has no source LAYER to inherit from: a layout's
    extent belongs to no layer, and the identity has to be given
    rather than copied.

    AN EMPTY BOX GIVES AN EMPTY LAYER, not a degenerate point
    rectangle. The distinction is the whole reason `Box` keeps
    emptiness as a state, and a chip extent of nothing must not read
    as a chip one dbu across at the origin.
    """
    from davinci.arrays import PolygonArray
    from davinci.layer import Layer

    layout, lay, dt = source
    from davinci._kernel import facade_column, facade_sequence

    x, y, sizes = _host_box_ring(coords, width)
    counts = facade_column(sizes, "uint32")
    obj = Layer.from_vertices(
        lay, dt, x, y, sizes,
        polygon_array=PolygonArray(facade_sequence(counts.size, "uint32"),
                                   counts),
        layout=layout)
    obj._register(layout.store, is_original=False)
    return obj


class Box:
    """A whole layer's bounding box: four integer corners, or nothing.

        box = layer.bbox
        box.empty                   # True when the layer has no vertex
        box.coords_dbu              # (x_ll, y_ll, x_ur, y_ur) or None
        box.width, box.height       # ScaledInteger, microns, exact

    EMPTY IS NOT (0, 0, 0, 0). A layer with no vertices has no box, and
    the point box at the origin is a real answer a different layer
    really gives -- so the two are different states and the corners of
    an empty one are None rather than a number that reads as an answer.

    The corners stay COORDINATES at the run's dynamic width: no
    difference is taken to build one, so a box spanning the whole signed
    range is returned exactly rather than refused for a span nothing
    asked for.
    """

    __slots__ = ("_coords", "_dbu", "_coord_width", "_source")

    def __init__(self, coords, dbu, coord_width, source=None):
        """Bind four corners, or declare the box empty.

        Parameters
        ----------
        coords : sequence of int or None
            ``(x_ll, y_ll, x_ur, y_ur)`` in dbu, or None for empty.
        dbu : int
            Database units per micron, positive.
        coord_width : int
            32 or 64 -- the run's width, carried even when empty.
        source : tuple, optional
            ``(layout, layer, datatype)`` -- where the box came from,
            and the only thing :meth:`to_polygon_set` needs to give
            the rectangle back as geometry. None for a box built
            standalone, which can still answer every measurement and
            refuses only the conversion.

        Raises
        ------
        TypeError
            If the dbu or a corner is not a plain integer.
        ValueError
            If the dbu is not positive, the width is not 32 or 64, or
            the payload is malformed, out of width, or inverted.
        """
        if isinstance(dbu, bool) or not isinstance(dbu, int):
            raise TypeError(f"dbu must be an integer, not "
                            f"{type(dbu).__name__}")
        if dbu <= 0:
            raise ValueError(f"dbu must be positive, got {dbu}")
        if coord_width not in _WIDTH_RANGE:
            raise ValueError(
                f"coord_width is the run's dynamic width, 32 or 64, not "
                f"{coord_width!r}")
        self._coords = (None if coords is None
                        else _checked_corners(coords, coord_width))
        self._dbu, self._coord_width = dbu, coord_width
        self._source = source

    @property
    def empty(self) -> bool:
        """Whether this box holds nothing.

        Returns
        -------
        bool
            True when the layer had no vertex to bound.
        """
        return self._coords is None

    @property
    def coords_dbu(self):
        """The four corners in dbu, or None.

        Returns
        -------
        tuple of int or None
            ``(x_ll, y_ll, x_ur, y_ur)``, exact integers at the run's
            width, or None for an empty box.
        """
        return self._coords

    @property
    def dbu(self) -> int:
        """Database units per micron.

        Returns
        -------
        int
            The run's scale.
        """
        return self._dbu

    @property
    def coord_width(self) -> int:
        """The run's coordinate width, 32 or 64.

        Returns
        -------
        int
            Carried even on an empty box, because it is a fact about
            the RUN rather than about the corners.
        """
        return self._coord_width

    def _corner(self, index):
        """One corner as an exact length, or None when empty.

        Parameters
        ----------
        index : int
            0 to 3, in ``(x_ll, y_ll, x_ur, y_ur)`` order.

        Returns
        -------
        ScaledInteger or None
            The coordinate in microns, exactly.
        """
        if self._coords is None:
            return None
        return ScaledInteger(self._coords[index], 1, self._dbu)

    def _span(self, lo, hi):
        """One side length as an exact length.

        Parameters
        ----------
        lo, hi : int
            Corner indices to subtract.

        Returns
        -------
        ScaledInteger
            The difference in microns, or zero for an empty box.

        Notes
        -----
        THE DIFFERENCE IS A PYTHON INT, so a box spanning the whole
        signed range reports its true width instead of an in-width
        wraparound. KLayout's own empty ``DBox`` answers 4294967294
        here -- measured on 0.30.9 -- because it subtracts its
        sentinels; this returns 0, agreeing with that box's own
        ``area``, which KLayout reports as 0.0. The disagreement is
        KLayout's, between two of its accessors, and is recorded rather
        than reproduced.
        """
        if self._coords is None:
            return ScaledInteger(0, 1, self._dbu)
        return ScaledInteger(self._coords[hi] - self._coords[lo], 1,
                             self._dbu)

    @property
    def left(self):
        """The lower x corner, or None when empty.

        Returns
        -------
        ScaledInteger or None
            Microns, exactly.
        """
        return self._corner(0)

    @property
    def bottom(self):
        """The lower y corner, or None when empty.

        Returns
        -------
        ScaledInteger or None
            Microns, exactly.
        """
        return self._corner(1)

    @property
    def right(self):
        """The upper x corner, or None when empty.

        Returns
        -------
        ScaledInteger or None
            Microns, exactly.
        """
        return self._corner(2)

    @property
    def top(self):
        """The upper y corner, or None when empty.

        Returns
        -------
        ScaledInteger or None
            Microns, exactly.
        """
        return self._corner(3)

    @property
    def width(self):
        """How far the box reaches in x.

        Returns
        -------
        ScaledInteger
            Microns, exactly; zero for an empty box.
        """
        return self._span(0, 2)

    @property
    def height(self):
        """How far the box reaches in y.

        Returns
        -------
        ScaledInteger
            Microns, exactly; zero for an empty box.
        """
        return self._span(1, 3)

    @property
    def area(self):
        """The box's own area -- NOT the layer's.

        Returns
        -------
        ScaledInteger
            Square microns, exactly; zero for an empty box.

        Notes
        -----
        A BOX'S AREA IS ITS OWN. ``layer.area()`` is the total of the
        layer's polygons and is a different number entirely; this is
        the rectangle, and it exists because a ``DBox`` has one.
        """
        span_x = self._span(0, 2).value
        span_y = self._span(1, 3).value
        return ScaledInteger(span_x * span_y, 2, self._dbu)

    def to_polygon_set(self):
        """This box's rectangle, as a polygon layer.

        Returns
        -------
        davinci.layer.Layer
            A registered owning polygon layer holding the one
            rectangle, or holding nothing when the box is empty.

        Raises
        ------
        NotImplementedError
            If this box was built with no source layout, so there is
            no registry to give the rectangle an identity in.

        Notes
        -----
        WHAT THE REFERENCE HANDS BACK DIRECTLY. KLayout's `extent` IS a
        Region and its `bbox` converts with `RBA::Region::new(box)`, so
        upstream decks write `CHIP = extent.sized(0.0)` and treat a
        chip boundary as geometry from the first line. Here `extent`
        and `bbox` both answer a `Box` -- which is the right answer for
        `width`, `height`, `area` and above all for EMPTINESS, none of
        which a layer can state -- and this is the one step back to
        geometry.

        WHY THE BOX KEEPS ITS RETURN TYPE. `Layout.extent` returning a
        layer would read closer to upstream and would lose the
        distinction between a design that bounds nothing and one
        bounding the point at the origin; it would also mean every
        extent allocated and registered a layer whether or not the
        caller wanted geometry. The conversion is explicit instead, and
        it is the SAME conversion the decks already spell as
        `chip_bbox.to_polygon_set()`.

        THE RESULT IS MERGED BY CONSTRUCTION -- one rectangle cannot
        overlap itself -- so it goes straight to the carrier without
        the union every generating command otherwise ends with.
        """
        if self._source is None:
            raise NotImplementedError(
                "this box carries no source layout, so its rectangle "
                "has nowhere to be registered -- take a box from a "
                "layer's `bbox` or a layout's `extent`")
        return _rectangle_layer(self._source, self._coords,
                                self._coord_width)

    def record(self) -> dict:
        """The canonical JSON record for this box.

        Returns
        -------
        dict
            ``kind``, ``empty``, ``coords_dbu`` as base-ten STRINGS or
            None, ``dbu_per_um`` as a string, and ``coord_width`` as an
            int.

        Notes
        -----
        ``coords_dbu = None`` is load-bearing: it is what distinguishes
        an empty box from the point box at the origin, and no sentinel
        coordinate is ever public.
        """
        got = self._coords
        return {"kind": "box", "empty": self.empty,
                "coords_dbu": (None if got is None else
                               [str(got[0]), str(got[1]),
                                str(got[2]), str(got[3])]),
                "dbu_per_um": str(self._dbu),
                "coord_width": self._coord_width}

    def __eq__(self, other):
        """Same emptiness, same corners, same scale and width.

        Parameters
        ----------
        other : object
            The right-hand side.

        Returns
        -------
        bool or NotImplemented
            Whether the two boxes are the same answer.
        """
        if not isinstance(other, Box):
            return NotImplemented
        return (self._coords == other._coords and self._dbu == other._dbu
                and self._coord_width == other._coord_width)

    def __hash__(self):
        """Hash the corners, the scale and the width.

        Returns
        -------
        int
            Equal boxes hash equally.
        """
        return hash((self._coords, self._dbu, self._coord_width))

    def __bool__(self):
        """Whether the box holds anything.

        Returns
        -------
        bool
            ``not empty``.
        """
        return self._coords is not None

    def __str__(self):
        """KLayout's ``DBox`` spelling, in exact microns.

        Returns
        -------
        str
            ``(left,bottom;right,top)``, or ``()`` when empty.
        """
        got = self._coords
        if got is None:
            return "()"
        scale = self._dbu
        return (f"({decimal_text(got[0], scale)},"
                f"{decimal_text(got[1], scale)};"
                f"{decimal_text(got[2], scale)},"
                f"{decimal_text(got[3], scale)})")

    def __repr__(self):
        """The box, its scale and its coordinate width.

        Returns
        -------
        str
            One line.
        """
        return (f"<davinci.Box {self} dbu={self._dbu} "
                f"coord=int{self._coord_width}>")
