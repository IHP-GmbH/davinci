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
"""Argument parsing and plain-Python helpers the commands share.

WHAT IS HERE. The forms a command's interface and the C++ route read
before any geometry is touched: a window's bounds (:func:`window_bounds`),
a length or an area threshold in dbu from a value in microns
(:func:`length_threshold`, :func:`area_threshold`), the selection rows a
reference may name (:func:`host_check_rings`), the corner modes of
``sized`` (:func:`cut_modes`, :func:`one_signed_offsets`), a distance
check's options (:class:`Spec`, :func:`angle_limit_cos`), a fill's units
(:func:`fill_units`), the coordinate window of the exact predicates
(:data:`COORD_BOUND`) and the rectangle filter's modes
(:data:`RECT_MODES`). Every one is plain Python over numbers or NumPy
columns.
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import NamedTuple

import numpy as np

__all__ = ["COORD_BOUND", "FillUnits", "RECT_MODES", "Spec", "angle_limit_cos",
           "area_threshold", "cut_modes", "fill_units", "host_check_rings",
           "length_threshold", "one_signed_offsets", "window_bounds"]


# ---- row windows and thresholds: read by the interface and the C++ route

def _is_infinite(bound):
    """Whether a bound is an infinity rather than a measurement.

    Parameters
    ----------
    bound : object
        A bound as the caller spelled it.

    Returns
    -------
    bool
        True for ``float("inf")`` and ``float("-inf")``, false for
        every finite value, for None, and for anything not a float.
    """
    return isinstance(bound, float) and math.isinf(bound)


def _open_if_infinite(bound):
    """One bound, with an infinity read as the open bound it means.

    Parameters
    ----------
    bound : object
        A bound as the caller spelled it.

    Returns
    -------
    object
        ``None`` for an infinity, the bound itself otherwise.
    """
    return None if _is_infinite(bound) else bound


def window_bounds(args):
    """The window a per-row filter's arguments spell.

    Parameters
    ----------
    args : tuple
        One value -- the EXACT form -- or two, ``(min, max)``, with
        ``None`` for an open bound.

    Returns
    -------
    lo, hi : object
        The two bounds, in the caller's own units, ``None`` where open.
    hi_inclusive : bool
        True for the exact form and false otherwise.

    Raises
    ------
    TypeError
        If there is neither one argument nor two. A guard RAISES.

    Notes
    -----
    THE EXACT FORM IS A DEGENERATE WINDOW, not a second comparison.
    ``with_area(v)`` is ``lo == hi == v`` with the upper bound made
    inclusive, so one window serves both spellings and there is no
    parallel code path to keep in step with the first.

    THE BOUNDS ARE PASSED THROUGH UNTOUCHED, apart from an INFINITY.
    This says only how many arguments mean what; the conversion into
    the run's units is the command's, because each filter measures in
    units of its own.

    AN INFINITE BOUND IS AN OPEN ONE. `float("inf")` is the spelling
    docs/SYNTAX.md gives for an open bound and the one the GF180 deck
    uses -- `res_mk.area(15_000.001, float("inf"))` -- and it reached
    the exact conversion as a number, where `Fraction(str(inf))` is
    `Fraction("inf")` and raises. It is normalised to `None` here, at
    the one funnel every per-row filter's bounds pass through, rather
    than at each of the four command sites.

    IN THE EXACT FORM IT IS REFUSED. `with_area(inf)` is not a window,
    it is a demand that a row measure infinity; normalising it would
    open BOTH ends and select every row, which is a complete,
    plausible, wrong answer.
    """
    if len(args) == 1:
        if _is_infinite(args[0]):
            raise ValueError(
                "the exact form of a per-row filter takes a value, not "
                "an open bound -- write the two-bound form for that")
        return args[0], args[0], True
    if len(args) == 2:
        return _open_if_infinite(args[0]), _open_if_infinite(args[1]), False
    raise TypeError(
        f"a per-row filter takes one bound (the exact form) or two "
        f"(min, max) -- got {len(args)}")


def area_threshold(um2, dbu):
    """A rule value in square microns as an integer threshold in dbu**2.

    Parameters
    ----------
    um2 : int or float or str
        The rule value, in square microns.
    dbu : int
        The run's own database units per micron.

    Returns
    -------
    int
        The threshold in dbu**2, rounded HALF AWAY FROM ZERO.

    Notes
    -----
    ONE HOST-SIDE CONVERSION PER RULE, IN EXACT ARITHMETIC. The value
    is read as a decimal fraction of its own printed digits, so
    ``0.0484`` is 484/10000 rather than the binary double nearest it,
    and the product with ``dbu**2`` is exact for every value a deck
    spells. No float reaches the comparison, and none is created here.

    HALF AWAY FROM ZERO, MEASURED. A conversion that lands on half a
    dbu**2 keeps the ring the oracle keeps only if the half rounds up:
    truncation and half-to-even both give the threshold below it and
    both select one polygon too many. Python's own ``round`` is
    half-to-even, so it is deliberately not the function used here.
    """
    exact = Fraction(str(um2)) * dbu * dbu
    sign = -1 if exact < 0 else 1
    num, den = abs(exact.numerator), exact.denominator
    return sign * ((2 * num + den) // (2 * den))


def length_threshold(um, dbu):
    """A rule value in microns as an integer threshold in dbu.

    Parameters
    ----------
    um : int or float or str
        The rule value, in microns.
    dbu : int
        The run's own database units per micron.

    Returns
    -------
    int
        The threshold in dbu, rounded HALF AWAY FROM ZERO.

    Notes
    -----
    THE LENGTH TWIN OF :func:`area_threshold`, and every word of that
    argument holds here: the value is read as a decimal fraction of its
    own printed digits, so no float is created and none reaches the
    comparison, and a half rounds AWAY from zero rather than to even.

    MEASURED, NOT INHERITED BY ANALOGY. ``with_bbox_min(2.5005)``
    selects the row whose smaller side is 2 501 dbu and not the one at
    2 500, so 2 500.5 converts to 2 501: truncation and half-to-even
    both give 2 500 and both select the wrong row.

    A BARE NUMBER IS MICRONS. The reference's DRC language reads an
    unsuffixed dimension as microns, so a deck's ``with_bbox_min(1000)``
    is a millimetre and not a thousand database units. Nothing here
    guesses; the caller has already decided the value is a length.
    """
    exact = Fraction(str(um)) * dbu
    sign = -1 if exact < 0 else 1
    num, den = abs(exact.numerator), exact.denominator
    return sign * ((2 * num + den) // (2 * den))


# ---- row selections: the checks the interface and the C++ route apply

#: The integer species a reference array may arrive in.
_HOST_ROW_SPECIES = frozenset(np.dtype(t) for t in (  # loop-ok: seven types
    np.uint8, np.int8, np.int16, np.int32, np.int64, np.uint16, np.uint32))


def host_check_rings(rows, n_rows, where):
    """Check a row selection against the layer it selects from.

    Parameters
    ----------
    rows : numpy.ndarray or sequence
        Candidate positions.
    n_rows : int
        Rows in the referenced layer.
    where : str
        The command, for the messages.

    Returns
    -------
    numpy.ndarray
        ``rows`` as int64.

    Raises
    ------
    ValueError
        Not one-dimensional, not strictly ascending, or past the layer.
    TypeError
        A non-empty array that is not an integer species.

    Notes
    -----
    THE SAME REFUSALS IN THE SAME ORDER: dimension, species (an empty array
    of any species passes: ``numpy.asarray([])`` is float),
    sortedness, range. The route's ``select`` asks it of a host run's rows.
    Memory: 8 B per row when the input is narrower than int64.
    """
    r = np.asarray(rows)
    if r.ndim != 1:
        raise ValueError(
            f"{where}: a reference array is one-dimensional, got shape "
            f"{tuple(r.shape)}")
    if r.shape[0] and r.dtype not in _HOST_ROW_SPECIES:
        raise TypeError(
            f"{where}: reference indices must use an integer dtype")
    r = r.astype(np.int64, copy=False)
    if r.shape[0] > 1 and not bool(np.all(r[1:] > r[:-1])):
        raise ValueError(
            f"{where}: a reference array must be sorted ascending with no "
            f"repeats -- it is a SET of the referenced layer's rows")
    if r.shape[0] and (int(r[0]) < 0 or int(r[-1]) >= int(n_rows)):
        raise ValueError(
            f"{where}: reference names rows {int(r[0])}..{int(r[-1])} of a "
            f"layer with {int(n_rows)} rows")
    return r


# ---- sizing modes and offsets: read by the interface and the C++ route

# The corner modes, by the DRC name the decks import, mapped to the BEND
# ANGLE beyond which the corner is CUT instead of mitered. `no_limit`
# never cuts here: the reference puts its cut-off near 168 degrees, which
# is not a rational tangent, and no shipped PDK deck asks for it.
# The corner modes, by the DRC name the decks import, mapped to the BEND
# ANGLE beyond which the corner is CUT instead of mitered -- and, in the
# second field, how far each offset foot is EXTENDED before the two are
# joined. The second number is the part a reading of the reference does
# not give and a measurement does: at a 90-degree bend and a 500 dbu
# offset, `diamond_limit` joins the feet themselves, `octagon_limit`
# extends each by 207 = 500 * tan(22.5 deg), and `square_limit` extends
# by 500 and so lands exactly on the miter point. So the cap is
# `d * tan(theta / 2)` in every mode, and "cut off beyond theta" is the
# same statement: a full miter needs `d * tan(turn / 2)`.
_MODES = {"diamond_limit": (0, "none"), "octagon_limit": (45, "half"),
          "square_limit": (90, "one"), "acute_limit": (135, "more"),
          "no_limit": (None, "none")}


def cut_modes():
    """The corner-mode names ``sized`` accepts.

    Returns
    -------
    tuple of str
        The reference's five names, in cut-off order.
    """
    return tuple(_MODES)


def one_signed_offsets(dist_x, dist_y):
    """``sized``'s two offsets with one sign, the one an offset of mixed signs means.

    Parameters
    ----------
    dist_x, dist_y : int
        The two offsets in dbu, as the command was given them.

    Returns
    -------
    tuple of int
        ``(dist_x, dist_y)`` unchanged when they do not have opposite signs
        (a zero has none); otherwise both magnitudes kept and both given the
        sign of the LARGER one, a tie shrinking: the sign of
        ``dist_x + dist_y``, negative at zero.

    Notes
    -----
    WHAT AN OFFSET OF MIXED SIGNS ANSWERS in the reference (KLayout 0.30.9):
    on 800 random unions of one to five boxes, in every corner mode,
    ``sized(-80, 20)`` answers exactly ``sized(-80, -20)`` and
    ``sized(-20, 80)`` answers ``sized(20, 80)`` -- the larger magnitude's
    sign wins -- in deep mode and in flat mode alike; and its single-polygon contour for ``(-30, 10)`` is the one
    for ``(-30, -10)``. Two exceptions, both the reference's: in FLAT mode a
    layer that merges to one single box, in the square, acute and no-limit
    modes, is sized per axis (a 100 x 300 box by ``(-30, 10)`` is 40 x 320;
    deep mode answers 40 x 280 there, as here); and on SLOPED input its
    corners are not well defined (an acute triangle of 500 dbu sized by
    ``(70, -38)`` reaches 600 dbu past its tip), so there the answer here is
    the one-signed offset's and can differ from the reference's. A tie
    (``|dist_x| == |dist_y|``) shrank on all 400 Manhattan layers tried, in
    either order of the signs. Before this fold every route answered the
    mixed offset edge by edge -- an x shrink with a y growth of a 100 x 300
    box left two 100 x 20 slivers OUTSIDE it.
    """
    if (dist_x < 0 < dist_y) or (dist_y < 0 < dist_x):
        sign = 1 if dist_x + dist_y > 0 else -1
        return sign * abs(dist_x), sign * abs(dist_y)
    return dist_x, dist_y


# ---- distance-check angle limits: read by the interface and the C++ route

class Spec(NamedTuple):
    """One check, fully specified in database units.

    Attributes
    ----------
    relation : str
        ``"width"``, ``"space"``, ``"overlap"`` or ``"inside"`` -- which
        sides of the two edges face each other (dbEdgePairRelations.h).
    d : int
        The check distance in dbu, non-negative.
    metric : str
        ``"euclidian"``, ``"square"`` or ``"projection"``.
    cos_limit : tuple
        ``(sign, num, den)`` -- the angle limit as the sign of its
        cosine and the cosine's SQUARE as an exact fraction; see
        :func:`angle_limit_cos`.
    min_proj, max_proj : int or None
        The projection limits in dbu; ``None`` where open.
    zd_mode : str
        One of :data:`ZD_MODES`.
    whole_edges : bool
        Emit the whole edges rather than the near parts.
    """

    relation: str
    d: int
    metric: str
    cos_limit: tuple
    min_proj: object
    max_proj: object
    zd_mode: str
    whole_edges: bool


# Limits whose cosine's square is an exact fraction, and their sign.
_EXACT_COS2 = {0: (1, 1, 1), 45: (1, 1, 2), 60: (1, 1, 4), 90: (0, 0, 1),
               120: (-1, 1, 4), 135: (-1, 1, 2), 180: (-1, 1, 1)}


def angle_limit_cos(degrees):
    """The angle limit as the sign and the exact square of its cosine.

    Parameters
    ----------
    degrees : float
        The limit in degrees, in ``[0, 180]``.

    Returns
    -------
    tuple
        ``(sign, num, den)`` with ``cos**2 == num / den``.

    Raises
    ------
    ValueError
        Outside ``[0, 180]``.

    Notes
    -----
    ONE HOST-SIDE CONVERSION PER RULE, never per pair (R5, R7). Every
    limit the decks use -- 90 by default, 135 and 180 -- has a rational
    square, so no approximation is made for them; any other limit is
    approximated once by the best fraction with a denominator below
    ``2**20``, and the per-pair test is then an integer comparison of
    products, which is what makes it exact on every lattice edge.
    """
    value = float(degrees)
    if not 0.0 <= value <= 180.0:
        raise ValueError(f"angle_limit takes degrees in [0, 180], got {value}")
    if value == int(value) and int(value) in _EXACT_COS2:
        return _EXACT_COS2[int(value)]
    cos = math.cos(math.radians(value))
    frac = Fraction(cos * cos).limit_denominator(1 << 20)
    return (1 if cos > 0 else -1 if cos < 0 else 0,
            frac.numerator, frac.denominator)


# ---- fill units: read by the interface and the C++ route

class FillUnits(NamedTuple):
    """One fill call's numbers, converted to dbu exactly once.

    Attributes
    ----------
    box : tuple of int
        ``(x0, y0, x1, y1)``: the placement footprint.
    grown : tuple of int
        The footprint enlarged by the margin, for the left-over
        subtraction and ``multi``'s next pass.
    rs, cs : tuple of int
        The row and column step vectors.
    origin : tuple of int or None
        The fixed anchor, or None for per-island auto anchors.
    """

    box: tuple
    grown: tuple
    rs: tuple
    cs: tuple
    origin: tuple


def _signed(value, dbu, where):
    """One micron value as dbu, sign kept, half away from zero.

    Parameters
    ----------
    value : int or float
        Microns, either sign.
    dbu : int
        Database units per micron.
    where : str
        The argument's name, for the refusal.

    Returns
    -------
    int
        The value in dbu.

    Raises
    ------
    TypeError
        For anything that is not a number.
    """
    if not isinstance(value, (int, float)):
        raise TypeError(f"{where} takes numbers in microns, got "
                        f"{value!r}")
    mag = length_threshold(abs(value), dbu)
    return -mag if value < 0 else mag


def _pair(value, fallback, dbu, where):
    """A step spelling -- bare main component or ``(x, y)`` -- as dbu.

    Parameters
    ----------
    value : int or float or tuple or None
        The caller's spelling; None takes the fallback unchanged.
    fallback : tuple of int
        The default step, already in dbu.
    dbu : int
        Database units per micron.
    where : str
        The argument's name, for the refusals.

    Returns
    -------
    tuple of int
        ``(x, y)`` in dbu.

    Raises
    ------
    TypeError
        A spelling that is neither a number nor a two-tuple.
    """
    if value is None:
        return fallback
    if isinstance(value, (int, float)):
        return ((_signed(value, dbu, where), 0)
                if where.endswith("hstep")
                else (0, _signed(value, dbu, where)))
    if len(value) != 2:
        raise TypeError(f"{where} is a number or an (x, y) pair, got "
                        f"{value!r}")
    return (_signed(value[0], dbu, where), _signed(value[1], dbu, where))


def fill_units(box, hstep, vstep, origin, margin, dbu):
    """Every number a fill pass needs, validated and in dbu.

    Parameters
    ----------
    box : tuple of float
        ``(x0, y0, x1, y1)`` microns.
    hstep, vstep : float or tuple or None
        Step vectors, microns; None defaults to the footprint pitch.
    origin : tuple of float or None
        Fixed anchor, or None for auto.
    margin : float or tuple or None
        Growth for the left-over subtraction.
    dbu : int
        Database units per micron.

    Returns
    -------
    FillUnits
        The converted call.

    Raises
    ------
    TypeError
        A malformed box, step, origin or margin spelling.
    ValueError
        The reference's own three step refusals, or a footprint
        without area.
    """
    if len(box) != 4:
        raise TypeError(f"fill's box is (x0, y0, x1, y1) in microns, "
                        f"got {box!r}")
    bx0, by0, bx1, by1 = (_signed(v, dbu, "fill box")  # loop-ok: args
                          for v in box)
    if bx1 <= bx0 or by1 <= by0:
        raise ValueError(f"fill's footprint must have area; "
                         f"({bx0}, {by0}, {bx1}, {by1}) dbu has none")
    rs = _pair(hstep, (bx1 - bx0, 0), dbu, "fill hstep")
    cs = _pair(vstep, (0, by1 - by0), dbu, "fill vstep")
    if rs[0] <= 0 or cs[1] <= 0:
        raise ValueError("fill: the row step must have a positive x "
                         "component and the column step a positive y "
                         "component -- the reference's own refusal")
    if rs[0] * cs[1] - rs[1] * cs[0] <= 0:
        raise ValueError("fill: row_step x column_step must be a "
                         "positive cross product -- the reference's "
                         "own refusal")
    if margin is None:
        mx = my = 0
    elif isinstance(margin, (int, float)):
        mx = my = _signed(margin, dbu, "fill margin")
    else:
        mx, my = (_signed(v, dbu, "fill margin")       # loop-ok: args
                  for v in margin)
    if origin is not None:
        if len(origin) != 2:
            raise TypeError(f"fill's origin is (x, y) in microns, got "
                            f"{origin!r}")
        origin = tuple(_signed(v, dbu, "fill origin")  # loop-ok: args
                       for v in origin)
    return FillUnits((bx0, by0, bx1, by1),
                     (bx0 - mx, by0 - my, bx1 + mx, by1 + my),
                     rs, cs, origin)


# ---- the coordinate bound: read by the interface and the C++ route

# The window every product in this module is proven inside. A difference
# of two coordinates then reaches 2**30, its product 2**60 and the cross
# 2**61 -- two bits of headroom in int64. Inclusive: a witness whose
# maximum coordinate is exactly 2**29 is ACCEPTED.
COORD_BOUND = 1 << 29


# ---- rectangle modes: read by the interface and the C++ route

#: The modes, in the reference's names.
RECT_MODES = ("one_side_allowed", "two_sides_allowed",
              "two_connected_sides_allowed", "two_opposite_sides_allowed",
              "three_sides_allowed", "four_sides_allowed")
