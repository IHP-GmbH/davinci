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
"""The commands of the C++ route, as a mixin of :class:`~davinci.cpproute.CppLayer`.

EVERY COMMAND HAS THE SAME SHAPE: translate the arguments the deck wrote
into the geometry core's numbers, hand anything the translation does not
cover to the command's interface (which refuses it in the command's own
words, :mod:`davinci._command_bodies`), run the handle
operation, and answer a hollow :class:`~davinci.cpproute.CppLayer`.
Nothing here decides geometry; the handles do (``davinci._kernel``).

THE TRANSLATIONS FOLLOW THE TWO READINGS ALREADY MEASURED AGAINST KLAYOUT
0.30.9: the product's (units: ``length_threshold``, half away from zero;
``with_angle`` windows; count windows) and the geometry core's own Python
layer at ``efc15708`` (hole-count and ratio windows), whichever owned the
question. Where they differ the product's answer is the API's.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["CppCommandsMixin", "ROUTED_COMMANDS"]

#: The Layer commands the dispatcher sends here when the route is on.
ROUTED_COMMANDS = ("__and__", "__sub__", "__or__", "xor", "and_", "not_",
                   "or_", "join", "sized", "holes", "with_holes",
                   "without_holes", "ongrid", "with_angle", "without_angle",
                   "area_ratio", "with_area_ratio", "without_area_ratio",
                   "with_length", "without_length",
                   "bbox_aspect_ratio", "with_bbox_aspect_ratio",
                   "without_bbox_aspect_ratio", "with_bbox_min",
                   "without_bbox_min", "with_bbox_max", "without_bbox_max",
                   "with_bbox_width", "without_bbox_width",
                   "with_bbox_height", "without_bbox_height",
                   "squares", "non_squares",
                   "select", "to_edges",
                   "inside_part", "outside_part", "interacting",
                   "not_interacting", "not_outside", "outside", "inside",
                   "not_inside", "overlapping", "not_overlapping",
                   "covering", "not_covering", "width",
                   "space",
                   "notch", "isolated", "separation", "sep", "overlap",
                   "enclosing", "enclosed", "polygons")

#: The routed commands whose deck spellings are KEYWORDS (``metric=``,
#: ``transparent=``, ``angle_limit=`` ...): the dispatcher hands their
#: keywords on instead of sending every keyword call to the interface.
#: The distance checks parse them with the body's own parser.
KEYWORD_COMMANDS = frozenset(("width", "space", "notch", "isolated",
                              "separation", "sep", "overlap", "enclosing",
                              "enclosed"))

# The 1.3.0 port areas add their own routed commands (davinci._port_routes).
from davinci import _port_routes  # noqa: E402

ROUTED_COMMANDS = ROUTED_COMMANDS + tuple(
    n for n in _port_routes.commands() if n not in ROUTED_COMMANDS)
KEYWORD_COMMANDS = KEYWORD_COMMANDS | frozenset(_port_routes.keyword_commands())

_INT64_MAX = (1 << 63) - 1
_INT32_MIN, _INT32_MAX = -(1 << 31), (1 << 31) - 1
_BOOLEANS = {"__and__": "and", "and_": "and", "__sub__": "not",
             "not_": "not", "__or__": "or", "or_": "or", "xor": "xor",
             "__xor__": "xor"}


def _number(value):
    """Whether a value is a plain real number, not a bool or a word.

    Parameters
    ----------
    value : object
        An argument.

    Returns
    -------
    bool
        True for int or float.
    """
    return isinstance(value, (int, float, np.integer, np.floating)) \
        and not isinstance(value, bool)


def _count(value):
    """Whether a value is a plain integer count.

    Parameters
    ----------
    value : object
        An argument.

    Returns
    -------
    bool
        True for an int that is not a bool.
    """
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _open_range(lo, hi):
    """Two optional non-negative bounds as ``(lo, hi)`` floats.

    Parameters
    ----------
    lo, hi : float or None
        ``None`` is the open bound.

    Returns
    -------
    tuple or None
        ``(lo, hi)``, or None when a bound is negative or not a number.
    """
    if any(b is not None and not _number(b) for b in (lo, hi)):  # loop-ok: two
        return None
    lo = 0.0 if lo is None else float(lo)
    hi = float("inf") if hi is None else float(hi)
    if lo < 0.0 or hi < 0.0 or not np.isfinite(lo):
        return None
    return lo, hi


def ratio_window(bounds, negate):
    """A ratio filter's arguments as ``(lo, hi, empty, whole)``.

    Parameters
    ----------
    bounds : tuple
        One exact value, or ``(min, max)`` with None open, both inclusive.
    negate : bool
        The ``without_`` form, which takes the plain complement.

    Returns
    -------
    tuple or None
        ``(lo, hi, empty, whole)``: the window, and whether the answer is
        nothing or everything outright; None to fall back.
    """
    if len(bounds) == 1 and _number(bounds[0]) and bounds[0] >= 0:
        lo = float(bounds[0])
        return (lo, lo if negate else math.nextafter(lo, math.inf), False, False)
    if len(bounds) != 2:
        return None
    if all(_number(b) for b in bounds) and bounds[1] < bounds[0]:  # loop-ok: two
        return (0.0, 0.0, not negate, negate)
    got = _open_range(*bounds)
    return None if got is None else (got[0], got[1], False, False)


def hole_window(bounds, negate):
    """A hole-count filter's arguments as ``(lo, hi, empty, whole)``.

    Parameters
    ----------
    bounds : tuple
        Nothing, one exact count, or ``(min, max)`` -- HALF-OPEN, None
        open (the reference's two-argument window, measured on 0.30.9).
    negate : bool
        The ``without_holes`` form.

    Returns
    -------
    tuple or None
        ``(lo, hi, empty, whole)`` with ``hi`` inclusive -- the window
        the plain form KEEPS, which ``negate`` complements; None to fall
        back.

    Notes
    -----
    THE BARE FORMS SHARE ONE WINDOW, "at least one hole": ``with_holes()``
    keeps it and ``without_holes()`` keeps its complement, the polygons
    with no hole. Handing the negated form the window ``(0, 0)`` negated
    the question twice and kept the polygons WITH holes -- which emptied
    the deck's circle filter (``area_ratio(...).without_holes()``).
    """
    if not bounds:
        return (1, _INT64_MAX, False, False)
    if len(bounds) == 1 and _count(bounds[0]) and bounds[0] >= 0:
        return (int(bounds[0]), int(bounds[0]), False, False)
    if len(bounds) != 2 or not all(b is None or (_count(b) and b >= 0)
                                   for b in bounds):  # loop-ok: two
        return None
    lo = 0 if bounds[0] is None else int(bounds[0])
    hi = _INT64_MAX if bounds[1] is None else int(bounds[1]) - 1
    if hi < lo:
        return (0, 0, not negate, negate)
    return (lo, hi, False, False)


def corner_window(args):
    """A polygon ``with_angle``'s arguments as a half-open window.

    Parameters
    ----------
    args : tuple
        One angle -- the reference's ``[a, a + 1e-4)`` sliver -- or two.

    Returns
    -------
    tuple or None
        ``(lo, hi)`` degrees; None to fall back.
    """
    if not 1 <= len(args) <= 2 or not all(_number(a) for a in args):  # loop-ok: two
        return None
    lo = float(args[0])
    return (lo, lo + 1e-4) if len(args) == 1 else (lo, float(args[1]))


def edge_angle(args):
    """An edge ``with_angle``'s arguments as ``(lo, hi, absolute, exact)``.

    Parameters
    ----------
    args : tuple
        One angle (exact); two (the window ``[min, max)``); an angle and
        ``absolute`` / ``True``; or both bounds and the marker.

    Returns
    -------
    tuple or None
        The selector; None to fall back (a family word, a value outside
        ``[-90, 90]``, anything else).
    """
    marker = ("absolute", True)
    args = list(args)
    absolute = False
    if len(args) == 3 or (len(args) == 2 and (isinstance(args[1], bool)
                                              or args[1] == "absolute")):
        flag = args.pop()
        if not (isinstance(flag, bool) or flag in marker):
            return None
        absolute = bool(flag) if isinstance(flag, bool) else True
    if not 1 <= len(args) <= 2 or not all(_number(a) and -90 <= a <= 90
                                          for a in args):  # loop-ok: two
        return None
    lo = float(args[0])
    if len(args) == 1:
        # AN EXACT ANGLE ONLY WHERE ITS TANGENT IS 0, 1 OR INFINITE: an
        # angle with no rational tangent has no exact integer test, and the
        # command's interface refuses it.
        return (lo, lo, absolute, True) if lo % 45 == 0 else None
    return (lo, float(args[1]), absolute, False)


def count_window(counts):
    """An interaction count window as ``(lo, hi)``, both inclusive.

    Parameters
    ----------
    counts : tuple
        Nothing, one ``N`` (``count >= N``), or two (closed).

    Returns
    -------
    tuple or None
        The window; None to fall back (the command's interface refuses it).
    """
    if not counts:
        return (1, _INT64_MAX)
    if len(counts) > 2 or not all(_count(c) and c >= 1 for c in counts):  # loop-ok: two
        return None
    return (int(counts[0]), int(counts[-1]) if len(counts) == 2
            else _INT64_MAX)


#: The route sizer's corner-mode code per mode name (``bridge/sizer.hpp``).
SIZE_MODES = {"diamond_limit": 0, "octagon_limit": 1, "square_limit": 2,
              "acute_limit": 3, "no_limit": 4}


def size_args(layer, args):
    """``sized``'s spellings as ``(dx, dy, mode)`` in whole dbu.

    Parameters
    ----------
    layer : Layer
        The receiver, for its dbu.
    args : tuple
        ``(d,)``, ``(dx, dy)`` or ``(d, mode)``, microns.

    Returns
    -------
    tuple or None
        The offsets rounded as every rule value is (half away from zero)
        and the mode code; None for any other spelling, which the command's
        interface refuses. Two offsets of opposite signs come back with one
        sign, as release 1.2.0 read them
        (:func:`davinci._hostforms.one_signed_offsets`).
    """
    from fractions import Fraction

    def length_threshold(value, dbu):
        """Convert a rule scalar using exact decimal rounding.

        Parameters
        ----------
        value : number
            Micron offset.
        dbu : int
            Database units per micron.
        """
        scaled = Fraction(str(value)) * dbu
        num, den = abs(scaled.numerator), scaled.denominator
        return (-1 if scaled < 0 else 1) * ((2 * num + den) // (2 * den))

    def one_signed_offsets(dx, dy):
        """Fold opposing offsets using the specified larger-magnitude sign.

        Parameters
        ----------
        dx, dy : int
            Offsets in database units.
        """
        if (dx < 0 < dy) or (dy < 0 < dx):
            sign = 1 if dx + dy > 0 else -1
            return sign * abs(dx), sign * abs(dy)
        return dx, dy

    if not 1 <= len(args) <= 2 or not (_number(args[0]) or isinstance(args[0], str)):
        return None
    dbu = layer._dbu()
    first = length_threshold(args[0], dbu)
    if len(args) == 1:
        return first, first, SIZE_MODES["square_limit"]
    if isinstance(args[1], str):
        mode = SIZE_MODES.get(args[1])
        return None if mode is None else (first, first, mode)
    if not _number(args[1]):
        return None
    return (*one_signed_offsets(first, length_threshold(args[1], dbu)),
            SIZE_MODES["square_limit"])


def grid_args(layer, grid):
    """``ongrid``'s one or two grids in whole dbu.

    Parameters
    ----------
    layer : Layer
        The receiver, for its dbu.
    grid : tuple
        One grid for both axes, or ``(gx, gy)``, microns.

    Returns
    -------
    tuple or None
        ``(gx, gy)``; None to fall back.
    """
    from davinci._hostforms import length_threshold

    if not 1 <= len(grid) <= 2 or not all(_number(g) for g in grid):  # loop-ok: two
        return None
    dbu = layer._dbu()
    gx = length_threshold(grid[0], dbu)
    gy = length_threshold(grid[-1], dbu)
    return None if gx < 0 or gy < 0 else (gx, gy)


def fits_int32(region):
    """Whether every coordinate of a region fits 32 bits.

    Parameters
    ----------
    region : davinci._kernel.Region
        The geometry.

    Returns
    -------
    bool
        True when its bounding box lies within int32, or it is empty.

    Notes
    -----
    THE GEOMETRY CORE'S EDGES ARE 32-BIT. Its polygons hold int64, but
    every edge it makes -- ``to_edges``, the ``ongrid`` markers, the
    corner pairs, the edges a relation walks -- is stored as int32 and
    cast without a check, so an int64 run past that range got WRAPPED
    coordinates (``to_edges`` x = -2,094,971,296 for 2,199,996,000). Such a
    region is not handed to them: the command refuses it.
    """
    box = region.bbox()
    return box is None or (min(box) >= _INT32_MIN and max(box) <= _INT32_MAX)


def _kind(layer):
    """What a layer holds, its reference suffix dropped.

    Parameters
    ----------
    layer : object
        Anything.

    Returns
    -------
    str or None
        ``"polygon"``, ``"edge"``, ... ; None for a non-layer.
    """
    from davinci.layer import Layer

    if not isinstance(layer, Layer):
        return None
    return object.__getattribute__(layer, "_lay_type").removesuffix("_ref")


def _raw(layer):
    """Whether a layer cannot take the C++ route as it stands.

    Parameters
    ----------
    layer : Layer
        The layer.

    Returns
    -------
    bool
        True when it reads its rows unmerged (``raw()``), or carries a
        property or net column: the flat-engine handles hold geometry
        only, so a route through them would drop those columns.
    """
    return bool(object.__getattribute__(layer, "_raw")) or any(
        object.__getattribute__(layer, name) is not None
        for name in ("_props", "_net"))  # loop-ok: two


from davinci._cppcmds import CppCommandsMixin  # noqa: E402
