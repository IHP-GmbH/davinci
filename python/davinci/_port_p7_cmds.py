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
"""Interface helpers for the native hierarchy machinery."""

import math
from fractions import Fraction

from davinci import _kernel

COMMANDS = ()


class Mixin:
    """Hierarchy helpers are used by the existing command mixins."""

    __slots__ = ()


def measure_window(bounds, dbu, area=False):
    """Parse a rule's scalar bounds using exact decimal unit conversion.

    Parameters
    ----------
    bounds : tuple
        Exact value, or lower and upper bounds.
    dbu : int
        Database units per micron.
    area : bool
        Convert square units.

    Returns
    -------
    tuple
        Integer lower and upper bounds and upper inclusivity.
    """
    if len(bounds) == 1:
        if isinstance(bounds[0], float) and math.isinf(bounds[0]):
            raise ValueError("the exact form of a per-row filter takes a value, not "
                             "an open bound -- write the two-bound form for that")
        lo, hi, exact = bounds[0], bounds[0], True
    elif len(bounds) == 2:
        lo, hi, exact = bounds[0], bounds[1], False
        lo = None if isinstance(lo, float) and math.isinf(lo) else lo
        hi = None if isinstance(hi, float) and math.isinf(hi) else hi
    else:
        raise TypeError(f"a per-row filter takes one bound (the exact form) or two "
                        f"(min, max) -- got {len(bounds)}")
    scale = dbu * dbu if area else dbu
    return _threshold(lo, scale), _threshold(hi, scale), exact


def _threshold(value, scale):
    """Convert one finite bound, rounding half away from zero.

    Parameters
    ----------
    value : object
        Decimal rule value, or None.
    scale : int
        Database unit factor.

    Returns
    -------
    int or None
        Converted bound.
    """
    if value is None:
        return None
    exact = Fraction(str(value)) * scale
    num, den = abs(exact.numerator), exact.denominator
    return (-1 if exact < 0 else 1) * ((2 * num + den) // (2 * den))


def frame_columns(layer):
    """Marshal attributed rings to the compiled hierarchy kernels.

    Parameters
    ----------
    layer : Layer
        Polygon owner or reference.

    Returns
    -------
    tuple
        Host x, y, starts, sizes, and variants.
    """
    from davinci import flatness
    from davinci.placement import _host_column

    x, y, sizes, offsets = layer._host_row_vertices()
    variants = flatness.host_variant_per_row(layer)
    if variants is None:
        variants = flatness._variant_per_row(layer)
    return tuple(_host_column(c) for c in (x, y, offsets[:-1], sizes, variants))  # loop-ok: five columns


def variant_matrix(columns, n_cells):
    """Construct the compact transform interface from native variant decisions.

    Parameters
    ----------
    columns : dict
        Layout variant columns.
    n_cells : int
        Cell count.

    Returns
    -------
    tuple
        Native variant metadata and compact matrix columns.
    """
    from davinci._core import linear_entries

    pins = _kernel.p7_variants(columns, n_cells, _native=True)
    a, b, c, d = linear_entries(pins["angle"], pins["mag"], pins["mirror"])
    info = {key: value.export() for key, value in pins.items()}
    matrix = {"a": a, "b": b, "c": c, "d": d, "nvid": info["nvid"],
              "ortho": info["exact"], "q": info["q"], "m": info["m"]}
    return info, matrix
