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
"""Thin report interfaces for native density arithmetic and formatting."""

from davinci import _kernel

__all__ = ["LOCAL_HEAD", "GLOBAL_HEAD", "local_density_notes",
           "global_density_notes", "polygon_boxes", "fixed3"]
LOCAL_HEAD = "Local Density Window Violation"
GLOBAL_HEAD = "Global Density Violation"
PPM = 1_000_000


def fixed3(value):
    """Format an exact scalar, rounded half to even.

    Returns
    -------
    str
        Three decimal places.
    """
    from fractions import Fraction

    value = Fraction(value)
    return _kernel.port_p6_fixed3(value.numerator, value.denominator)


def polygon_boxes(arrays):
    """Get each report polygon's native bounding box.

    Returns
    -------
    tuple
        Four coordinate columns.
    """
    return _kernel.port_p6_boxes(arrays)


def local_density_notes(props, boxes, dbu):
    """Format all local density notes in C++.

    Returns
    -------
    numpy.ndarray
        Eight text columns per window.
    """
    columns = (props.column("density_num2"), props.column("density_den2"),
               props.column("density_lo_ppm"), props.column("density_hi_ppm"),
               props.column("density_mode"))
    return _kernel.port_p6_local_notes(columns, boxes, int(dbu))


def global_density_notes(bbox, chip_area, layer_area, ratio, limit, mode):
    """Format a global marker from the deck's scalar values.

    Returns
    -------
    list
        Eight text lines.
    """
    if mode not in ("min", "max"):
        raise ValueError(f"a density limit is 'min' or 'max', not {mode!r}")
    return _kernel.port_p6_global_notes(
        bbox, chip_area, layer_area, ratio, limit, mode == "min")
