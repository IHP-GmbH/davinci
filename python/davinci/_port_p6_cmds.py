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
"""Native density and fill routes."""

from typing import NamedTuple

from davinci import _kernel
from davinci.density import _length as length_threshold

COMMANDS = ("with_density", "without_density", "fill", "fill_with_left")
KEYWORD_COMMANDS = COMMANDS


def density_scan(layer, args, kwargs, inverse):
    """Parse a scan and pass native handles to the compiled implementation.

    Returns
    -------
    Layer
        Unmerged windows carrying density properties.
    """
    from davinci.cpproute import CppLayer, count_route, _width
    from davinci.density import _parse, _dbu_pair
    from davinci.props import Props

    layer = CppLayer.adopt(layer)
    layer._require_kind("polygon")
    scan = _parse(args, kwargs)
    dbu = layer._dbu()
    size = _dbu_pair(scan.size, dbu)
    step = size if scan.step is None else _dbu_pair(scan.step, dbu)
    if step[0] > size[0] or step[1] > size[1]:
        raise ValueError("tile_step larger than the tile_size leaves gaps")
    if scan.padding == "ignore" and scan.boundary is None:
        raise TypeError("with_density(padding_ignore) needs tile_boundary")
    origin = None if scan.origin is None else _dbu_pair(scan.origin, dbu)
    count = None if scan.count is None else (int(scan.count[0]), int(scan.count[1]))
    boundary = None if scan.boundary is None else CppLayer.adopt(scan.boundary)._cpp_region()
    source, other, overlap = _density_input(layer)
    handle, num, den = _kernel.port_p6_density(
        source, boundary, size, step, origin, count,
        scan.lo, scan.hi, scan.padding == "ignore", inverse, _width(layer._layout)(0).itemsize * 8,
        other, overlap)
    out = CppLayer.born("polygon", layer, handle, merged=False)
    out._props = Props(len(num))
    out._props.put("density_num2", num)
    out._props.put("density_den2", den)
    out._props.put("density_lo_ppm", _ppm(scan.lo, 0))
    out._props.put("density_hi_ppm", _ppm(scan.hi, 1_000_000))
    out._props.put("density_mode", int(inverse))
    count_route("without_density" if inverse else "with_density")
    return out


def _ppm(value, default):
    """Convert a scalar bound to the property unit.

    Returns
    -------
    int or float
        Parts per million.
    """
    from fractions import Fraction

    if value is None:
        return default
    ppm = Fraction(str(value)) * 1_000_000
    return int(ppm) if ppm.denominator == 1 else float(ppm)


class Mixin:
    """Native command methods for routed layers."""

    __slots__ = ()

    def with_density(self, *args, **kwargs):
        """Select native density windows.

        Returns
        -------
        Layer
            Selected windows.
        """
        return density_scan(self, args, kwargs, False)

    def without_density(self, *args, **kwargs):
        """Select the complement of a native density scan.

        Returns
        -------
        Layer
            Selected windows.
        """
        return density_scan(self, args, kwargs, True)

    def fill(self, box, hstep=None, vstep=None, origin=None,
             exclude=None, margin=None, multi=False):
        """Place native lattice footprints inside this region.

        Returns
        -------
        Layer
            One box for every accepted placement.
        """
        return fill_scan(self, box, hstep, vstep, origin, exclude, margin, multi, False)

    def fill_with_left(self, box, hstep=None, vstep=None, origin=None,
                       exclude=None, margin=None, multi=False):
        """Place native footprints and return the unfilled region.

        Returns
        -------
        tuple
            Placement and remainder layers.
        """
        return fill_scan(self, box, hstep, vstep, origin, exclude, margin, multi, True)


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


def fill_scan(layer, box, hstep, vstep, origin, exclude, margin, multi, left):
    """Pass fill parameters and geometry handles to the native lattice.

    Returns
    -------
    Layer or tuple
        Placements, optionally with the remaining region.
    """
    from davinci.cpproute import CppLayer, count_route, _width

    layer = CppLayer.adopt(layer)
    if layer.lay_type not in ("polygon", "polygon_ref"):
        raise TypeError(f"fill works on polygon layers; this one "
                        f"holds {layer.lay_type!r} rows")
    if multi and origin is not None:
        raise TypeError("fill: multi repeats the AUTO origin; give "
                        "multi=True or a fixed origin, not both")
    units = fill_units(box, hstep, vstep, origin, margin, layer._dbu())
    exc = None
    if exclude is not None:
        exclude = CppLayer.adopt(layer._same_kind(exclude, "fill exclude"))
        exc = exclude._cpp_region()
    rows = _remainder_rows(layer) if left or exclude is not None else None
    placed, remaining = _kernel.port_p6_fill(
        layer._cpp_region(), exc, units.box, units.grown, units.rs, units.cs,
        units.origin, multi, left, _width(layer._layout)(0).itemsize * 8,
        rows, _fill_initial_box(layer, origin, exclude))
    placed = CppLayer.born("polygon", layer, placed, merged=False)
    count_route("fill_with_left" if left else "fill")
    if not left:
        return placed
    return placed, CppLayer.born("polygon", layer, remaining, merged=False if rows is not None else None)


def _density_input(layer):
    """Read the native merged view, or the stored rows under raw semantics.

    Returns
    -------
    tuple
        Source, optional additive region and optional overlap to subtract.
    """
    from davinci._cppops import _raw
    from davinci._cppcmds import _flat_rows
    from davinci.cpproute import _key
    from davinci._cppparted import PartedUnion

    if isinstance(layer, PartedUnion) and layer._pparts is not None:
        parts = layer._pparts
        overlap = parts.terms[0][0] if parts.terms else None
        return parts.whole, parts.other, overlap
    if not _raw(layer):
        return layer._cpp_region(), None, None
    handle = layer._cpp_rows_handle()
    if handle is not None:
        return handle, None, None
    x, y, sizes, _clockwise, _apart = _flat_rows(layer._source)
    return _kernel.Region.from_rings(_key(layer), x, y, sizes, merge=False), None, None


def _remainder_rows(layer):
    """Pass deep subjects in their original placed rows for final clipping.

    Returns
    -------
    Region or None
        Unmerged placed rows, or None for the ordinary flat boolean.
    """
    from davinci._cppcmds import _flat_rows
    from davinci.cpproute import _key
    from davinci import flatness

    source = layer._source
    if source is None or flatness._is_flat_already(source) or flatness._all_in_top(source):
        return None
    x, y, sizes, _clockwise, _apart = _flat_rows(source)
    return _kernel.Region.from_rings(_key(layer), x, y, sizes, merge=False)


def _fill_initial_box(layer, origin, exclude):
    """Preserve the fixed lattice's first search box on stored deep rows.

    Returns
    -------
    tuple or None
        The original local extent, before the first subtraction flattens it.
    """
    from davinci import flatness
    from davinci.cpproute import _key

    source = layer._source
    if origin is None or exclude is not None or source is None:
        return None
    if flatness._is_flat_already(source) or flatness._all_in_top(source):
        return None
    x, y, sizes, _offsets = source._host_row_vertices()
    return _kernel.Region.from_rings(_key(layer), x, y, sizes, merge=False).bbox()
