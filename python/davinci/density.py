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
"""Density argument markers and the native scan interface."""

from fractions import Fraction

__all__ = ["DensityMixin", "TileSize", "TileStep", "TileOrigin",
           "TileCount", "TileBoundary", "DensityPadding", "tile_size",
           "tile_step", "tile_origin", "tile_count", "tile_boundary",
           "padding_zero", "padding_ignore"]


class _Pair:
    """A marker carrying one value or an ``(x, y)`` pair."""

    __slots__ = ("x", "y")

    def __init__(self, x, y=None):
        """Bind the pair, an isotropic value doubling for both axes.

        Parameters
        ----------
        x : float
            The value, or the horizontal one.
        y : float, optional
            The vertical one; ``x`` again when absent.
        """
        self.x = x
        self.y = x if y is None else y

    def get(self):
        """The pair.

        Returns
        -------
        tuple
            ``(x, y)``.
        """
        return self.x, self.y

    def __repr__(self):
        """The deck spelling.

        Returns
        -------
        str
            ``davinci.<name>(x, y)``.
        """
        return f"davinci.{_SPELLING[type(self)]}({self.x}, {self.y})"


class TileSize(_Pair):
    """``tile_size(w[, h])``: the measured window, in microns."""

    __slots__ = ()


class TileStep(_Pair):
    """``tile_step(sx[, sy])``: the grid pitch, in microns."""

    __slots__ = ()


class TileOrigin(_Pair):
    """``tile_origin(x, y)``: the first grid cell's lower left corner."""

    __slots__ = ()


class TileCount(_Pair):
    """``tile_count(nx, ny)``: how many cells, instead of deriving them."""

    __slots__ = ()


class TileBoundary:
    """``tile_boundary(layer)``: a layer added to the total box."""

    __slots__ = ("layer",)

    def __init__(self, layer):
        """Bind the layer.

        Parameters
        ----------
        layer : Layer
            Its box joins the input's to make the scanned area.
        """
        self.layer = layer

    def get(self):
        """The layer.

        Returns
        -------
        Layer
            The boundary.
        """
        return self.layer

    def __repr__(self):
        """The deck spelling.

        Returns
        -------
        str
            ``davinci.tile_boundary(...)``.
        """
        return "davinci.tile_boundary(...)"


class DensityPadding:
    """``padding_zero`` or ``padding_ignore``: what the outside counts as."""

    __slots__ = ("name",)

    def __init__(self, name):
        """Name the mode.

        Parameters
        ----------
        name : str
            ``zero`` or ``ignore``.
        """
        self.name = name

    def __repr__(self):
        """The deck spelling.

        Returns
        -------
        str
            ``davinci.padding_<name>``.
        """
        return f"davinci.padding_{self.name}"


#: Each pair marker's deck spelling, so `__repr__` reads it off a table
#: rather than taking a name apart character by character.
_SPELLING = {TileSize: "tile_size", TileStep: "tile_step",
             TileOrigin: "tile_origin", TileCount: "tile_count"}

padding_zero = DensityPadding("zero")
padding_ignore = DensityPadding("ignore")


def tile_size(w, h=None):
    """The measured window, in microns.

    Parameters
    ----------
    w : float
        The width, or both dimensions when ``h`` is absent.
    h : float, optional
        The height.

    Returns
    -------
    TileSize
        The marker.
    """
    return TileSize(w, h)


def tile_step(sx, sy=None):
    """The grid pitch, in microns.

    Parameters
    ----------
    sx : float
        The horizontal step, or both when ``sy`` is absent.
    sy : float, optional
        The vertical step.

    Returns
    -------
    TileStep
        The marker.
    """
    return TileStep(sx, sy)


def tile_origin(x, y=None):
    """The first grid cell's lower left corner, in microns.

    Parameters
    ----------
    x : float
        The corner's x, or both coordinates when ``y`` is absent.
    y : float, optional
        The corner's y.

    Returns
    -------
    TileOrigin
        The marker.
    """
    return TileOrigin(x, y)


def tile_count(nx, ny=None):
    """How many grid cells, instead of deriving them from the box.

    Parameters
    ----------
    nx : int
        Cells across, or both counts when ``ny`` is absent.
    ny : int, optional
        Cells up.

    Returns
    -------
    TileCount
        The marker.
    """
    return TileCount(nx, ny)


def tile_boundary(layer):
    """A layer whose box joins the input's to make the scanned area.

    Parameters
    ----------
    layer : Layer
        The boundary layer.

    Returns
    -------
    TileBoundary
        The marker.
    """
    return TileBoundary(layer)


# The keyword spellings the ported decks write, and the marker each is.
_KEYWORDS = {"tile_size": TileSize, "tile_step": TileStep,
             "tile_origin": TileOrigin, "tile_count": TileCount,
             "tile_boundary": TileBoundary, "padding": None}


class _Scan:
    """The options of one density scan, parsed."""

    __slots__ = ("size", "step", "origin", "count", "boundary", "padding",
                 "lo", "hi")

    def __init__(self):
        """Every option at the reference's default.

        Notes
        -----
        No window, the step equal to the size, the grid centred on the
        total box, the count derived from it, no boundary layer, and
        the outside counted as zero density.
        """
        self.size = self.step = self.origin = self.count = None
        self.boundary = None
        self.padding = "zero"
        self.lo, self.hi = None, None


def _marker(key, value):
    """The marker a keyword spelling names.

    Parameters
    ----------
    key : str
        One of :data:`_KEYWORDS`.
    value : object
        The keyword's value.

    Returns
    -------
    object
        A marker the positional path also accepts.
    """
    if key == "padding":
        return DensityPadding(str(value))
    kind = _KEYWORDS[key]
    if isinstance(value, kind):
        return value
    if kind is TileBoundary:
        return TileBoundary(value)
    if isinstance(value, (tuple, list)):
        return kind(*value)
    return kind(value)


#: Which field of a scan each marker class sets.
_FIELD = {TileSize: "size", TileStep: "step", TileOrigin: "origin",
          TileCount: "count", TileBoundary: "boundary"}


def _apply(scan, item):
    """Set the option one marker names.

    Parameters
    ----------
    scan : _Scan
        The options being built.
    item : object
        A marker.

    Returns
    -------
    bool
        Whether the marker was recognised.
    """
    if isinstance(item, DensityPadding):
        scan.padding = item.name
        return True
    field = _FIELD.get(type(item))
    if field is None:
        return False
    setattr(scan, field, item.get())
    return True


def _positional(scan, args):
    """The markers and the bounds a positional call spells.

    Parameters
    ----------
    scan : _Scan
        The options being built, updated in place.
    args : tuple
        The call's positional arguments.

    Returns
    -------
    list
        The bounds found among them.

    Raises
    ------
    TypeError
        For an argument that is neither a marker nor a bound.
    """
    bounds = []
    for item in args:                                 # loop-ok: args
        if _apply(scan, item):
            continue
        if isinstance(item, (tuple, list)) and len(item) == 2:
            bounds = list(item)
        elif item is None or isinstance(item, (int, float)):
            bounds.append(item)
        else:
            raise TypeError(f"with_density: unexpected argument {item!r}")
    return bounds


def _parse(args, kwargs):
    """The bounds and the options of one scan.

    Parameters
    ----------
    args : tuple
        The bounds and any markers, in either order.
    kwargs : dict
        The same markers by keyword, as the ported decks spell them.

    Returns
    -------
    _Scan
        Everything the scan needs.

    Raises
    ------
    TypeError
        For a third bound, an unknown keyword, or no ``tile_size``.
    """
    scan = _Scan()
    bounds = _positional(scan, args)
    for key, value in kwargs.items():                 # loop-ok: args
        if key not in _KEYWORDS:
            raise TypeError(f"with_density() got an unexpected keyword "
                            f"{key!r}")
        _apply(scan, _marker(key, value))
    if len(bounds) > 2:
        raise TypeError("with_density takes at most two bounds")
    if scan.padding not in ("zero", "ignore"):
        raise TypeError(f"with_density: padding is 'zero' or 'ignore', "
                        f"not {scan.padding!r}")
    if scan.size is None:
        raise TypeError("with_density needs tile_size")
    scan.lo = bounds[0] if bounds else None
    scan.hi = bounds[1] if len(bounds) > 1 else None
    return scan


def _dbu_pair(pair, dbu):
    """One micron ``(x, y)`` as two integer database-unit counts.

    Parameters
    ----------
    pair : tuple
        Two values in microns.
    dbu : int
        Database units per micron.

    Returns
    -------
    tuple of int
        The pair, each rounded half away from zero.
    """
    return _length(pair[0], dbu), _length(pair[1], dbu)


class DensityMixin:
    """Density commands through the native region interface."""

    __slots__ = ()

    def with_density(self, *args, **kwargs):
        """Select windows inside a density band.

        Returns
        -------
        Layer
            The selected windows with exact area measurements.
        """
        from davinci._port_p6_cmds import density_scan

        return density_scan(self, args, kwargs, False)

    def without_density(self, *args, **kwargs):
        """Select windows outside a density band.

        Returns
        -------
        Layer
            The selected windows with exact area measurements.
        """
        from davinci._port_p6_cmds import density_scan

        return density_scan(self, args, kwargs, True)


def _length(value, dbu):
    """Convert one interface scalar to database units, half away from zero.

    Returns
    -------
    int
        Signed database units.
    """
    exact = Fraction(str(value)) * dbu
    n, d = abs(exact.numerator), exact.denominator
    return (-1 if exact < 0 else 1) * ((2 * n + d) // (2 * d))
