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
"""THE TILED DENSITY SCAN: ``with_density`` and ``without_density``.

    activ.with_density(0.0, 0.35, tile_size=(200, 200),
                       tile_step=(100, 100), tile_boundary=chip)

FOUR THINGS DECIDE THE ANSWER AND NONE OF THEM IS GUESSABLE, so all four
are read off the reference at source -- ``_drc_layer.rb:4519-4634`` for
the options and ``dbTilingProcessor.cc:880-960`` for the grid:

THE GRID STEPS BY ``tile_step``; THE WINDOW IS ``tile_size``. The
reference hands the tiling processor the STEP as its tile and the
half-difference as a BORDER, and the script then measures over
``_tile.bbox.enlarged(xoverlap, yoverlap)`` -- so the grid cell is the
step and the measured window is the cell grown by ``(size - step) / 2``
on each side, which makes it exactly ``tile_size`` across. ``tile_step``
defaults to ``tile_size``, and then the windows tile the plane.

THE ORIGIN IS THE GRID'S LOWER LEFT, and when it is not given the grid
is CENTRED on the total box rather than started at its corner:
``l = round(centre.x - nx * step / 2)``. The total box is the input's
own box unioned with ``tile_boundary``'s, GROWN by the same border, and
the count is ``ceil(extent / step)`` unless ``tile_count`` names one.

A PARTIAL WINDOW IS DIVIDED BY THE WHOLE WINDOW. ``padding_zero`` -- the
default -- divides the covered area by the window's own area, so a
window hanging off the edge of the layout reads as LOW density rather
than being skipped. ``padding_ignore`` divides by the boundary area
inside the window instead, and skips a window with none.

THE RANGE IS INCLUSIVE AT BOTH ENDS. The reference's own test is
``d > vmin - 1e-10 && d < vmax + 1e-10``: the epsilon is there to make a
float division land on its bound, and davinci compares the exact
rational ``covered / window`` against the bound instead, so the answer
does not depend on how the division rounded.

AND THE ONE NOBODY WOULD GUESS: a 1x1 GRID EMITS NOTHING. The tiling
processor only creates tiles when ``ntiles_w > 1 || ntiles_h > 1``, and
the density script is guarded by ``_tile &&``, so a scan whose grid came
out one tile wide and one tall reports no window at all. The IHP deck's
own comment says so in as many words -- *"KLayout emits no window for
the explicit 1x1 base scan"* -- and its backup scans exist to cover it.

THE COVERED AREA IS A BOOLEAN, not a rasterisation. Windows of one
RESIDUE CLASS -- those whose grid indices agree modulo
``ceil(size / step)`` -- cannot overlap each other, so each class is one
``and`` against the input and every resulting polygon lies in exactly
one window of that class. With the default step that is a single
boolean; at the decks' own half-step it is four. Nothing is sampled and
nothing is approximated: the area is the engine's own exact integer
shoelace over the intersection.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from davinci._hostforms import length_threshold
from davinci.props import Props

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


def _like(column, value):
    """One python integer as a scalar of the column's own width.

    Parameters
    ----------
    column : numpy.ndarray
        The column to match.
    value : int
        The value.

    Returns
    -------
    numpy.ndarray
        A 0-d array at that width, so the step it feeds stays width-native
        rather than promoting to int64.
    """
    return np.array(value, dtype=column.dtype)


def _sub_guarded(a, b, where):
    """Subtract two coordinates AT THEIR OWN WIDTH, raising on overflow.

    Parameters
    ----------
    a, b : numpy.ndarray
        Coordinates at the run's width (``b`` may be a 0-d array).
    where : str
        What is being computed, to open the error message.

    Returns
    -------
    numpy.ndarray
        ``a - b``, at the same width.

    Raises
    ------
    OverflowError
        If any row's difference does not fit the coordinate width.

    Notes
    -----
    A coordinate difference at int32 can reach 2**32, so the subtraction
    happens at the operands' own width and the overflow is detected
    in-width by the signed-subtraction test: ``a - b`` overflows exactly
    when ``a`` and ``b`` differ in sign AND the result differs in sign
    from ``a``. Nothing is widened, and nothing is truncated.
    """
    d = a - b
    if bool((((a ^ b) & (a ^ d)) < 0).any()):
        raise OverflowError(
            f"{where}: coordinate difference does not fit {a.dtype} -- "
            f"the operands are further apart than the run's coordinate "
            f"width can express")
    return d


def _ragged_arange(counts):
    """Owner and offset-within, for every row of a ragged table.

    Parameters
    ----------
    counts : numpy.ndarray
        Rows owned by each item.

    Returns
    -------
    ids : numpy.ndarray
        int64 owning item per row.
    local : numpy.ndarray
        int64 offset inside that item.
    """
    counts = np.asarray(counts).astype(np.int64, copy=False)
    ends = np.cumsum(counts)
    total = int(ends[-1]) if counts.shape[0] else 0
    ids = np.repeat(np.arange(counts.shape[0], dtype=np.int64), counts)
    return ids, np.arange(total, dtype=np.int64) - (ends - counts)[ids]


def _cumsum0(counts):
    """The CSR offsets of a run of segment counts, a leading zero first.

    Parameters
    ----------
    counts : numpy.ndarray
        Per-segment counts, length ``n``.

    Returns
    -------
    numpy.ndarray
        int64, length ``n + 1``: ``out[i]`` is segment ``i``'s first row
        and ``out[-1]`` the total.
    """
    out = np.zeros(np.asarray(counts).shape[0] + 1, dtype=np.int64)
    np.cumsum(counts, out=out[1:])
    return out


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
    return length_threshold(pair[0], dbu), length_threshold(pair[1], dbu)


def _round_half_up(num, den):
    """``round(num / den)``, halves AWAY from zero, in integers.

    Parameters
    ----------
    num, den : int
        The quotient, ``den`` positive.

    Returns
    -------
    int
        The rounded value.

    Notes
    -----
    THE REFERENCE'S OWN CONVERSION, ``dbu * floor(0.5 + v / dbu + 1e-10)``
    (dbTilingProcessor.cc:910), done in integers so a grid line never
    lands a database unit off because a double could not hold the
    quotient.
    """
    if num >= 0:
        return (2 * num + den) // (2 * den)
    return -((-2 * num + den) // (2 * den))


class DensityMixin:
    """The tiled density scan, mixed into ``Layer``."""

    __slots__ = ()

    def with_density(self, *args, **kwargs):
        """The tiles whose density falls inside a range.

        Parameters
        ----------
        *args
            Two bounds -- ``min`` and ``max`` as fractions of 1.0, with
            ``None`` for an open one -- or a ``(min, max)`` pair, then
            any markers: ``davinci.tile_size(w[, h])`` (REQUIRED),
            ``tile_step``, ``tile_origin``, ``tile_count``,
            ``tile_boundary(layer)``, ``padding_zero`` /
            ``padding_ignore``.
        **kwargs
            The same options by keyword, as the ported decks spell them:
            ``tile_size=(w, h)``, ``tile_step=``, ``tile_origin=``,
            ``tile_count=``, ``tile_boundary=``, ``padding="zero"``.

        Returns
        -------
        Layer
            A registered polygon layer of the WINDOWS that passed, each
            one ``tile_size`` across. The windows overlap when the step
            is smaller than the size, and they are NOT merged -- the
            reference outputs one box per passing window and a deck
            counts them.

        Raises
        ------
        TypeError
            For a receiver that is not polygons, a missing
            ``tile_size``, an unknown option, or a third bound.
        ValueError
            For a non-positive tile size or step, or a step larger than
            the size.

        Notes
        -----
        THE RECEIVER IS ITS MERGED POLYGONS (``_merged_view``), as the
        reference merges its input before measuring the area, so an
        overlap is counted once and a density never exceeds 1; a deck
        that says ``merged_layer.with_density(...)`` pays for no second
        merge, and a ``raw()`` receiver counts each row as drawn.

        A 1x1 GRID EMITS NOTHING, which is the reference's behaviour and
        not an edge case this skipped: see the module docstring.
        """
        return self._density_scan(args, kwargs, inverse=False)

    def without_density(self, *args, **kwargs):
        """The tiles whose density falls OUTSIDE the range.

        Parameters
        ----------
        *args, **kwargs
            The bounds and the tile options, as for :meth:`with_density`.

        Returns
        -------
        Layer
            The complement of :meth:`with_density` over the same grid.

        Notes
        -----
        THE COMPLEMENT OVER THE SAME WINDOWS, not over the whole plane:
        a window the scan never made cannot be reported by either form.
        """
        return self._density_scan(args, kwargs, inverse=True)

    def _density_scan(self, args, kwargs, inverse, measure=None):
        """One scan, from the parsed options to the passing windows.

        Parameters
        ----------
        args, kwargs : tuple, dict
            The bounds and the options.
        inverse : bool
            Whether to keep the windows OUTSIDE the range.
        measure : object, optional
            What reads the receiver: its box, its area per window and the
            layer of windows (see :class:`_RowsMeasure`). None for this
            body's own, over the receiver's merged rows; the C++ route
            passes one over the merged region it holds.

        Returns
        -------
        Layer
            The passing windows, as polygons.
        """
        self._require_kind("polygon")
        if measure is None:
            self = self._merged_view()
            measure = _RowsMeasure(self)
        scan = _parse(args, kwargs)
        dbu = self._dbu()
        sw, sh = _dbu_pair(scan.size, dbu)
        if sw <= 0 or sh <= 0:
            raise ValueError(f"with_density needs a positive tile_size, "
                             f"got {scan.size}")
        if scan.step is None:
            px, py = sw, sh
        else:
            px, py = _dbu_pair(scan.step, dbu)
        if px <= 0 or py <= 0:
            raise ValueError(f"with_density needs a positive tile_step, "
                             f"got {scan.step}")
        if px > sw or py > sh:
            raise ValueError(
                f"with_density: a tile_step larger than the tile_size "
                f"leaves gaps the reference does not scan; got step "
                f"{scan.step} against size {scan.size}")
        grid = self._density_grid(scan, dbu, (sw, sh), (px, py),
                                  measure.box())
        if grid is None:
            out = measure.windows(None, (sw, sh))
            none = np.zeros(0, dtype=np.int64)
            out._props = _density_props(0, none, none, scan, inverse)
            return out
        origin, count = grid
        keep, num2, den2 = self._density_select(scan, origin, count,
                                                (sw, sh), (px, py), inverse,
                                                measure)
        out = measure.windows(keep, (sw, sh))
        # THE MEASUREMENTS TRAVEL WITH THE WINDOWS. What the scan
        # compared -- twice the material area inside the window, twice
        # the window's denominator, both exact -- is what the report
        # writes beside each marker, so it is kept as properties of the
        # rows rather than thrown away here and recomputed there.
        out._props = _density_props(out.size, num2, den2, scan, inverse)
        return out

    def _density_grid(self, scan, dbu, size, step, own_box):
        """The grid's origin and cell count, or None where there is none.

        Parameters
        ----------
        scan : _Scan
            The parsed options.
        dbu : int
            Database units per micron.
        size, step : tuple
            The window and the pitch, in dbu.
        own_box : tuple or None
            The receiver's own box ``(lo_x, lo_y, hi_x, hi_y)`` in dbu, or
            None when it is empty.

        Returns
        -------
        tuple or None
            ``((l, b), (nx, ny))`` in dbu, or None when the reference
            makes no tile at all.

        Notes
        -----
        THE TOTAL BOX IS GROWN BY THE BORDER before the count is taken,
        exactly as ``tot_box.enlarge(DVector(m_tile_bx, m_tile_by))``
        does it (dbTilingProcessor.cc:898), so a window may reach past
        the geometry and the grid still covers it.

        AN EXPLICIT COUNT WITH AN EXPLICIT ORIGIN NEEDS NO BOX at all --
        the reference returns early only when the box is empty AND one
        of the three was not given.
        """
        (sw, sh), (px, py) = size, step
        bx, by = (sw - px) // 2, (sh - py) // 2
        box = _total_box(own_box, scan.boundary)
        told = scan.count is not None and scan.origin is not None
        if box is None and not told:
            return None
        if box is None:
            lo_x = hi_x = lo_y = hi_y = 0
        else:
            lo_x, lo_y, hi_x, hi_y = box
            lo_x, lo_y, hi_x, hi_y = lo_x - bx, lo_y - by, hi_x + bx, hi_y + by
        if scan.count is not None:
            nx, ny = int(scan.count[0]), int(scan.count[1])
        else:
            nx = -(-(hi_x - lo_x) // px)
            ny = -(-(hi_y - lo_y) // py)
        nx, ny = max(nx, 1), max(ny, 1)
        # A 1x1 GRID IS NOT A TILE. `has_tiles` is false there, and the
        # density script never runs, so the reference reports nothing.
        if nx <= 1 and ny <= 1:
            return None
        if scan.origin is not None:
            left = length_threshold(scan.origin[0], dbu)
            bottom = length_threshold(scan.origin[1], dbu)
        else:
            left = _round_half_up(lo_x + hi_x - nx * px, 2)
            bottom = _round_half_up(lo_y + hi_y - ny * py, 2)
        return (left - bx, bottom - by), (nx, ny)

    def _density_select(self, scan, origin, count, size, step, inverse,
                        measure):
        """Which windows pass, as a bool mask over the grid.

        Parameters
        ----------
        scan : _Scan
            The parsed options.
        origin : tuple
            The FIRST WINDOW's lower left corner in dbu -- the grid
            origin already moved out by the border.
        count : tuple
            ``(nx, ny)``.
        size, step : tuple
            The window and the pitch, in dbu.
        inverse : bool
            Whether to keep the windows outside the range.
        measure : object
            What reads the receiver's area per window
            (:meth:`_RowsMeasure.covered`).

        Returns
        -------
        tuple
            ``((x0, y0), num2, den2)``: int64 columns of the passing
            windows' lower left corners, then twice the material area
            inside each and twice its denominator, in square dbu.
        """
        (sw, sh), (px, py) = size, step
        _nx, ny = count
        covered = np.asarray(measure.covered(origin, count, size, step)).astype(
            np.int64, copy=False)
        if scan.padding == "ignore":
            if scan.boundary is None:
                raise TypeError(
                    "with_density(padding_ignore) needs "
                    "tile_boundary: the mode divides by the boundary "
                    "area inside each window, and without one there "
                    "is nothing to divide by")
            denom = _tiled_area(scan.boundary, origin, count, size, step)
            live = denom > 0
        else:
            denom = np.full(covered.shape, 2 * sw * sh, dtype=np.int64)
            live = None
        inside = _in_range(covered, denom, scan.lo, scan.hi)
        keep = inside ^ bool(inverse)
        if live is not None:
            keep &= live
        idx = np.nonzero(keep.reshape(-1))[0].astype(np.int64)
        ix, iy = idx // ny, idx % ny
        return ((origin[0] + ix * px, origin[1] + iy * py),
                covered.reshape(-1)[idx], denom.reshape(-1)[idx])


def _ppm(bound, default):
    """A bound as exact parts per million.

    Parameters
    ----------
    bound : float or None
        The bound as the scan received it, a fraction of one.
    default : int
        What an open bound stands for: 0 below, 1_000_000 above.

    Returns
    -------
    int or float
        An integer for every bound a deck writes; the exact decimal
        only when it needs more than six places.
    """
    if bound is None:
        return default
    ppm = Fraction(str(bound)) * 1_000_000
    return int(ppm) if ppm.denominator == 1 else float(ppm)


def _density_props(size, num2, den2, scan, inverse):
    """The windows' measurements as row properties.

    Parameters
    ----------
    size : int
        The window count.
    num2, den2 : numpy.ndarray
        int64, twice the covered area and twice the denominator per
        kept window.
    scan : _Scan
        The parsed options, for the bounds.
    inverse : bool
        Whether the result is ``without_density``'s.

    Returns
    -------
    Props
        ``density_num2``, ``density_den2``, ``density_lo_ppm``,
        ``density_hi_ppm`` and ``density_mode`` (0 inside the band, 1
        outside it), all NUMBER columns. The integers are exact in the
        column below 2**53 square dbu -- a window sixty millimetres
        across at a nanometre grid -- which no tile density window
        approaches.
    """
    props = Props(size)
    props.put("density_num2", np.asarray(num2, dtype=np.int64))
    props.put("density_den2", np.asarray(den2, dtype=np.int64))
    props.put("density_lo_ppm", _ppm(scan.lo, 0))
    props.put("density_hi_ppm", _ppm(scan.hi, 1_000_000))
    props.put("density_mode", 1 if inverse else 0)
    return props


def _no_rings(layer):
    """An empty ring stream at the receiver's own width.

    Parameters
    ----------
    layer : Layer
        The receiver, for its coordinate width.

    Returns
    -------
    tuple
        ``(x, y, sizes)``, all empty.
    """
    dtype = np.asarray(layer.x[:0]).dtype
    return (np.zeros(0, dtype=dtype), np.zeros(0, dtype=dtype),
            np.zeros(0, dtype=np.int64))


def _window_rings(corners, size):
    """The passing windows as a four-vertex ring stream.

    Parameters
    ----------
    corners : tuple
        ``(x0, y0)`` int64 columns.
    size : tuple
        ``(sw, sh)`` in dbu.

    Returns
    -------
    tuple
        ``(x, y, sizes)``: int64 coordinates, four vertices per window
        (lower left, lower right, upper right, upper left).
    """
    x0, y0 = (np.asarray(c).astype(np.int64, copy=False) for c in corners)  # loop-ok: two
    sw, sh = size
    x1, y1 = x0 + sw, y0 + sh
    x = np.stack((x0, x1, x1, x0), axis=1).reshape(-1)
    y = np.stack((y0, y0, y1, y1), axis=1).reshape(-1)
    sizes = np.full(x0.shape[0], 4, dtype=np.int64)
    return x, y, sizes


class _RowsMeasure:
    """The scan's readings of a receiver, from its merged rows.

    Parameters
    ----------
    layer : Layer
        The receiver's merged view.

    Notes
    -----
    THE THREE THINGS A SCAN READS OF ITS RECEIVER: its box (the grid),
    its area inside every window (the densities) and a layer of windows
    beside it (the answer). The C++ route reads the same three from the
    merged region it holds instead of from rows (``_cppcmds``), and the
    rest of the scan is this module's either way.
    """

    __slots__ = ("layer",)

    def __init__(self, layer):
        """Hold the receiver.

        Parameters
        ----------
        layer : Layer
            The receiver's merged view.
        """
        self.layer = layer

    def box(self):
        """The receiver's box.

        Returns
        -------
        tuple or None
            ``(lo_x, lo_y, hi_x, hi_y)`` in dbu, or None when empty.
        """
        return self.layer.bbox.coords_dbu

    def covered(self, origin, count, size, step):
        """Twice the receiver's area inside every window.

        Parameters
        ----------
        origin, count, size, step : tuple
            The grid, as :func:`_tiled_area` takes it.

        Returns
        -------
        numpy.ndarray
            int64, shape ``(nx, ny)``.
        """
        return _tiled_area(self.layer, origin, count, size, step)

    def windows(self, corners, size):
        """The windows that passed, as a registered polygon layer.

        Parameters
        ----------
        corners : tuple or None
            ``(x0, y0)`` int64 columns; None for no window at all.
        size : tuple
            ``(sw, sh)`` in dbu.

        Returns
        -------
        Layer
            One box per window, at the receiver's coordinate width.
        """
        if corners is None:
            return self.layer._rings_to_layer(_no_rings(self.layer))
        return self.layer._rings_to_layer(
            _at_width(self.layer, _window_rings(corners, size)))


def _total_box(own, boundary):
    """The box the grid is derived from, in dbu, or None.

    Parameters
    ----------
    own : tuple or None
        The scanned layer's own box, in dbu, or None when it is empty.
    boundary : Layer or None
        The ``tile_boundary`` layer, whose box joins it.

    Returns
    -------
    tuple or None
        ``(lo_x, lo_y, hi_x, hi_y)``, or None when neither has a box.

    Notes
    -----
    THE BOUNDARY ADDS TO THE INPUT, it does not replace it -- *"the
    layer given in tile_boundary adds to the input layer for computing
    the bounding box. The computed area is at least the area of the
    input layer."* When none is given the reference passes the input's
    OWN box as the boundary, which is the same union.
    """
    other = None if boundary is None else boundary.bbox.coords_dbu
    if own is None:
        return other
    if other is None:
        return own
    return (min(own[0], other[0]), min(own[1], other[1]),
            max(own[2], other[2]), max(own[3], other[3]))


def _tiled_area(layer, origin, count, size, step):
    """Twice the layer's area inside every window of the grid.

    Parameters
    ----------
    layer : Layer
        The polygons to measure -- merged already, so no two overlap.
    origin : tuple
        The first window's lower left corner in dbu.
    count : tuple
        ``(nx, ny)``.
    size, step : tuple
        The window and the pitch, in dbu.

    Returns
    -------
    numpy.ndarray
        int64, shape ``(nx, ny)`` -- TWICE the covered area in square
        dbu, undivided so the ratio stays exact.

    Notes
    -----
    A RECTILINEAR RING NEEDS NO BOOLEAN. Its area inside an axis-parallel
    window is a closed form over its horizontal edges
    (:func:`_straight_area`) -- exact, integer, and independent of how
    large the ring is. Merged polygons do not overlap, so their areas ADD:
    the rings with a sloped edge, and only those, go through the boolean
    (:func:`_boolean_area`), and the two totals are summed.

    It used to be the boolean for everything, and what that cost was the
    boolean's grouping stage meeting a window as large as the design:
    every ring touches it, so the whole layer became one group. Measured
    2026-09-21 on a 54,000-polygon SRAM layer, a 200 um tile: 203 s and
    15 GB, against 0.09 s in the reference.
    """
    flat = layer.flatten()
    x, y = np.asarray(flat.x), np.asarray(flat.y)
    sizes = np.asarray(flat.sizes).astype(np.int64)
    if not sizes.shape[0]:
        return np.zeros(count, dtype=np.int64)
    straight = _straight_rings(x, y, sizes)
    total = _straight_area(x, y, sizes, straight, (origin, count, size, step))
    if not bool(straight.all()):
        from davinci.layer import Layer

        sloped = Layer.from_rings(layer, *_at_width(
            layer, _rows_of(x, y, sizes, ~straight)))
        total = total + _boolean_area(sloped, origin, count, size, step)
    return total


def _rows_of(x, y, sizes, keep):
    """A ring stream restricted to the flagged rings.

    Parameters
    ----------
    x, y : numpy.ndarray
        Vertex stream.
    sizes : numpy.ndarray
        int64 vertices per ring.
    keep : numpy.ndarray
        Bool per ring.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y, sizes)`` over the kept rings only.
    """
    if keep.shape[0] and bool(keep.all()):
        return x, y, sizes
    starts = _cumsum0(sizes)[:-1]
    counts = sizes[keep]
    if counts.shape[0] == 0:
        return x[:0], y[:0], sizes[:0]
    owner, local = _ragged_arange(counts)
    take = starts[keep][owner] + local
    return x[take], y[take], counts


def _next_vertex(sizes):
    """Each vertex's successor round its own ring.

    Parameters
    ----------
    sizes : numpy.ndarray
        int64 vertices per ring.

    Returns
    -------
    ring : numpy.ndarray
        int64 per vertex: the ring it belongs to.
    nxt : numpy.ndarray
        int64 per vertex: the index of the next vertex, the last of a
        ring pointing back at its first.
    """
    ring, local = _ragged_arange(sizes)
    here = np.arange(ring.shape[0], dtype=np.int64)
    last = local == sizes[ring] - 1
    return ring, np.where(last, here - local, here + 1)


def _straight_rings(x, y, sizes):
    """Which rings are rectilinear: every edge, the closing one too.

    Parameters
    ----------
    x, y : numpy.ndarray
        The flat vertex stream.
    sizes : numpy.ndarray
        int64 vertices per ring.

    Returns
    -------
    numpy.ndarray
        Bool per ring.
    """
    ring, nxt = _next_vertex(sizes)
    sloped = (x[nxt] != x) & (y[nxt] != y)
    out = np.ones(sizes.shape[0], dtype=bool)
    out[ring[sloped]] = False
    return out


def _straight_area(x, y, sizes, straight, grid):
    """Twice the area of the rectilinear rings inside every window, exactly.

    Parameters
    ----------
    x, y : numpy.ndarray
        The flat vertex stream.
    sizes : numpy.ndarray
        int64 vertices per ring.
    straight : numpy.ndarray
        Bool per ring: the rings this measures.
    grid : tuple
        ``(origin, count, size, step)`` in dbu.

    Returns
    -------
    numpy.ndarray
        int64, shape ``(nx, ny)``.

    Notes
    -----
    GREEN'S THEOREM OVER THE HORIZONTAL EDGES ALONE. A region's area is
    ``-(closed integral of y dx)``, and a rectilinear ring has ``dx`` only
    on its horizontal edges. Clipped to a window ``[x0, x1] x [y0, y1]``
    an edge from ``xa`` to ``xb`` at height ``y`` contributes

        -(clamp(xb) - clamp(xa)) * (clamp(y) - y0)

    -- its x-overlap with the window times its clamped height above the
    window's floor -- and the ``y0`` may be subtracted because the
    x-overlaps of a closed ring sum to zero. Every quantity is an integer
    and the sum is the area of ``ring AND window``, not an approximation
    of it.

    ONE EDGE, MANY WINDOWS, AND ALMOST ALL OF THEM THE SAME. Every window
    wholly BELOW the edge receives the full window height, so that term is
    scattered once, at the highest such row, and a reverse cumulative sum
    down the rows delivers it to the rest. Only the one or two rows the
    edge lies INSIDE need a term of their own.

    THE SIGN IS THE LAYER'S ORIENTATION, taken from the same sum over an
    unbounded window, so holes -- rings wound the other way, or the cut
    line of a keyhole, whose two halves cancel -- subtract themselves.
    """
    (ox, oy), (nx, ny), (sw, sh), (px, py) = grid
    ring, nxt = _next_vertex(sizes)
    flat = np.nonzero(straight[ring] & (y[nxt] == y) & (x[nxt] != x))[0]
    xa, xb = x[flat], x[nxt[flat]]
    # AT THE RUN'S OWN WIDTH, REFUSING RATHER THAN WRAPPING: every position
    # becomes an offset from the grid's origin through `_sub_guarded`, as
    # `_accumulate` does it, and nothing is widened until two of them are
    # MULTIPLIED -- which is where R2 says to widen, and R9 says not before.
    where = "with_density window offset"
    lo = _sub_guarded(np.minimum(xa, xb), _like(xa, ox), where)
    hi = _sub_guarded(np.maximum(xa, xb), _like(xa, ox), where)
    up = _sub_guarded(y[flat], _like(xa, oy), where)
    sign = np.where(xb > xa, -1, 1).astype(np.int64)
    orientation = np.sign((sign * (hi - lo).astype(np.int64)
                           * y[flat].astype(np.int64)).sum())
    edge, ix = _overlapped(lo, hi, px, sw, nx)
    left = ix * px
    span = (np.minimum(hi[edge].astype(np.int64), left + sw)
            - np.maximum(lo[edge].astype(np.int64), left)) * sign[edge]
    total = np.zeros((nx, ny), dtype=np.int64)
    full = np.minimum(_floor_div(up[edge] - sh, py).astype(np.int64), ny - 1)
    below = full >= 0
    np.add.at(total, (ix[below], full[below]), span[below] * sh)
    total = np.ascontiguousarray(np.cumsum(total[:, ::-1], axis=1)[:, ::-1])
    part, iy = _overlapped(up[edge], up[edge], py, sh, ny)
    rise = up[edge][part].astype(np.int64) - iy * py
    np.add.at(total, (ix[part], iy), span[part] * rise)
    return 2 * orientation * total


def _floor_div(value, step):
    """``floor(value / step)`` for a positive integer ``step``.

    Parameters
    ----------
    value : numpy.ndarray
        Integers.
    step : int
        Positive.

    Returns
    -------
    numpy.ndarray
        At ``value``'s width, rounded towards minus infinity.
    """
    return np.floor_divide(value, step)


def _overlapped(lo, hi, step, size, count):
    """Every (interval, window) pair whose OPEN overlap is not empty.

    Parameters
    ----------
    lo, hi : numpy.ndarray
        Per interval, ``lo <= hi``, as OFFSETS from the grid's origin at
        the run's own width. A point (``lo == hi``) is paired with the
        windows it lies strictly inside.
    step, size, count : int
        Window ``i`` covers ``[i * step, i * step + size]`` for
        ``0 <= i < count``.

    Returns
    -------
    owner : numpy.ndarray
        int64 per pair: the interval.
    index : numpy.ndarray
        int64 per pair: the window.
    """
    first = np.maximum((_floor_div(lo - size, step) + 1).astype(np.int64), 0)
    last = np.minimum((-_floor_div(-hi, step) - 1).astype(np.int64), count - 1)
    owner, local = _ragged_arange(np.maximum(last - first + 1, 0))
    return owner, first[owner] + local


def _boolean_area(layer, origin, count, size, step):
    """Twice the layer's area inside every window, by one boolean a class.

    Parameters
    ----------
    layer : Layer
        The polygons to measure.
    origin : tuple
        The first window's lower left corner in dbu.
    count : tuple
        ``(nx, ny)``.
    size, step : tuple
        The window and the pitch, in dbu.

    Returns
    -------
    numpy.ndarray
        int64, shape ``(nx, ny)`` -- TWICE the covered area in square
        dbu, undivided so the ratio stays exact.

    Notes
    -----
    ONE BOOLEAN PER RESIDUE CLASS. Windows overlap whenever the step is
    smaller than the size, and a boolean against overlapping windows
    cannot say which window a result polygon belongs to. Windows whose
    grid indices agree modulo ``size // step + 1`` are SEPARATED by at
    least one step, so each class is one ``and`` and every result
    polygon lands in exactly one window of it -- found by an integer
    division, not by a search.

    SEPARATED, NOT MERELY DISJOINT, and the difference is a measured
    defect. The obvious stride is ``ceil(size / step)``, which makes the
    windows of a class TOUCH; a boolean over touching boxes sees one
    region, so a shape crossing the shared line comes back as ONE
    polygon spanning two windows and its whole area is charged to the
    left one. `with_density(0.4 .. 1.0, tile_size(4), tile_step(2))`
    reported 40 windows against KLayout's 27 until the stride was one
    cell wider. The cost is 4 passes at the default step and 9 at the
    decks' own half-step, each against its own quarter or ninth of the
    grid, and it buys an answer that is the engine's exact boolean
    rather than an attribution rule that is nearly right.
    """
    from davinci.layer import Layer

    (sw, sh), (px, py) = size, step
    nx, ny = count
    total = np.zeros((nx, ny), dtype=np.int64)
    kx, ky = sw // px + 1, sh // py + 1
    for cx in range(min(kx, nx)):                     # loop-ok: args
        for cy in range(min(ky, ny)):                 # loop-ok: args
            ix = np.arange(cx, nx, kx, dtype=np.int64)
            iy = np.arange(cy, ny, ky, dtype=np.int64)
            gx, gy = np.meshgrid(ix, iy, indexing="ij")
            gx, gy = gx.reshape(-1), gy.reshape(-1)
            corners = (origin[0] + gx * px, origin[1] + gy * py)
            rings = _window_rings(corners, size)
            windows = Layer.from_rings(layer, *_at_width(layer, rings))
            hits = layer & windows
            first = (origin[0] + cx * px, origin[1] + cy * py)
            _accumulate(total, hits, first, (px, py), (kx, ky), (cx, cy))
    return total


def _at_width(layer, rings):
    """A ring stream cast to the receiver's coordinate width.

    Parameters
    ----------
    layer : Layer
        The receiver, whose width the rings must retain.
    rings : tuple
        ``(x, y, sizes)`` at any integer width.

    Returns
    -------
    tuple
        The same stream, coordinates at the run's width.
    """
    want = np.asarray(layer.x[:0]).dtype
    return rings[0].astype(want), rings[1].astype(want), rings[2]


def _accumulate(total, hits, first, step, classes, residue):
    """Add one class's intersection areas to the per-window total.

    Parameters
    ----------
    total : numpy.ndarray
        The C-contiguous int64 ``(nx, ny)`` accumulator, updated in place.
    hits : Layer
        The intersection of the layer with this class's windows.
    first : tuple
        THIS CLASS's first window's lower left corner -- the grid
        origin moved out by the class's own residue, not the grid
        origin itself.
    step : tuple
        ``(px, py)``.
    classes : tuple
        ``(kx, ky)`` -- the class stride in grid cells.
    residue : tuple
        ``(cx, cy)`` -- which class this is.

    Returns
    -------
    None
        ``total`` is updated in place.

    Notes
    -----
    THE ATTRIBUTION IS AN INTEGER DIVISION FROM THIS CLASS'S OWN FIRST
    WINDOW. Within one class the windows are separated and sit at a
    pitch of ``kx * px``, so a result polygon's lower left corner names
    its window outright -- no search, no point-in-box test, and no
    chance of charging a polygon to two windows. Dividing from the GRID
    origin instead of this class's first window is off by the residue,
    which lands the last class's last window one cell past the end.
    """
    if hits.size == 0:
        return
    x, y = np.asarray(hits.x), np.asarray(hits.y)
    sizes = np.asarray(hits.sizes).astype(np.int64)
    pid, _local = _ragged_arange(sizes)
    lo_x, lo_y = _ring_lows(x, y, pid, sizes.shape[0])
    # THE SHOELACE WIDENS FOR ITSELF, bbox-rebased: R2's
    # widen-before-multiply lives inside it, and casting here would be
    # the defensive widening R9 calls a defect rather than a margin.
    a2 = np.abs(_shoelace2(x, y, sizes, pid, (lo_x, lo_y)))
    px, py = step
    kx, ky = classes
    # AT THE RUN'S OWN WIDTH, and REFUSING rather than truncating. The
    # offset from this class's first window is a coordinate DIFFERENCE,
    # which at int32 can reach 2**32, so `_sub_guarded` is the
    # width-native form R9 asks for and a widening cast is not.
    ix = _floor_div(_sub_guarded(lo_x, _like(lo_x, first[0]),
                                 "with_density window offset"),
                    kx * px) * kx + residue[0]
    iy = _floor_div(_sub_guarded(lo_y, _like(lo_y, first[1]),
                                 "with_density window offset"),
                    ky * py) * ky + residue[1]
    flat = ix.astype(np.int64) * total.shape[1] + iy.astype(np.int64)
    np.add.at(total.reshape(-1), flat, a2)


def _ring_lows(x, y, pid, n):
    """Each ring's lowest x and lowest y, at the coordinates' own width.

    Parameters
    ----------
    x, y : numpy.ndarray
        The vertex stream.
    pid : numpy.ndarray
        int64 owning ring per vertex.
    n : int
        The ring count, so a ring with no vertex still gets a row.

    Returns
    -------
    tuple of numpy.ndarray
        ``(min x, min y)`` per ring; a ring with no vertex keeps the
        width's largest value.
    """
    big = np.iinfo(x.dtype).max
    lo_x = np.full(n, big, dtype=x.dtype)
    lo_y = np.full(n, big, dtype=y.dtype)
    np.minimum.at(lo_x, pid, x)
    np.minimum.at(lo_y, pid, y)
    return lo_x, lo_y


def _shoelace2(x, y, sizes, pid, lows):
    """Twice the SIGNED area of each ring, bbox-rebased.

    Parameters
    ----------
    x, y : numpy.ndarray
        The vertex stream.
    sizes : numpy.ndarray
        int64 vertices per ring.
    pid : numpy.ndarray
        int64 owning ring per vertex.
    lows : tuple of numpy.ndarray
        Each ring's lowest x and y (:func:`_ring_lows`).

    Returns
    -------
    numpy.ndarray
        int64 doubled signed area per ring; zero for a ring with no vertex.

    Notes
    -----
    BBOX-REBASED, so the products stay far inside int64 whatever the
    absolute frame: every vertex is taken relative to its ring's lowest
    corner, at int64, before any product.
    """
    lx = x.astype(np.int64) - lows[0].astype(np.int64)[pid]
    ly = y.astype(np.int64) - lows[1].astype(np.int64)[pid]
    _ring, nxt = _next_vertex(sizes)
    a2 = np.zeros(sizes.shape[0], dtype=np.int64)
    np.add.at(a2, pid, lx * ly[nxt] - lx[nxt] * ly)
    return a2


def _in_range(covered, denom, lo, hi):
    """Whether ``covered / denom`` lies in ``[lo, hi]``, exactly.

    Parameters
    ----------
    covered, denom : numpy.ndarray
        int64, both doubled, so the factor cancels.
    lo, hi : float or None
        The bounds as fractions of 1.0; None is 0.0 and 1.0.

    Returns
    -------
    numpy.ndarray
        bool, the same shape.

    Raises
    ------
    OverflowError
        When the exact comparison would leave int64.

    Notes
    -----
    NO DIVISION AND NO EPSILON. The reference tests
    ``d > vmin - 1e-10 && d < vmax + 1e-10`` over a double quotient, and
    the epsilon is there to make the division land on its bound. The
    comparison here is of PRODUCTS against the bound read as an exact
    fraction of its own printed digits, so ``covered / window`` being
    exactly the bound is a fact rather than a rounding.
    """
    keep = np.ones(covered.shape, dtype=bool)
    biggest = int(covered.max()) if covered.size else 0
    biggest = max(biggest, int(denom.max()) if denom.size else 0)
    for bound, upper in ((lo, False), (hi, True)):    # loop-ok: fixed
        if bound is None:
            continue
        frac = Fraction(str(bound))
        num, den = frac.numerator, frac.denominator
        if biggest * max(abs(num), den) > (1 << 62):
            raise OverflowError(
                f"with_density: comparing a {biggest} dbu^2 area against "
                f"{bound} exactly would leave int64")
        left, right = covered * den, denom * num
        keep &= (left <= right) if upper else (left >= right)
    return keep
