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
"""THE LABEL HELPERS of ``texts`` / ``texts_not``: which rows match, and their boxes.

Both answer in numpy -- the rows as a numpy index, the boxes placed by the
placement tree's walk and wound by the C++ tidy.
"""

import numpy as np

__all__ = ["label_boxes", "label_rows"]


def label_rows(layer, want, glob):
    """The rows whose label matches, ascending.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A text layer.
    want : str or None
        The pattern, or None for every label.
    glob : bool
        Whether to match it as a glob.

    Returns
    -------
    numpy.ndarray
        int64 row positions into this layer.

    Raises
    ------
    ValueError
        For a glob carrying ``{`` or ``}``.

    Notes
    -----
    THE STRINGS ARE A PYTHON LIST AND NOTHING CAN MAKE THEM A
    COLUMN. They live in a C++ ``std::vector<std::string>``;
    ``TextArray``'s own docstring says they "cannot be viewed at
    all" and that ``text`` builds the list once, on first access, by
    design. So the match is ONE python pass over that list -- there
    is no array to vectorize, which is why the marker is
    ``strings`` and not a number-shaped one. It is proportional to
    the labels of one text layer, the smallest carrier the engine
    has, and every deck site asks it once per run.

    AN EXACT MATCH AND A GLOB ARE ONE PASS, not two: the predicate
    is chosen before the pass rather than inside it.
    """
    import fnmatch

    strings = layer.text_array.text
    if glob and want is not None and ("{" in want or "}" in want):
        raise ValueError(
            f"texts: {want!r} uses the reference's brace "
            f"alternation, which davinci does not implement -- "
            f"spell the alternatives as separate calls")
    if want is None:
        keep = range(len(strings))
    else:
        hit = ((lambda s: fnmatch.fnmatchcase(s, want)) if glob
               else (lambda s: s == want))
        keep = [i for i, s in enumerate(strings)      # loop-ok: strings
                if hit(s)]
    return np.asarray(keep, dtype=np.int64)


def label_boxes(layer, rows, grow):
    """The matched labels as 2x2 dbu boxes, one per placement image.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A text layer.
    rows : numpy.ndarray
        The matching row positions.
    grow : int
        The enlargement in dbu, on all four sides.

    Returns
    -------
    Layer
        A registered ``"polygon"`` layer owning its coordinates, at
        the run's own width and in the store's winding.

    Raises
    ------
    OverflowError
        When a placed label, or its box, leaves the +-2**29 window.
    NotImplementedError
        For labels of a hierarchical layout the placement tree does not
        walk (:func:`davinci.flatness.flatten_labels`).

    Notes
    -----
    PLACED FIRST, GROWN AFTER (:func:`davinci.flatness.flatten_labels`):
    a label row sits in its cell's frame, and the box is a fixed
    size in the TOP frame -- a magnified placement moves the label's
    point, it does not make its box bigger.

    THE POINT IS CHECKED BEFORE IT IS GROWN, and the box is written at
    the label columns' width (R9). The window is +-2**29, and a point
    inside it survives the growth at every width the reader can be in;
    checking only AFTER the growth would be the unsafe order -- an add
    that wrapped would be read as a small number and pass -- so the raw
    point is checked first and the grown box after.
    """
    from davinci import _kernel
    from davinci.flatness import flatten_labels
    px, py, _src = (np.asarray(c).astype(np.int64)  # loop-ok: three interface columns
                    for c in flatten_labels(layer, rows))
    _require_window(x=px, y=py)
    x, y, sizes = _kernel.facade_point_boxes(px, py, -grow, -grow, grow, grow)
    _require_window(x0=x[::4], x1=x[1::4], y0=y[::4], y1=y[2::4])
    width = np.asarray(layer.text_array.x).dtype
    x, y, sizes = _kernel.tidy_rings(x.astype(width), y.astype(width), sizes)
    return type(layer).from_rings(layer, x, y, sizes)


def _require_window(**cols):
    """Refuse label coordinates outside the +-2**29 window.

    Parameters
    ----------
    **cols : numpy.ndarray
        int64 coordinate columns to check, by name.

    Raises
    ------
    OverflowError
        Naming ``texts(as_boxes)`` and the first column past the window.

    Notes
    -----
    The extremes are read as PYTHON integers, because ``abs`` on the most
    negative value of a signed width is that value again.
    """
    from davinci._hostforms import COORD_BOUND

    for name, col in cols.items():          # loop-ok: args
        if col.shape[0] and (int(col.max()) > COORD_BOUND
                             or int(col.min()) < -COORD_BOUND):
            raise OverflowError(
                f"texts(as_boxes): {name} leaves the +-2**29 window this "
                f"relation's integer products are proven inside -- a "
                f"coordinate that far out would wrap int64 without raising")
