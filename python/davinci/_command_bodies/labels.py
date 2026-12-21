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

Selection returns ascending row indices. Box construction registers the rings
after placement, window checks and winding.
"""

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
    Match the public text list so edits to that list affect later selections.
    """
    return _label_rows(layer, want, glob, False)


def _label_rows(layer, want, glob, discard):
    """Check the labels and collect positions when the caller consumes them.

    Returns
    -------
    numpy.ndarray or None
        Matching positions, or None after the checks for a refused command.
    """
    from davinci._kernel import _matching_text_rows

    return _matching_text_rows(layer.text_array, want, glob, discard)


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
    from davinci._kernel import _build_label_boxes

    return _build_label_boxes(layer, rows, grow)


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
    from davinci._kernel import _label_check_columns

    _label_check_columns(cols)


def _label_window_error(name):
    """Report the first out-of-window coordinate column.

    Parameters
    ----------
    name : str
        Point or box side that failed its width check.
    """
    raise OverflowError(
        f"texts(as_boxes): {name} leaves the +-2**29 window this "
        f"relation's integer products are proven inside -- a "
        f"coordinate that far out would wrap int64 without raising")
