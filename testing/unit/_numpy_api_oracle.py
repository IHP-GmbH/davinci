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
"""Preserved array preparation models for native differential tests."""

import numpy as np

from davinci import _kernel


def _bent_placement(plan, dx, dy):
    """Why the placements keep a deep sizing off the route, or None.

    Parameters
    ----------
    plan : dict
        The receiver's flatten plan (its cell transforms).
    dx, dy : int
        The offsets in dbu.

    Returns
    -------
    str or None
        The :data:`SIZE_REFUSALS` key, or None when every frame's answer
        reads the same through every placement of it.

    Notes
    -----
    A SIZING DISTANCE IS A DISTANCE IN THE TOP'S FRAME. A frame sized in
    its own coordinates is right through a placement that keeps lengths
    and axes: any translation, quarter turn or mirror for an isotropic
    offset, and for an anisotropic one only those that keep x along x (a
    quarter turn trades dx for dy). A magnified placement rescales the
    distance and one off the quarter turn rounds a lifted ring twice, so
    those refuse. The test is over every placement of the layout, as
    release 1.2.0's Python body's was.
    """
    if not bool((plan["ct_mag"] == 1.0).all()):
        return "deep_magnified"
    angle = plan["ct_angle"]
    if not bool(((angle % 90.0) == 0).all()):
        return "deep_off_quarter_turn"
    if dx != dy and not bool(((angle % 180.0) == 0).all()):
        return "deep_axes_swapped"
    return None


def drawn_edges(layer, flat=None):
    """The edges of a polygon layer's flat rows as drawn, as columns.

    Parameters
    ----------
    layer : Layer
        A polygon layer or polygon reference.
    flat : Layer, optional
        Its flat rows, when the caller has them already; else
        ``layer.as_flat()``.

    Returns
    -------
    tuple of numpy.ndarray
        ``(owner, x1, y1, x2, y2)``: one edge per stored vertex of the flat
        rows (``flat``), edge ``j`` ENDING at vertex ``j`` and
        starting at the ring's previous vertex (its last, for its first);
        cut lines and zero-length edges kept. ``owner`` is the ultimate
        owning row (int64); the coordinates keep the run's width.

    Notes
    -----
    Index arithmetic only, no geometry. Memory: the flat rows (once, if
    the layer is not flat already), then four coordinate columns and one
    id column per vertex.
    """
    import numpy as np

    flat = layer.as_flat() if flat is None else flat
    x, y, sizes, _offsets = flat._host_row_vertices()
    x, y = np.asarray(x), np.asarray(y)
    sizes = np.asarray(sizes, dtype=np.int64)
    ends = np.cumsum(sizes)
    live = sizes > 0
    prev = np.arange(x.shape[0], dtype=np.int64) - 1
    prev[(ends - sizes)[live]] = ends[live] - 1
    owner = np.repeat(np.arange(sizes.shape[0], dtype=np.int64), sizes)
    if flat.is_ref:
        owner = np.asarray(flat.index_ref, dtype=np.int64)[owner]
    return owner, x[prev], y[prev], x.copy(), y.copy()


def _select_rows(layer, rows):
    """Check a selection's rows and compose them onto the owner's.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The receiver.
    rows : numpy.ndarray or sequence of int
        Row positions within this layer, sorted ascending and unique.

    Returns
    -------
    tuple
        ``(base_id, within, idx)``: the owner's registry id, the rows
        within this layer, and the same rows numbered in the owner.

    Notes
    -----
    The rows are checked in NumPy (:func:`davinci._hostforms.host_check_rings`:
    one-dimensional integers, strictly ascending, in range) and composed
    onto the owner's, so a reference is always one hop from its owner.
    """
    import numpy as np

    from davinci._hostforms import host_check_rings

    if layer._index_ref is None:
        base_id = layer._require_registered()
        within = host_check_rings(rows, layer.size, "select")
        return base_id, within, within
    within = host_check_rings(rows, int(layer._index_ref.shape[0]), "select")
    owner_rows = np.asarray(layer._index_ref).astype(np.int64, copy=False)
    return layer._ref_base_id, within, owner_rows[within]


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
    from _numpy_flatness_oracle import flatten_labels

    px, py, _src = (np.asarray(c).astype(np.int64)  # loop-ok: three
                    for c in flatten_labels(layer, rows))
    _require_window(x=px, y=py)
    lo_x, hi_x, lo_y, hi_y = px - grow, px + grow, py - grow, py + grow
    _require_window(x0=lo_x, x1=hi_x, y0=lo_y, y1=hi_y)
    width = np.asarray(layer.text_array.x).dtype
    x = np.stack((lo_x, hi_x, hi_x, lo_x), axis=1).reshape(-1).astype(width)
    y = np.stack((lo_y, lo_y, hi_y, hi_y), axis=1).reshape(-1).astype(width)
    x, y, sizes = _kernel.tidy_rings(x, y, np.full(px.shape[0], 4, dtype=np.int64))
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


def invariant(plan, need):
    """The original full-column placement invariance decision."""
    ok = True
    if "ortho" in need:
        ok = ok and bool(((plan["ct_angle"] % 90.0) == 0).all())
    if "norot" in need:
        ok = ok and bool(((plan["ct_angle"] % 180.0) == 0).all())
    if "unit" in need:
        ok = ok and bool((plan["ct_mag"] == 1.0).all())
    return ok


def _register_text(self, layer, where):
    """Place label points and build their marker rings in C++.

    Returns
    -------
    int
        Text layer registration index.
    """
    from davinci.placement import layout_tree, _memory_box_bytes
    from davinci.cpproute import _polygon_layer

    known = self._index.get(id(layer))
    if known is not None:
        return known
    labels = layer.text_array
    n = len(labels.x)
    indices = _kernel.port_p5_components([], [], n)[0]
    _sizes, x, y, source = layout_tree(layer._layout).expand(
        labels.x, labels.y, indices, np.ones(n, dtype=np.int64),
        labels.cell_trans_id, with_source=True, host=True,
        threads=1, budget=_memory_box_bytes())
    boxes = _polygon_layer(layer, *_kernel.port_p5_text_markers(x, y), clean=False)
    k = len(self._layers)
    self._layers.append(boxes)
    self._index[id(layer)] = self._index[id(boxes)] = k
    self._texts[k] = _kernel.port_p5_take_texts(labels.text, source, own=True)
    return k


def region_windows(self, corners, size):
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
        One clockwise box per window, unmerged.
    """
    from davinci.cpproute import _polygon_layer

    if corners is None:
        empty = np.zeros(0, dtype=np.int64)
        return _polygon_layer(self.layer, empty, empty, empty, clean=False)
    # the boxes built and tidied (compress, wind) in C++
    from davinci import _kernel

    x0, y0 = (np.asarray(c).astype(np.int64, copy=False) for c in corners)  # loop-ok: two
    x1, y1 = x0 + size[0], y0 + size[1]
    x = np.stack((x0, x1, x1, x0), axis=1).reshape(-1)
    y = np.stack((y0, y0, y1, y1), axis=1).reshape(-1)
    x, y, sizes = _kernel.tidy_rings(x, y, np.full(x0.shape[0], 4, dtype=np.int64))
    return _polygon_layer(self.layer, x, y, sizes, clean=False)
