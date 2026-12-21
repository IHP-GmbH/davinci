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
"""Native shape generators; Python parses parameters and wraps native columns."""
from fractions import Fraction

from davinci import _kernel

COMMANDS = ("first_edges", "second_edges", "extended", "extended_in", "extended_out",
            "extents", "centers", "corners", "middle", "extent_refs", "hulls",
            "start_segments", "end_segments", "moved", "move", "transformed",
            "rotated", "rotate", "scaled", "snapped", "snap", "edges",
            "row_vertices", "vertices_of", "smoothed", "rounded_corners")
KEYWORD_COMMANDS = COMMANDS

#: A new layer's column sets kept as they were given -- already engine storage, contiguous, of their dtype
#: (``held``) -- and those copied into engine storage (``copied``), for the tests. 1.2.0's layers held
#: the arrays they were given; the port copied every generated answer once more at birth.
STORED = {"held": 0, "copied": 0}


def _held(columns, dtypes):
    """Whether every column is already engine storage: a contiguous 1-D array of its dtype the engine owns.

    Returns
    -------
    bool
        True when a new layer may hold the columns as they are; counts the answer in ``STORED``.
    """
    import numpy as np

    from davinci.arrays.edge import is_engine_owned

    held = all(column is None or (isinstance(column, _kernel._P3Column) and column.dtype == dtype)
               or (isinstance(column, np.ndarray) and column.ndim == 1  # loop-ok: columns
                   and column.flags.c_contiguous and column.dtype == dtype
                   and is_engine_owned(column))
               for column, dtype in zip(columns, dtypes))
    STORED["held" if held else "copied"] += 1
    return held


_EXTENT_REFS = {
    "center": (0.5, 0.5, 0.5, 0.5), "c": (0.5, 0.5, 0.5, 0.5),
    "bottom_center": (0.5, 0.0, 0.5, 0.0), "bc": (0.5, 0.0, 0.5, 0.0),
    "bottom_left": (0.0, 0.0, 0.0, 0.0), "bl": (0.0, 0.0, 0.0, 0.0),
    "bottom_right": (1.0, 0.0, 1.0, 0.0), "br": (1.0, 0.0, 1.0, 0.0),
    "top_center": (0.5, 1.0, 0.5, 1.0), "tc": (0.5, 1.0, 0.5, 1.0),
    "top_left": (0.0, 1.0, 0.0, 1.0), "tl": (0.0, 1.0, 0.0, 1.0),
    "top_right": (1.0, 1.0, 1.0, 1.0), "tr": (1.0, 1.0, 1.0, 1.0),
    "left_center": (0.0, 0.5, 0.0, 0.5), "lc": (0.0, 0.5, 0.0, 0.5),
    "right_center": (1.0, 0.5, 1.0, 0.5), "rc": (1.0, 0.5, 1.0, 0.5),
    "south": (0.5, 0.0, 0.5, 0.0), "s": (0.5, 0.0, 0.5, 0.0),
    "left": (0.0, 0.0, 0.0, 1.0), "l": (0.0, 0.0, 0.0, 1.0),
    "bottom": (1.0, 0.0, 0.0, 0.0), "b": (1.0, 0.0, 0.0, 0.0),
    "right": (1.0, 1.0, 1.0, 0.0), "r": (1.0, 1.0, 1.0, 0.0),
    "top": (0.0, 1.0, 1.0, 1.0), "t": (0.0, 1.0, 1.0, 1.0),
}


def _width(layer):
    """Coordinate bits from the carrier's declared dtype.

    Returns
    -------
    int
        32 or 64.
    """
    from davinci.cpproute import _sync_threads

    _sync_threads()
    return layer.coord_dtype.itemsize * 8


def _distance(layer, value, name, signed=False):
    """Convert one scalar micron argument without entering a compute body.

    Returns
    -------
    int
        Database units, rounded away from zero at ties.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError(f"{name} needs a distance in microns, got {type(value).__name__}")
    frac = Fraction(str(value)) * layer._dbu()
    p, q = frac.numerator, frac.denominator
    answer = (2 * abs(p) + q) // (2 * q)
    answer = -answer if p < 0 else answer
    if abs(answer) >= 1 << 61:
        raise OverflowError(f"{name}: distance exceeds the integer range")
    return answer


def _stored_columns(layer, *, native=False):
    """Read structural rows in their own frames without changing vertex order.

    Returns
    -------
    tuple
        Three native ring columns.
    """
    layer._require_kind("polygon")
    # Access the actual row owner, including a lazy merged view. Its source
    # can have different rows, coordinate width and registry attribution.
    if native:
        from davinci._port_p3_cmds import _flat_area_columns
        return _flat_area_columns(layer)[:3]
    return layer._host_row_vertices()[:3]


def _region(layer, merged=True):
    """Read or build a native region; the shared bridge supplies deep placements.

    Returns
    -------
    Region
        Native polygon rows, optionally merged.
    """
    from davinci._cppcmds import _flat_rows
    from davinci.cpproute import _key, _sync_threads

    _sync_threads()
    layer._require_kind("polygon")
    if layer._cpp_hollow():
        return layer._cpp_region() if merged else layer._cpp_rows_region()
    x, y, sizes, clockwise, _cells = _flat_rows(layer._source, own_frame=merged)
    return _kernel.port_p1_region(_key(layer), (x, y, sizes), merge=merged,
                                  spans=merged, clockwise=clockwise)


def _ring_columns(layer, merged=False, split=False):
    """Read native polygon rows, projecting deep inputs through the shared bridge.

    Returns
    -------
    tuple
        Native ring columns.
    """
    from davinci._cppcmds import _flat_rows
    from davinci._cppops import _raw

    layer._require_kind("polygon")
    if not merged and not split and not layer._cpp_hollow():
        x, y, sizes, _clockwise, _cells = _flat_rows(layer._source)
        return x, y, sizes
    if split and _raw(layer):
        return _kernel.port_p1_rings(_ring_columns(layer), 8, width=_width(layer), _native=True)
    region = _region(layer, merged=merged and not _raw(layer))
    return region.hull_and_hole_rings() if split else region.rings()


def _edge_columns(layer):
    """Read an edge carrier's columns; the shared bridge projects deep inputs.

    Returns
    -------
    tuple
        Provenance and four endpoint columns.
    """
    from davinci.arrays import EdgeArray

    layer._require_kind("edge")
    base = layer._refbase()
    if base is not None and base.lay_type == "polygon":
        cols = _kernel.port_p1_rings((base.x, base.y, base.sizes), 7, width=_width(layer), _native=True)
        return _kernel.port_p1_select(cols, layer.index_ref, _width(layer), 1, _native=True)
    array = layer.edge_array if base is None else base.edge_array
    field = getattr if type(array) is EdgeArray and array._native_edges is not None else _kernel._p1_field
    cols = tuple(field(array, name) for name in EdgeArray.__slots__)  # loop-ok: five edge columns
    return cols if base is None else _kernel.port_p1_select(cols, layer.index_ref, _width(layer), 1, _native=True)


def _edge_variants(layer, columns):
    """Keep each deep edge's cell attribution through native row generators.

    Returns
    -------
    array or None
        Native uint32 variants for deep rows; None for flat rows.
    """
    from davinci import flatness

    if flatness._is_flat_already(layer):
        return None
    base = layer._refbase()
    if base is not None and base.lay_type == "polygon":
        return _kernel.port_p1_select((base.polygon_array.cell_trans_id,), columns[0], 33, _native=True)[0]
    if base is not None:
        return _kernel.port_p1_select((base.edge_variants,), layer.index_ref, 33, _native=True)[0]
    return _kernel.port_p1_store_columns((layer._edge_variants,), width=33, _native=True)[0]


def _edge_input(layer):
    """Gather edge rows and, for deep rows, the variant each one is placed by.

    Returns
    -------
    tuple
        Columns and variants (None for flat rows).

    Notes
    -----
    A deep row's edge is generated in its cell's frame exactly as stored,
    and its variant then places the answer, whatever the placement: under a
    mirror the anchor of a start / end segment and the begin / end of an
    extrusion stay the stored edge's own, as the deep reference measures
    them.
    """
    columns = _edge_columns(layer)
    return columns, _edge_variants(layer, columns)


def _deep_corners(layer, angles):
    """Run the shared native resolve and assemble corner rows in C++.

    Returns
    -------
    Layer or None
        Native deep markers, or None when the shared resolve does not apply.
    """
    from davinci.placement import can_flatten_natively, host_plan

    if layer.is_raw() or layer.is_ref or not can_flatten_natively(layer._layout):
        return None
    plan = host_plan(layer._layout)
    if not _kernel.port_p1_regular(plan["ct_angle"], plan["ct_mag"]):
        return None
    x, y, sizes, offsets = layer._host_row_vertices()
    try:
        x, y, sizes, frame = _kernel.regular_frame_operand(
            plan, x, y, offsets[:-1], sizes, layer.polygon_array.cell_trans_id, 2, _native=True)
    except (ValueError, RuntimeError, OverflowError):
        return None
    from davinci.cpproute import _key

    try:
        mx, my, ms, variants = _kernel.port_p1_corner_frames(
            _key(layer), (x, y, sizes), frame, plan["ident"], angles, _width(layer), _native=True)
    except OverflowError:
        return None
    answer = from_rings(layer, mx, my, ms, variants=variants, copy=False)
    kept = layer._plan
    if kept is not None and kept.get("n_ct") == answer._nct():
        from davinci.layer import keep_plan

        keep_plan(answer, kept)
    return answer


def _merged_operand(layer):
    """The receiver as a merged-semantics command reads it.

    Returns
    -------
    Layer
        The merged rows (the native merge, in the cells where the layer is
        deep) for a polygon layer under the default merged semantics; the
        layer itself for a raw layer or any other kind.
    """
    from davinci._cppops import _kind, _raw
    from davinci.cpproute import CppLayer
    from davinci._port_p2_cmds import native_merge_rows

    if _kind(layer) != "polygon" or _raw(layer):
        return layer
    # MERGED ROWS -- in the cells for a deep receiver, so a generator keeps
    # the rows' hierarchy. `merged()` itself answers the routed commands with
    # a view over the flat merged region, whose rows a generator must not read.
    mine = CppLayer.adopt(layer)
    if mine._props is None and mine._net is None:
        return CppLayer.adopt(native_merge_rows(mine))
    return CppLayer.adopt(layer.merged())


def _local_generator(layer, name, op, args=(), values=(), edge=False):
    """Keep original row attribution when C++ certifies placement commutation.

    Returns
    -------
    Layer or None
        Hierarchical answer, or None for native image-frame evaluation.
    """
    from davinci import flatness
    from davinci.placement import can_flatten_natively, host_plan

    source = layer._source
    if source is None or not flatness.prefers_deep(source):
        return None
    if source.lay_type.removesuffix("_ref") != "polygon" or not can_flatten_natively(source._layout):
        return None
    if not _kernel.port_p1_generator_commutes(host_plan(source._layout), op, args, values):
        return None
    variants = flatness.host_variant_per_row(source)
    if variants is None:
        return None
    got = _kernel.port_p1_rings(_stored_columns(source, native=True), op, args, values, _width(source), _native=True)
    return _answer(source, name, got, edge=edge, variants=variants)


def _deep_moved(layer, name, dx, dy):
    """A move of a deep polygon layer under bent placements, copy by copy as the deep reference moves it.

    Returns
    -------
    Layer or None
        The moved copies in the top frame, or None when the layout bends no
        placement (a move then equals moving the placed copies, which the
        caller's image form does) or the receiver is not a deep polygon layer.

    Notes
    -----
    The deep reference moves a cell's shapes in that cell's frame by the
    vector taken back through the copy's placement (rounded half away from
    zero there), then places them. Off the quarter turn or under a
    magnification that differs from moving the placed copy by up to a dbu.
    One whole-layer expansion with the vector
    (``LayerExpansion::move_each_image``): each copy's cell-frame vector
    once, each point placed from the moved cell-frame shape with one
    rounding. No merge and no context is involved, so no isolation
    certificate is needed.
    """
    from davinci import flatness
    from davinci._cppops import _kind
    from davinci.placement import _memory_box_bytes, can_flatten_natively, host_plan, layout_tree
    from davinci.settings import settings

    source = getattr(layer, "_source", None) or layer
    if _kind(source) != "polygon" or source.is_ref or source._layout is None:
        return None
    if not flatness.prefers_deep(source) or not can_flatten_natively(source._layout):
        return None
    plan = host_plan(source._layout)
    if _kernel.port_p1_regular(plan["ct_angle"], plan["ct_mag"]):
        return None
    x, y, sizes, offsets = source._host_row_vertices()
    projected = layout_tree(source._layout).expand(
        x, y, offsets[:-1], sizes, source.polygon_array.cell_trans_id,
        threads=settings.threads or 1, host=True, budget=_memory_box_bytes(), move=(int(dx), int(dy)))
    return _answer(source, name, (projected[1], projected[2], projected[0]))


def _deep_generator(layer, name, op, args=()):
    """Resolve interactions before evaluating independent native cell frames.

    Returns
    -------
    Layer or None
        Attributed polygons, or None when image-frame evaluation is needed.
    """
    from davinci import flatness
    from davinci.cpproute import _key
    from davinci.placement import can_flatten_natively, host_plan

    source = layer._source
    if source is None or source.is_raw() or not flatness.prefers_deep(source):
        return None
    if not can_flatten_natively(source._layout):
        return None
    plan = host_plan(source._layout)
    if not _kernel.port_p1_regular(plan["ct_angle"], plan["ct_mag"]):
        return None
    if op == 6 and not _kernel.port_p1_generator_commutes(plan, 1):
        return None
    x, y, sizes, offsets = source._host_row_vertices()
    variants = flatness.host_variant_per_row(source)
    if variants is None:
        return None
    try:
        x, y, sizes, frames = _kernel.regular_frame_operand(
            plan, x, y, offsets[:-1], sizes, variants, 0, _native=True)
    except (ValueError, RuntimeError, OverflowError):
        return None
    x, y, sizes, variants = _kernel.port_p1_generator_frames(
        _key(source), (x, y, sizes), frames, plan["ident"], op, args, _width(source), _native=True)
    return _answer(source, name, (x, y, sizes), clean=True, variants=variants)


def _frame_source(layer):
    """The layer whose stored rows a cell-frame measure reads: its ``_source`` when it has one.

    Parameters
    ----------
    layer : Layer or CppLayer
        Any receiver.

    Returns
    -------
    Layer
        For a partial-hierarchy view (``HierCppLayer``), the read it was made
        from (``_hwhole``: the same geometry, whose stored rows the
        certificate reads); else ``layer._source`` when set, else ``layer``.
        Compared with None rather than by truth value: a layer's truth value
        is its size, which a layer without rows cannot give.
    """
    from davinci.cpproute import _set_slot

    whole = _set_slot(layer, "_hwhole")
    if whole is not None:
        return whole
    source = getattr(layer, "_source", None)
    return layer if source is None else source


def cell_frame_rows(layer, mirrors=False, any_route=False):
    """The variant of every stored row when its own cell's frame is the measuring frame.

    Parameters
    ----------
    layer : Layer or CppLayer
        A polygon receiver under merged semantics.
    mirrors : bool
        Also take a plan whose only bend is a mirror. A command whose answer
        depends on an edge's direction along the boundary (an anchored
        segment, an extrusion with different begin and end) changes under a
        mirror even at a unit quarter turn; a per-polygon measure does not.
    any_route : bool
        Certify even when the flat route is the cheaper form for this layer
        (``flatness.prefers_deep`` False, e.g. one or two copies): where the
        cell frame changes the answer, the route's cost cannot choose it.

    Returns
    -------
    numpy.ndarray or None
        The variant per stored row when the layout bends a placement
        (magnified or off the quarter turn; with ``mirrors``, also mirrored)
        AND the C++ certificate ``port_p1_isolated_frames`` holds: every row
        in its cell's identity frame, no two placed images sharing a point,
        no two rows of one cell sharing a point. None otherwise -- including
        every layout of unit quarter-turn placements (without ``mirrors``),
        whose existing deep paths already measure in the cell frame.

    Notes
    -----
    A per-polygon measure that a placement does not preserve -- whether a
    polygon is a box, square or rectilinear, and its bounding box -- is
    taken on the shape as its cell holds it, then placed: that is the deep
    reference's answer. It equals measuring the placed image only when the
    placement is a unit quarter turn. The certificate makes "the shape as
    its cell holds it" well defined: with nothing touching, the cell's merge
    is its stored rows and no placement brings context into the cell.
    The certificate is answered once per layer (``_cell_frames``), apart
    from the plan's gate; the projection it reads is the one the top-frame
    path would build, so it adds the joins' preparation (~54 B per ring)
    and no second copy of the layer.
    """
    from davinci import flatness
    from davinci._cppops import _kind, _raw
    from davinci.placement import can_flatten_natively, host_plan

    source = _frame_source(layer)
    if _kind(source) != "polygon" or _raw(source) or source.is_ref or _route_rows_unbuilt(source):
        return None
    if source._layout is None or not can_flatten_natively(source._layout):
        return None
    if flatness._is_flat_already(source) or not (any_route or flatness.prefers_deep(source)):
        return None
    plan = host_plan(source._layout)
    if _kernel.port_p1_regular(plan["ct_angle"], plan["ct_mag"]) and not (
            mirrors and _kernel.port_p1_any_mirrored(plan["ct_mirror"])):
        return None
    cached = getattr(source, "_cell_frames", None)
    if cached is not None:
        return None if cached is False else cached
    answer = _certified_variants(source, plan)
    source._cell_frames = answer
    return None if answer is False else answer


def _certified_variants(source, plan):
    """The variant per stored row when ``port_p1_isolated_frames`` certifies the layer, else False.

    Parameters
    ----------
    source : Layer
        The layer whose stored rows are measured in their cells' frames.
    plan : dict
        Its layout's host plan.

    Returns
    -------
    numpy.ndarray or bool
        The variants, or False.

    Notes
    -----
    THE STORED ROWS FIRST (``port_p1_isolated_cell_rows``): rows of one cell
    touching refuse the certificate without the projection, which is its
    cost -- greyhound_09's Metal2, 491 K stored rows to 7.0 M images: 28 s
    and the images' memory for the whole certificate, 12 s for the stored-row
    half, which refuses. The answer is the same: the certificate is the AND
    of the two halves.
    """
    from davinci import flatness
    from davinci.placement import _memory_box_bytes, layout_tree
    from davinci.settings import settings

    variants = flatness.host_variant_per_row(source)
    if variants is None:
        return False
    x, y, sizes, offsets = source._host_row_vertices()
    threads = settings.threads or 1
    if not _kernel.port_p1_isolated_cell_rows((x, y, sizes), variants, plan["cell_of"], plan["ident"], threads):
        return False
    projected = layout_tree(source._layout).expand(
        x, y, offsets[:-1], sizes, source.polygon_array.cell_trans_id,
        threads=threads, host=True, budget=_memory_box_bytes())
    images = (projected[1], projected[2], projected[0])
    if _kernel.port_p1_isolated_frames(images, (x, y, sizes), variants, plan["cell_of"], plan["ident"], threads):
        return variants
    return False


def _route_rows_unbuilt(layer):
    """Whether a route answer holds only its handle: flat rows, not yet written out.

    Parameters
    ----------
    layer : Layer or CppLayer
        The layer whose stored rows a cell-frame measure would read.

    Returns
    -------
    bool
        True for a hollow route layer (``_cpp_hollow``): its geometry is the
        geometry kernel's region in the top frame, so the certificate's answer
        is None, as ``flatness._is_flat_already`` gives once the rows exist.

    Notes
    -----
    WHY. ``_is_flat_already`` reads layer slots a hollow layer has not set,
    and the first read writes every row out on the host and keeps them.
    On greyhound_09 the density deck's three global areas (``(drawn |
    filler).area()``) each paid that before measuring the region: 14-21 s
    and +470 / +963 / +1,328 MiB kept on the layer, for an answer the
    region already gave. O(1); builds nothing.
    """
    hollow = getattr(type(layer), "_cpp_hollow", None)
    return hollow is not None and bool(hollow(layer))


def _cell_frames(layer):
    """The frame kernels' operands when each row is evaluated in its own cell's frame.

    Returns
    -------
    tuple or None
        ``(source, rings, frames, identities)`` -- the stored rings, each
        row's cell as its frame and the plan's identity variant per cell --
        when :func:`cell_frame_rows` certifies the receiver and the plan does
        not magnify; None otherwise. A frame kernel then evaluates every
        cell's rows together and attributes the answer to the cell's identity
        variant, which the placements place: the deep reference's corner
        markers and rounded corners off the quarter turn. (Under a
        magnification the deep reference rounds those differently again; the
        image form, within a dbu of it, answers there.)
    """
    variants = cell_frame_rows(layer)
    if variants is None:
        return None
    from davinci.placement import host_plan

    source = _frame_source(layer)
    plan = host_plan(source._layout)
    if not _kernel.port_p1_unmagnified(plan["ct_mag"]):
        return None
    frames = _kernel.facade_column(plan["cell_of"], rows=variants)
    return source, source._host_row_vertices()[:3], frames, plan["ident"]


def _framed_receiver(layer):
    """The edges a direction-reading generator measures: a deferred ``to_edges`` in its cells' frames.

    Parameters
    ----------
    layer : Layer
        An edge receiver.

    Returns
    -------
    Layer
        :func:`cell_frame_edges` of the polygon source when ``layer`` is the
        partial-hierarchy route's deferred ``to_edges`` (``HierCppEdges``,
        no filter applied yet) and that source is certified; ``layer``
        otherwise. The deferred edges are the placed images' edges, which a
        mirror reverses; the other commands read them unchanged, so only the
        anchored segments and an extrusion with different ends ask.
    """
    from davinci._cpphier import HierCppEdges

    if isinstance(layer, HierCppEdges) and layer._esrc is not None and not layer._esteps:
        # The deferral's source is the partial-hierarchy view of the read; the
        # certificate reads the read itself (_frame_source).
        framed = cell_frame_edges(layer._esrc)
        if framed is not None:
            return framed
    return layer


def cell_frame_edges(layer):
    """``to_edges`` of a certified receiver, each stored row's edges kept in its own cell's frame.

    Parameters
    ----------
    layer : Layer or CppLayer
        A polygon receiver.

    Returns
    -------
    Layer or None
        A deep edge owner -- every edge carries its row's variant -- when the
        plan mirrors or bends a placement, :func:`cell_frame_rows` certifies the
        receiver and no stored row repeats a vertex (a keyhole's cut line is no
        boundary edge); None otherwise, and the caller's route answers.

    Notes
    -----
    The deep reference takes a polygon's edges in its cell's frame and places
    them, so a command that reads an edge's direction along the boundary
    (start / end segments, an extrusion with different begin and end) answers
    the stored edge's start and end under a mirror, and every edge measure is
    taken before the placement rounds it. Edges of the placed images, as the
    flat route builds them, cannot carry that. With the certificate the
    merged polygons are the stored rows, so the edges are each row's ring
    tidied (straight joints dropped, wound clockwise) in one native pass
    (``port_p1_rings`` op 9). Memory: 40 B per edge (row + four endpoints) and
    4 B per edge for its variant; no copy of the layer's vertices beyond that.
    """
    from davinci.placement import host_plan

    variants = cell_frame_rows(layer, mirrors=True, any_route=True)
    if variants is None:
        return None
    source = _frame_source(layer)
    # The deep reference keeps a magnification in its measuring frame, so an
    # edge measure's distances (a segment's length, an extrusion) are top-level
    # units there: a magnified plan keeps the placed images' edges.
    if not _kernel.port_p1_unmagnified(host_plan(source._layout)["ct_mag"]):
        return None
    rings = _stored_columns(source, native=True)
    if not _kernel.port_p1_simple_rings(rings):
        return None
    from davinci.layer import mark_edges_merged

    got = _kernel.port_p1_rings(rings, 9, width=_width(source), _native=True)
    edge_variants = _kernel.port_p1_select((variants,), got[0], 33, _native=True)[0]
    # Edges of rows that share no point with each other, each ring tidied:
    # nothing joins, nothing cancels -- merged edges as they are.
    return mark_edges_merged(_answer(source, "to_edges", got, edge=True, variants=edge_variants))


def _cell_frame_extents(layer, name, values, dots):
    """Row boxes or extent references taken in each row's own cell frame.

    Returns
    -------
    Layer or None
        The deep answer attributed to each row's variant, or None when
        :func:`cell_frame_rows` does not certify the receiver.
    """
    variants = cell_frame_rows(layer)
    if variants is None:
        return None
    source = _frame_source(layer)
    if name != "extents":
        # A reference point re-rounds under magnification, and the deep
        # reference keeps the magnification in its measuring frame by a rule
        # of its own. A plan that only magnifies keeps the image form (within
        # a dbu of the reference); once a placement also turns off the
        # quarter turn the image form has no answer at all, and the cell's
        # frame -- exact without magnification, within a dbu with it --
        # answers.
        from davinci.placement import host_plan
        plan = host_plan(source._layout)
        if not _kernel.port_p1_unmagnified(plan["ct_mag"]) and _kernel.port_p1_quarter_turns(plan["ct_angle"]):
            return None
    got = _kernel.port_p1_rings(_stored_columns(source, native=True), 1, values, width=_width(source), _native=True)
    return _answer(source, name, got, edge=dots, clean=name == "extents", variants=variants)


def _answer(layer, name, columns, edge=False, clean=False, variants=None):
    """Register native columns and count the route only after the kernel succeeds.

    Returns
    -------
    Layer
        A generated owning layer.
    """
    from davinci.arrays.edge import EdgeArray
    from davinci.cpproute import count_route
    from davinci.layer import Layer

    if edge:
        if variants is None:
            answer = Layer.from_edge_array(layer, EdgeArray(*columns))
        else:
            answer = Layer("edge", layer.layer, layer.datatype,
                           edge_array=EdgeArray(*columns), layout=layer._layout)
            answer._deep_rows, answer._edge_variants = True, variants
            answer._edge_owner_id = layer._edge_owner_id
            if answer._edge_owner_id is None:
                answer._edge_owner_id = layer._ref_base_id
            answer._register(layer._layout.store, is_original=False)
    else:
        answer = from_rings(layer, *columns, variants=variants)
        answer._clean = clean
    count_route(name)
    return answer


def from_rings(source, x, y, sizes, variants=None, *, copy=True):
    """Store generated ring columns in native owned buffers and register them.

    Returns
    -------
    Layer
        An owning polygon layer.
    """
    from davinci.arrays import PolygonArray
    from davinci.layer import Layer

    if not isinstance(source, Layer):
        raise TypeError("from_rings needs a source Layer")
    if source.coord_dtype.name != str(x.dtype).rsplit(".", 1)[-1]:
        raise TypeError("generated rings must retain the source coordinate width")
    if source._layout is None:
        raise NotImplementedError("generated layers register at birth, but the source has no layout registry")
    if copy and not _held((x, y, sizes), (x.dtype, x.dtype, "int64")):
        x, y, sizes = _kernel.port_p1_rings((x, y, sizes), width=_width(source), _native=True)
    _offsets, zeros, counts = _kernel.port_p1_metadata(sizes, _native=True)
    if variants is not None:
        variants = _kernel.port_p1_store_columns((variants,), width=33, _native=True)[0]
    columns = PolygonArray(zeros if variants is None else variants, counts)
    answer = Layer.from_vertices(source.layer, source.datatype, x, y, sizes,
                                 polygon_array=columns, copy=False)
    answer._layout = source._layout
    answer._deep_rows = variants is not None
    answer._register(source._layout.store, is_original=False)
    return answer


def _extent_args(args):
    """Parse the extent reference names, scalar fractions and output mode.

    Returns
    -------
    tuple
        Kernel arguments and whether the answer is edges.
    """
    from davinci.selects import OutputMode

    coords, mode = [], None
    for item in args:  # loop-ok: scalar arguments
        if isinstance(item, str):
            name = item.lstrip(":")
            if name not in _EXTENT_REFS:
                raise TypeError(f"extent_refs: unknown reference {item!r}")
            coords = list(_EXTENT_REFS[name])
        elif isinstance(item, OutputMode):
            if mode is not None:
                raise TypeError("extent_refs takes one output mode")
            mode = item.name
        elif isinstance(item, (int, float)):
            coords.append(item)
        else:
            raise TypeError(f"extent_refs: unexpected argument {item!r}")
    if len(coords) > 4:
        raise TypeError(f"extent_refs takes at most four relative coordinates, got {len(coords)}")
    coords = coords + coords if len(coords) == 2 else (coords + [0.5] * 4)[:4]
    fractions = [Fraction(str(c)) for c in coords]  # loop-ok: four scalars
    pairs = [v for f in fractions for v in (f.numerator, f.denominator)]  # loop-ok: four scalars
    return (1, *pairs, int(mode == "as_dots")), mode == "as_dots"


class Mixin:
    """Layer commands implemented by native whole-column calls."""

    __slots__ = ()

    def _p1_pair(self, name, side):
        """Split one pair side in C++.

        Returns
        -------
        Layer
            Edges with pair row provenance.
        """
        from davinci.arrays import EdgePairArray
        from davinci.cpproute import count_route
        from davinci.layer import Layer

        self._require_kind("edge_pair")
        base = self._refbase()
        arr = self.edge_pair_array if base is None else base.edge_pair_array
        rows = None if base is None else self.index_ref
        owner = _kernel._p8_packed_pair_owner(arr)
        if owner is not None and _width(self) == owner.dtype.itemsize * 8:
            edges = _kernel._p8_packed_pair_edges(owner, rows, side, gather=rows is not None)
            answer = Layer.from_edge_array(self, edges)
            count_route(name)
            return answer
        field = getattr if type(arr) is EdgePairArray and arr._native_pairs is not None else _kernel._p1_field
        cols = tuple(field(arr, key) for key in EdgePairArray.__slots__)  # loop-ok: nine pair columns
        got = _kernel.port_p1_pairs(cols, rows, side, _width(self), _native=True)
        return _answer(self, name, got, edge=True)

    def _p1_extend(self, name, offsets, named):
        """Parse the four extrusion distances and call the native kernel.

        Returns
        -------
        Layer
            Extrusion quadrilaterals.
        """
        if self.lay_type.removesuffix("_ref") != "edge":
            raise TypeError(f"extended needs an edge layer, this one is {self.lay_type!r}")
        names = ("begin", "end", "outside", "inside")
        if len(offsets) > 4:
            raise TypeError(f"extended takes at most 4 distances, got {len(offsets)}")
        if set(named) - set(names):
            raise TypeError(f"extended got unknown distances {sorted(set(named) - set(names))}; it takes {list(names)}")
        given = dict(zip(names, offsets))
        if set(given) & set(named):
            raise TypeError(f"extended got {sorted(set(given) & set(named))} both positionally and by name")
        given.update(named)
        values = [_distance(self, given.get(n, 0), "extended") for n in names]  # loop-ok: scalar arguments
        receiver = _framed_receiver(self) if values[0] != values[1] else self
        columns, variants = _edge_input(receiver)
        got = _kernel.port_p1_edges(columns, 2, values, width=_width(receiver), _native=True)
        return _answer(receiver, name, got, variants=variants)

    def _p1_extents(self, name, args=(), refs=False):
        """Build native row boxes or relative references.

        Returns
        -------
        Layer
            Boxes or edge markers.
        """
        from davinci._cppops import _kind

        if name == "extents" and _kind(self) == "polygon":
            answer = _deep_generator(self, name, 1)
            if answer is not None:
                return answer
        values, dots = _extent_args(args) if refs else ((), False)
        if _kind(self) == "polygon":
            # Bent placements: the box is the stored shape's, then placed.
            answer = _cell_frame_extents(self, name, values, dots)
            if answer is not None:
                return answer
        # extent_refs reads the MERGED polygons, as every command does unless
        # it says otherwise: one reference per merged polygon, not per row.
        operand = _merged_operand(self) if name == "extent_refs" else self
        if refs:
            answer = _local_generator(operand, name, 1, values, edge=dots)
            if answer is not None:
                return answer
        variants = None
        if _kind(operand) == "edge":
            if name == "extents":
                columns, variants = _edge_input(operand)
            else:
                columns = _edge_columns(operand)
            got = _kernel.port_p1_edges(columns, 1, values, width=_width(operand), _native=True)
        else:
            got = _kernel.port_p1_rings(_ring_columns(operand, merged=name == "extents"),
                                        1, values, width=_width(operand), _native=True)
        return _answer(operand, name, got, edge=dots, clean=name == "extents", variants=variants)

    def _p1_segments(self, name, length, fraction, anchor):
        """Select a rational or length-dominated segment in C++.

        Returns
        -------
        Layer
            One segment per edge.
        """
        if self.lay_type.removesuffix("_ref") != "edge":
            raise TypeError(f"{name} needs an edge layer, this one is {self.lay_type!r}")
        frac = Fraction(str(fraction))
        args = (_distance(self, length, name), frac.numerator, frac.denominator, anchor)
        receiver = _framed_receiver(self) if anchor else self
        columns, variants = _edge_input(receiver)
        got = _kernel.port_p1_edges(columns, 4, args, width=_width(receiver), _native=True)
        return _answer(receiver, name, got, edge=True, variants=variants)

    def _p1_transform(self, name, rotation=0.0, magnification=1.0, mirror=False, dx=0, dy=0):
        """Apply a native affine transform to polygon or edge columns.

        Returns
        -------
        Layer
            Transformed geometry.
        """
        from davinci._cppops import _kind

        if isinstance(magnification, bool) or not isinstance(magnification, (int, float)) or magnification <= 0:
            raise TypeError(f"transformed needs a positive magnification, got {magnification!r}")
        args = (int(bool(mirror)), _distance(self, dx, name, True),
                _distance(self, dy, name, True), _width(self))
        values = (float(rotation), float(magnification))
        answer = _local_generator(self, name, 3, args, values)
        if answer is not None:
            return answer
        if name in ("moved", "move") and not mirror and float(rotation) == 0.0 and float(magnification) == 1.0:
            answer = _deep_moved(self, name, args[1], args[2])
            if answer is not None:
                return answer
        edge = _kind(self) == "edge"
        columns = _edge_columns(self) if edge else _ring_columns(self)
        kernel = _kernel.port_p1_edges if edge else _kernel.port_p1_rings
        got = kernel(columns, 3, args, values, width=_width(self), _native=True)
        return _answer(self, name, got, edge=edge)

    def _p1_snap(self, name, grids):
        """Snap whole coordinate columns in C++.

        Returns
        -------
        Layer
            Polygon rows snapped half upward.
        """
        if not 1 <= len(grids) <= 2:
            raise TypeError(f"{name} takes one grid or two, got {len(grids)}")
        args = (_distance(self, grids[0], name), _distance(self, grids[-1], name))
        # Snapping reads the MERGED polygons (merged semantics), so abutting
        # rows snap as the one polygon they form.
        operand = _merged_operand(self)
        answer = _local_generator(operand, name, 4, args)
        if answer is not None:
            return answer
        got = _kernel.port_p1_rings(_ring_columns(operand), 4, args, width=_width(operand), _native=True)
        return _answer(operand, name, got)

    def corners(self, *bounds):
        """Build exact-turn corner markers in C++.

        Returns
        -------
        Layer
            Merged corner markers.
        """
        if len(bounds) == 1:
            angles = [float(bounds[0])]
            if angles[0] not in range(-180, 181, 45):
                raise NotImplementedError("corners needs an angle with a rational tangent")
        elif len(bounds) == 2:
            angles = [float(a) for a in range(-180, 181, 45)  # loop-ok: scalar angle grammar
                      if float(bounds[0]) <= a <= float(bounds[1])]
        else:
            raise TypeError(f"corners takes one angle or two, got {len(bounds)}")
        from davinci import flatness

        framed = _cell_frames(self)
        if framed is not None:
            # Off the quarter turn: the markers of the shapes as their cells hold them, placed.
            from davinci.cpproute import _key

            source, rings, frames, identities = framed
            mx, my, ms, variants = _kernel.port_p1_corner_frames(
                _key(source), rings, frames, identities, angles, _width(source), _native=True)
            answer = from_rings(source, mx, my, ms, variants=variants, copy=False)
            from davinci.cpproute import count_route

            count_route("corners")
            return answer
        if self._source is not None and flatness.prefers_deep(self._source):
            from davinci.cpproute import count_route

            answer = _deep_corners(self._source, angles)
            if answer is not None:
                count_route("corners")
                return answer
        got = _kernel.port_p1_rings(_ring_columns(self, merged=True, split=True),
                                    2, values=angles, width=_width(self), _native=True)
        from davinci.cpproute import _key

        from davinci._cppops import _raw

        if _raw(self):
            return _answer(self, "corners", got, clean=True)
        region = _kernel.port_p1_region(_key(self), got)
        answer = self._cpp_answer("corners", region)
        answer._raw_rows = got
        return answer

    def hulls(self):
        """Read native outer boundaries.

        Returns
        -------
        Layer
            Hull polygons.
        """
        answer = _deep_generator(self, "hulls", 9)
        if answer is not None:
            return answer
        return self._cpp_answer("hulls", _kernel.port_p1_hulls(_region(self)))

    def row_vertices(self):
        """Expose native row columns and offsets.

        Returns
        -------
        tuple
            x, y, sizes and offsets.
        """
        from davinci.cpproute import count_route

        cols = _stored_columns(self)
        offsets = self.offsets if self._refbase() is None else _kernel.port_p1_metadata(cols[2])[0]
        count_route("row_vertices")
        return *cols, offsets

    def vertices_of(self, index):
        """Gather one row as a native interleaved coordinate table.

        Returns
        -------
        array
            Coordinates of the requested row.
        """
        from davinci.cpproute import count_route

        from operator import index as integer_index

        cols = _kernel.port_p1_gather(_stored_columns(self, native=True), (integer_index(index),), _width(self), _native=True)
        got = _kernel.port_p1_vertices(cols)
        count_route("vertices_of")
        return got

    def edges(self):
        """Expose native implicit boundary columns in stored row order.

        Returns
        -------
        tuple
            Four endpoint columns.
        """
        from davinci.cpproute import count_route

        got = _kernel.port_p1_rings(_ring_columns(self), 7, width=_width(self))
        count_route("edges")
        return got[1:]

    def first_edges(self):
        """Run the native first_edges generator.

        Returns
        -------
        Layer
            Generated geometry.
        """
        return self._p1_pair("first_edges", 0)

    def second_edges(self):
        """Run the native second_edges generator.

        Returns
        -------
        Layer
            Generated geometry.
        """
        return self._p1_pair("second_edges", 1)

    def extended(self, *offsets, **named):
        """Run the native extended generator.

        Returns
        -------
        Layer
            Generated geometry.
        """
        return self._p1_extend("extended", offsets, named)

    def extended_in(self, distance):
        """Run the native extended_in generator.

        Returns
        -------
        Layer
            Generated geometry.
        """
        return self._p1_extend("extended_in", (0, 0, 0, distance), {})

    def extended_out(self, distance):
        """Run the native extended_out generator.

        Returns
        -------
        Layer
            Generated geometry.
        """
        return self._p1_extend("extended_out", (0, 0, distance, 0), {})

    def extents(self):
        """Run the native extents generator.

        Returns
        -------
        Layer
            Generated geometry.
        """
        return self._p1_extents("extents")

    def extent_refs(self, *args):
        """Run the native extent_refs generator.

        Returns
        -------
        Layer
            Generated geometry.
        """
        return self._p1_extents("extent_refs", args, True)

    def middle(self):
        """Run the native middle generator.

        Returns
        -------
        Layer
            Generated geometry.
        """
        return self._p1_extents("middle", ("center",), True)

    def centers(self, length, fraction=0.0):
        """Run the native centers generator.

        Returns
        -------
        Layer
            Generated geometry.
        """
        return self._p1_segments("centers", length, fraction, 0)

    def start_segments(self, length, fraction=0.0):
        """Run the native start_segments generator.

        Returns
        -------
        Layer
            Generated geometry.
        """
        return self._p1_segments("start_segments", length, fraction, 1)

    def end_segments(self, length, fraction=0.0):
        """Run the native end_segments generator.

        Returns
        -------
        Layer
            Generated geometry.
        """
        return self._p1_segments("end_segments", length, fraction, 2)

    def moved(self, dx, dy):
        """Run the native moved generator.

        Returns
        -------
        Layer
            Generated geometry.
        """
        return self._p1_transform("moved", dx=dx, dy=dy)

    def move(self, dx, dy):
        """Run the native move generator.

        Returns
        -------
        Layer
            Generated geometry.
        """
        return self._p1_transform("move", dx=dx, dy=dy)

    def rotated(self, degrees):
        """Run the native rotated generator.

        Returns
        -------
        Layer
            Generated geometry.
        """
        return self._p1_transform("rotated", rotation=degrees)

    def rotate(self, degrees):
        """Run the native rotate generator.

        Returns
        -------
        Layer
            Generated geometry.
        """
        return self._p1_transform("rotate", rotation=degrees)

    def scaled(self, factor):
        """Run the native scaled generator.

        Returns
        -------
        Layer
            Generated geometry.
        """
        return self._p1_transform("scaled", magnification=factor)

    def snapped(self, *grids):
        """Run the native snapped generator.

        Returns
        -------
        Layer
            Generated geometry.
        """
        return self._p1_snap("snapped", grids)

    def snap(self, *grids):
        """Run the native snap generator.

        Returns
        -------
        Layer
            Generated geometry.
        """
        return self._p1_snap("snap", grids)

    def transformed(self, rotation=0.0, magnification=1.0, mirror=False, dx=0.0, dy=0.0):
        """Run the native transformed generator.

        Returns
        -------
        Layer
            Generated geometry.
        """
        return self._p1_transform("transformed", rotation, magnification, mirror, dx, dy)

    def smoothed(self, d, hv_keep=False):
        """Simplify native contours with exact integer chord tests.

        Returns
        -------
        Layer
            Smoothed polygons.
        """
        from davinci.cpproute import _key, _sync_threads

        _sync_threads()
        args = (_distance(self, d, "smoothed"), int(bool(hv_keep)))
        answer = _deep_generator(self, "smoothed", 6, args)
        if answer is not None:
            return answer
        return self._cpp_answer("smoothed", _kernel.port_p1_curve_columns(_key(self), _ring_columns(self), 6, args))

    def rounded_corners(self, inner, outer, points):
        """Replace native corners with the sanctioned circle approximation.

        Returns
        -------
        Layer
            Rounded polygons.
        """
        if isinstance(points, bool) or not isinstance(points, int) or points < 3:
            raise TypeError(f"rounded_corners needs a plain integer of at least 3 circle points, got {points!r}")
        args = (_distance(self, inner, "rounded_corners"),
                _distance(self, outer, "rounded_corners"), points)
        framed = _cell_frames(self)
        if framed is not None:
            # Off the quarter turn: rounded as the cells hold the shapes, then placed.
            from davinci.cpproute import _key

            source, rings, frames, identities = framed
            x, y, sizes, variants = _kernel.port_p1_generator_frames(
                _key(source), rings, frames, identities, 5, args, _width(source), _native=True)
            return _answer(source, "rounded_corners", (x, y, sizes), clean=True, variants=variants)
        return self._cpp_answer("rounded_corners", _kernel.port_p1_curved(_region(self), 5, args))


def store_edges(array):
    """Copy an edge carrier into native owned buffers.

    Returns
    -------
    EdgeArray
        Views of the owned columns.
    """
    from davinci.arrays import EdgeArray

    if type(array) is EdgeArray and array._native_edges is not None:
        STORED["held"] += 1
        return array
    columns = tuple(_kernel._p1_field(array, name) for name in EdgeArray.__slots__)  # loop-ok: five fields
    if _held(columns, ("int64",) + (_kernel._p1_field(array, "x1").dtype,) * 4):
        return array
    got = _kernel.port_p1_edges(columns, width=_column_width(_kernel._p1_field(array, "x1")), _native=True)
    return EdgeArray(*got)


def store_pairs(array):
    """Copy an edge-pair carrier into native owned buffers.

    Returns
    -------
    EdgePairArray or PairRows
        The native payload or views of the owned columns.
    """
    from davinci.arrays import EdgePairArray

    if isinstance(array, _kernel.PairRows):
        return array
    if type(array) is EdgePairArray and array._native_pairs is not None:
        STORED["held"] += 1
        return array
    columns = tuple(_kernel._p1_field(array, name) for name in EdgePairArray.__slots__)  # loop-ok: nine fields
    if _held(columns, (_kernel._p1_field(array, "a_x1").dtype,) * 8 + ("bool",)):
        return array
    got = _kernel.port_p1_store_pairs(columns, width=_column_width(_kernel._p1_field(array, "a_x1")), _native=True)
    return EdgePairArray(*got)


def _column_width(column):
    """The declared coordinate width of an interface column.

    Returns
    -------
    int
        Bits in the dtype.
    """
    name = str(column.dtype).rsplit(".", 1)[-1]
    if name not in ("int32", "int64"):
        raise TypeError("coordinates must hold int32 or int64 values")
    return 32 if name == "int32" else 64


def store_polygon(array):
    """Store supplied polygon metadata alongside native vertex columns.

    Returns
    -------
    PolygonArray or None
        Native attribution, counts and any already computed flags.
    """
    from davinci.arrays import PolygonArray

    if array is None:
        return None
    field = _kernel._p1_field
    fields = tuple(field(array, name) for name in ("cell_trans_id", "vertex_count", "_ortho", "_ring"))  # loop-ok: four fields
    if _held(fields, ("uint32", "uint32", "bool", "bool")):
        return array
    variants, counts = _kernel.port_p1_store_columns(
        (field(array, "cell_trans_id"), field(array, "vertex_count")), width=33, _native=True)
    flags = tuple(None if field(array, key) is None else
                  _kernel.port_p1_store_columns((field(array, key),), width=8, _native=True)[0]
                  for key in ("_ortho", "_ring"))  # loop-ok: two optional columns
    return PolygonArray(variants, counts, *flags)
