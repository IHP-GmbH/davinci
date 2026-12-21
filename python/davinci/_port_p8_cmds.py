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
"""Native facade column preparation and lifecycle entry points."""

from davinci import _kernel

COMMANDS = ("raw", "flatten", "as_flat", "is_raw", "is_edge_pairs", "count", "hier_count", "select")
KEYWORD_COMMANDS = COMMANDS


def cell_extent(layout):
    """Reduce all cell geometry and label boxes through native placements.

    Returns
    -------
    tuple or None or bool
        Top-cell box, empty, or False when per-point projection is required.
    """
    from davinci._core import Layout as CoreLayout
    from davinci.placement import layout_tree

    if layout._gtrans is not None or len(layout._top_ids) != 1:
        return False
    core = layout.core
    if type(core) is CoreLayout:
        seed = _kernel.facade_cell_box_seed(*core._cell_box_inputs(), _native=True)
        if not seed:
            return False
        return layout_tree(core)._pinned_cell_extent(seed, int(layout._top_ids[0]))
    seed = _kernel.facade_cell_box_seed(
        core.cell_geometry_boxes(), core.cell_trans_columns())
    if not seed:
        return False
    boxes, has, ident, cell, matrix = list(seed[:4]), seed[4], seed[5], seed[6], list(seed[7:])
    layout_tree(core).variant_boxes(boxes, has, matrix, ident, cell)
    top = int(ident[int(layout._top_ids[0])])
    return tuple(int(column[top]) for column in boxes) if has[top] else None  # loop-ok: four corners


def variant_matrix(columns):
    """Build compact variant matrices using compiled column operations.

    Returns
    -------
    dict
        Orthogonal codes and compact nonorthogonal entries.
    """
    return _kernel.placement_variant_matrix(columns)


def _selection_gather(column, rows, index=False):
    """Compose a checked selection or gather its net ids.

    Returns
    -------
    object
        A native integer result, retaining the facade's typed conversion for external columns.
    """
    import numpy as np

    if index:
        return _kernel._p2_compose_reference(column, rows)
    native = isinstance(rows, _kernel._P3Column) or isinstance(column, _kernel._P3Column)
    if native and (type(column) is np.ndarray or isinstance(column, _kernel._P3Column)):
        kinds = ("int32", "int64", "uint32", "bool", "uint8")
        if column.ndim == 1 and column.dtype.isnative and column.dtype.name in kinds:
            try:
                return _kernel.port_p3_gather(column, rows, _owned=True)
            except ValueError as exc:
                if str(exc) == "row index outside column":
                    raise IndexError("column row outside bounds") from exc
                raise
    return _kernel.facade_column(column, rows=rows)


def select_rows(layer, rows):
    """Validate and compose a reference's row index in C++.

    Returns
    -------
    Layer
        A reference sharing its ultimate owner's storage.
    """
    from davinci.layer import Layer, edges_known_merged, mark_edges_merged
    from davinci.cpproute import CppLayer

    layer._check()
    native = isinstance(rows, _kernel._P3Column) and rows.dtype.name == "int64"
    within = (_kernel._p3_select_index(rows, layer.size) if native
              else checked_rows(rows, layer.size, "select", _native=True))
    base_id = layer._ref_base_id if layer.is_ref else layer._require_registered()
    idx = _selection_gather(layer._buffer_index_ref, within, index=True) if layer.is_ref else within
    kind = layer._lay_type if layer.is_ref else layer._lay_type + "_ref"
    if isinstance(layer, CppLayer) and layer._cpp_hollow():
        handle = layer._cpp_rows_handle()
        picked = handle if len(within) == layer.size else _kernel._layer_pick(handle, within)
        out = layer._cpp_reference("select", handle, within, picked,
                                   merged=None if layer._clean else False)
    else:
        out = Layer(kind, layer._layer, layer._datatype, layout=layer._layout)
        out._ref_base_id, out._index_ref = base_id, idx
    out._clean = layer._clean
    if edges_known_merged(layer):
        mark_edges_merged(out)
    if _kernel._layer_net(layer) is not None:
        out._net = _kernel._layer_take_net(_kernel._layer_net(layer), within)
        out._net_frame = layer._net_frame
    out._edge_owner_id = layer._edge_owner_id
    if layer._props is not None:
        out._props = _kernel.facade_props(layer._props, within)
    return out


def flat_owner(like, x, y, sizes):
    """Wrap native flat ring columns and register their ownership.

    Returns
    -------
    Layer
        An owning polygon layer.
    """
    from davinci.arrays import PolygonArray
    from davinci.layer import Layer

    counts, frames = _kernel._layer_flat_columns(sizes)
    out = Layer.from_vertices(
        like.layer, like.datatype, x, y, _kernel._layer_wide(sizes, native=True),
        polygon_array=PolygonArray(frames, counts), layout=None)
    out._layout = like._layout
    if out._layout is not None:
        out._register(out._layout.store, is_original=False)
    return out


def is_flat_rows(layer):
    """Whether row coordinates already use the top frame.

    Returns
    -------
    bool
        True for a flat design or a flat generated owner.
    """
    from davinci.layout import design_is_flat

    if layer._layout is None or design_is_flat(layer._layout):
        return True
    if layer._lay_type.removesuffix("_ref") == "edge_pair":
        return True
    if getattr(layer, "_deep_rows", False) or getattr(layer, "_edge_variants", None) is not None:
        return False
    owner = layer._ref_base_id if layer.is_ref else layer.lay_id
    if owner is None:
        if (layer._lay_type.removesuffix("_ref") == "polygon"
                and layer._polygon_array is None):
            raise TypeError("rows have no cell attribution; only an already flat layer may omit it")
        return True
    record = layer._layout.store.base(owner)
    return (not record.is_original and not record.deep_rows
            and getattr(record, "edge_variants", None) is None)


def flatten_layer(layer):
    """Project polygons through the native placement tree, without merging.

    Returns
    -------
    Layer
        Flat rings at the run's coordinate width.
    """
    from davinci.placement import _memory_box_bytes, layout_tree
    from davinci.settings import settings

    layer._check()
    if layer._lay_type not in ("polygon", "polygon_ref"):
        raise TypeError("flatten() needs a polygon layer")
    x, y, sizes, offsets = layer._host_row_vertices()
    sources = None
    if not is_flat_rows(layer):
        tree = layout_tree(layer._layout)
        projected = tree.expand(
            x, y, offsets[:-1], sizes, layer.polygon_array.cell_trans_id,
            threads=settings.threads or 1, host=True,
            with_source=layer._props is not None, budget=_memory_box_bytes())
        sizes, x, y = projected[:3]
        sources = projected[3] if len(projected) == 4 else None
        x, y, sizes = _kernel.flat_own_columns(x, y, sizes)
    out = flat_owner(layer, x, y, sizes)
    out._props = _kernel.facade_props(layer._props, sources)
    retain_read_lifetime(out)
    return out


def retain_read_lifetime(layer):
    """Register a flat buffer view with the read whose lifetime it shares.

    Returns
    -------
    None
        Nothing; this is registry metadata only.
    """
    if layer._layout is None or layer.size == 0:
        return
    record = _kernel._layer_read_owner(layer)
    if record is not None:
        layer._layout._invalidate_with(
            record.layer, record.datatype, "polygon", layer, layer.lay_id)


def raw_layer(layer):
    """Switch to unmerged rows with native row-index preparation.

    Returns
    -------
    Layer
        A raw polygon or edge layer.
    """
    layer._check()
    kind = layer._lay_type.removesuffix("_ref")
    if kind not in ("polygon", "edge"):
        raise TypeError("raw needs a polygon or edge layer")
    if _kernel._layer_raw_rows(layer, probe=True) is not None:
        out = flat_owner(layer, *_kernel.tidy_rings(*_kernel._layer_raw_rows(layer), _native=True))
    else:
        rows = _kernel.facade_sequence(layer.size, increment=True, _native=True)
        out = select_rows(layer, rows)
    out._raw = True
    return out


class Mixin:
    """The route's facade operations use the same native helpers."""

    __slots__ = ()

    @property
    def bbox(self):
        """Reduce native rows into their placed bounding box.

        Returns
        -------
        Box
            A scaled box, with an explicit empty state.
        """
        return native_bbox(self)

    def raw(self):
        """Return unmerged native rows.

        Returns
        -------
        Layer
            A raw view.
        """
        from davinci.cpproute import count_route

        out = raw_layer(self)
        count_route("raw")
        return out

    def flatten(self):
        """Project the rows with the native placement tree.

        Returns
        -------
        Layer
            A flat owner.
        """
        from davinci.cpproute import count_route

        out = flatten_layer(self)
        count_route("flatten")
        return out

    def as_flat(self):
        """Return the cached native flat view.

        Returns
        -------
        Layer
            Flat rows.
        """
        from davinci.cpproute import count_route

        out = as_flat_layer(self)
        count_route("as_flat")
        return out

    def is_raw(self):
        """Read the layer mode at the interface.

        Returns
        -------
        bool
            Whether merged semantics are disabled.
        """
        return self._raw

    def is_edge_pairs(self):
        """Read the layer kind at the interface.

        Returns
        -------
        bool
            Whether the payload consists of edge pairs.
        """
        self._check()
        return self._lay_type.removesuffix("_ref") == "edge_pair"

    def select(self, rows):
        """Gather a native row reference without entering a compute body.

        Returns
        -------
        Layer
            Selected rows in their ultimate owner's numbering.
        """
        from davinci.cpproute import CppLayer, count_route

        out = select_rows(self, rows)
        if not isinstance(out, CppLayer):
            count_route("select")
        return out

    def count(self):
        """Count placed rows with native multiplicity gathers.

        Returns
        -------
        int
            Raw objects in the flat projection.
        """
        from davinci.cpproute import count_route

        answer = native_count(self)
        count_route("count")
        return answer

    def hier_count(self):
        """Read the native stored row count.

        Returns
        -------
        int
            Stored objects.
        """
        self._check()
        return self.size


def report_rows(rows, size):
    """Validate an optional native report index.

    Returns
    -------
    array or None
        Strictly ascending positions.
    """
    return None if rows is None else _kernel._report_rows_handle(rows, size).export()


def report_owner(layer):
    """Resolve report attribution from the held id or the layer key.

    Returns
    -------
    StoredLayer
        A live record carrying the edge provenance.
    """
    store = layer.layout.store
    if layer.edge_owner_id is not None:
        try:
            return store.base(layer.edge_owner_id)
        except KeyError:
            pass
    owner = store.id_of(layer.layer, layer.datatype, "polygon")
    if owner is None:
        raise RuntimeError("generated edges have no live polygon owner")
    return store.base(owner)


def deep_boxes(layer, local):
    """Sweep local boxes through the compiled placement tree.

    Returns
    -------
    BBoxArray
        Native coordinate and occupancy columns per variant.
    """
    from davinci._core import Layout as CoreLayout, PlacementTree, _linear_entry_handles, _read_variant_inputs
    from davinci.arrays import BBoxArray
    from davinci.placement import layout_tree

    core = layer._layout
    native = type(core) is CoreLayout
    if native:
        fields, _ = _read_variant_inputs(core)
        ct = dict(zip(("cell", "angle", "mag", "mirror"), fields))
    else:
        ct = core.cell_trans_columns()
    ortho, quarter, mirror, non, ident = _kernel.facade_matrix_info(
        ct["angle"], ct["mag"], ct["mirror"], ct["cell"],
        core.cell_count, _native=native)
    work = "float64" if len(non) else "int64"
    matrix = _kernel.facade_dense_entries(
        _linear_entry_handles(ct["angle"], ct["mag"], ct["mirror"]),
        quarter, mirror, ortho, _native=native)
    boxes, has = _kernel._lift_box_work(local, work, native)
    tree = layout_tree(core)
    if native and type(tree) is not PlacementTree:
        # Custom tree methods receive the public writable arguments.
        boxes = [col.export() for col in boxes]
        has, ident = has.export(), ident.export()
        matrix = tuple(col.export() for col in matrix)
        native = False
    tree.variant_boxes(boxes, has, matrix, ident, _kernel.facade_column(ct["cell"], "int64", _native=native))
    cols = tuple(_kernel.facade_round(c, layer.coord_dtype, k >= 2, has=has, _native=native)
                 for k, c in enumerate(boxes))  # loop-ok: box columns
    return BBoxArray(*cols, _kernel.facade_column(has, "bool", _native=native))


def bounds(x, y):
    """Bound a native coordinate stream.

    Returns
    -------
    tuple or None
        Integer corners, or None for no points.
    """
    if not len(x):
        return None
    sizes = _kernel.facade_sequence(1, value=len(x))
    owner = _kernel.facade_sequence(1, "uint32")
    boxes = _kernel.facade_local_boxes(x, y, sizes, owner, 1)
    return tuple(int(c[0]) for c in boxes[:4])  # loop-ok: box corners


def signed_distance(value, dbu):
    """Translate a scalar micron argument at the interface.

    Returns
    -------
    int
        Database units rounded half away from zero.
    """
    from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError("a distance must be a number in microns")
    try:
        amount = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("a distance must be a number in microns") from exc
    if not amount.is_finite():
        raise ValueError("a distance must be finite")
    return int((amount * int(dbu)).to_integral_value(rounding=ROUND_HALF_UP))


def transform_read(layer, spec):
    """Apply the read's global transformation using native columns.

    Returns
    -------
    Layer
        Flat transformed rows, wound as the source rows.
    """
    flat = flatten_layer(layer)
    x, y, sizes, _ = flat._host_row_vertices()
    x, y = _kernel.facade_transform(
        x, y, float(spec.get("rotation", 0)),
        float(spec.get("magnification", 1)), bool(spec.get("mirror", False)),
        signed_distance(spec.get("dx", 0), layer._dbu()),
        signed_distance(spec.get("dy", 0), layer._dbu()))
    if spec.get("mirror", False):
        x, y = _kernel.facade_reverse_rings(x, y, sizes)
    return flat_owner(layer, x, y, sizes)


def identity_frames(layer, variants):
    """Check all report owner variants against their cell identities.

    Returns
    -------
    bool
        Whether every owner names its own identity frame.
    """
    return _kernel.placement_identity(layer, variants)


def as_flat_layer(layer):
    """Resolve the flat-view facade without entering a preserved body.

    Returns
    -------
    Layer
        Existing top-frame rows or the cached native projection.
    """
    from davinci.settings import settings

    layer._check()
    ratio = native_ratio(layer)
    limit = settings.flat_ratio_force_flattening
    if ratio <= limit:
        raise NotImplementedError(
            f"layer {layer._layer}/{layer._datatype} has a flatness ratio of "
            f"{ratio:.6g}, at or below settings.flat_ratio_force_flattening "
            f"({limit:.6g}): {layer.size:,} stored rows project to "
            f"{native_count(layer):,}. That is a DEEP layer and this command "
            "has no deep variant yet -- flatten the design, or lower the "
            "threshold below this ratio if flattening this one is what you "
            "want")
    if is_flat_rows(layer):
        return layer
    require_flat_view(layer)
    if layer._flat_view is None:
        from davinci import _flatlog

        ticket = _flatlog.start(layer, f"ratio {ratio:.6g} > {limit:.6g}", force_reason=True)
        layer._flat_view = flatten_layer(layer)
        _flatlog.finish_host(ticket, layer._flat_view)
        layer._flat_view._kept_as_view = True
    return layer._flat_view


def require_flat_view(layer):
    """Preserve refusals for row spaces that a flat view would replace.

    Raises
    ------
    NotImplementedError
        For a deep edge owner or a reference into deep rows.
    """
    owner = layer._ref_base_id if layer.is_ref else layer.lay_id
    record = layer.layout.store.base(owner) if owner is not None else layer
    variants = getattr(record, "edge_variants", layer._edge_variants)
    if layer._lay_type.removesuffix("_ref") == "edge" and variants is not None:
        raise NotImplementedError(
            f"layer {layer._layer}/{layer._datatype} is a deep EDGE "
            "owner: its rows sit in their cells' own frames and an edge "
            "stream has no flat projection to build -- this command has "
            "no deep variant yet for it; flatten the design")
    if layer.is_ref:
        raise NotImplementedError(
            f"layer {layer._layer}/{layer._datatype} is a "
            f"{layer._lay_type!r} and clears the flatten threshold, but a "
            "REFERENCE cannot be flattened: it names row positions in an "
            "array the flatten would replace, and every one of those "
            "positions would mean a different row afterwards. Flatten the "
            "layer it references, then select from that")


def placement_columns(table, cell_of, live, lattice=False):
    """Wrap the native plan's fixed placement-column schema.

    Returns
    -------
    dict
        Single or symbolic-array columns, gathered in C++.
    """
    return _kernel.placement_columns(table, cell_of, live, lattice)


def native_plan(core):
    """Assemble a plan from native hierarchy columns, with no per-row Python work.

    Returns
    -------
    dict
        Native-backed numeric views and fixed plan metadata.
    """
    from davinci._core import _placement_plan

    return _placement_plan(core, False)


def _foreign_native_plan(core, tree):
    """Admit a caller's variant and placement tables through the column interface.

    Returns
    -------
    dict
        A fresh plan for the cached tree, with native-backed column exports.
    """
    ct = core.cell_trans_columns()
    cell_of = _kernel.facade_column(ct["cell"], "int64")
    _, _, _, _, ident = _kernel.facade_matrix_info(
        ct["angle"], ct["mag"], ct["mirror"], ct["cell"], core.cell_count)
    parent, child = tree.live_edges()
    plan = {"cell_of": cell_of, "matrix": variant_matrix(ct),
            "n_cells": int(core.cell_count), "ident": ident,
            "level": _kernel.facade_column(tree.levels()), "top": tree.top,
            "e_parent": _kernel.facade_column(parent, "int64"), "e_child": _kernel.facade_column(child, "int64"),
            "n_ct": cell_of.size, "_tree": tree, "_flat_multiplicity": native_multiplicity(core)}
    for name in ("angle", "mag", "mirror"):  # loop-ok: transform schema
        plan["ct_" + name] = _kernel.facade_column(ct[name])
    live = tree.live_rows()
    single, lattice = (None, None) if live is None else live
    plan.update(placement_columns(core.instance_columns(), cell_of, single))
    plan.update(placement_columns(core.array_instance_columns(), cell_of, lattice, True))
    return plan


def row_variants(layer, *, _native=False):
    """Resolve each row's stored frame through native provenance gathers.

    Returns
    -------
    array or None
        Owner variants, or None for rows already in the top frame.
    """
    kind = layer._lay_type.removesuffix("_ref")
    if kind == "polygon":
        return layer.polygon_array.cell_trans_id
    if kind == "text":
        return layer.text_array.cell_trans_id
    base = layer._refbase() if layer.is_ref else None
    variants = getattr(base, "edge_variants", None) if base is not None else layer._edge_variants
    if variants is not None:
        return _kernel.facade_column(variants, rows=layer._index_ref, _native=_native)
    source_id = layer.edge_owner_id
    if base is not None and base.lay_type == "polygon":
        owner = base
    elif source_id is not None:
        owner = layer._layout.store.base(source_id)
    else:
        return None
    if owner.lay_type != "polygon" or (not owner.is_original and not owner.deep_rows):
        return None
    return _kernel.facade_column(owner.polygon_array.cell_trans_id,
                                 rows=layer.edge_array.poly_id, _native=_native)


def native_count(layer):
    """Reduce per-row cell multiplicity in compiled code.

    Returns
    -------
    int
        Projected raw row count, without expanding placements.
    """
    from davinci.cpproute import CppLayer

    layer._check()
    if isinstance(layer, CppLayer) and layer._cpp_hollow():
        return layer.size
    if is_flat_rows(layer):
        return layer.size
    variants = row_variants(layer)
    if variants is None:
        return layer.size
    return _kernel.flat_weighted_count(
        layer._layout.cell_trans_columns()["cell"], variants,
        lambda: native_multiplicity(layer._layout))


def native_bbox(layer):
    """Bound polygon vertices or both endpoints of edge rows in C++.

    Returns
    -------
    Box
        Placed coordinates at the layout's run width.
    """
    from davinci.results import Box

    coords = native_bbox_coords(layer)
    width = 64 if layer.coord_dtype.name == "int64" else 32
    return Box(coords, layer._dbu(), width,
               source=(layer._layout, layer.layer, layer.datatype))


def native_bbox_coords(layer):
    """The placed box's corners in dbu, reduced in C++, before any width check.

    Returns
    -------
    tuple or None
        ``(lo_x, lo_y, hi_x, hi_y)``, or None for a layer with no rows.

    Raises
    ------
    OverflowError
        When the placements may carry a coordinate past the run width.
    """
    from davinci.placement import layout_tree

    layer._check()
    kind = layer._lay_type.removesuffix("_ref")
    if kind == "polygon":
        x, y, sizes, offsets = layer._host_row_vertices()
    elif kind == "edge":
        array = layer.edge_array
        x = _kernel.facade_points(array.x1, array.x2).reshape(-1)
        y = _kernel.facade_points(array.y1, array.y2).reshape(-1)
        sizes = _kernel.facade_sequence(array.size, value=2)
        offsets = _kernel.facade_offsets(sizes)
    else:
        raise TypeError("bbox reduces a polygon or edge layer")
    if is_flat_rows(layer):
        return bounds(x, y)
    return layout_tree(layer._layout).scalar_reduce(
        x, y, offsets[:-1], sizes, row_variants(layer), "bbox")


def native_ratio(layer):
    """Compare two native row counts for the routing policy.

    Returns
    -------
    float
        Stored rows divided by projected rows, or one for empty layers.
    """
    try:
        cached = object.__getattribute__(layer, "_flat_ratio")
    except AttributeError:
        cached = None
    if cached is not None:
        return cached
    stored = layer.size
    total = native_count(layer) if stored else 0
    layer._flat_ratio = stored / total if total else 1.0
    return layer._flat_ratio


def native_multiplicity(core):
    """Expose exact native counts, refusing an overflowed placement tree.

    Returns
    -------
    numpy.ndarray
        Native-backed int64 multiplicities.
    """
    from davinci.placement import layout_tree

    columns = layout_tree(core).multiplicity_columns()
    if columns["overflow"]:
        raise OverflowError("placement multiplicity exceeds int64")
    return _kernel.facade_column(columns["multiplicity"], "int64")


def checked_rows(rows, size, where, *, _native=False):
    """Validate array metadata and hand row decisions to C++.

    Returns
    -------
    numpy.ndarray
        Native-backed strictly ascending int64 positions.
    """
    return _kernel._layer_checked_rows(rows, size, where, native=_native)


def native_totals(layer):
    """Reduce raw projected count and doubled area in native code.

    Returns
    -------
    tuple
        Projected count and doubled area, or None for a nonpolygon.
    """
    from davinci import _core

    count = native_count(layer)
    if layer._lay_type.removesuffix("_ref") != "polygon":
        return count, None
    x, y, sizes, offsets = layer._host_row_vertices()
    measures = _core.native_ring_measures(x, y, offsets[:-1], sizes)
    if is_flat_rows(layer):
        return count, _kernel.facade_reduce(measures)
    plan = native_plan(layer._layout)
    cells = _kernel.facade_column(plan["cell_of"], "uint32",
                                  layer.polygon_array.cell_trans_id)
    weights = _kernel.facade_area_weights(plan)
    return count, _core.native_weighted_total(measures, cells, weights)
