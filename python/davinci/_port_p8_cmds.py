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
    from davinci.placement import layout_tree

    if layout._gtrans is not None or len(layout._top_ids) != 1:
        return False
    core = layout.core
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
    from davinci._core import linear_entries

    cell = columns["cell"]
    # The identity table is not needed by this compact matrix builder.
    count = int(_kernel.facade_max(cell)) + 1
    ortho, q, mirror, non, _ = _kernel.facade_matrix_info(
        columns["angle"], columns["mag"], columns["mirror"], cell, count)
    entries = linear_entries(*(
        _kernel.facade_column(columns[name], rows=non)
        for name in ("angle", "mag", "mirror")))  # loop-ok: transform columns
    a, b, c, d = (_kernel.facade_column(c) for c in entries)  # loop-ok: matrix columns
    return dict(a=a, b=b, c=c, d=d, nvid=non, ortho=ortho, q=q, m=mirror)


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
    within = checked_rows(rows, layer.size, "select")
    base_id = layer._ref_base_id if layer.is_ref else layer._require_registered()
    idx = (within if not layer.is_ref else
           _kernel.facade_column(layer._index_ref, "int64", within))
    kind = layer._lay_type if layer.is_ref else layer._lay_type + "_ref"
    if isinstance(layer, CppLayer) and layer._cpp_hollow():
        handle = layer._cpp_rows_handle()
        picked = handle if within.size == layer.size else handle.select(within)
        out = layer._cpp_reference("select", handle, within, picked,
                                   merged=None if layer._clean else False)
    else:
        out = Layer(kind, layer._layer, layer._datatype, layout=layer._layout)
        out._ref_base_id, out._index_ref = base_id, idx
    out._clean = layer._clean
    if edges_known_merged(layer):
        mark_edges_merged(out)
    if layer._net is not None:
        out._net = _kernel.facade_column(layer._net, rows=within)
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

    counts = _kernel.facade_column(sizes, "uint32")
    variants = _kernel.facade_sequence(counts.size, "uint32")
    out = Layer.from_vertices(
        like.layer, like.datatype, x, y,
        _kernel.facade_column(sizes, "int64"),
        polygon_array=PolygonArray(variants, counts), layout=None)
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
        x, y, sizes = (_kernel.facade_column(c) for c in (x, y, sizes))  # loop-ok: columns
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
    pointer = layer._x.ctypes.data
    for record in layer._layout.store.originals("polygon"):  # loop-ok: read-layer metadata
        if record.x.ctypes.data == pointer:
            layer._layout._invalidate_with(
                record.layer, record.datatype, "polygon", layer, layer.lay_id)
            return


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
    if layer._raw_rows is not None:
        out = flat_owner(layer, *_kernel.tidy_rings(*layer._raw_rows))
    else:
        rows = _kernel.facade_sequence(layer.size, increment=True)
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
    return None if rows is None else checked_rows(rows, size, "output")


def polygon_report_arrays(layer, rows):
    """Prepare report ring offsets, cells and vertices in C++.

    Returns
    -------
    tuple
        Cell ids, ring offsets, vertex offsets and coordinate columns.
    """
    from davinci._core import _flat_generated_rows, _top_cell_index

    x, y, sizes, offsets = layer._host_row_vertices()
    chosen = report_rows(rows, sizes.size)
    if chosen is not None:
        x, y, sizes, offsets = _kernel.facade_gather_rings(x, y, sizes, chosen)
    if _flat_generated_rows(layer):
        cells = _kernel.facade_sequence(
            sizes.size, "uint32", _top_cell_index(layer.layout))
    else:
        variants = layer.polygon_array.cell_trans_id
        if chosen is not None:
            variants = _kernel.facade_column(variants, rows=chosen)
        cells = report_variant_cells(layer.layout, variants)
    return (cells, _kernel.facade_sequence(sizes.size + 1, "uint64", increment=True),
            _kernel.facade_column(offsets, "uint64"), x, y)


def pair_report_arrays(layer, rows):
    """Prepare pair report columns in native storage.

    Returns
    -------
    tuple
        Cells, eight endpoint columns and symmetry.
    """
    from davinci._core import _top_cell_index

    array = layer.edge_pair_array
    chosen = report_rows(rows, array.size)
    cols = tuple(_kernel.facade_column(getattr(array, name), rows=chosen)
                 for name in ("a_x1", "a_y1", "a_x2", "a_y2",  # loop-ok: endpoint columns
                              "b_x1", "b_y1", "b_x2", "b_y2"))
    sym = (_kernel.facade_sequence(cols[0].size, "uint8")
           if array.symmetric is None else
           _kernel.facade_column(array.symmetric, "uint8", chosen))
    cells = _kernel.facade_sequence(
        cols[0].size, "uint32", _top_cell_index(layer.layout))
    return (cells, *cols, sym)


def edge_report_arrays(layer, rows):
    """Resolve edge provenance and report columns in C++.

    Returns
    -------
    tuple
        Cell ids and the four endpoint columns.
    """
    from davinci._core import _top_cell_index

    array = layer.edge_array
    chosen = report_rows(rows, array.size)
    ids, *cols = (_kernel.facade_column(getattr(array, name), rows=chosen)
                  for name in ("poly_id", "x1", "y1", "x2", "y2"))  # loop-ok: edge columns
    source = report_owner(layer)
    # An edge owner can retain ids from several earlier carriers after joins
    # and clipping. They are provenance labels, not positions in this owner's
    # current edge column; only polygon and pair owners supply an index space.
    if source.lay_type != "edge":
        report_edge_ids(ids, source.size, source.lay_type)
    if (source.lay_type in ("edge", "edge_pair")
            or (not source.is_original and not source.deep_rows)):
        cells = _kernel.facade_sequence(
            ids.size, "uint32", _top_cell_index(layer.layout))
    else:
        owner_cells = report_variant_cells(layer.layout, source.polygon_array.cell_trans_id)
        cells = _kernel.facade_column(owner_cells, rows=ids)
    return (cells, *cols)


def report_edge_ids(ids, size, kind="polygon"):
    """Check provenance without imposing sortedness on edge owners.

    Returns
    -------
    None
        Nothing.
    """
    # A gather validates every id; its values are otherwise unused.
    try:
        _kernel.facade_column(_kernel.facade_sequence(size, "bool"), rows=ids)
    except (IndexError, OverflowError) as exc:
        raise ValueError(f"edge poly_id lies outside its {kind} owner") from exc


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


def report_variant_cells(core, variants):
    """Gather native cell ids while preserving the report's error contract.

    Returns
    -------
    numpy.ndarray
        Native-backed cell ids.
    """
    try:
        return _kernel.facade_column(core.cell_trans_columns()["cell"], "uint32", variants)
    except (IndexError, OverflowError) as exc:
        raise ValueError("polygon variant id lies outside the layout registry") from exc


def deep_report_source(layer, rows):
    """Project a generated deep polygon subset using the native tree.

    Returns
    -------
    Layer or None
        A flat projection, or None for rows already reportable as stored.
    """
    from davinci._core import _in_identity_frames

    if layer.layout is None:
        return None
    owner = layer._ref_base_id if layer.is_ref else layer.lay_id
    rec = layer.layout.store.base(owner) if owner is not None else None
    deep = rec.deep_rows if rec is not None else layer._deep_rows
    if not deep:
        return None
    if (not layer.is_ref and rec is not None and rec.in_cells
            and _in_identity_frames(layer, rec.polygon_array.cell_trans_id)):
        return None
    chosen = report_rows(rows, layer.size)
    src = layer if chosen is None else select_rows(layer, chosen)
    return flatten_layer(src)


def deep_boxes(layer, local):
    """Sweep local boxes through the compiled placement tree.

    Returns
    -------
    BBoxArray
        Native coordinate and occupancy columns per variant.
    """
    from davinci._core import linear_entries
    from davinci.arrays import BBoxArray
    from davinci.placement import layout_tree

    ct = layer._layout.cell_trans_columns()
    ortho, quarter, mirror, non, ident = _kernel.facade_matrix_info(
        ct["angle"], ct["mag"], ct["mirror"], ct["cell"],
        layer._layout.cell_count)
    work = "float64" if non.size else "int64"
    matrix = _kernel.facade_dense_entries(
        linear_entries(ct["angle"], ct["mag"], ct["mirror"]),
        quarter, mirror, ortho)
    boxes = [_kernel.facade_column(c, work) for c in  # loop-ok: box columns
             (local.x_ll, local.y_ll, local.x_ur, local.y_ur)]
    has = _kernel.facade_column(local.has, "uint8")
    layout_tree(layer._layout).variant_boxes(
        boxes, has, matrix, ident, _kernel.facade_column(ct["cell"], "int64"))
    cols = tuple(_kernel.facade_round(c, layer.coord_dtype, k >= 2, has=has)
                 for k, c in enumerate(boxes))  # loop-ok: box columns
    return BBoxArray(*cols, _kernel.facade_column(has, "bool"))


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
    ct = layer.layout.cell_trans_columns()
    _, _, _, _, ident = _kernel.facade_matrix_info(
        ct["angle"], ct["mag"], ct["mirror"], ct["cell"], layer.layout.cell_count)
    cells = _kernel.facade_column(ct["cell"], "int64", variants)
    expected = _kernel.facade_column(ident, rows=cells)
    return _kernel.facade_equal(expected, variants)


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
    if isinstance(live, slice):
        live = None
    prefix = "a_" if lattice else "s_"
    ref = _kernel.facade_column(table["ref_cell_trans_id"], "int64", live)
    parent = _kernel.facade_column(table["parent_cell_trans_id"], "int64", live)
    out = {prefix + "ref_ct": ref, prefix + "parent_ct": parent,
           prefix + "ref_cell": _kernel.facade_column(cell_of, rows=ref),
           prefix + "parent": _kernel.facade_column(cell_of, rows=parent)}
    schema = (("x", "x"), ("y", "y"), ("cols", "columns"), ("rows", "rows"),
              ("csx", "col_step_x"), ("csy", "col_step_y"),
              ("rsx", "row_step_x"), ("rsy", "row_step_y")) if lattice else (
                  ("dx", "x"), ("dy", "y"))
    for name, source in schema:  # loop-ok: fixed placement schema
        dtype = "int64" if name in ("cols", "rows") else None
        out[prefix + name] = _kernel.facade_column(table[source], dtype, live)
    return out


def native_plan(core):
    """Assemble a plan from native hierarchy columns, with no per-row Python work.

    Returns
    -------
    dict
        Native-backed numeric views and fixed plan metadata.
    """
    from davinci.placement import layout_tree

    tree = layout_tree(core)
    ct = core.cell_trans_columns()
    cell_of = _kernel.facade_column(ct["cell"], "int64")
    _, _, _, _, ident = _kernel.facade_matrix_info(
        ct["angle"], ct["mag"], ct["mirror"], ct["cell"], core.cell_count)
    parent, child = tree.live_edges()
    plan = {"cell_of": cell_of, "matrix": variant_matrix(ct),
            "n_cells": int(core.cell_count), "ident": ident,
            "level": _kernel.facade_column(tree.levels()), "top": tree.top,
            "e_parent": _kernel.facade_column(parent, "int64"),
            "e_child": _kernel.facade_column(child, "int64"),
            "n_ct": cell_of.size, "_tree": tree,
            "_flat_multiplicity": native_multiplicity(core)}
    for name in ("angle", "mag", "mirror"):  # loop-ok: transform schema
        plan["ct_" + name] = _kernel.facade_column(ct[name])
    live = tree.live_rows()
    single, lattice = (None, None) if live is None else live
    plan.update(placement_columns(core.instance_columns(), cell_of, single))
    plan.update(placement_columns(core.array_instance_columns(), cell_of, lattice, True))
    return plan


def row_variants(layer):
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
        return _kernel.facade_column(variants, rows=layer._index_ref)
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
                                 rows=layer.edge_array.poly_id)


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
    cells = _kernel.facade_column(layer._layout.cell_trans_columns()["cell"],
                                  "int64", variants)
    weights = _kernel.facade_column(native_multiplicity(layer._layout),
                                    "int64", cells)
    return _kernel.facade_reduce(weights)


def native_bbox(layer):
    """Bound polygon vertices or both endpoints of edge rows in C++.

    Returns
    -------
    Box
        Placed coordinates at the layout's run width.
    """
    from davinci.placement import layout_tree
    from davinci.results import Box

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
        coords = bounds(x, y)
    else:
        coords = layout_tree(layer._layout).scalar_reduce(
            x, y, offsets[:-1], sizes, row_variants(layer), "bbox")
    width = 64 if layer.coord_dtype.name == "int64" else 32
    return Box(coords, layer._dbu(), width,
               source=(layer._layout, layer.layer, layer.datatype))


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


def checked_rows(rows, size, where):
    """Validate array metadata and hand row decisions to C++.

    Returns
    -------
    numpy.ndarray
        Native-backed strictly ascending int64 positions.
    """
    import numpy as np

    if isinstance(rows, (list, tuple)) and not rows:
        return _kernel.facade_sequence(0)
    raw = np.asarray(rows.cpu().numpy() if hasattr(rows, "cpu") else rows)
    if raw.ndim != 1:
        species = "a 1-D index array" if where == "output" else "a one-dimensional index array"
        raise ValueError(f"{where}: rows must be {species}")
    if raw.size == 0 and where == "select":
        return _kernel.facade_sequence(0)
    if raw.dtype.kind not in "iu" or (where == "select" and raw.dtype.name == "uint64"):
        raise TypeError(f"{where}: rows must use an integer dtype (integer index positions)")
    try:
        return _kernel.facade_checked_rows(raw, size)
    except (IndexError, OverflowError) as exc:
        raise ValueError("rows must lie inside the layer") from exc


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


def deep_edge_report_source(layer, rows):
    """Project stored edge rows through the native placement tree.

    Returns
    -------
    Layer or None
        Top-frame edges, or None for rows already in that frame.
    """
    from davinci.arrays import EdgeArray
    from davinci.layer import Layer
    from davinci.placement import _memory_box_bytes, layout_tree
    from davinci.settings import settings

    if layer._lay_type.removesuffix("_ref") != "edge" or is_flat_rows(layer):
        return None
    chosen = report_rows(rows, layer.size)
    src = layer if chosen is None else select_rows(layer, chosen)
    variants = row_variants(src)
    if variants is None:
        return None
    array = src.edge_array
    x = _kernel.facade_points(array.x1, array.x2).reshape(-1)
    y = _kernel.facade_points(array.y1, array.y2).reshape(-1)
    sizes = _kernel.facade_sequence(array.size, value=2)
    offsets = _kernel.facade_offsets(sizes)
    projected = layout_tree(src._layout).expand(
        x, y, offsets[:-1], sizes, variants, host=True, edge_rows=True,
        threads=settings.threads or 1, with_source=True, budget=_memory_box_bytes())
    order = _kernel.facade_stable_order(projected[3])
    sizes = projected[0]
    x, y = (_kernel.facade_column(c) for c in projected[1:3])  # loop-ok: columns
    ids = _kernel.facade_sequence(sizes.size, increment=True)
    out = Layer("edge", src.layer, src.datatype,
                edge_array=EdgeArray(ids, *(
                    _kernel.facade_column(c, rows=order)
                    for c in (x[::2], y[::2], x[1::2], y[1::2]))),  # loop-ok: columns
                layout=src._layout)
    out._register(src._layout.store, is_original=False)
    out._edge_owner_id = out.lay_id
    if src._props is not None:
        out._props = _kernel.facade_props(
            src._props, _kernel.facade_column(projected[3], rows=order))
    return out
