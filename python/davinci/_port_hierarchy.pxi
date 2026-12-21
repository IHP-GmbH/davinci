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
"""Handles for a deep read, its cached audit and exact projections."""

from weakref import KeyedRef as _HierarchyKeyedRef


cdef class HierReadLinks:
    """Weak identity lookup. The binding pool exposes its facade references to GC."""

    def __cinit__(self):
        self.pool = _StorePins()
        self.pool.objects = {}
        self.pool_ref = _storage_weakref.ref(self.pool)
        self.callback = self._forget

    def remember(self, target, *handles, verdict_only=False):
        cdef uintptr_t key = id(target)
        ref = _HierarchyKeyedRef(target, self.callback, key)
        cdef _StoreLink link = _StoreLink.__new__(_StoreLink)
        link.pool_ref = self.pool_ref
        cdef StorageHandle held = storage_handle(link, _release_store_link)
        self.pool.objects[link] = (ref, *handles)
        self.index.remember(key, <uintptr_t><PyObject*>ref, held, verdict_only)

    def _forget(self, dead):
        self.index.forget(dead.key, <uintptr_t><PyObject*>dead)

    def entry(self, target, full=False):
        cdef uintptr_t key = id(target)
        cdef StorageHandle held = self.index.find(key, full is True)
        cdef bint verdict_only
        if held:
            value = _store_exported(held)
            if value[0]() is target:
                if type(full) is not bool:
                    verdict_only = self.index.find(key, True).get() == NULL
                    if full and verdict_only:
                        return None
                return value

    def get(self, key, default=None):
        cdef StorageHandle held = self.index.find(key, False)
        return _store_exported(held) if held else default

    def __getitem__(self, key):
        value = self.get(key)
        if value is None:
            raise KeyError(key)
        return value

    def __contains__(self, key):
        return self.index.find(key, False).get() != NULL

    def __len__(self):
        return self.index.size()

    def clear(self):
        self.index.clear()


def hier_read_counts(core, rows):
    """Sum placed multiplicity without exporting the tree's cell column."""
    from davinci._core import PlacementTree, _probe_multiplicity
    from davinci.placement import layout_tree

    stored = len(rows["sizes"])
    tree = layout_tree(core)
    mult = _probe_multiplicity(tree)["multiplicity"] if type(tree) is PlacementTree else tree.multiplicity()
    return stored, p7_row_count(mult, rows["cell"])


def hier_take_flat(read, stored, flat, state):
    from davinci import _cpphier_route, _flatlog
    mode = state["_ROUTE_MODE"]
    cdef int64_t small = 0, reuse = 0, placed = 0, rows = 0
    cdef string text
    cdef HierTake take
    if type(mode) is not str or not mode.isascii():
        return _cpphier_route._take_flat(read, stored, flat, state)
    if mode == "constants":
        floor, factor = state["F_SMALL"], state["MIN_REUSE"]
        if (type(floor) is not int or type(factor) is not int
                or not -(1 << 63) <= floor < (1 << 63) or not -(1 << 63) <= factor < (1 << 63)):
            return _cpphier_route._take_flat(read, stored, flat, state)
        small, reuse, rows, placed = floor, factor, stored, flat
    text = mode.encode("ascii")
    take = HierReadView.take(text, rows, placed, small, reuse)
    if take == HierTake.Selector:
        return _cpphier_route._take_flat(read, stored, flat, state)
    if take == HierTake.Hierarchy or take == HierTake.ForcedHier:
        return False
    if take == HierTake.ForcedFlat:
        _flatlog.note(read, "route selector force_flat: flat", remember=True)
    else:
        _flatlog.note(read, "below F_SMALL" if take == HierTake.Small else "below MIN_REUSE", remember=True)
    return True


def hier_all_through(column, rows, int64_t value):
    """Whether every ``column[rows]`` equals ``value``, with the gather's bounds check, without the gather."""
    cdef _HierColumn values, selection
    cdef bint out
    values, selection = _p7_inputs(column, rows, _h_int64)
    with nogil:
        out = HierReadView.all_through(values.native.words(), values.count, selection.native.words(),
                                       selection.count, value)
    return out


def hier_read_abutting(HierMergeAudit audit not None, int64_t flat, share):
    # Settings may supply an arbitrary numeric threshold.
    if type(share) is float:
        return bool(HierReadView.too_much_flat(audit._impl[0], flat, share))
    return audit._impl.stats().dirty_flat_rows > share * flat


cdef class HierReadAudit:
    """One read's selection and decision owner. Legacy readers request columns individually."""

    def __cinit__(self, HierMergeAudit impl not None, cells, abutting=False):
        cdef bint abuts = bool(abutting)
        self._impl = impl
        cdef P7Rows rows = P7Rows(impl, cells)
        self.native = rows
        self.cell_ids = _hier_index_buffer(_ring_pin(cells, np.int64))
        cdef size_t count = self.cell_ids.span.length()
        with nogil:
            self.view.bind(rows._rows[0], count, abuts)
        self.clean_ids = _p3_handle(self.view.clean())

    @property
    def abutting(self):
        return bool(self.view.abutting())

    @property
    def has_dirty(self):
        return bool(self.view.has_dirty())

    @property
    def flat_partials(self):
        return self.view.flat_partials

    @flat_partials.setter
    def flat_partials(self, value):
        self.view.flat_partials = value

    @property
    def cells(self):
        return self.cell_ids if isinstance(self.cell_ids, _P3Column) else self.cell_ids.export()

    @property
    def clean(self):
        return self.clean_ids

    @property
    def dirty(self):
        return self._impl.row_dirty()

    @property
    def groups(self):
        return self._impl.twin_groups()

    @property
    def boxes(self):
        return self._impl.row_boxes()

    @property
    def kinds(self):
        return self._impl.row_kinds()

    @property
    def area2(self):
        return self._impl.row_area2()

    @property
    def axes(self):
        if self.axis_bits is None:
            self.axis_bits = _hier_index_buffer(facade_column(self._impl.axis_classes(_native=True), _native=True))
        return self.axis_bits

    @property
    def mult(self):
        cdef _PinnedColumn copies
        if self.copies is None:
            copies = facade_column(self._impl.multiplicity(_native=True), _native=True)
            self.copies = _p3_handle(copies.span, numpy_dtype=True)
        return self.copies

    def dirty_rows(self):
        cdef vector[int64_t] ids
        if type(self.native) is not P7Rows:
            return self.native.clean(True)
        cdef P7Rows rows = self.native
        with nogil:
            ids = rows._rows.clean(True)
        return _p3_handle(take_result(ids))

    def images(self):
        cdef int64_t count
        if type(self.native) is not P7Rows:
            return self.native.images(self.clean_ids)
        cdef P7Rows rows = self.native
        with nogil:
            count = self.view.images(rows._rows[0])
        return count


cdef _PinnedColumn _hier_index_buffer(_PinnedColumn pin):
    # The buffer-compatible selection is only writable for writable input.
    cdef CheckedView view = pin.span.view(pin.span.kind(), pin.span.width(), 0, pin.span.length())
    if not view.writable or (view.length > 1 and view.stride != 1):
        return pin
    return _p3_buffer(pin)


def hier_projection_rows(rows):
    """Pin the original selection, including writable aliases held by its producer."""
    # Product selections already own native storage. A public replacement may
    # change dtype or shape before use, so admit its live header when read.
    return _layer_assigned_buffer(rows)


def hier_projection_source(entry):
    return entry[1], _layer_buffer_argument(entry[2])


def hier_project_stream(base, rows):
    """Gather the stored ring records and place them at their original coordinate width."""
    from davinci._core import PlacementTree, _hier_project_columns
    from davinci.placement import layout_tree, _memory_box_bytes
    from davinci.layer import Layer
    from davinci.settings import settings

    if not isinstance(base, Layer):
        from davinci._cpphier import _projected_rings
        sizes, x, y = _projected_rings(base, rows)
        return x, y, np.asarray(sizes, dtype=np.int64)
    owner = _hier_host_argument(_placement_slot(object.__getattribute__(base, "_polygon_array"), "cell_trans_id"))
    x = _hier_host_argument(_placement_slot(base, "_x"))
    y = _hier_host_argument(_placement_slot(base, "_y"))
    starts = frame_starts(_hier_host_argument(_placement_slot(base, "_offsets")))
    sizes = _hier_host_argument(_placement_slot(base, "_sizes"))
    selected = p7_gather({"x": x, "y": y, "starts": starts, "sizes": sizes, "cell": owner, "owner": owner},
                         rows, _native=True)
    threads = int(settings.threads) if settings.threads is not None else 0
    tree = layout_tree(base._layout)
    budget = _memory_box_bytes()
    fields = (selected["x"], selected["y"], selected["starts"], selected["sizes"], selected["owner"])
    if type(tree) is not PlacementTree:
        sizes, x, y = tree.project(*(field.export() for field in fields), threads=threads, budget=budget)
        return x, y, np.asarray(sizes, dtype=np.int64)
    # The public projector reads the owner variant as uint32.
    fields = (*fields[:4], facade_column(fields[4], "uint32", _native=True))
    buffers = tuple(_p3_buffer(field) for field in fields)
    sizes, x, y, _ = _hier_project_columns(tree, buffers, threads, budget)
    return _p3_buffer(x), _p3_buffer(y), _p3_buffer(sizes)


cdef int _hier_read_fact(void* context, HierReadFact fact) except -1:
    read = <object>context
    get = object.__getattribute__
    if fact == HierReadFact.Polygon:
        return not (get(read, "_lay_type") != "polygon")
    if fact == HierReadFact.Plain:
        if get(read, "_raw") or get(read, "_props") is not None:
            return 0
        descriptor = getattr(type(read), "_net", None)
        if type(descriptor) is ReadColumnSlot:
            return (<ReadColumnSlot>descriptor).current(read) is None
        return get(read, "_net") is None
    if fact == HierReadFact.Layout:
        return get(read, "_layout") is not None
    if fact == HierReadFact.Live:
        return bool(get(read, "_valid"))
    try:
        if get(read, "_polygon_array") is None:
            return 0
        key = get(read, "_lay_id")
    except AttributeError:
        return 0
    return key is not None and bool(get(read, "_layout").store.is_read(key))


def hier_read_admitted(read):
    return bool(hier_probe_read(<void*>read, _hier_read_fact))


cdef class _HierBooleanCall:
    pass


cdef int _hier_boolean_call(void* context, HierBooleanStep step) except -1:
    cdef _HierBooleanCall args = <_HierBooleanCall><object>context
    if step == HierBooleanStep.Stored:
        from davinci._cpphier import _stored_boolean
        args.answer = _stored_boolean(args.layer, args.view, args.other, args.op)
    elif step == HierBooleanStep.Lift:
        args.answer = args.lift()
    else:
        from davinci._cpphier_cover import cover_boolean
        args.answer = cover_boolean(args.layer, args.other, args.op)
    return args.answer is not None


def hier_boolean_answer(layer, view, other, op, lift):
    cdef _HierBooleanCall args = _HierBooleanCall()
    args.layer, args.view, args.other, args.op, args.lift = layer, view, other, op, lift
    hier_route_boolean(view is not None, lift is not None, <void*>args, _hier_boolean_call)
    return args.answer


def hier_stored_answer(view, other, op, theirs, disjoint, partial, answered, refuse):
    from davinci._cpphier import HierCppLayer
    overlap = disjoint is None
    cdef HierStoredAnswer step = hier_stored_step(overlap, overlap and partial[0], not overlap and op == "not")
    if step == HierStoredAnswer.Partial or step == HierStoredAnswer.Refuse:
        answer = view._hier_partial(other, op, theirs) if step == HierStoredAnswer.Partial else None
        if answer is None:
            refuse(view, "boolean operands overlap")
        return answer
    if step == HierStoredAnswer.Intersect:
        answered["__and__"] += 1
        part = None if view._hpart is None else view._hpart & other
        return view._hier_subset(port_p3_constant(0, 0, _owned=True), part)
    answered["__sub__"] += 1
    if disjoint == "empty":
        return HierCppLayer.over(view, view._hbase, view._hrows, view._haudit,
                                 whole=view._hwhole, part=object.__getattribute__(view, "_hpart_held"))
    part = None if view._hpart is None else view._hpart - other
    return view._hier_subset(view._hier_rows(), part)


def hier_pair_columns(array, bint owned=False):
    cdef PairRows pairs = _p8_packed_pair_owner(array)
    cdef CP4PairView view
    cdef P7PairTables result
    if pairs is not None:
        view = pairs._coords.view()
        with nogil:
            result = hier_edge_tables(view)
        return _p7_matrix(result.first, owned, 4), _p7_matrix(result.second, owned, 4)
    # Resolve all eight public attributes before converting the first side.
    fields = tuple(_placement_slot(array, name) for name in _PAIR_NAMES)
    return (p7_pack_columns(tuple(_hier_host_argument(c) for c in fields[:4]), _native=owned),
            p7_pack_columns(tuple(_hier_host_argument(c) for c in fields[4:]), _native=owned))


cdef object _hier_host_argument(value):
    return value if isinstance(value, _PinnedColumn) else np.asarray(value)


cdef bint _hier_borrowed_words(value):
    cdef _PinnedColumn pin
    if isinstance(value, _PinnedColumn):
        pin = value
        return pin.span.kind() == ColumnKind.Int64 and (not pin._admitted or pin._export_view.stride == 1)
    return (type(value) is np.ndarray and value.ndim == 1 and value.dtype == np.int64
            and value.flags.c_contiguous and value.flags.aligned)


def hier_untied(hier):
    result = dict(hier)
    cdef int64_t count = 0
    cdef vector[const int64_t*] pointers
    cdef vector[TypedSpan] out
    for names in (_hier_fields[:5], _hier_fields[5:]):  # loop-ok: SREF and AREF schemas
        columns = tuple(hier[name] for name in names)
        # A foreign converter can replace earlier fields. Gather from the live
        # mapping after deduplication, in the original field access order.
        if type(hier) is not dict or not all(_hier_borrowed_words(v) for v in columns):
            keep = p7_unique_records(columns, _native=True)
            if len(keep) != len(columns[0]):
                for name in names:
                    field = hier[name]
                    if isinstance(field, _PinnedColumn):
                        selected = p7_take(field, keep, _native=True)
                        result[name] = _p3_handle((<_PinnedColumn>selected).span)
                    else:
                        result[name] = p7_take(field, keep)
            continue
        pointers.clear()
        owners = _p7_record_columns(columns, pointers, count, False)
        with nogil:
            out = hier_untied_fields(pointers, count)
        for i in range(out.size()):  # loop-ok: placement fields
            result[names[i]] = (_p3_handle(out[i]) if isinstance(columns[i], _PinnedColumn)
                                else _p7_result(out[i], False))
    return result


def hier_read_operand(layer, enabled, view_type, route_type, bint audit_only):
    """Resolve a facade without materializing its rows or a deferred flat part."""
    from davinci import _flatlog
    from davinci._cpphier import _audit_of
    if not enabled:
        _flatlog.note(layer, "route switched off")
        return None, None
    if isinstance(layer, view_type):
        if audit_only:
            return None, layer._haudit if layer._hier_usable() else None
        return None, layer if layer._hbase is not None else None
    if type(layer) is not route_type:
        return None, None
    source = object.__getattribute__(layer, "_source")
    if source is None or not object.__getattribute__(layer, "_valid"):
        if not audit_only:
            _flatlog.note(layer, "derived / flat result")
        return None, None
    return source, _audit_of(source)


def hier_gather_rows(base, rows, cells):
    """Gather stored vertices from the original read, in field admission order."""
    table = {}
    for key, name in (("x", "_x"), ("y", "_y"), ("starts", "_offsets"), ("sizes", "_sizes")):
        value = (_placement_slot(base, name) if isinstance(getattr(type(base), name, None), ReadColumnSlot)
                 else object.__getattribute__(base, name))
        column = _hier_host_argument(value)
        table[key] = frame_starts(column) if key == "starts" else column
    for key in ("cell", "owner"):
        polygon = object.__getattribute__(base, "_polygon_array")
        table[key] = _hier_host_argument(_placement_slot(polygon, "cell_trans_id"))
    gathered = p7_gather(table, rows, _native=True)
    return {"x": _p3_handle((<_PinnedColumn>gathered["x"]).span),
            "y": _p3_handle((<_PinnedColumn>gathered["y"]).span),
            "sizes": _p3_handle((<_PinnedColumn>gathered["sizes"]).span), "cell": cells}


cdef class _HierRowSlot(_LayerBufferSlot):
    """A native row selection with the live public header available to its writer."""

    def __get__(self, instance, cls):
        if instance is None:
            return self
        raw = self.member.__get__(instance, cls)
        value = _layer_buffer_argument(raw)
        if type(value) is _LayerAlias:
            pin = _hier_index_buffer(value)
            return pin if isinstance(pin, _P3Column) else value.export()
        if type(value) is _PinnedColumn:
            return value.export()
        return value


def hier_row_storage(cls):
    """Install the row slot before deferred joins capture its descriptor."""
    cdef _HierRowSlot slot = _HierRowSlot()
    slot.member = cls.__dict__["_hrows"]
    cls._hrows = slot
    return cls


def hier_present(audit, rows):
    if type(audit) is not P7Rows:
        return audit.present(rows)
    cdef _PinnedColumn selected = audit.present(rows, _native=True)
    return _p3_handle(selected.span)


def hier_choose(rows, keep):
    cdef _PinnedColumn selected = p7_choose(rows, keep, _native=True)
    return _p3_handle(selected.span)


def hier_hole_rows(rows, lo, hi, empty, whole, negate):
    cdef int64_t low = 0, high = 0
    cdef bint invert = False
    if not (empty or whole):
        # The count parser accepts arbitrarily large nonnegative Python integers.
        low = 0 if lo is None else min(lo, INT64_MAX)
        high = 0 if hi is None else min(hi, INT64_MAX)
        invert = negate
    if HierReadView.keeps_zero_holes(low, high, empty, whole, invert):
        return rows
    return port_p3_constant(0, 0, _owned=True)


def hier_size_rows(audit, rows, dx, dy):
    """Return the projected survivors, or None when the whole layer is required."""
    if type(audit) is not P7Rows:
        if not rows.size:
            return rows
        if dx < 0 and dy < 0:
            kept = audit.shrink_survivors(rows, dx, dy)
            if kept.size != rows.size:
                return kept
        return None
    cdef P7Rows native = audit
    cdef _HierColumn r = _p7_word(rows)
    cdef int64_t x = 0, y = 0
    # A growth or empty input never passed its Python integers to the shrink kernel.
    if r.count and dx < 0 and dy < 0:
        x, y = dx, dy
    cdef HierSizeSelection out
    with nogil:
        out = HierReadView.sized(native._rows[0], r.native.words(), r.count, x, y)
    if out.route == HierSizeRoute.Whole:
        return None
    return _p3_handle(out.rows) if r.count else rows


def hier_count_plan(impl, native, rows):
    """The kept rows' placed images when each is its own merged polygon, else None (count by tile)."""
    cdef HierWholeCount out
    cdef _HierColumn ids
    cdef P7Rows packed
    cdef HierMergeAudit core
    if type(native) is not P7Rows or type(impl) is not HierMergeAudit:
        stats = impl.stats()
        return native.images(rows) if stats["twins"] == 0 and stats["ties"] == 0 else None
    packed, core = native, impl
    ids = _p7_word(rows)
    with nogil:
        out = HierReadView.whole_count(core._impl[0], packed._rows[0], ids.native.words(), ids.count)
    return out.images if out.whole else None


def hier_tile_plan(native, rows, d, bint square):
    """``(reach, halo, sloped)`` of a distance check over the kept rows, or None when one is not a rectangle."""
    cdef HierTilePlan out
    cdef _HierColumn ids
    cdef P7Rows packed
    cdef int64_t span = d if type(d) is int and 0 <= d < (1 << 40) else -1
    import math
    if type(native) is P7Rows and span >= 0:
        packed = native
        ids = _p7_word(rows)
        with nogil:
            out = HierReadView.tile_plan(packed._rows[0], ids.native.words(), ids.count, span, square)
        if not out.rectangles:
            return None
        if out.fits:
            return out.reach, out.halo, out.sloped
    if not native.rectangles(rows):
        return None
    reach = 2 * d if square else d
    return reach, reach + 1 + native.max_span(rows), math.isqrt(2 * d * d) + 2 if square else d + 1


def hier_touch_exceeds(impl, native, rows, loose, reach, cap):
    """Whether more than ``cap`` kept-row images touch some loose box grown by ``reach``."""
    cdef _HierColumn ids, boxes
    cdef P7Rows packed
    cdef HierMergeAudit core
    cdef int64_t grow, limit
    cdef bint out
    if type(native) is not P7Rows or type(impl) is not HierMergeAudit:
        found = impl.placed_rows_touching(p7_grown_boxes(loose, reach), native.mask(rows), cap=cap)
        return found.shape[0] > cap
    packed, core = native, impl
    ids = _p7_word(rows)
    grow = reach
    boxes = _p7_box_column(loose)
    limit = cap
    with nogil:
        out = HierReadView.reaches_past(core._impl[0], packed._rows[0], ids.native.words(), ids.count,
                                        boxes.native.words(), boxes.count // 4, grow, limit)
    return out


def hier_route_request(mode):
    """``(mode, seed, priced)`` for the native route gate: a fuzz mode carries its seed; any other is priced."""
    cdef string text
    cdef HierRouteRequest out
    if type(mode) is not str or not mode.isascii():
        return ("fuzz", mode[5:], False) if mode.startswith("fuzz:") else (mode, "0", True)
    text = mode.encode("ascii")
    with nogil:
        out = HierReadView.route_request(text)
    return out.mode.decode("ascii"), out.seed.decode("ascii"), bool(out.priced)


def hier_route_key(layer, datatype):
    """The native gate's layer key of a read's layer and datatype."""
    cdef int64_t key = -1
    first = int(layer)
    second = int(datatype)
    if 0 <= first <= 0xFFFF and 0 <= second <= 0xFFFF:
        key = HierReadView.route_key(first, second)
    return key if key >= 0 else (first << 16) | second


def hier_edge_axes(axes, selector, bint negate):
    """The deferred edge classes left by an angle filter, or None when the filter does not narrow them."""
    cdef int bits, got
    if selector is None:
        return None
    if type(axes) is not frozenset or not axes <= frozenset(("h", "v")):
        if not (selector[2] and selector[3]) or selector[0] not in (0.0, 90.0):
            return None
        axis = frozenset("h" if selector[0] == 0.0 else "v")
        return axes - axis if negate else axes & axis
    bits = (1 if "h" in axes else 0) | (2 if "v" in axes else 0)
    got = HierReadView.narrow_axes(bits, selector[0], bool(selector[2]), bool(selector[3]), negate)
    if got < 0:
        return None
    return frozenset(name for name, bit in (("h", 1), ("v", 2)) if got & bit)


def hier_mask(audit, rows):
    if type(audit) is P7Rows:
        return _p3_handle((<_PinnedColumn>audit.mask(rows, _native=True)).span)
    return audit.mask(rows)


def hier_join_flags(audit, rows, pieces):
    if type(audit) is P7Rows:
        return audit.join_flags(rows, pieces, _native=True)
    return audit.join_flags(rows, [np.asarray(p) for p in pieces])


def hier_split_join(rows, flat, stored):
    """Compact both native membership columns against the same admitted selection."""
    if not isinstance(flat, _PinnedColumn) or not isinstance(stored, _PinnedColumn) or _hier_may_call_python(rows):
        return hier_choose(rows, flat), hier_choose(rows, stored)
    cdef _PinnedColumn a = flat, b = stored
    if a.span.kind() != ColumnKind.Bool or b.span.kind() != ColumnKind.Bool:
        return hier_choose(rows, flat), hier_choose(rows, stored)
    cdef CheckedView project = a.span.view(ColumnKind.Bool, 1, 0, a.span.length())
    cdef CheckedView keep = b.span.view(ColumnKind.Bool, 1, 0, b.span.length())
    if project.stride != 1 or keep.stride != 1:
        return hier_choose(rows, flat), hier_choose(rows, stored)
    cdef _HierColumn ids = _p7_word(rows)
    if project.length != ids.count or keep.length != ids.count:
        raise ValueError("hier selection: mask count differs from rows")
    cdef pair[TypedSpan, TypedSpan] both
    with nogil:
        both = HierReadView.split_join(ids.native.words(), ids.count, <const uint8_t*>project.data,
                                       <const uint8_t*>keep.data)
    return _p3_handle(both.first), _p3_handle(both.second)


def hier_relation_rows(bits, rows, bint words=False):
    """Gather relation bytes at the selection width without widening the whole read."""
    cdef _HierColumn source, ids
    cdef TypedSpan out
    if not _hier_may_call_python(rows) and (
            isinstance(bits, _PinnedColumn) and (<_PinnedColumn>bits).span.kind() == ColumnKind.UInt8
            or type(bits) is np.ndarray and bits.ndim == 1 and bits.dtype == np.uint8):
        source = _p7_admit(bits, _h_byte)
        ids = _p7_word(rows)
        with nogil:
            out = HierReadView.relation_rows(<const uint8_t*>source.native.data, source.count,
                                             ids.native.words(), ids.count, words)
        return _p3_handle(out)
    return hier_take_words(bits, rows)


def hier_take_words(column, rows):
    """Select a word column for a stored command, retaining its native buffer."""
    cdef _PinnedColumn result = p7_take(column, rows, _native=True)
    return _p3_handle(result.span)


def hier_related_rows(audit, theirs, keep, rows, threads, bint touching=False):
    """Relate wound hulls and holes and gather the verdicts in stored row order."""
    cdef HierMergeAudit native
    cdef Region region
    cdef CRingStream rings
    cdef int team
    cdef CheckedView mask
    cdef _PinnedColumn member = None
    cdef vector[uint8_t] bits
    if type(keep) is _P3Column and (<_PinnedColumn>keep).span.kind() == ColumnKind.Bool:
        member = keep
        mask = member.span.view(ColumnKind.Bool, 1, 0, member.span.length())
    if type(audit) is not HierMergeAudit or type(theirs) is not Region or member is None or mask.stride != 1:
        kwargs = {"threads": threads, "wound": True}
        if touching:
            kwargs["touching"] = True
        result = audit.relate_images(*theirs.hull_and_hole_rings(),
                                     keep.export() if isinstance(keep, _P3Column) else keep, **kwargs)
        return hier_relation_rows(result, rows, touching)
    native, region = audit, theirs
    hull_and_hole_rings_from_polygon_set(region._impl.get()[0], rings)
    team = threads
    try:
        with nogil:
            bits = HierReadView.relate(native._impl[0], rings, <const uint8_t*>mask.data,
                                       mask.length, team, touching)
    except (IndexError, RuntimeError) as exc:
        raise ValueError(str(exc)) from exc
    return hier_relation_rows(_p3_handle(take_result(bits)), rows, touching)


def hier_decide(audit, rows, bits, negate, share):
    if type(audit) is not P7Rows:
        return audit.decide(rows, np.asarray(bits, dtype=np.int64), negate=negate, share=share)
    cdef _PinnedColumn kept, flat
    kept, flat, refused = audit.decide(rows, bits, negate=negate, share=share, _native=True)
    return _p3_handle(kept.span), _p3_handle(flat.span), refused
