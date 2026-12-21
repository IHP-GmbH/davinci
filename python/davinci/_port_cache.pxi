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
"""Read-region and placement-index caches held under byte budgets."""

from cpython.ref cimport Py_REFCNT
from posix.types cimport pid_t
from posix.unistd cimport getpid as _cache_getpid
from weakref import ref as _cache_weak_ref


def _cache_region_bytes(region):
    """Estimate the memory a merged region holds from its counts.

    A route region reads its native counts; any other object answers through
    its own ``vertex_count`` and ``count``, the vertex count first.
    """
    if type(region) is Region:
        return _p7_region_bytes(region)
    return 16 * int(region.vertex_count()) + 64 * int(region.count())


cdef object _cache_limit(dict module, object name):
    """The limit under ``name`` in the interface module, read now: a number, or what a callable answers."""
    value = module[name]
    if callable(value):
        return value()
    return value


cdef class _CacheLimit(_P7CacheBudget):
    """A running charge that reads its limit from the interface module at each question, after the size is priced."""

    cdef bint keep(self, object size, dict module, object name) except *:
        cdef int64_t n, ceiling
        if self._wide is None:
            n = _p7_native_charge(size)
            if n >= 0:
                ceiling = _p7_native_charge(_cache_limit(module, name))
                if ceiling >= 0:
                    return self._budget.keep_if_fits(n, ceiling)
        total = self._bytes() + size
        if total > _cache_limit(module, name):
            return False
        self._charge(size)
        return True


cdef class _ReadCache


cdef class _DeadRead:
    """The weak-reference callback of one lent record."""

    def __call__(self, ref):
        """Drop the record under the key when ``ref`` is still its reference."""
        record = self._cache._records.get(self._key)
        if record is not None and record[0] is ref:
            self._cache.drop(self._key)


cdef class _ReadCache:
    """Recorded reads, least recently used first, with their regions' sizes and the forgotten ones.

    The order, the record identities and the forgotten set live in native
    books; a record is ``(weak reference, bytes, lent region or None, the pid
    that built it)``. A walk keeps a native cursor over the owners present
    when it began and asks the live book before each step, so what a release
    changed (the budget, the order, a replaced record, a dead owner) decides
    what comes next. The limits, switches and the release of one read's
    region are read from the interface module at each question. A record
    another process built (the parent of a forked worker) is passed over by
    every release here: dropping it would free nothing in this process.
    """

    def __cinit__(self, dict module):
        self._module = module
        self._records = {}
        self._audits = {}

    def keys(self):
        """The recorded reads' keys, least recently used first."""
        cdef vector[CacheSlot] slots = self._regions.slots()
        cdef CacheSlot slot
        keys = []
        for slot in slots:
            keys.append(slot.key)
        return keys

    def record(self, key):
        """The record under ``key``, or None."""
        return self._records.get(key)

    def records(self):
        """``(key, record)`` for every recorded read, least recently used first."""
        cdef vector[CacheSlot] slots = self._regions.slots()
        cdef CacheSlot slot
        rows = []
        for slot in slots:
            rows.append((slot.key, self._records[slot.key]))
        return rows

    def put(self, key, ref, size, lent, pid=None):
        """Record a read as the newest; a key already recorded keeps its place.

        ``pid`` is the process that built the region (this one when None).
        """
        self._regions.assign(key, lent is not None)
        self._records[key] = (ref, size, lent, _cache_getpid() if pid is None else pid)

    def pop(self, key):
        """Forget the record under ``key`` if there is one."""
        if self._regions.erase(key):
            del self._records[key]

    def drop(self, key):
        """Forget the record under ``key``; a key not recorded is an error."""
        if not self._regions.erase(key):
            raise KeyError(key)
        del self._records[key]

    def touch(self, key):
        """Mark the read under ``key`` as used last."""
        if not self._regions.touch(key):
            raise KeyError(key)

    def forgotten_keys(self):
        """The keys of the forgotten reads still held, in the order they were forgotten."""
        cdef vector[CacheSlot] slots = self._forgotten.slots()
        cdef CacheSlot slot
        keys = []
        for slot in slots:
            keys.append(slot.key)
        return keys

    def unforget(self, key):
        """Take ``key`` off the forgotten reads."""
        self._forgotten.erase(key)

    def forget_dead(self, key):
        """A weak-reference callback that drops the record under ``key`` once its read is gone."""
        cdef _DeadRead callback = _DeadRead.__new__(_DeadRead)
        callback._cache = self
        callback._key = key
        return callback

    def held_bytes(self):
        """The bytes of the recorded regions whose read is alive."""
        cdef _CacheLimit total = _CacheLimit()
        cdef vector[CacheSlot] slots = self._regions.slots()
        cdef CacheSlot slot
        for slot in slots:
            record = self._records[slot.key]
            if record[0]() is not None:
                total.charge(record[1])
        return total._bytes()

    def region_read(self, layer):
        """Mark a read's recorded region as used last, and as live."""
        cdef uint64_t key = id(layer)
        record = self._records.get(key)
        if record is not None and record[0]() is layer:
            self._regions.touch(key)
            self._forgotten.erase(key)

    def read_forgotten(self, layer):
        """Release a forgotten read's region now, or as soon as nothing else holds it.

        A region another process built stays (releasing it frees nothing here).
        """
        cdef uint64_t key = id(layer)
        record = self._records.get(key)
        if record is not None and record[0]() is layer and self._module["_RELEASE_FORGOTTEN"][0] \
                and record[3] == _cache_getpid():
            self._forgotten.assign(key, False)
        self.release_forgotten()

    def release_forgotten(self):
        """Release every forgotten read's region that nothing else holds any more."""
        cdef CacheWalk walk
        cdef CacheSlot slot
        if self._forgotten.size() == 0 or not self._module["_RELEASE_REGIONS"][0]:
            return
        walk = CacheWalk(self._forgotten, False)
        while walk.next(slot):
            record = self._records.get(slot.key)
            layer = None if record is None else record[0]()
            if layer is None:
                self._forgotten.erase(slot.key)
                if record is not None:
                    self.drop(slot.key)
                continue
            if record[3] != _cache_getpid():
                self._forgotten.erase(slot.key)  # built by the parent: kept, free here
                continue
            if self._module["_release_region"](layer):
                self._forgotten.erase(slot.key)
                self.drop(slot.key)

    def region_built(self, layer):
        """Record a read's region just built, and release the others past the budget."""
        cdef uint64_t key = id(layer)
        self.pop(key)
        self._forgotten.erase(key)
        self.release_past_budget()
        ref = _cache_weak_ref(layer)
        handle = object.__getattribute__(layer, "_handle")
        self.put(key, ref, self._module["region_bytes"](handle), None)

    def release_past_budget(self):
        """Release recorded regions, least recently used first, until the rest fit the budget.

        The budget is the interface module's ``read_region_budget()``, read
        at each question. Records another process built are passed over.
        """
        cdef CacheWalk walk
        cdef CacheSlot slot
        cdef _CacheLimit held
        cdef pid_t own
        if not self._module["_RELEASE_REGIONS"][0]:
            return
        own = _cache_getpid()
        held = _CacheLimit()
        walk = CacheWalk(self._regions, True)
        while walk.next(slot):
            if not self._regions.current(slot.key, slot.serial):
                continue
            ref, size, lent, pid = self._records[slot.key]
            other = ref()
            if other is None:
                self.drop(slot.key)
                continue
            if pid != own:
                continue
            if held.keep(size, self._module, "read_region_budget"):
                continue
            if lent is not None or self._module["_release_region"](other):
                if self._regions.current(slot.key, slot.serial):
                    self.drop(slot.key)
                continue
            held.charge(size)

    def lend_region(self, layer, region):
        """Record a read's region built for an argument reader, for the next one."""
        cdef uint64_t key
        if not self._module["_LEND_REGIONS"][0]:
            return
        key = id(layer)
        self.pop(key)
        self._forgotten.erase(key)
        self.release_past_budget()
        callback = self.forget_dead(key)
        ref = _cache_weak_ref(layer, callback)
        self.put(key, ref, self._module["region_bytes"](region), region)

    def lent_region(self, layer, touch=True):
        """The region lent for a read, or None; ``touch`` marks it used last."""
        cdef uint64_t key = id(layer)
        record = self._records.get(key)
        if record is None or record[2] is None or record[0]() is not layer:
            return None
        if touch:
            self.touch(key)
        return record[2]

    def take_lent_region(self, layer):
        """Hand a read the region lent for it, no longer recorded as lent, or None."""
        region = self.lent_region(layer, False)
        if region is not None:
            self.drop(id(layer))
        return region

    def release_lent_regions(self):
        """Drop every lent region, oldest first; the bytes released."""
        cdef CacheWalk walk = CacheWalk(self._regions, False)
        cdef vector[CacheSlot] slots = self._regions.slots()
        cdef CacheSlot slot
        cdef _CacheLimit released = _CacheLimit()
        cdef size_t i
        rows = []  # the records present now, in order: freed together when the walk ends
        for i in range(slots.size()):
            rows.append(self._records[slots[i].key])
        i = 0
        while walk.next(slot):
            ref, size, lent, pid = rows[i]
            i += 1
            if lent is not None and pid == _cache_getpid():
                self.drop(slot.key)
                released.charge(size)
        rows = None
        return released._bytes()

    def index_used(self, audit):
        """Mark an audit's index as used last, and release the others past the budget."""
        cdef uint64_t key = id(audit)
        cdef CacheWalk walk
        cdef CacheSlot slot
        cdef _CacheLimit held
        if self._indexes.erase(key):
            del self._audits[key]
        if not self._module["_RELEASE_INDEXES"][0]:
            self._keep_index(key, _cache_weak_ref(audit))
            return
        held = _CacheLimit()
        refs = dict(self._audits)  # the references of the owners present now, as the walk met them
        walk = CacheWalk(self._indexes, True)
        while walk.next(slot):
            other = refs[slot.key]()
            if other is None or not other._impl.index_held:
                self._drop_index(slot.key)
                continue
            size = other._impl.index_bytes()
            if held.keep(size, self._module, "INDEX_BUDGET"):
                continue
            if other._impl.release_index():
                self._drop_index(slot.key)
                continue
            held.charge(size)
        self._keep_index(key, _cache_weak_ref(audit))

    def built_indexes(self):
        """The keys of the audits whose index is recorded, least recently used first."""
        cdef vector[CacheSlot] slots = self._indexes.slots()
        cdef CacheSlot slot
        keys = []
        for slot in slots:
            keys.append(slot.key)
        return keys

    cdef void _keep_index(self, uint64_t key, object ref) except *:
        self._indexes.assign(key, False)
        self._audits[key] = ref

    cdef void _drop_index(self, uint64_t key) except *:
        if not self._indexes.erase(key):
            raise KeyError(key)
        del self._audits[key]


cdef class _KeptParts


cdef class _DeadPart:
    """The weak-reference callback of one kept part."""

    def __call__(self, ref):
        """Drop the record under the key when ``ref`` is still its reference."""
        record = self._parts._records.get(self._key)
        if record is not None and record[0] is ref:
            self._parts.drop(self._key)


cdef class _KeptParts:
    """The merged parts kept on audits, least recently used first: ``(weak reference, bytes)`` by audit id."""

    def __cinit__(self):
        self._records = {}

    def keys(self):
        """The audits' keys, least recently used first."""
        cdef vector[CacheSlot] slots = self._book.slots()
        cdef CacheSlot slot
        keys = []
        for slot in slots:
            keys.append(slot.key)
        return keys

    def count(self):
        """How many parts are recorded."""
        return self._book.size()

    def record(self, key):
        """The record under ``key``, or None."""
        return self._records.get(key)

    def put(self, key, ref, size):
        """Record a part as the newest; a key already recorded moves to the newest place."""
        self._book.erase(key)
        self._book.assign(key, False)
        self._records[key] = (ref, size)

    def drop(self, key):
        """Forget the record under ``key``; a key not recorded is an error."""
        if not self._book.erase(key):
            raise KeyError(key)
        del self._records[key]

    def total(self):
        """The recorded bytes, dead audits included."""
        cdef _CacheLimit total = _CacheLimit()
        cdef vector[CacheSlot] slots = self._book.slots()
        cdef CacheSlot slot
        for slot in slots:
            total.charge(self._records[slot.key][1])
        return total._bytes()

    def forget_dead(self, key):
        """A weak-reference callback that drops the record under ``key`` once its audit is gone."""
        cdef _DeadPart callback = _DeadPart.__new__(_DeadPart)
        callback._parts = self
        callback._key = key
        return callback

    def keep_region(self, audit, region, budget_of):
        """Keep ``region`` on ``audit``; release the least recently used others past ``budget_of()``.

        Each release is one removal from the oldest end followed by the audit's own setter, which may
        touch, keep or drop other parts: the next victim and whether more than one part is kept are read live
        after it; the byte total is summed once and each removed size is subtracted from that running total.
        """
        cdef uint64_t key
        cdef _CacheLimit total
        if audit is None:
            return
        from davinci._cppheld import region_bytes

        key = id(audit)
        audit.part_region = region
        ref = _cache_weak_ref(audit, self.forget_dead(key))
        self.put(key, ref, int(region_bytes(region)))
        total = _CacheLimit()
        for slot_key in self.keys():
            total.charge(self._records[slot_key][1])
        budget = budget_of()
        while total._bytes() > budget and self._book.size() > 1:
            ref, size = self.pop_oldest()
            total.discharge(size)
            held = ref()
            if held is not None:
                held.part_region = None

    def pop_oldest(self):
        """Remove and return the least recently used record."""
        cdef CacheSlot slot
        if not self._book.oldest(slot):
            raise KeyError("dictionary is empty")
        record = self._records.pop(slot.key)
        self._book.erase(slot.key)
        return record

    def kept_region(self, audit):
        """The merged region kept on ``audit``, marked used last, or None."""
        cdef uint64_t key
        cdef CacheSlot slot
        if audit is None:
            return None
        region = getattr(audit, "part_region", None)
        key = id(audit)
        if region is not None and self._book.find(key, slot):
            self._book.touch(key)
        return region


cdef class _CacheSlotHolder:
    """One slot, held by nothing else: the baseline of the reference counts below."""

    def __cinit__(self):
        self.value = object()


cdef Py_ssize_t _cache_slot_references(object owner, object name) except -1:
    # The interpreter's count of a slot's value, read through a local name; a value its slot
    # alone holds gives _cache_sole.
    value = object.__getattribute__(owner, name)
    return Py_REFCNT(value)


cdef Py_ssize_t _cache_sole = _cache_slot_references(_CacheSlotHolder(), "value")


cdef bint _cache_chained(object link, object layer, object set_slot) except *:
    # Whether link names an owner other than itself and the layer; no local holds the owner.
    return (set_slot(link, "_mview") is not None and set_slot(link, "_mview") is not link
            and set_slot(link, "_mview") is not layer)


def _cache_owner_unnamed(layer):
    """Whether a read keeps no merged-view owner, or one no reference names."""
    from davinci.cpproute import CppLayer, _set_slot

    owner = _set_slot(layer, "_mview")
    if owner is None:
        return True
    if not isinstance(owner, CppLayer):
        return False
    lay_id = _set_slot(owner, "_lay_id")
    if lay_id is not None and owner._layout.store.claims(lay_id) > 1:
        return False
    return owner is layer or _cache_owner_unnamed(owner)


def _cache_owner_chain_references(layer, region):
    """The references to a read's region that go with its merged-view owners, or None.

    Each owner's holders are counted BEFORE a local name refers to it: a local is
    one more reference, which the count would read as a holder.
    """
    from davinci.cpproute import _set_slot

    count = 0
    link = layer
    while _cache_chained(link, layer, _set_slot):
        if _cache_slot_references(link, "_mview") > _cache_sole:
            return None
        link = _set_slot(link, "_mview")
        count += int(_set_slot(link, "_handle") is region) + int(_set_slot(link, "_mhandle") is region)
        lay_id = _set_slot(link, "_lay_id")
        if lay_id is not None and _set_slot(link, "_handle") is region \
                and object.__getattribute__(link, "_layout").store.is_reserved(lay_id):
            count += 1
    return count


def _cache_release_region(layer):
    """Drop a read's merged region when nothing but the read holds it; whether it went."""
    get = object.__getattribute__
    if not get(layer, "_valid"):
        return True
    if get(layer, "_handle") is None:
        return True
    if get(layer, "_mhandle") is not None or not _cache_owner_unnamed(layer):
        return False
    chain = _cache_owner_chain_references(layer, get(layer, "_handle"))
    if chain is None:
        return False  # someone holds an owner itself
    if _cache_slot_references(layer, "_handle") > _cache_sole + chain:
        return False
    # the owner goes first: its finaliser hands its claim back to the store,
    # and with the id's last claim the store drops the builder
    object.__setattr__(layer, "_mview", None)
    object.__setattr__(layer, "_handle", None)
    object.__setattr__(layer, "_rings", None)
    return True


def _cache_memory_share(share):
    """The process's memory box over ``share``, read when asked, so the run's own ceiling decides."""
    from davinci.placement import _memory_box_bytes

    return _memory_box_bytes() // share


cdef void _cache_debit(_P7CacheBudget held, object size) except *:
    """Take ``size`` off the running total: natively while it fits, else by an in-place subtract (``total -= size``) that raises the ``-=`` TypeError text for a size that is not a number."""
    cdef int64_t n
    if held._wide is None:
        n = _p7_native_charge(size)
        if n >= 0 and held._budget.discharge(n):
            return
    total = held._bytes()
    total -= size
    held._wide = total


def _cache_keep_cutters(dict module, key, entry, cutters):
    """Keep ``cutters`` in ``entry``; release the least recently used others past the cutter budget.

    ``module`` is the interface module's namespace: ``_cutter_budget``, ``CUTTER_COUNTS`` and
    ``_CUTTERS`` are read from it where they are used, so what a release did to the registry is seen
    by the next step. Cutters larger than the budget alone are counted ``too_large`` and never kept.
    The byte total is summed once over the registry's records, the keys are snapshotted once, oldest
    first, and each step reads the live record under the next key: the protected key and records
    holding no bytes are skipped, the others are debited and lose their cutters (what that drop runs
    can resize, remove or reorder records; a record removed before its turn is a KeyError).
    """
    cdef _P7CacheBudget held
    cdef P7CacheOrder order
    cdef int64_t ceiling
    cdef size_t pos = 0
    size = int(cutters.nbytes())
    budget = module["_cutter_budget"]()
    if size > budget:
        module["CUTTER_COUNTS"]["too_large"] += 1
        entry[1] = False
        return
    module["CUTTER_COUNTS"]["built"] += 1
    entry[1] = cutters
    entry[2] = size
    held = _p7_sum_cache(module["_CUTTERS"].values(), 2, False)
    keys = list(module["_CUTTERS"])
    order = P7CacheOrder(len(keys))
    ceiling = _p7_native_charge(budget)
    while True:
        if held._wide is None and ceiling >= 0:
            if not order.oldest_over(held._budget, ceiling, pos):
                return
        elif not order.oldest(pos) or held._bytes() <= budget:
            return
        other = keys[pos]
        if other == key or not module["_CUTTERS"][other][2]:
            continue
        _cache_debit(held, module["_CUTTERS"][other][2])
        module["_CUTTERS"][other][1:] = [None, 0]


cdef class _CutterBook:
    """An ordered map of argument cutters' records, least recently used first (native order).

    A record is the list ``[weak reference, cutters, bytes]`` the owner changes in place.
    """

    def __cinit__(self):
        self._entries = {}

    def __len__(self):
        return self._book.size()

    def __contains__(self, key):
        return key in self._entries

    def __getitem__(self, key):
        try:
            return self._entries[key]
        except KeyError:
            raise KeyError(key) from None

    def __setitem__(self, key, entry):
        self._book.assign(key, False)
        self._entries[key] = entry

    def __delitem__(self, key):
        if not self._book.erase(key):
            raise KeyError(key)
        del self._entries[key]

    def __iter__(self):
        return iter(self._keys())

    def _keys(self):
        cdef vector[CacheSlot] slots = self._book.slots()
        cdef CacheSlot slot
        keys = []
        for slot in slots:
            keys.append(slot.key)
        return keys

    def keys(self):
        """The keys, least recently used first."""
        return self._keys()

    def values(self):
        """The records, least recently used first."""
        return [self._entries[key] for key in self._keys()]

    def items(self):
        """``(key, record)`` pairs, least recently used first."""
        return [(key, self._entries[key]) for key in self._keys()]

    def get(self, key, default=None):
        """The record under ``key``, or ``default``."""
        return self._entries.get(key, default)

    def move_to_end(self, key):
        """Mark the record under ``key`` as used last."""
        if not self._book.touch(key):
            raise KeyError(key)


cdef class PendingPart:
    """The rows of a read that go flat, projected and merged on first read.

    Built once and shared by every layer that holds it (a view and the
    answers that keep its part as it is). Until then it costs its row list:
    8 B per row that goes flat.
    """

    def __init__(self, like, base, rows, audit=None):
        """A part not built yet.

        ``like`` is the layer whose key the part takes, ``base`` the product read, ``rows`` the int64
        positions of its rows that go flat, and ``audit`` the read's merge audit, on which the merged
        region is kept for every later view of the read (None keeps it on this part only).
        """
        self._like, self._base, self._rows, self._built = like, base, rows, None
        self._audit = audit

    def build(self):
        """The part: every occurrence of the rows placed flat and merged; the same object on every call."""
        if self._built is None:
            from davinci import _cpphier_parts as parts
            from davinci._cpphier import _note_projection
            from davinci.cpproute import CppLayer

            region = parts._kept_region(self._audit)
            if region is None:
                region = parts._projected_region(self._like, self._base, self._rows, why="crossing rows")
                parts._COUNTS["merged"] += 1
                parts._keep_region(self._audit, region)
            else:
                parts._COUNTS["reused"] += 1
            self._built = _note_projection(CppLayer.born("polygon", self._like, region),
                                           self._base, self._rows)
            self._like = self._base = self._rows = self._audit = None
        return self._built


def _cache_projected_rings(base, rows):
    """Stored rows of a deep read, every occurrence placed flat, unmerged: ``(sizes, x, y)``."""
    from davinci import _kernel
    from davinci.cpproute import _host
    from davinci.layer import Layer
    from davinci.placement import _memory_box_bytes, layout_tree
    from davinci.settings import settings

    if isinstance(base, Layer):
        x, y, sizes = _kernel.hier_project_stream(base, rows)
        return sizes, x, y
    get = object.__getattribute__
    owner = _host(get(base, "_polygon_array").cell_trans_id)
    table = {"x": _host(get(base, "_x")), "y": _host(get(base, "_y")),
             "starts": _host(get(base, "_offsets"))[:-1], "sizes": _host(get(base, "_sizes")),
             "cell": owner, "owner": owner}
    got = _kernel.p7_gather(table, rows)
    threads = int(settings.threads) if settings.threads is not None else 0
    return layout_tree(base._layout).project(got["x"], got["y"], got["starts"], got["sizes"],
                                             got["owner"], threads=threads, budget=_memory_box_bytes())


def _cache_projected_region(like, base, rows, why=None, log=True):
    """Stored rows of a deep read, projected flat and merged."""
    from davinci import _kernel, _flatlog
    from davinci import _cpphier_parts as parts
    from davinci.cpproute import _key, _sync_threads

    _sync_threads()
    if rows.size == 0:
        return _kernel.Region.empty(_key(like))
    ticket = _flatlog.start(like, why, stored_rows=int(rows.size), force_reason=why is not None) if log else None
    flat_sizes, x, y = parts._projected_rings(base, rows)
    region = _kernel.Region.from_spans(_key(like), x, y, flat_sizes, clockwise=True)
    _flatlog.finish(ticket, region)
    return region


def _cache_view_region(view):
    """Build and log a hierarchical subset's whole flat fallback."""
    from davinci import _flatlog
    from davinci import _cpphier_parts as parts
    from davinci.cpproute import region_of

    if view._hrows is None and view._hwhole is not None:
        return region_of(view._hwhole)
    rows = view._hier_rows()
    ticket = _flatlog.start(view, stored_rows=int(rows.size))
    region = parts._projected_region(view, view._hbase, rows, log=False)
    if view._hpart is not None:
        part = region_of(view._hpart)
        if not part.is_empty():
            region = part if region.is_empty() else region.join_apart(part)
    _flatlog.finish(ticket, region)
    return region
