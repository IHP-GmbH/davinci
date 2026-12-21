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

from cpython.object cimport PyObject, PyObject_IsTrue, PyObject_RichCompareBool, Py_EQ
from libc.stdint cimport uintptr_t
from functools import partial as _diagnostic_partial
from weakref import ref as _diagnostic_ref
from collections import Counter as _DiagnosticCounter


cdef int _diagnostic_truth(PyObject* value) except -1:
    return PyObject_IsTrue(<object>value)


cdef int _diagnostic_equal(PyObject* left, PyObject* right) except -1:
    return PyObject_RichCompareBool(<object>left, <object>right, Py_EQ)


def _flat_clock():
    return diagnostic_clock()


def _flat_rss_mib():
    cdef CMemoryReading reading = resident_reading(_resource_fs_root, False)
    if reading.missing:
        return -1.0
    if reading.text.empty():
        return reading.bytes / 1048576.0
    # statm was opened as ASCII. Keep its exact integer and decoding rules
    # when the field cannot be represented as a native byte count.
    try:
        return int(reading.text.decode("ascii").split()[1]) * (reading.page_size / 1048576.0)
    except (ValueError, IndexError):
        return -1.0


cdef class _OperandReasons:
    cdef void put(self, uintptr_t key, uintptr_t ref, object pin) except *:
        cdef size_t slot
        if self.pins is None:
            self.pins = []
        slot = self.slots.assign(key, ref)
        if slot == <size_t>len(self.pins):
            try:
                self.pins.append(pin)
            except BaseException:
                self.slots.forget(key, ref)
                raise
        else:
            self.pins[slot] = pin

    def forget(self, uintptr_t key, ref):
        cdef size_t slot = self.slots.forget(key, <uintptr_t><PyObject*>ref)
        if slot != <size_t>-1:
            last = self.pins.pop()
            if slot < <size_t>len(self.pins):
                self.pins[slot] = last


cdef class _FlatCommand(_OperandReasons):
    def __cinit__(self, name, receiver):
        self.name = name
        self.receiver = receiver


cdef object _diagnostic_native = object()


cdef class _FlatStatistics:
    def __cinit__(self):
        self.admissions = _OperandReasons()
        self.other_bytes = self.other_seconds = _diagnostic_native

    cdef void sync(self) except *:
        if self.state.sync_process():
            self.other_bytes = self.other_seconds = _diagnostic_native

    def note(self, _FlatCommand current, base, reason, remember):
        cdef uintptr_t key = <uintptr_t><PyObject*>base
        if current is not None:
            current.put(key, 0, reason)
        if remember:
            ref = _diagnostic_ref(base, _diagnostic_partial(self.admissions.forget, key))
            self.admissions.put(key, <uintptr_t><PyObject*>ref, (ref, reason))

    def reason(self, _FlatCommand current, base):
        cdef CDiagnosticReasons* local = NULL
        if current is not None:
            local = &current.slots
        cdef CDiagnosticSlot slot = self.admissions.slots.resolve(local, <uintptr_t><PyObject*>base)
        if slot.local:
            return current.pins[slot.index]
        if slot.index != <size_t>-1:
            ref, reason = self.admissions.pins[slot.index]
            if ref() is base:
                return reason
        return "unknown"

    def start(self, identity, _FlatCommand current, reason, why, force, stored, cells, rss, clock):
        cdef object unknown = "unknown"
        cdef object selected = <object>diagnostic_start_reason(
            <PyObject*>reason, <PyObject*>why, <PyObject*>force, <PyObject*>unknown,
            _diagnostic_truth, _diagnostic_equal)
        return (identity, unknown if current is None else current.name, selected, stored,
                cells, rss(), clock())

    def totals(self):
        self.sync()
        size = self.state.bytes() if self.other_bytes is _diagnostic_native else self.other_bytes
        seconds = self.state.seconds() if self.other_seconds is _diagnostic_native else self.other_seconds
        return self.state.events(), size, seconds

    def record(self, size, elapsed):
        cdef int overflow
        cdef int64_t amount
        self.sync()
        self.state.count_event()
        if self.other_bytes is _diagnostic_native and type(size) is int:
            amount = PyLong_AsLongLongAndOverflow(size, &overflow)
            if overflow or not self.state.add_bytes(amount):
                self.other_bytes = <object>self.state.bytes() + size
        else:
            prior = self.state.bytes() if self.other_bytes is _diagnostic_native else self.other_bytes
            prior += size
            self.other_bytes = prior
        if self.other_seconds is _diagnostic_native and type(elapsed) is float:
            self.state.add_seconds(<double>elapsed)
        else:
            prior = self.state.seconds() if self.other_seconds is _diagnostic_native else self.other_seconds
            prior += elapsed
            self.other_seconds = prior


cdef class _RouteCounts:
    """Ordered command counts and a mapping adapter for legacy counter callers."""

    def __cinit__(self):
        self.counts = _CommandCounts()

    cdef object custom(self):
        if self.foreign is None:
            self.foreign = _DiagnosticCounter(self.counts.snapshot())
            self.counts.totals.clear()
            self.counts.names.clear()
        return self.foreign

    def record(self, name):
        if type(name) is str and self.foreign is None:
            self.counts.record(name)
        else:
            mapping = self.custom()
            mapping[name] += 1

    def __getitem__(self, name):
        if type(name) is str and self.foreign is None:
            return self.counts.totals.lookup((<str>name).encode("utf-8", "surrogatepass"))
        return self.custom()[name]

    def __setitem__(self, name, value):
        if self.foreign is None and type(name) is str and type(value) is int and value == self[name] + 1:
            self.counts.record(name)
        else:
            self.custom()[name] = value

    def pop(self, name, default):
        if self.foreign is None and type(name) is str:
            value = self[name]
            if not value:
                return default
            if self.counts.names[len(self.counts.names) - 1] == name:
                self.counts.totals.undo_insert((<str>name).encode("utf-8", "surrogatepass"))
                self.counts.names.pop()
                return value
        return self.custom().pop(name, default)

    def __len__(self):
        return len(self.counts.names) if self.foreign is None else len(self.foreign)

    def snapshot(self):
        return self.counts.snapshot() if self.foreign is None else dict(self.foreign)

    def __iter__(self):
        return iter(self.snapshot())

    def keys(self):
        return self.snapshot().keys()

    def values(self):
        return self.snapshot().values()

    def items(self):
        return self.snapshot().items()

    def total(self):
        if self.foreign is not None:
            return sum(self.foreign.values())
        return self.counts.totals.total()

    def clear(self):
        self.counts.totals.clear()
        self.counts.names.clear()
        if self.foreign is not None:
            mapping = self.foreign
            mapping.clear()
            if self.foreign is mapping and not mapping:
                self.foreign = None


def _flat_finish_region(region, ticket, elapsed, after, report):
    cdef CDiagnosticCost cost
    if type(region) is not Region or (<Region>region)._impl.get() == NULL:
        return False
    cost = diagnostic_region_cost((<Region>region)._impl)
    report(ticket, cost.rows, cost.points, cost.bytes, elapsed, after)
    return True


def _flat_region_bytes(rows, points):
    cdef int over_rows, over_points
    cdef int64_t r, p, total
    if type(rows) is int and type(points) is int:
        r = PyLong_AsLongLongAndOverflow(rows, &over_rows)
        p = PyLong_AsLongLongAndOverflow(points, &over_points)
        if not (over_rows or over_points) and diagnostic_region_bytes(r, p, total):
            return total
    return 16 * points + 64 * rows


def _flat_host_bytes(x, y, sizes):
    cdef int over_x, over_y, over_sizes
    cdef int64_t a = PyLong_AsLongLongAndOverflow(x, &over_x)
    cdef int64_t b = PyLong_AsLongLongAndOverflow(y, &over_y)
    cdef int64_t c = PyLong_AsLongLongAndOverflow(sizes, &over_sizes)
    cdef int64_t total
    if not (over_x or over_y or over_sizes) and diagnostic_host_bytes(a, b, c, total):
        return total
    return x + y + sizes


def _flat_elapsed(clock, ticket):
    cdef double now
    if clock is not _flat_clock:
        return clock() - ticket[6]
    now = diagnostic_clock()
    started = ticket[6]
    if type(started) is float:
        return now - <double>started
    return <object>now - started


def _reset_route_counts(_RouteCounts routed, _RouteCounts fallen):
    routed.clear()
    fallen.clear()


cdef int _diagnostic_sync_settings() except -1:
    from davinci._runcontext import sync
    sync()
    return 0


cdef class _CommandScope:
    """Thread-owned readings. Interpreter pins keep callback results GC-visible."""

    def enter(self):
        return self.state.enter(_diagnostic_sync_settings)

    def leave(self):
        if not self.state.leave():
            return False
        if self.foreign is not None:
            mapping = self.foreign
            mapping.clear()
            if self.foreign is mapping and not mapping:
                self.foreign = None
        elif self.pins is not None:
            self.pins.clear()
        return True

    cdef void admit_keys(self) except *:
        if self.foreign is None:
            self.foreign = {} if self.pins is None else dict(self.pins)
            self.state.drop_index()
            self.pins = None

    cdef void publish(self, name, value) except *:
        cdef size_t slot
        cdef string word
        if type(name) is not str:
            self.admit_keys()
        if self.foreign is not None:
            self.foreign[name] = value
            return
        word = (<str>name).encode("utf-8", "surrogatepass")
        slot = self.state.find(word)
        if slot != <size_t>-1:
            self.pins[slot] = (self.pins[slot][0], value)
        else:
            if self.pins is None:
                self.pins = []
            self.pins.append((name, value))
            try:
                self.state.append(word)
            except BaseException:
                self.pins.pop()
                raise

    def reading(self, name, read):
        cdef string word
        cdef size_t slot
        if not self.state.active():
            return read()
        if type(name) is not str:
            self.admit_keys()
        try:
            if self.foreign is not None:
                return self.foreign[name]
            word = (<str>name).encode("utf-8", "surrogatepass")
            slot = self.state.find(word)
            if slot != <size_t>-1:
                return self.pins[slot][1]
            raise KeyError(name)
        except KeyError:
            value = read()
            self.publish(name, value)
            return value
