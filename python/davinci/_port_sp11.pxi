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
import logging as _sp11_logging


def _sp11_availability():
    host = _sp10_os.cpu_count() or 1
    process_count = getattr(_sp10_os, "process_cpu_count", None)
    process = (process_count() or 1) if process_count is not None else host
    return sp11_available(host, process, _sp10_cpus().size())


def _sp11_free_bytes(parent):
    cdef string raw, available
    cdef int fd, error = 0
    parent, encoded, fd = _sp10_path_arg(parent)
    if encoded is None:
        st = _sp10_os.statvfs(parent)
        return st.f_bavail * st.f_frsize
    raw = encoded
    with nogil:
        available = sp11_free(raw, fd, fd != -1, error)
    if error:
        raise OSError(error, _sp10_os.strerror(error), parent)
    return int(available, 16)


def _sp11_write_probe(int fd, int64_t byte_count, int64_t block_size):
    cdef SP11Storage s
    with nogil:
        s = sp11_write_probe(fd, byte_count, block_size, NULL, NULL)
    if s.error:
        raise OSError(s.error, _sp10_os.strerror(s.error))
    return s.write_ns, s.sync_ns


cdef dict _sp11_storage(const SP11Storage& s):
    if not s.reason.empty():
        return {"ok": False, "reason": s.reason.decode("ascii"), "device": s.device}
    return {"ok": True, "bytes": s.bytes, "write_ns": s.write_ns, "sync_ns": s.sync_ns,
            "durable_bytes_s": int(s.rate, 16), "device": s.device}


cdef int _sp11_sync(void* context, int fd, string& reason) noexcept with gil:
    try:
        (<tuple>context)[0](fd)
        return 0
    except OSError as exc:
        reason = f"io_error:{exc.errno}".encode("ascii")
        return 0
    except BaseException as exc:
        (<tuple>context)[1].append(exc)
    return -1


def _sp11_destination(path, byte_count, reserve, sync=None):
    cdef uint64_t device
    parent, device = _sp10_parent_device(path)
    cdef string directory = _sp10_os.fsencode(parent)
    cdef bint bytes_parent = isinstance(parent, bytes)
    cdef string size = _p8_integer(byte_count)
    cdef string floor = _p8_integer(reserve)
    cdef SP11Storage s
    cdef int error = 0
    cdef SP11Sync callback = NULL
    cdef object context = (sync, [])
    cdef void* address = <void*>context
    if sync is not None:
        callback = _sp11_sync
    if byte_count < 1:
        size = b"0"
    with nogil:
        s = sp11_destination(directory, device, size, floor, bytes_parent, callback, address, error)
    _sp11_cleanup(s)
    if context[1]:
        raise context[1][0]
    _sp11_parent_error(error, parent)
    result = _sp11_storage(s)
    if result["ok"]:
        result["bytes"] = byte_count
    return result


cdef void _sp11_cleanup(const SP11Storage& s) except *:
    if s.cleanup_error:
        message = _sp10_os.strerror(s.cleanup_error)
        if not s.cleanup_path.empty():
            raise OSError(s.cleanup_error, message, _sp10_os.fsdecode(s.cleanup_path))
        raise OSError(s.cleanup_error, message)


cdef void _sp11_parent_error(int error, parent) except *:
    if error == -1:
        raise TypeError("Can't mix bytes and non-bytes in path components.")
    if error:
        raise OSError(error, _sp10_os.strerror(error), parent)


cdef dict _sp11_format_export(const P8FormatMeasurements& measured, int64_t items):
    samples, medians = {}, {}
    cdef size_t i
    for i in range(measured.widths.size()):
        width = measured.widths[i]
        samples[width] = measured.samples[i]
        medians[width] = measured.medians[i]
    return {"items": items, "bytes": measured.bytes, "median_ns": medians, "samples_ns": samples}


def _sp11_measure_formatter(widths, int64_t items, probe=None):
    cdef vector[int64_t] candidates
    cdef P8Column column
    cdef list keep = []
    if isinstance(widths, _PinnedColumn):
        column = _p8_column(widths, keep)
        with nogil:
            candidates = calibration_candidates(column)
    else:
        candidates = widths
    cdef SP11Probe callback = NULL
    if probe is not None:
        callback = _p8_format_probe
    cdef object context = (probe, [])
    cdef void* address = <void*>context
    cdef P8FormatMeasurements measured
    with nogil:
        measured = sp11_formatter(candidates, items, callback, address)
    if not measured.ok:
        raise context[1][0]
    return _sp11_format_export(measured, items)


cdef object _sp11_export(const shared_ptr[SP10Record]& ptr):
    cdef SP10Record* record = ptr.get()
    if not record.disk_json.empty():
        result = _sp10_json.loads(record.disk_json.decode("utf-8"))
        del result["_key"]
        return result
    user = <object>record.user_setting.get() if record.user_setting else int(record.user_hex, 16)
    return {"threads": record.width, "cap": record.cap, "available": record.available,
            "user_cap": user, "runtime_cap": int(record.runtime_hex, 16),
            "cache_hit": False, "cache_scope": "persistent", "storage": _sp11_storage(record.storage),
            "formatter": _sp11_format_export(record.formatted, record.items), "tolerance_percent": 5}


cdef class _SP11Calibration:
    def export(self):
        result = _sp11_export(self.decision.record)
        if self.decision.hit:
            result["cache_hit"] = True
        return result


cdef int _sp11_admit_items(void* context, int64_t& items) noexcept with gil:
    try:
        items = (<tuple>context)[0]
        return 0
    except BaseException as exc:
        (<tuple>context)[1].append(exc)
        return -1


def _sp11_decide(path, threads, runtime_cap, items, module, bint native=False, probe=None, sync=None):
    cdef SP11Request q
    q.available = _sp11_availability()
    runtime = int(runtime_cap)
    q.user_hex = _p8_integer(threads)
    q.runtime_hex = _p8_integer(runtime)
    parent = _sp10_identity(path, threads, runtime_cap, module, &q.key)
    q.parent = _sp10_os.fsencode(parent)
    q.bytes_parent = isinstance(parent, bytes)
    q.runtime_decimal = str(runtime).encode("ascii")
    if type(threads) is int:
        q.user_json = str(threads).encode("ascii")
    else:
        # Keep the original interface scalar, including integer subclasses, on process hits.
        q.user_setting = store_exporter_pin(threads)
        try:
            q.user_json = _sp10_json.dumps(threads).encode()
        except (TypeError, ValueError):
            pass
    cdef list errors = []
    cdef object sync_context = (sync, errors)
    if sync is not None:
        q.sync = _sp11_sync
        q.sync_context = <void*>sync_context
    cdef object item_context = (items, errors)
    cdef object probe_context = (probe, errors)
    cdef void* errors_ptr = <void*>errors
    cdef void* items_ptr = <void*>item_context
    cdef void* probe_ptr = <void*>probe_context
    cdef SP11Probe callback = NULL
    if probe is not None:
        callback = _p8_format_probe
    cdef _SP11Calibration decision = _SP11Calibration.__new__(_SP11Calibration)
    with nogil:
        decision.decision = sp11_calibrate(_sp10_state.cache, q, _sp10_decode, errors_ptr, _sp11_admit_items,
                                           items_ptr, callback, probe_ptr)
    if decision.decision.record:
        _sp11_cleanup(decision.decision.record.get().storage)
    if errors:
        raise errors[0]
    _sp11_parent_error(decision.decision.parent_error, parent)
    cdef SP10Record* r = decision.decision.record.get()
    if not decision.decision.hit:
        reason = r.storage.reason.decode("ascii") or "ok"
        _sp11_logging.getLogger("davinci").info(
            "report: calibrated LYRDB formatter at %d threads (cap %d, destination probe %s)",
            r.width, r.cap, reason)
    if native:
        return pinned_column_v1(decision, sp11_width_span(decision.decision.record, <int>int(r.width_hex, 16)))
    return decision.export()
