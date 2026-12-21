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

from time import perf_counter as _resource_clock


_HEAP_TRIM_FLOOR = c_heap_trim_floor
_HEAP_MIN_COMMAND_S = c_heap_min_command_s
_resource_fs_root = b""
_heap_logger = logging.getLogger("davinci.heap")


cdef object _heap_report(CHeapTrim event):
    if event.ran:
        _heap_logger.debug("heap trim: %d MiB resident, %d MiB released in %.1f ms",
                           event.resident >> 20, event.released >> 20, event.seconds * 1e3)
    return event.released


cdef class _HeapResources:
    """Process-local heap accounting, optionally measured from a recorded process."""

    def __cinit__(self, samples=None, baseline=0):
        if samples is not None:
            self._state.use_samples(samples, baseline)

    @property
    def baseline(self):
        return self._state.baseline()

    @property
    def reads(self):
        return self._state.reads()

    @property
    def trim_calls(self):
        return self._state.trim_calls()

    def resident_bytes(self):
        cdef CMemoryReading reading
        if self._state.sampled():
            return self._state.resident_bytes(_resource_fs_root)
        reading = resident_reading(_resource_fs_root, True)
        value = _export_resident(reading, True)
        return 0 if value is None else value

    def stats(self):
        cdef CHeapStatistics stats = self._state.stats()
        return {"trims": stats.trims, "released": stats.released, "seconds": stats.seconds}

    def release(self, floor):
        cdef string root = _resource_fs_root
        cdef int overflow
        cdef int64_t threshold, resident
        if floor is None:
            return _heap_report(self._state.release(root, c_heap_trim_floor))
        if type(floor) is int:
            threshold = PyLong_AsLongLongAndOverflow(floor, &overflow)
            if not overflow:
                return _heap_report(self._state.release(root, threshold))
        elif type(floor) is float:
            return _heap_report(self._state.release(root, <double>floor))
        # Admit arbitrary rich-comparison operands after the baseline takes its reading.
        resident = self._state.resident_bytes(root)
        if self._state.growth(resident) < floor:
            return 0
        return _heap_report(self._state.trim(root, resident))

    def after_command(self, started):
        if type(started) is float:
            return _heap_report(self._state.after_command(_resource_fs_root, <double>started))
        if _resource_clock() - started < _HEAP_MIN_COMMAND_S:
            return 0
        return _heap_report(self._state.release(_resource_fs_root, c_heap_trim_floor))


cdef object _resource_file_text(const string& raw):
    # Apply the universal newlines of the text-mode procfs and cgroup readers.
    return raw.decode().replace("\r\n", "\n").replace("\r", "\n")


cdef int _resource_decode_cgroup(const string& membership, string& suffix, cppbool strict) except -1:
    try:
        text = _resource_file_text(membership)
        path = text.rsplit(":", 1)[-1].strip()
        if "\x00" in path:
            raise ValueError("embedded null byte")
        suffix = path.encode()
    except ValueError:
        if strict:
            raise
        return 1
    return 0


def _host_free_bytes():
    """Read the live host and cgroup allowance in bytes."""
    cdef CHostFreeReading reading = c_resource_host_free(_resource_fs_root, _resource_decode_cgroup)
    if not reading.extended:
        return reading.bytes
    # int() supplies Python's full integer syntax and errors for non-kernel spellings.
    ceiling = _resource_file_text(reading.ceiling).strip()
    if ceiling == "max" or not reading.has_current:
        return reading.bytes
    used = int(_resource_file_text(reading.current).strip())
    limit = int(ceiling)
    return c_resource_wide_allowance(_signed_byte_string(limit), _signed_byte_string(used), reading.bytes)


cdef object _unexported = object()


cdef class _ProbeContext:
    def __cinit__(self):
        self.overrides = {}

    cdef void _admit_custom_keys(self) except *:
        # User-supplied option objects can compare equal to earlier built-in keys.
        cdef vector[string] ordered = self.cache.keys_in_order()
        cdef size_t slot
        restored = {}
        for slot in range(ordered.size()):
            accelerators, calibrate, mode, directory, options = json.loads(ordered[slot].decode("utf-8", "surrogatepass"))
            key = (accelerators, calibrate, mode, directory, tuple(tuple(option) for option in options))
            restored[key] = slot
        self.custom_keys = restored


cdef _ProbeContext _run_profiles = _ProbeContext()


def _clear_child_profiles():
    """Install a fresh mutex and cache even if another thread was probing at fork."""
    global _run_profiles
    _run_profiles = _ProbeContext()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_clear_child_profiles)


cdef class _ResourceSnapshot:
    def __cinit__(self):
        self._export = _unexported

    cdef void _import(self, text) except *:
        # Validate at construction, retaining an immutable copy until an explicit export.
        # The original byte encoding can be UTF-8, UTF-16 or UTF-32 with or without a BOM.
        json.loads(text)
        if isinstance(text, str):
            self._document = str.encode(text, "utf-8", "surrogatepass")
        else:
            self._document = bytes(memoryview(text))
        self._export = _unexported
        self._sections = None

    cdef object _load(self):
        return json.loads(<bytes>self._document)

    @property
    def data(self):
        if self._export is _unexported:
            snapshot = self._load()
            if self._sections is not None:
                snapshot.update(self._sections)
                self._sections = None
            self._export = snapshot
        return self._export

    @data.setter
    def data(self, value):
        self._export = value
        self._sections = None

    cdef object _load_section(self, key):
        return self.data[key]

    def _section(self, key):
        if self._export is not _unexported:
            return self._export[key]
        if self._sections is not None and key in self._sections:
            return self._sections[key]
        section = self._load_section(key)
        if self._export is _unexported:
            if self._sections is None:
                self._sections = {}
            self._sections[key] = section
        return section

    def __reduce_ex__(self, protocol):
        from copyreg import __newobj__
        if isinstance(self, _ProfileOwner):
            slots = {"data": self.data, "json": self.json, "log_line": self.log_line}
        else:
            slots = {"data": self.data, "log_lines": self.log_lines}
        return __newobj__, (type(self),), (getattr(self, "__dict__", None), slots)

    def __setstate__(self, state):
        attributes, slots = state
        if attributes:
            self.__dict__.update(attributes)
        self.data = slots["data"]
        if isinstance(self, _ProfileOwner):
            self.json, self.log_line = slots["json"], slots["log_line"]
        else:
            self.log_lines = slots["log_lines"]


cdef class _ProfileOwner(_ResourceSnapshot):
    def _import_record(self, text, line):
        self.json = text
        self._import(text)
        self._profile.reset()
        self.log_line = line

    @property
    def json(self):
        if self._public_json is _unexported:
            if self._cached_json is None:
                self._cached_json = self._document.decode(errors="replace")
            return self._cached_json
        return self._public_json

    @json.setter
    def json(self, value):
        self._public_json = value
        self._parsed_input.reset()
        if (self._cache_identity.get() != NULL and
                _run_profiles.cache.find(self._slot).get() == self._cache_identity.get()):
            _run_profiles.overrides[self._slot] = value

    cdef object _load(self):
        if self._profile.get() != NULL:
            return json.loads(self._document.decode(errors="replace"))
        return _ResourceSnapshot._load(self)

    cdef object _load_section(self, key):
        if self._profile.get() == NULL:
            return _ResourceSnapshot._load_section(self, key)
        return json.loads(profile_section_json(deref(self._profile), key.encode()).decode(errors="replace"))

    def _threads(self):
        if self._export is _unexported and self._profile.get() != NULL:
            return profile_threads(deref(self._profile))
        return self.data["cpu"]["usable_threads"]

    def _usable_bytes(self):
        if self._export is _unexported and self._profile.get() != NULL:
            return profile_bytes(deref(self._profile))
        return self.data["memory"]["usable_bytes"]

    def _cache_path(self):
        if self._export is _unexported and self._profile.get() != NULL:
            return profile_cache_path(deref(self._profile)).decode(errors="replace")
        return self.data["cache_path"]


cdef class _BudgetOwner(_ResourceSnapshot):
    def _import_record(self, text, lines):
        self._import(text)
        self._source.reset()
        self._public_lines = lines

    cdef object _load(self):
        if self._source.get() != NULL:
            return json.loads(c_budget_json(self._budget).decode(errors="replace"))
        return _ResourceSnapshot._load(self)

    cdef object _load_section(self, key):
        if self._source.get() == NULL:
            return _ResourceSnapshot._load_section(self, key)
        return json.loads(budget_section_json(self._budget, key.encode()).decode(errors="replace"))

    @property
    def log_lines(self):
        if self._public_lines is _unexported:
            self._public_lines = c_resource_log_lines(deref(self._source), self._budget).decode(errors="replace")
        return self._public_lines

    @log_lines.setter
    def log_lines(self, lines):
        self._public_lines = lines

    def _threads(self):
        if self._export is _unexported and self._source.get() != NULL:
            return budget_threads(self._budget)
        return self.data["threads"]

    def _plan_bytes(self):
        if self._export is _unexported and self._source.get() != NULL:
            return budget_bytes(self._budget)
        return self.data["plan_bytes"]

    def _gpu_on(self):
        if self._export is _unexported and self._source.get() != NULL:
            return bool(budget_gpu(self._budget))
        return self.data["gpu_on"]

    def _usable_devices(self):
        from operator import itemgetter
        cdef vector[size_t] positions
        if (self._export is _unexported and self._source.get() != NULL and
                (self._sections is None or "devices" not in self._sections)):
            positions = usable_positions(self._budget)
            devices = self._section("devices")
            return gather_device_snapshot(devices, positions)
        # User-created or already exported dictionaries may have been edited.
        return list(filter(itemgetter("usable"), self._section("devices")))


def _profile_argument(profile, cls):
    """Use the typed record until a caller explicitly replaces its JSON input."""
    cdef _ProfileOwner owner
    if type(profile) is cls and isinstance(profile, _ProfileOwner):
        owner = profile
        if owner._profile.get() != NULL and owner._public_json is _unexported:
            return owner
        if type(owner._public_json) is str:
            return owner, owner._public_json
    return (profile.json,)


cdef shared_ptr[CMachineProfile] _parse_profile_argument(source) except *:
    cdef shared_ptr[CMachineProfile] result = shared_ptr[CMachineProfile](new CMachineProfile())
    result.get()[0] = _profile_from(source)
    return result


cdef CProbeOptions _cold_options(accelerators, calibrate, cache_mode, cache_dir, version, testing):
    cdef CProbeOptions options
    # Let the original binding reject unknown or multiply supplied switches.
    if not testing.keys() <= {"calibrate_cpu_devices", "disabled_apis", "library_overrides", "fs_root",
                              "affinity_override", "calibration_bytes"}:
        machine_probe(accelerators=accelerators, calibrate=calibrate, cache_mode=cache_mode,
                      cache_dir=cache_dir, engine_version=version, **testing)
    options.accelerators = bool(accelerators)
    options.calibrate = bool(calibrate)
    options.calibrate_cpu_devices = bool(testing.get("calibrate_cpu_devices", False))
    options.cache_mode = str(cache_mode).encode()
    options.cache_dir = str(cache_dir).encode()
    options.engine_version = str(version).encode()
    options.disabled_apis = _text_list(testing.get("disabled_apis", ()))
    options.library_overrides = _text_list(testing.get("library_overrides", ()))
    options.fs_root = str(testing.get("fs_root", "")).encode()
    options.affinity_override = int(testing.get("affinity_override", 0))
    options.calibration_bytes = int(testing.get("calibration_bytes", 128 << 20))
    return options


def _owned_probe(cls, key, accelerators, calibrate, cache_mode, cache_dir, version, refresh, testing):
    cdef CProbeOptions options
    cdef _ProfileOwner profile = cls.__new__(cls)
    if profile is None:
        raise TypeError("expected a machine profile owner")
    cdef _ProbeContext context = _run_profiles
    cdef shared_ptr[CMachineProfile] held
    cdef string line, native_key
    cdef Py_ssize_t slot = -1
    cdef bint ordinary
    with nogil:
        context.cache.lock()
    try:
        force = bool(refresh)
        ordinary = (context.custom_keys is None and type(cache_mode) is str and type(cache_dir) is str and
                    all(type(name) is str and type(value) is str for name, value in key[4]))
        if ordinary:
            native_key = json.dumps(key, ensure_ascii=False, separators=(",", ":")).encode("utf-8", "surrogatepass")
            if not force:
                slot = context.cache.lookup_key(native_key)
        else:
            if context.custom_keys is None:
                context._admit_custom_keys()
            if not force:
                slot = context.custom_keys.get(key, -1)
        if slot >= 0:
            held = context.cache.find(slot)
        if held.get() != NULL:
            if slot in context.overrides:
                held = _parse_profile_argument(context.overrides[slot])
            options.fs_root = str(testing.get("fs_root", "")).encode()
            options.affinity_override = int(testing.get("affinity_override", 0))
        else:
            options = _cold_options(accelerators, calibrate, cache_mode, cache_dir, version, testing)
        with nogil:
            profile._profile = run_probe(held, options, profile._document, line)
        profile._public_json = _unexported
        profile.log_line = line.decode(errors="replace")
        if ordinary:
            profile._slot = context.cache.intern_key(native_key)
        else:
            profile._slot = context.custom_keys.setdefault(key, len(context.custom_keys))
        context.cache.publish(profile._slot, profile._profile)
        profile._cache_identity = profile._profile
        context.overrides.pop(profile._slot, None)
    finally:
        context.cache.unlock()
    return profile


cdef shared_ptr[CMachineProfile] _resolved_input(source) except *:
    cdef shared_ptr[CMachineProfile] profile
    if isinstance(source, _ProfileOwner):
        profile = (<_ProfileOwner>source)._profile
        if profile.get() == NULL:
            raise ValueError("expected an initialized machine profile")
        return profile
    cdef _ProfileOwner owner
    if len(source) == 2:
        owner, text = source
        if owner is None:
            raise TypeError("expected a machine profile owner")
        if owner._public_json is text and owner._parsed_input.get() != NULL:
            return owner._parsed_input
        profile = _parse_profile_argument(text)
        if owner._public_json is text:
            owner._parsed_input = profile
        return profile
    return _parse_profile_argument(source[0])


cdef CResourceRequest _resource_request(max_threads, max_memory_gb, gpu, gpu_devices, max_gpu_memory_gb):
    cdef CResourceRequest request
    request.max_threads = int(max_threads or 0)
    request.max_memory_gb = float(max_memory_gb or 0.0)
    request.gpu = str(gpu or "auto").encode()
    request.gpu_devices = _text_list(gpu_devices)
    request.max_gpu_memory_gb = float(max_gpu_memory_gb or 0.0)
    return request


def _owned_budget(cls, source, max_threads, max_memory_gb, gpu, gpu_devices, max_gpu_memory_gb):
    cdef _BudgetOwner result = cls.__new__(cls)
    if result is None:
        raise TypeError("expected a resource budget owner")
    result._source = _resolved_input(source)
    cdef CResourceRequest request = _resource_request(max_threads, max_memory_gb, gpu, gpu_devices, max_gpu_memory_gb)
    with nogil:
        result._budget = owned_plan_resources(deref(result._source), request)
    result._public_lines = _unexported
    return result


def _owned_run_plan(source, int tables, max_threads, max_memory_gb, gpu, gpu_devices, max_gpu_memory_gb):
    # the run's plan (machine::plan_run) of the profile under the request, as a dict
    cdef shared_ptr[CMachineProfile] profile = _resolved_input(source)
    cdef CResourceRequest request = _resource_request(max_threads, max_memory_gb, gpu, gpu_devices, max_gpu_memory_gb)
    cdef string text
    with nogil:
        text = c_run_plan_json(c_plan_run(deref(profile), request, tables))
    return json.loads(text.decode(errors="replace"))


def _run_plan_of_facts(int threads, int cores, int64_t plan_bytes, gpu, gpu_route, int64_t gpu_bytes,
                       int gpu_compute_units, npus, int tables):
    # the plan's rule over explicit facts (machine::plan_run(RunFacts)): for the tests' machines
    cdef CRunFacts facts
    facts.threads = threads
    facts.cores = cores
    facts.plan_bytes = plan_bytes
    facts.gpu = str(gpu).encode()
    facts.gpu_route = str(gpu_route).encode()
    facts.gpu_bytes = gpu_bytes
    facts.gpu_compute_units = gpu_compute_units
    for name in npus:  # loop-ok: the NPUs' names
        facts.npus.push_back(str(name).encode())
    cdef string text
    with nogil:
        text = c_run_plan_json(c_plan_run_of_facts(facts, tables))
    return json.loads(text.decode(errors="replace"))


def _owned_router(source, max_threads, max_memory_gb, gpu, gpu_devices, max_gpu_memory_gb,
                  calibrate, scale, cache_path, blas_libraries):
    cdef shared_ptr[CMachineProfile] profile = _resolved_input(source)
    cdef CResourceRequest request = _resource_request(max_threads, max_memory_gb, gpu, gpu_devices, max_gpu_memory_gb)
    cdef CRouterOptions options
    options.calibrate = bool(calibrate)
    options.scale = float(scale)
    options.cache_path = os.fsencode(cache_path)
    options.blas_libraries = _text_list(blas_libraries)
    cdef MathRouter router = MathRouter.__new__(MathRouter)
    with nogil:
        router.budget = owned_plan_resources(deref(profile), request)
        router.router = owned_make_router(deref(profile), router.budget, options)
    router.router.get().set_call_grant(budget_threads(router.budget), 0)
    return router


from libc.math cimport isfinite


cdef string _signed_byte_string(value):
    # One sign bit beyond the magnitude, including a single zero byte for zero.
    return value.to_bytes((value.bit_length() + 8) // 8, "little", signed=True)


cdef object _export_resident(CMemoryReading& reading, bint binary=False):
    if reading.missing:
        return None
    if reading.text.empty():
        return reading.bytes
    # Admit non-ASCII text and unbounded decimal page counts with the public decoder.
    try:
        fields = (<bytes>reading.text).split() if binary else reading.text.decode().split()
        pages = int(fields[1])
    except (IndexError, ValueError):
        return None
    return int.from_bytes(<bytes>wide_page_bytes(_signed_byte_string(pages), reading.page_size),
                          "little", signed=True)


def _resource_rss_bytes():
    """Read the second text field of the live process record."""
    cdef CMemoryReading reading = resident_reading(_resource_fs_root, False)
    return _export_resident(reading)


def _resource_headroom(settings, reader):
    """Apply the ceiling in effect after the resident reading completes."""
    cdef CMemoryReading reading
    cdef double limit
    cdef int overflow
    cdef int64_t resident_word
    if reader is None:
        reading = resident_reading(_resource_fs_root, False)
        resident = _export_resident(reading)
    else:
        resident = reader()
    if resident is None:
        return None
    ceiling = settings.max_memory_gb
    if type(resident) is not int or type(ceiling) is not float:
        # Overridden settings and readers retain their public numeric protocol.
        return max(0, int(ceiling * (1 << 30)) - resident)
    limit = ceiling_bytes(ceiling)
    resident_word = PyLong_AsLongLongAndOverflow(resident, &overflow)
    if not overflow and -(2.0 ** 63) <= limit < 2.0 ** 63:
        return remaining_bytes(limit, resident_word)
    return int.from_bytes(<bytes>wide_remaining(_signed_byte_string(int(limit)),
                                               _signed_byte_string(resident)), "little")


def _resource_memory_box():
    """Measure physical memory and the current cgroup's hard limit."""
    cdef CMemoryReading reading = memory_box(_resource_fs_root, _resource_decode_cgroup)
    if not reading.text.empty():
        try:
            # Unusual text limits may exceed a native word, including negative limits.
            limit = int(_resource_file_text(reading.text).strip())
            return min(reading.bytes, limit)
        except ValueError:
            pass
    return reading.bytes


def _resource_cap_memory(box, ceiling):
    """Apply the active run's configured ceiling to the measured box."""
    if ceiling is None:
        return box
    cdef double limit = ceiling_bytes(ceiling)
    if not isfinite(limit) or limit < 0:
        return min(box, int(limit))
    cdef int overflow
    cdef int64_t value = PyLong_AsLongLongAndOverflow(box, &overflow)
    if overflow:
        return box  # Only a negative cgroup limit can lie outside the physical box.
    return cap_memory(value, limit)


cdef object _forms_profile_path(profile, cls):
    if type(profile) is cls:
        return profile._cache_path()
    return profile.data["cache_path"]


def _owned_router_cache(profile, cls, settings, gpu, scale, _BudgetOwner owner not None):
    if not _forms_profile_path(profile, cls) or settings.machine_probe == "skip":
        return ""
    from hashlib import sha1
    cdef string key = forms_cache_key(owner._budget, json.dumps(gpu).encode(), json.dumps(scale).encode())
    path = _forms_profile_path(profile, cls).replace(".json", "-forms-" + sha1(<bytes>key).hexdigest()[:12] + ".json")
    cdef int error
    if settings.machine_probe == "measure":
        try:
            filename = os.fsencode(path)
        except ValueError:
            return path  # exists() treats unrepresentable paths as missing.
        if b"\x00" not in filename:
            error = remove_forms_cache(filename)
            if error:
                raise OSError(error, os.strerror(error), path)
    return path
