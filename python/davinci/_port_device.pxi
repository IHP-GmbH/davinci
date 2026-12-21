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

from cpython.object cimport PyObject_Call
from cpython.long cimport PyLong_AsLongLongAndOverflow


cdef object _lane_operand_edges(object mine, object theirs):
    cdef CPolygonSet* other = NULL
    if type(mine) is Region and (theirs is None or type(theirs) is Region):
        if theirs is not None:
            other = (<Region>theirs)._impl.get()
        return CLanePolicy.operand_edges((<Region>mine)._impl.get()[0], other)
    # Foreign region adapters supply their own count and addition protocols.
    edges = mine.vertex_count()
    if theirs is not None:
        edges += theirs.vertex_count()
    return edges


cdef class _CommandCounts:
    def __cinit__(self):
        self.names = []

    cdef void record(self, object key, cppbool occurred=True) except *:
        cdef string word
        cdef size_t index
        if self.foreign is None and type(key) is str:
            word = (<str>key).encode("utf-8", "surrogatepass")
            index = self.totals.record(word, occurred)
            if index == <size_t>len(self.names):
                # Keep the original public key object for dictionary exports.
                try:
                    self.names.append(key)
                except BaseException:
                    self.totals.undo_insert(word)
                    raise
            return
        if not occurred:
            return
        if self.foreign is None:
            # A caller-defined command name can compare equal to any earlier
            # key or change its hash. Keep its public mapping intact so a
            # snapshot copies the cached keys without invoking callbacks.
            self.foreign = self.snapshot()
        self.foreign[key] = self.foreign.get(key, 0) + 1

    cdef dict snapshot(self):
        cdef size_t index
        if self.foreign is not None:
            return self.foreign.copy()
        return {key: self.totals.get(index) for index, key in enumerate(self.names)}


cdef class _LanePolicy:
    """Lane setup and per-command accounting for this interpreter."""

    def __cinit__(self):
        self._answered = _CommandCounts()
        self._fallback = _CommandCounts()

    cdef void _record(self, object where, bint answered) except *:
        if answered:
            self._answered.record(where)
        else:
            self._fallback.record(where)

    def counts(self, bint answered):
        """Export an independent dictionary in first-call order."""
        if answered:
            return self._answered.snapshot()
        return self._fallback.snapshot()

    def begin_setup(self):
        return bool(self.state.begin_setup())

    def operand_edges(self, mine, theirs):
        return _lane_operand_edges(mine, theirs)

    def wants_device(self, mine, theirs, pool, threshold, ready):
        cdef CPolygonSet* other = NULL
        cdef DistanceOffer offer
        cdef int overflow
        cdef int64_t minimum
        if (type(mine) is Region and (theirs is None or type(theirs) is Region)
                and type(threshold) is int and type(pool) is str):
            minimum = PyLong_AsLongLongAndOverflow(threshold, &overflow)
            if not overflow:
                if theirs is not None:
                    other = (<Region>theirs)._impl.get()
                offer = CLanePolicy.distance_offer((<Region>mine)._impl.get()[0], other,
                                                   minimum, _lane_pool_code(pool))
                if offer == DistanceOffer.CheckLane:
                    return ready("space")
                return offer == DistanceOffer.HostFallback
        if _lane_operand_edges(mine, theirs) < threshold:
            return False
        if theirs is not None or pool != "self":
            return True
        return ready("space")

    def request(self, count, threshold, bint nets, ready, budget):
        cdef int count_over, threshold_over
        cdef int64_t n, t, minimum
        if threshold is None:
            return 0, 0
        if type(count) is int and type(threshold) is int:
            n = PyLong_AsLongLongAndOverflow(count, &count_over)
            t = PyLong_AsLongLongAndOverflow(threshold, &threshold_over)
            if not count_over and not threshold_over:
                minimum = CLanePolicy.request_minimum(n, t, nets)
                if minimum and ready("nets" if nets else "space"):
                    return budget(), minimum
                return 0, 0
        # Oversized counts and foreign scalars retain Python comparison and
        # conversion order, including a budget error before int(threshold).
        if count < threshold or (nets and count == 0) or not ready("nets" if nets else "space"):
            return 0, 0
        return budget(), max(int(threshold), 1)

    def pass_space(self, hp, call, options):
        budget, minimum = options
        cdef cppbool offered = not (budget == 0)
        cdef cppbool answered
        result = _lane_submit(offered, answered, _space_call, hp, call, budget, minimum, offered)
        if answered:
            self._record("space", True)
        return result

    def pass_enclosed(self, hp, call, options):
        budget, minimum = options
        cdef cppbool offered = not (budget == 0)
        cdef cppbool answered
        result = _lane_submit(offered, answered, _enclosed_call, hp, call, budget, minimum, offered)
        if answered:
            self._record("enclosed", True)
        return result

    def note_nets(self, stats):
        self._answered.record("nets", bool(stats.get("device_joins", 0)))

    def device_pairs(self, where, plan, mine, theirs, wide, ready, budget, cppbool owned):
        if not _lane_admit_pairs(theirs is not None, plan, ready, _lane_self, _space_ready):
            self._record(where, False)
            return None
        cdef cppbool answered
        result = _lane_submit_pairs(True, answered, _pairs_call, mine, theirs, plan, wide, budget, owned)
        self._record(where, answered)
        return result


cdef int _lane_pool_code(str pool):
    # the pool as the native checks name it: 0 two-layer, 1 self, 2 own polygon
    return 1 if pool == "self" else (2 if pool == "intra" else 0)


cdef int _lane_self(object plan) except -1:
    # the pools the lane takes on one layer: 1 self, 2 own polygon (width, notch), else 0
    pool = plan.pool
    return 1 if pool == "self" else (2 if pool == "intra" else 0)


cdef int _space_ready(object ready) except -1:
    return bool(ready("space"))


cdef object _space_call(object hp, object call, object budget, object minimum, cppbool offered):
    if type(call) is not tuple:
        from davinci._cppgpu import _call_arguments
        options = {"lane_budget": budget, "lane_min_edges": minimum} if offered else {}
        return _call_arguments(hp.space, call, options)
    if offered:
        return hp.space(*call, lane_budget=budget, lane_min_edges=minimum)
    return hp.space(*call)


cdef object _enclosed_call(object hp, object call, object budget, object minimum, cppbool offered):
    if offered:
        return hp.enclosed(*call, lane_budget=budget, lane_min_edges=minimum)
    return hp.enclosed(*call)


cdef object _pairs_call(object mine, object theirs, object plan, object wide, object budget, cppbool owned):
    method = mine.distance_pairs
    args = (theirs, plan.subject_faces, plan.partner_faces, plan.pool, plan.d,
            False, plan.different_polygons, plan.metric, plan.angle, plan.zero_distance,
            plan.min_projection, plan.max_projection, plan.shielded, plan.whole_edges, wide)
    limit = budget()
    modes = plan.rect_modes
    if owned and type(mine) is Region:
        return _owned_lane_pairs(mine, plan, *args, lane_budget=limit, rect_modes=modes)
    return method(*args, lane_budget=limit, rect_modes=modes)


def _owned_lane_pairs(Region mine not None, plan, Region other, str subject_faces,
                      str partner_faces, str pool, int64_t d, bint inclusive,
                      bint different_polygons, str metric, double angle_limit, str zero_distance,
                      int64_t min_projection, int64_t max_projection, bint shielded, bint whole_edges,
                      bint wide, int64_t lane_budget, unsigned int rect_modes):
    return mine._distance_result(
        plan, other, subject_faces, partner_faces, pool, d, inclusive, different_polygons,
        metric, angle_limit, zero_distance, min_projection, max_projection, shielded,
        whole_edges, wide, True, True, 8388608, "any", None, None, lane_budget, rect_modes, False)


def _lane_budget_bytes(free):
    cdef int overflow
    cdef object value = int(free)
    cdef int64_t available = PyLong_AsLongLongAndOverflow(value, &overflow)
    if overflow > 0:
        return value // 2
    return CLanePolicy.budget_bytes(available)


cdef object _lane_pair_owner(CPairColumns& columns, bint wide, object symmetric):
    cdef vector[uint8_t] flags
    flags.assign(columns.rows(), bool(symmetric))
    return _p4_adopt_pairs(<CP4PairColumns&>columns, flags, wide)


cdef int _lane_decimal_char(unsigned point) noexcept:
    return Py_UNICODE_ISDECIMAL(point)


cdef object _lane_probe_budget(token):
    cdef _BudgetOwner owner
    try:
        from davinci import machine
        budget = machine.resources(gpu="on", gpu_devices=(token,))
    except Exception:
        return None
    if isinstance(budget, _BudgetOwner) and type(budget) is machine.ResourceBudget:
        owner = budget
        if (owner._export is _unexported and owner._source.get() != NULL and
                (owner._sections is None or "devices" not in owner._sections)):
            return owner
    # Snapshots exposed to the caller can have edited keys or usable flags.
    return [str(d["key"]) for d in budget.usable_devices if str(d.get("key", "")).startswith("pci:")]


def _device_probe_keys(token):
    budget = _lane_probe_budget(token)
    if not isinstance(budget, _BudgetOwner):
        return [] if budget is None else budget
    cdef vector[string] keys = lane_probe_keys((<_BudgetOwner>budget)._budget)
    return [key.decode("utf-8", "replace") for key in keys]


cdef object _lane_resolved_words(token):
    budget = _lane_probe_budget(token)
    if not isinstance(budget, _BudgetOwner):
        return budget
    # All PCI keys for this token cross as one setting string.
    joined = lane_probe_selector((<_BudgetOwner>budget)._budget).decode("utf-8", "replace")
    return (joined,) if joined else ()


cdef object _foreign_lane_word(token):
    # str subclasses can supply both strip() and lower(). Preserve the user
    # protocols and regex diagnostics when strip() returns a foreign object.
    import re
    lowered = token.lower()
    if not token:
        return None, False
    if re.fullmatch(r"\d+:\d+", token) or lowered.startswith("pci:"):
        return token, False
    view = re.fullmatch(r"opencl:(\d+)[.:](\d+)", lowered)
    if view:
        return f"{view.group(1)}:{view.group(2)}", False
    return token, (token.isdigit() and len(token) <= 2) or ":" in lowered


def _device_lane_selector(devices, resolve, native_resolver):
    cdef CLaneWord parsed
    cdef object converted, token
    cdef bint probe
    words = []
    for word in devices:
        converted = str(word)
        token = converted.strip()
        if type(token) is str:
            if not token:
                continue
            parsed = lane_selector_word(token.encode("utf-8", "surrogatepass"),
                                        len(token) <= 2 and token.isdigit(), _lane_decimal_char)
            probe = parsed.probe
            if not probe:
                words.append(parsed.text.decode("utf-8", "surrogatepass"))
        else:
            literal, probe = _foreign_lane_word(token)
            if not probe and literal is not None:
                words.append(literal)
        if probe:
            keys = _lane_resolved_words(token) if native_resolver else resolve(token)
            words.extend(keys if keys else [f"unresolved:{token}"])
    # User-supplied resolvers may return non-strings. The join reports these
    # only after subsequent inputs and resolver calls have completed.
    return ",".join(words) or None


cdef object _invoke_route(object method, object args, object kwargs):
    if type(args) is tuple and type(kwargs) is dict:
        return PyObject_Call(method, args, (<dict>kwargs).copy())
    from davinci._cppgpu import _call_arguments
    return _call_arguments(method, args, kwargs)


def _call_on_route_host(method, args, kwargs):
    """Read layout metadata before entering the host-only scope."""
    layout = getattr(getattr(method, "__self__", None), "_layout", None)
    if layout is not None:
        run_context_width(getattr(layout, "coord_width", "int32"))
    return _host_scope_call(_invoke_route, method, args, kwargs)
