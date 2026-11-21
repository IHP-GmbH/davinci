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

from libcpp.map cimport map
from libcpp.utility cimport pair
from libc.stdint cimport INT64_MAX

cdef extern from "bridge/distance.hpp" namespace "davinci::bridge":
    cdef cppclass CP4PairColumns "davinci::bridge::PairColumns":
        CP4PairColumns()
        void allocate(int64_t, cppbool) except +
        void* data()
        void* release()
        int64_t rows()
    void p4_net_pairs "davinci::bridge::region_distance_pairs"(
        CPolygonSet&, CPolygonSet*, CCompareOp, const CP4Options&, cppbool,
        CP4PairColumns&, const vector[int64_t]*, const vector[int64_t]*,
        vector[int64_t]*) except + nogil


cdef extern from "port/p4/distance.hpp" namespace "davinci::port::p4":
    vector[int64_t] p4_deep_edge_rows "davinci::port::p4::deep_edge_rows"(
        const CResolvePlan64&, const vector[int64_t]&, const vector[int64_t]&,
        const vector[int64_t]&, const vector[int64_t]&, const vector[int64_t]&,
        const vector[int64_t]&, const vector[double]&, const vector[double]&,
        const vector[int64_t]&, const vector[int64_t]&, uint64_t) except + nogil
    cdef cppclass CP4NetRings "davinci::port::p4::NetRings":
        vector[int64_t] x, y, sizes, labels
    vector[int64_t] p4_local_net_scope "davinci::port::p4::local_net_scope"(
        const vector[int64_t]&, const vector[int64_t]&, const vector[int64_t]&) except + nogil
    cppbool p4_row_net_frames "davinci::port::p4::row_net_frames"(
        const CResolvePlan64&, const vector[int64_t]&, const vector[int64_t]&,
        const vector[int64_t]&, const vector[int64_t]&, const vector[int64_t]&,
        vector[int64_t]&) except + nogil
    unique_ptr[CPolygonSet] p4_merge_net_rings "davinci::port::p4::merge_net_rings"(
        uint32_t, const vector[int64_t]&, const vector[int64_t]&, const vector[int64_t]&,
        const vector[int64_t]&, vector[int64_t]&) except + nogil
    int64_t p4_net_merge_calls "davinci::port::p4::net_merge_calls"()
    int64_t p4_projection_frame_count "davinci::port::p4::projection_frame_count"()
    CP4NetRings p4_local_net_rings "davinci::port::p4::local_net_rings"(
        const CResolvePlan64&, const vector[int64_t]&, const vector[int64_t]&,
        const vector[int64_t]&, const vector[int64_t]&, const vector[int64_t]&,
        const vector[double]&, const vector[double]&, const vector[int64_t]&,
        const vector[int64_t]&, const vector[int64_t]&, const vector[int64_t]&,
        uint64_t, cppbool, int64_t, int64_t) except + nogil
    vector[int64_t] p4_expression "davinci::port::p4::expression"(
        CPolygonSet&, CPolygonSet*, CP4Options, int64_t, int64_t,
        cppbool, cppbool, cppbool, const vector[int64_t]&, const vector[int64_t]&) except + nogil
    vector[int64_t] p4_distance_rows "davinci::port::p4::distance_rows"(
        const int64_t*, int64_t, int64_t, int64_t, cppbool) except + nogil
    vector[int64_t] p4_edge_expression "davinci::port::p4::edge_expression"(
        CEdgeSet&, CEdgeSet*, CP4Options, int64_t, int64_t, cppbool, cppbool) except + nogil
    cppbool p4_top_net_labels "davinci::port::p4::top_net_labels"(
        const vector[int64_t]&, const vector[int64_t]&, int64_t) except + nogil
    cppbool p4_singleton_net_labels "davinci::port::p4::singleton_net_labels"(
        const vector[int64_t]&, const vector[int64_t]&, const vector[int64_t]&) except + nogil

cdef extern from "checks/distance_checks.hpp" namespace "davinci::checks":
    cdef cppclass CP4Options "davinci::checks::CheckOptions":
        CP4Options()
        CFacingSide subject_faces
        CFacingSide partner_faces
        int pool
        double rule_dbu
        cppbool different_polygons
        CMetric metric
        double angle_limit_deg
        CZeroDistance zero_distance
        int64_t min_proj_dbu
        int64_t max_proj_dbu
        cppbool with_shielding
        cppbool whole_edges
        unsigned int rect_modes
        CNetMatch net_match

cdef CP4Options _p4_options(object plan):
    cdef CP4Options out
    out.subject_faces = <CFacingSide><int>_FACING[plan.subject_faces]
    out.partner_faces = <CFacingSide><int>_FACING[plan.partner_faces]
    out.pool = _POOLS[plan.pool]
    out.different_polygons = plan.different_polygons
    out.metric = <CMetric><int>_METRICS[plan.metric]
    out.angle_limit_deg = plan.angle
    out.zero_distance = <CZeroDistance><int>_ZERO_DISTANCE[plan.zero_distance]
    out.min_proj_dbu = plan.min_projection
    out.max_proj_dbu = plan.max_projection
    out.with_shielding = plan.shielded
    out.whole_edges = plan.whole_edges
    out.rect_modes = plan.rect_modes
    out.net_match = <CNetMatch><int>_NET_MATCH[plan.net_match]
    return out


cdef CResolvePlan64 _p4_projection_plan(dict plan, list keep):
    """Bind placement columns, retaining their views for the compiled call."""
    cdef int64_t dummy = 0
    cdef CResolvePlan64 p
    p.n_cells = int(plan["n_cells"])
    p.top = int(plan["top"])
    p.n_single = len(plan["s_parent"])
    p.s_parent = _i64_ptr(plan["s_parent"], keep, &dummy)
    p.s_ref_cell = _i64_ptr(plan["s_ref_cell"], keep, &dummy)
    p.s_ref_ct = _i64_ptr(plan["s_ref_ct"], keep, &dummy)
    p.s_dx = _i64_ptr(plan["s_dx"], keep, &dummy)
    p.s_dy = _i64_ptr(plan["s_dy"], keep, &dummy)
    p.n_array = len(plan["a_parent"])
    p.a_parent = _i64_ptr(plan["a_parent"], keep, &dummy)
    p.a_ref_cell = _i64_ptr(plan["a_ref_cell"], keep, &dummy)
    p.a_ref_ct = _i64_ptr(plan["a_ref_ct"], keep, &dummy)
    p.a_x = _i64_ptr(plan["a_x"], keep, &dummy)
    p.a_y = _i64_ptr(plan["a_y"], keep, &dummy)
    p.a_cols = _i64_ptr(plan["a_cols"], keep, &dummy)
    p.a_rows = _i64_ptr(plan["a_rows"], keep, &dummy)
    p.a_csx = _i64_ptr(plan["a_csx"], keep, &dummy)
    p.a_csy = _i64_ptr(plan["a_csy"], keep, &dummy)
    p.a_rsx = _i64_ptr(plan["a_rsx"], keep, &dummy)
    p.a_rsy = _i64_ptr(plan["a_rsy"], keep, &dummy)
    return p


def port_p4_project_edges(dict plan, array, variants, selected, uint64_t budget):
    """Project directed edge columns through a checked orthogonal placement plan."""
    from davinci.cpproute import _host

    cdef vector[int64_t] x1, y1, x2, y2, ids, owners, cells, copies, mirrors, rows
    cdef vector[double] angles, magnifications
    _fill64(x1, _host(array.x1))
    _fill64(y1, _host(array.y1))
    _fill64(x2, _host(array.x2))
    _fill64(y2, _host(array.y2))
    column = _host(variants)
    if selected is not None:
        _fill64(ids, _host(selected))
        column = _p4_take_buffer(column, ids)
    _fill64(owners, column)
    _fill64(cells, plan["cell_of"])
    _fill64(copies, plan["_flat_multiplicity"])
    _fill64(mirrors, plan["ct_mirror"])
    cdef const double[::1] av = np.ascontiguousarray(plan["ct_angle"], dtype=np.float64)
    cdef const double[::1] mv = np.ascontiguousarray(plan["ct_mag"], dtype=np.float64)
    if av.shape[0]:
        angles.assign(&av[0], &av[0] + av.shape[0])
    if mv.shape[0]:
        magnifications.assign(&mv[0], &mv[0] + mv.shape[0])
    cdef list keep = []
    cdef CResolvePlan64 p = _p4_projection_plan(plan, keep)
    with nogil:
        rows = p4_deep_edge_rows(p, x1, y1, x2, y2, owners, cells, angles,
                                 magnifications, mirrors, copies, budget)
    return _copy64(rows).reshape(-1, 4)


def port_p4_local_scope(dict plan, columns, nets, other_columns=None, other_nets=None):
    """Prove one owner per label over both operands and return scope and stride."""
    from davinci.cpproute import _host

    cdef vector[int64_t] owners, cells, labels, scope, extra
    _fill64(owners, _host(columns[3]))
    _fill64(cells, plan["cell_of"])
    _fill64(labels, _host(nets))
    if other_columns is not None:
        _fill64(extra, _host(other_columns[3]))
        owners.insert(owners.end(), extra.begin(), extra.end())
        _fill64(extra, _host(other_nets))
        labels.insert(labels.end(), extra.begin(), extra.end())
    with nogil:
        scope = p4_local_net_scope(owners, cells, labels)
    return None if scope.size() != 2 else (scope[0], scope[1])


def port_p4_row_net_frames(dict plan, columns, nets, frames, other_columns=None, other_nets=None):
    """Prove one owner and one relative placement for each reused net label."""
    from davinci.cpproute import _host

    cdef vector[int64_t] owners, cells, labels, resolved, copies, extra, result
    _fill64(owners, _host(columns[3]))
    _fill64(labels, _host(nets))
    if other_columns is not None:
        _fill64(extra, _host(other_columns[3]))
        owners.insert(owners.end(), extra.begin(), extra.end())
        _fill64(extra, _host(other_nets))
        labels.insert(labels.end(), extra.begin(), extra.end())
    _fill64(cells, plan["cell_of"])
    _fill64(copies, plan["_flat_multiplicity"])
    _fill64(resolved, _host(frames))
    cdef list keep = []
    cdef CResolvePlan64 p = _p4_projection_plan(plan, keep)
    cdef cppbool valid
    with nogil:
        valid = p4_row_net_frames(p, owners, cells, labels, resolved, copies, result)
    return _copy64(result) if valid else None


def port_p4_local_net_rings(dict plan, columns, nets, frames, uint64_t budget, bint narrow=False,
                          int64_t scope_cell=-1, int64_t label_stride=0):
    """Project row-local net frames with deterministic shared occurrence labels."""
    from davinci.cpproute import _host

    x, y, sizes, owners = columns
    cdef vector[int64_t] vx, vy, counts, owned, labels, resolved, cells, copies, mirrors
    cdef vector[double] angles, magnifications
    _fill64(vx, _host(x))
    _fill64(vy, _host(y))
    _fill64(counts, _host(sizes))
    _fill64(owned, _host(owners))
    _fill64(labels, _host(nets))
    if frames is not None:
        _fill64(resolved, _host(frames))
    _fill64(cells, plan["cell_of"])
    _fill64(copies, plan["_flat_multiplicity"])
    _fill64(mirrors, plan["ct_mirror"])
    cdef const double[::1] av = np.ascontiguousarray(plan["ct_angle"], dtype=np.float64)
    cdef const double[::1] mv = np.ascontiguousarray(plan["ct_mag"], dtype=np.float64)
    if av.shape[0]:
        angles.assign(&av[0], &av[0] + av.shape[0])
    if mv.shape[0]:
        magnifications.assign(&mv[0], &mv[0] + mv.shape[0])
    cdef list keep = []
    cdef CResolvePlan64 p = _p4_projection_plan(plan, keep)
    cdef CP4NetRings result
    with nogil:
        result = p4_local_net_rings(p, vx, vy, counts, owned, cells, angles,
            magnifications, mirrors, copies, labels, resolved, budget, narrow, scope_cell, label_stride)
    return _copy64(result.x), _copy64(result.y), _copy64(result.sizes), _copy64(result.labels)


def port_p4_net_pairs(Region subject, Region partner, plan, subject_nets, partner_nets, bint wide):
    """Run a whole-column check and optionally copy each marker's subject net."""
    cdef CP4Options opts = _p4_options(plan)
    opts.rule_dbu = plan.d
    cdef CPolygonSet* other = NULL
    cdef CP4PairColumns columns
    cdef vector[int64_t] mine, theirs, labels
    cdef vector[int64_t]* copied = &labels if plan.copy_props else NULL
    _fill64(mine, subject_nets)
    if partner is not None:
        other = partner._impl.get()
        _fill64(theirs, partner_nets)
    with nogil:
        p4_net_pairs(subject._impl.get()[0], other, <CCompareOp>0, opts, wide,
                     columns, &mine, &theirs, copied)
    return (_owned_columns(columns.release(), columns.rows(), wide),
            None if copied == NULL else _copy64(labels))


def port_p4_merge_net_rings(uint32_t key, x, y, sizes, nets):
    """Merge whole ring columns by net while retaining boundaries between labels."""
    cdef vector[int64_t] vx, vy, counts, labels, polygon_labels
    cdef unique_ptr[CPolygonSet] region
    _fill64(vx, x)
    _fill64(vy, y)
    _fill64(counts, sizes)
    _fill64(labels, nets)
    with nogil:
        region = p4_merge_net_rings(key, vx, vy, counts, labels, polygon_labels)
    return Region.wrap(move(region), key), _copy64(polygon_labels)


def port_p4_net_merge_calls():
    """Return the merge-engine calls the per-net merge made since load -- scaling tests."""
    return p4_net_merge_calls()


def port_p4_projection_frames():
    """Return the placement-walk frames the deep edge projection visited since load -- scaling tests."""
    return p4_projection_frame_count()


def port_p4_top_nets(nets, frames, int64_t top):
    """Prove every row's label names a net resolved in the top cell."""
    cdef vector[int64_t] labels, cells
    cdef cppbool valid
    _fill64(labels, nets)
    _fill64(cells, frames)
    with nogil:
        valid = p4_top_net_labels(labels, cells, top)
    return bool(valid)


def port_p4_singleton_nets(nets, frames, multiplicity):
    """Prove each net's resolution cell has exactly one placed occurrence."""
    cdef vector[int64_t] labels, cells, copies
    cdef cppbool valid
    _fill64(labels, nets)
    _fill64(cells, frames)
    _fill64(copies, multiplicity)
    with nogil:
        valid = p4_singleton_net_labels(labels, cells, copies)
    return bool(valid)


def port_p4_net_columns(layer):
    """Read row handles and gather a reference's variants in compiled code."""
    base = layer._refbase()
    array = layer._polygon_array if base is None else base.polygon_array
    if array is None or array.cell_trans_id is None:
        return None
    owners = array.cell_trans_id
    owners = np.asarray(owners.cpu() if hasattr(owners, "cpu") else owners)
    cdef vector[int64_t] rows
    if base is not None:
        selected = layer._index_ref
        _fill64(rows, selected.cpu() if hasattr(selected, "cpu") else selected)
        owners = _p4_take_buffer(owners, rows)
    x, y, sizes, _offsets = layer._host_row_vertices()
    if len(sizes) != len(owners):
        raise ValueError("net projection: owners must align with stored rows")
    return x, y, sizes, owners


def port_p4_project_net_rings(tree, columns, nets, uint64_t budget):
    """Project top-resolved net carriers and gather labels by native source row."""
    x, y, sizes, owners = columns
    cdef const int64_t[::1] counts = np.ascontiguousarray(sizes, dtype=np.int64)
    cdef int64_t n = counts.shape[0], r
    starts = np.empty(n, dtype=np.int64)
    cdef int64_t[::1] offsets = starts
    cdef int64_t at = 0
    with nogil:
        for r in range(n):
            if counts[r] < 0 or at > INT64_MAX - counts[r]:
                raise ValueError("net projection: invalid ring sizes")
            offsets[r] = at
            at += counts[r]
    projected = tree.expand(x, y, starts, sizes, owners, with_source=True,
                            threads=1, budget=budget, host=True)
    cdef vector[int64_t] rows
    _fill64(rows, projected[3])
    return projected[1], projected[2], projected[0], _p4_take_buffer(nets, rows)


def port_p4_expression(Region subject, Region partner, plan,
                       int64_t below, int64_t start, bint mode_or,
                       bint both_edges, subject_nets=None, partner_nets=None):
    """Evaluate two bounds over the same native edge streams."""
    cdef CP4Options opts = _p4_options(plan)
    cdef CPolygonSet* other = NULL
    cdef vector[int64_t] out, mine, theirs
    cdef bint copy_props = plan.copy_props
    if subject_nets is not None:
        _fill64(mine, subject_nets)
    if partner_nets is not None:
        _fill64(theirs, partner_nets)
    if partner is not None:
        other = partner._impl.get()
    with nogil:
        out = p4_expression(subject._impl.get()[0], other, opts,
                            below, start, mode_or, both_edges, copy_props, mine, theirs)
    return _copy64(out).reshape(-1, 4)


def port_p4_edge_expression(Edges subject, Edges partner, plan,
                            int64_t below, int64_t start, bint mode_or, bint both_edges):
    """Evaluate edge-collection bounds on one merged native scanner stream."""
    cdef CP4Options opts = _p4_options(plan)
    cdef CEdgeSet* other = NULL
    cdef vector[int64_t] out
    if partner is not None:
        other = partner._impl.get()
    with nogil:
        out = p4_edge_expression(subject._impl.get()[0], other, opts,
                                 below, start, mode_or, both_edges)
    return _copy64(out).reshape(-1, 4)


def port_p4_distance_filter(array, int64_t lo, int64_t hi, bint negate, nets=None, properties=None):
    """Filter whole pair columns and symmetry in compiled loops."""
    names = ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2")
    cols = np.ascontiguousarray(tuple(getattr(array, n) for n in names), dtype=np.int64)
    cdef bint no_symmetry = array.symmetric is None
    sym = np.empty(0, dtype=np.uint8) if no_symmetry else np.ascontiguousarray(array.symmetric, dtype=np.uint8)
    cdef const int64_t[:, ::1] values = cols
    cdef const uint8_t[::1] flags = sym
    cdef int64_t n = cols.shape[1]
    cdef int64_t dummy = 0
    cdef const int64_t* ptr = &values[0, 0] if n else &dummy
    cdef vector[int64_t] rows
    with nogil:
        rows = p4_distance_rows(ptr, n, lo, hi, negate)
    cdef int64_t k = rows.size(), i, c
    cdef bint wide = np.dtype(array.dtype) == np.dtype("int64")
    cdef CP4PairColumns result
    result.allocate(k, wide)
    cdef int64_t* wide_values = <int64_t*>result.data()
    cdef int32_t* narrow_values = <int32_t*>result.data()
    symmetric = np.empty(k, dtype=np.bool_)
    cdef uint8_t[::1] sy = symmetric.view(np.uint8)
    with nogil:
        for i in range(k):
            for c in range(8):
                if wide:
                    wide_values[c*k+i] = values[c, rows[i]]
                else:
                    narrow_values[c*k+i] = <int32_t>values[c, rows[i]]
            sy[i] = 0 if no_symmetry else flags[rows[i]]
    selected_nets = None if nets is None else _p4_take_buffer(nets, rows)
    selected_props = {}
    if properties is not None:
        for key, column in properties.items():
            selected_props[key] = _p4_take_property(column, rows)
    return _owned_columns(result.release(), k, wide), symmetric, selected_nets, selected_props


cdef extern from "port/p4/expressions.hpp" namespace "davinci::port::p4":
    cdef cppclass CP4Column "davinci::port::p4::Column":
        CP4Column()
        vector[double] numbers
        vector[string] strings
        vector[uint8_t] present
        cppbool text
        void number(double)
        void string(const string&)
        void missing()
        size_t size()
    cdef cppclass CP4Program "davinci::port::p4::Program":
        CP4Program()
        CP4Program(int64_t)
        int add(const string&, const string&, const string&, const vector[int]&, const CP4Column&)
        void input(const string&, const CP4Column&) except +
        CP4Column run(int) except + nogil
        map[string, CP4Column] written
        map[string, CP4Column] locals
        vector[uint8_t] skipped

cdef CP4Column _p4_vm_value(object value):
    cdef CP4Column out
    cdef int64_t i
    cdef const double[::1] numbers
    if value is None:
        out.missing()
    elif isinstance(value, str):
        out.string(value.encode("utf-8"))
    elif isinstance(value, (int, float, bool, np.number)):
        out.number(float(value))
    else:
        values = np.asarray(value)
        if values.ndim == 0:
            return _p4_vm_value(values.item())
        if values.dtype.kind in "biuf":
            numbers = np.ascontiguousarray(values, dtype=np.float64)
            for i in range(numbers.shape[0]):
                out.number(numbers[i])
        else:
            out.text = True
            for i in range(len(values)):
                if values[i] is None:
                    out.missing()
                elif isinstance(values[i], str):
                    out.string(values[i].encode("utf-8"))
                else:
                    raise ValueError("a string property contains an unsupported value")
    return out

cdef object _p4_vm_output(const CP4Column& value, bint scalar=True):
    cdef size_t i, n = value.size()
    cdef double[::1] numbers
    if n == 1 and scalar:
        if value.text:
            if value.present[0] == 2:
                return value.numbers[0]
            return value.strings[0].decode("utf-8") if value.present[0] else None
        return value.numbers[0]
    if value.text:
        out = np.empty(n, dtype=object)
        for i in range(n):
            if value.present[i] == 2:
                out[i] = value.numbers[i]
            else:
                out[i] = value.strings[i].decode("utf-8") if value.present[i] else None
    else:
        out = np.empty(n, dtype=np.float64)
        numbers = out
        for i in range(n):
            numbers[i] = value.numbers[i]
    return out

cdef int _p4_vm_input(CP4Program& program, object name, object value):
    cdef CP4Column column = _p4_vm_value(value)
    cdef vector[int] children
    cdef string key = name.encode("utf-8")
    program.input(key, column)
    return program.add(b"input", b"", key, children, CP4Column())

cdef int _p4_vm_node(CP4Program& program, object node, object ctx, set local_names) except -1:
    from davinci import expressions as ex
    cdef vector[int] children
    cdef CP4Column column
    cdef string kind = node[0].encode("utf-8"), name = b"", op = b""
    tag = node[0]
    if tag in ("num", "str"):
        column = _p4_vm_value(node[1])
        kind = b"const"
    elif tag == "attr":
        return _p4_vm_input(program, "@shape:" + ex._spell(node), ex._attr(node, ctx))
    elif tag == "name":
        name = node[1].encode("utf-8")
        if node[1] not in local_names:
            if node[1] in ctx.locals:
                program.input(name, _p4_vm_value(ctx.locals[node[1]]))
            elif node[1] in ctx.variables:
                program.input(name, _p4_vm_value(ctx.variables[node[1]]))
            elif node[1] in ctx.scalars:
                program.input(name, _p4_vm_value(ex._column(ctx.scalars, node[1])))
            elif ctx.props is not None and ctx.props.column(node[1]) is not None:
                program.input(name, _p4_vm_value(ctx.props.column(node[1])))
    elif tag == "call":
        if node[1] in ("value", "put", "skip"):
            if node[1] == "value":
                if len(node[2]) != 1:
                    raise ValueError("value(name) takes exactly one name")
                key = ex._literal(node[2][0], "value")
                value = None if ctx.props is None else ctx.props.column(key)
                return _p4_vm_input(program, "@property:" + key, float("nan") if value is None else value)
            if node[1] == "put":
                if len(node[2]) != 2:
                    raise ValueError("put(name, value) takes a name and a value")
                name = ex._literal(node[2][0], "put").encode("utf-8")
                children.push_back(_p4_vm_node(program, node[2][1], ctx, local_names))
            else:
                if len(node[2]) > 1:
                    raise ValueError("skip takes one argument at most")
                if node[2]:
                    children.push_back(_p4_vm_node(program, node[2][0], ctx, local_names))
            kind = node[1].encode("utf-8")
        elif node[1] in ctx.keyed:
            if len(node[2]) != 1:
                raise ValueError(f"{node[1]}(symbol) takes exactly one symbol")
            return _p4_vm_input(program, "@keyed:" + repr(node), ex._keyed(ctx, node[1], node[2][0]))
        else:
            raise ValueError(f"{node[1]}() is not part of the expression language this engine implements")
    elif tag == "seq":
        for child in node[1]:
            children.push_back(_p4_vm_node(program, child, ctx, local_names))
    elif tag == "var":
        children.push_back(_p4_vm_node(program, node[2], ctx, local_names))
        name = node[1].encode("utf-8")
        local_names.add(node[1])
    else:
        if tag in ("bin", "un"):
            op = node[1].encode("utf-8")
            args = node[2:]
        else:
            args = node[1:]
        for child in args:
            children.push_back(_p4_vm_node(program, child, ctx, local_names))
    return program.add(kind, op, name, children, column)


def port_p4_program(tree, context):
    """Bind expression metadata once and execute all row columns in C++."""
    cdef CP4Program program = CP4Program(context.size)
    cdef int root = _p4_vm_node(program, tree, context, set())
    cdef CP4Column result
    cdef pair[string, CP4Column] entry
    with nogil:
        result = program.run(root)
    for entry in program.written:
        context.written[entry.first.decode("utf-8")] = _p4_vm_output(entry.second)
    for entry in program.locals:
        context.locals[entry.first.decode("utf-8")] = _p4_vm_output(entry.second)
    context.skipped = _copy8(program.skipped).view(np.bool_)
    return _p4_vm_output(result)

cdef extern from "port/p4/measures.hpp" namespace "davinci::port::p4":
    vector[double] p4_measure "davinci::port::p4::measure"(
        const int64_t*, const int64_t*, const int64_t*, const int64_t*,
        int64_t, const string&, int64_t) except + nogil


def port_p4_measure(layer, str key):
    """Read a row stream and measure it without geometry work in Python."""
    x, y, sizes, offsets = layer._host_row_vertices()
    cdef list keep = []
    cdef int64_t dummy = 0
    cdef const int64_t* px = _i64_ptr(x, keep, &dummy)
    cdef const int64_t* py = _i64_ptr(y, keep, &dummy)
    cdef const int64_t* ps = _i64_ptr(sizes, keep, &dummy)
    cdef const int64_t* po = _i64_ptr(offsets, keep, &dummy)
    cdef int64_t n = len(sizes), dbu = layer._dbu()
    cdef string name = key.encode("utf-8")
    cdef vector[double] out
    with nogil:
        out = p4_measure(px, py, ps, po, n, name, dbu)
    return _copy_double(out)

cdef extern from "port/p4/distance.hpp" namespace "davinci::port::p4":
    vector[int64_t] p4_edge_windows "davinci::port::p4::edge_windows"(CPolygonSet&, int64_t, int64_t) except + nogil
    vector[int64_t] p4_edge_windows_rows "davinci::port::p4::edge_windows_rows"(const int64_t*, int64_t, int64_t) except + nogil
    vector[int64_t] p4_ring_boxes "davinci::port::p4::ring_boxes"(const int64_t*, const int64_t*, const int64_t*, int64_t) except + nogil
    unique_ptr[CPolygonSet] p4_grown_boxes "davinci::port::p4::grown_boxes"(CPolygonSet&, int64_t) except + nogil
    vector[uint8_t] p4_symmetry "davinci::port::p4::symmetry"(int64_t, cppbool) except + nogil


def port_p4_symmetry(int64_t n, bint flag):
    cdef vector[uint8_t] out
    with nogil:
        out = p4_symmetry(n, flag)
    return _copy8(out).view(np.bool_)


def port_p4_edge_windows(Region region, int64_t reach, int64_t sloped_reach):
    cdef vector[int64_t] out
    with nogil:
        out = p4_edge_windows(region._impl.get()[0], reach, sloped_reach)
    return _copy64(out).reshape(-1, 4)


def port_p4_edge_windows_rows(Edges edges, int64_t reach):
    cdef const int64_t[:, ::1] view = np.ascontiguousarray(edges.rows(), dtype=np.int64)
    cdef int64_t dummy = 0, n = view.shape[0]
    cdef const int64_t* ptr = &view[0, 0] if n else &dummy
    cdef vector[int64_t] out
    with nogil:
        out = p4_edge_windows_rows(ptr, n, reach)
    return _copy64(out).reshape(-1, 4)


def port_p4_ring_boxes(x, y, sizes):
    cdef list keep = []
    cdef int64_t dummy = 0, n = len(sizes)
    cdef const int64_t* px = _i64_ptr(x, keep, &dummy)
    cdef const int64_t* py = _i64_ptr(y, keep, &dummy)
    cdef const int64_t* ps = _i64_ptr(sizes, keep, &dummy)
    cdef vector[int64_t] out
    with nogil:
        out = p4_ring_boxes(px, py, ps, n)
    return _copy64(out).reshape(-1, 4)


def port_p4_grown_boxes(Region region, int64_t reach):
    cdef unique_ptr[CPolygonSet] out
    with nogil:
        out = p4_grown_boxes(region._impl.get()[0], reach)
    return Region.wrap(move(out), region.layer_key)

cdef extern from "port/p4/expressions.hpp" namespace "davinci::port::p4":
    vector[int64_t] p4_kept_rows "davinci::port::p4::kept_rows"(const uint8_t*, int64_t) except + nogil


def port_p4_kept(skipped):
    cdef const uint8_t[::1] view = np.ascontiguousarray(skipped, dtype=np.uint8)
    cdef uint8_t dummy = 0
    cdef int64_t n = view.shape[0]
    cdef const uint8_t* ptr = &view[0] if n else &dummy
    cdef vector[int64_t] out
    with nogil:
        out = p4_kept_rows(ptr, n)
    return None if out.size() == <size_t>n else _copy64(out)

cdef extern from "port/p4/expressions.hpp" namespace "davinci::port::p4":
    CP4Column p4_select_column "davinci::port::p4::select_column"(const CP4Column&, const vector[int64_t]&) except + nogil
    void p4_gather_bytes "davinci::port::p4::gather_bytes"(const uint8_t*, int64_t, int64_t, const vector[int64_t]&, uint8_t*) except + nogil

cdef object _p4_take_buffer(object column, const vector[int64_t]& rows):
    values = np.ascontiguousarray(column)
    out = np.empty(rows.size(), dtype=values.dtype)
    cdef const uint8_t[::1] source = values.view(np.uint8)
    cdef uint8_t[::1] target = out.view(np.uint8)
    cdef uint8_t dummy = 0
    cdef const uint8_t* ps = &source[0] if source.shape[0] else &dummy
    cdef uint8_t* pt = &target[0] if target.shape[0] else &dummy
    cdef int64_t n = values.shape[0], stride = values.dtype.itemsize
    with nogil:
        p4_gather_bytes(ps, n, stride, rows, pt)
    return out

cdef object _p4_take_property(object column, const vector[int64_t]& rows):
    if np.asarray(column).dtype.kind != "O":
        return _p4_take_buffer(column, rows)
    cdef CP4Column source = _p4_vm_value(column)
    cdef CP4Column out
    with nogil:
        out = p4_select_column(source, rows)
    return _p4_vm_output(out, False)
