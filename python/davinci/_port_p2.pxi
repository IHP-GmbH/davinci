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
# Bulk native operations. Geometry remains in its existing native handles.
from libcpp.string cimport string as p2_string

cdef extern from "port/p2/operations.hpp" namespace "davinci::port::p2" nogil:
    vector[p2_string] p2_split_contract "davinci::port::p2::split_contract"(
        const p2_string&, const p2_string&) except +
    unique_ptr[CPolygonSet] p2_polygons "davinci::port::p2::polygons"(
        CPolygonSet&, CPolygonSet&, const p2_string&, int64_t, int64_t) except +
    unique_ptr[CEdgeSet] p2_edges "davinci::port::p2::edges"(
        CEdgeSet&, CEdgeSet&, const p2_string&) except +
    unique_ptr[CPolygonSet] p2_merge "davinci::port::p2::merge"(
        CPolygonSet&, int64_t) except +
    vector[int64_t] p2_identity "davinci::port::p2::identity"(
        CPolygonSet&, CPolygonSet&, cppbool) except +


cdef extern from "port/p2/operations.hpp" namespace "davinci::port::p2" nogil:
    unique_ptr[CPolygonSet] p2_polygon_edges "davinci::port::p2::polygon_edge_relation"(
        CPolygonSet&, CEdgeSet&, const p2_string&, int64_t, int64_t) except +


def port_p2_split_contract(str command, str kind):
    """Read the native split route's relations and result kind."""
    cdef vector[p2_string] contract = p2_split_contract(command.encode('utf8'), kind.encode('utf8'))
    return (contract[0].decode('utf8'), contract[1].decode('utf8'), contract[2].decode('utf8'))


def port_p2_polygons(Region a, b, str operation, int64_t lo=1, int64_t hi=-1):
    """Apply one native relation to whole polygon or edge columns."""
    cdef p2_string op = operation.encode('utf8')
    cdef unique_ptr[CPolygonSet] result
    cdef Region region
    cdef Edges edge
    if isinstance(b, Edges):
        edge=b
        with nogil:
            result=p2_polygon_edges(a._impl.get()[0],edge._impl.get()[0],op,lo,hi)
    else:
        region=b
        with nogil:
            result=p2_polygons(a._impl.get()[0],region._impl.get()[0],op,lo,hi)
    return Region.wrap(move(result), a.layer_key)


def port_p2_edges(Edges a, Edges b, str operation):
    """Apply one native operation to whole edge columns."""
    cdef p2_string op = operation.encode('utf8')
    cdef unique_ptr[CEdgeSet] result
    with nogil:
        result = p2_edges(a._impl.get()[0], b._impl.get()[0], op)
    return Edges.wrap(move(result), a.layer_key)


def port_p2_merge(Region a, int64_t count=1):
    """Merge the sources with an integer coverage count."""
    cdef unique_ptr[CPolygonSet] result
    with nogil:
        result = p2_merge(a._impl.get()[0], count)
    return Region.wrap(move(result), a.layer_key)


def port_p2_identity(Region a, Region b, bint negate=False):
    """Return source row positions matching another ring value."""
    cdef vector[int64_t] result
    with nogil:
        result = p2_identity(a._impl.get()[0], b._impl.get()[0], negate)
    return _copy64(result)


cdef extern from "port/p2/operations.hpp" namespace "davinci::port::p2" nogil:
    cdef cppclass p2_groups "davinci::port::p2::ContributorGroups":
        vector[int64_t] start
        vector[int32_t] rows

    cdef cppclass p2_merge_work "davinci::port::p2::MergeGroupWork":
        int64_t clusters, shortcut, refined, refined_rows

    p2_groups p2_contributors "davinci::port::p2::contributors"(
        CPolygonSet&, CPolygonSet&) except +

    p2_groups p2_component_contributors "davinci::port::p2::component_contributors"(
        CPolygonSet&, CPolygonSet&) except +

    unique_ptr[CPolygonSet] p2_merge_with_groups "davinci::port::p2::merge_with_groups"(
        CPolygonSet&, p2_groups&, p2_merge_work&) except +


def port_p2_join_indices(left, right):
    """Merge sorted reference indices, refusing duplicate rows."""
    cdef const int64_t[::1] a = np.ascontiguousarray(left, dtype=np.int64)
    cdef const int64_t[::1] b = np.ascontiguousarray(right, dtype=np.int64)
    cdef vector[int64_t] rows
    cdef Py_ssize_t i = 0, j = 0
    while i < a.shape[0] and j < b.shape[0]:
        if a[i] == b[j]:
            return None
        if a[i] < b[j]:
            rows.push_back(a[i])
            i += 1
        else:
            rows.push_back(b[j])
            j += 1
    while i < a.shape[0]:
        rows.push_back(a[i])
        i += 1
    while j < b.shape[0]:
        rows.push_back(b[j])
        j += 1
    return _copy64(rows)


cdef extern from "port/p2/reduction.hpp" namespace "davinci::port::p2" nogil:
    vector[double] p2_reduce_numbers "davinci::port::p2::reduce_numbers"(
        const vector[double]&, const vector[int64_t]&, const vector[int32_t]&) except +
    void p2_reduce_strings "davinci::port::p2::reduce_strings"(
        const vector[string]&, const vector[uint8_t]&, const vector[int64_t]&, const vector[int32_t]&,
        vector[string]&, vector[uint8_t]&) except +


#: How many times the contributor groups of a merge were walked (``p2_contributors`` /
#: ``p2_component_contributors``), for the tests.
cdef uint64_t _p2_contributor_walks = 0


def port_p2_contributor_walks(bint reset=False):
    """The contributor-group walks since the last reset."""
    global _p2_contributor_walks
    got = _p2_contributor_walks
    if reset:
        _p2_contributor_walks = 0
    return got


#: What the merges that handed back their groups did (``port_p2_merge_groups``): calls, clusters, clusters
#: taken as they stand, clusters refined by the walk and the rows of those, for the tests.
_P2_GROUP_WORK = [0, 0, 0, 0, 0]


def port_p2_merge_group_work(bint reset=False):
    """``(calls, clusters, shortcut, refined, refined_rows)`` of the group handbacks since the last reset."""
    got = tuple(_P2_GROUP_WORK)
    if reset:
        _P2_GROUP_WORK[:] = [0, 0, 0, 0, 0]
    return got


cdef class P2Contributors:
    """One merge's contributor groups, walked once (or handed back by the merge) and read by every caller."""
    cdef p2_groups groups
    cdef bint component_last

    def columns(self):
        """``(start, rows)``: merged polygon i's source rows are ``rows[start[i]:start[i + 1]]``, ascending."""
        cdef Py_ssize_t n = self.groups.rows.size()
        cdef Py_ssize_t k
        rows = np.empty(n, dtype=np.int32)
        cdef int32_t[::1] view = rows
        with nogil:
            for k in range(n):
                view[k] = self.groups.rows[k]
        return _copy64(self.groups.start), rows


def port_p2_merge_groups(Region source):
    """Merge the sources (count 1, ``port_p2_merge(source, 1)`` path for path) and hand back its contributor groups.

    The groups come from the merge's own clusters; only clusters that wrote several polygons, or hold a row of no
    area, are walked (together, once). No contributor walk is counted.
    """
    cdef P2Contributors groups = P2Contributors.__new__(P2Contributors)
    cdef p2_merge_work work
    cdef unique_ptr[CPolygonSet] result
    groups.component_last = False
    with nogil:
        result = p2_merge_with_groups(source._impl.get()[0], groups.groups, work)
    _P2_GROUP_WORK[0] += 1
    _P2_GROUP_WORK[1] += work.clusters
    _P2_GROUP_WORK[2] += work.shortcut
    _P2_GROUP_WORK[3] += work.refined
    _P2_GROUP_WORK[4] += work.refined_rows
    return Region.wrap(move(result), source.layer_key), groups


def port_p2_contributors(Region source, Region result, bint component_last=False):
    """The source rows contributing to each merged polygon (per component when ``component_last``)."""
    global _p2_contributor_walks
    cdef P2Contributors out = P2Contributors.__new__(P2Contributors)
    out.component_last = component_last
    with nogil:
        if component_last:
            out.groups = p2_component_contributors(source._impl.get()[0], result._impl.get()[0])
        else:
            out.groups = p2_contributors(source._impl.get()[0], result._impl.get()[0])
    _p2_contributor_walks += 1
    return out


def port_p2_merged_properties(Region source, Region result, properties, bint component_last=False,
                              P2Contributors contributors=None):
    """Reduce native columns over the existing merge's contributor groups (``contributors`` when held)."""
    cdef NumericProps props = NumericProps.from_props(properties, numeric_only=False)
    if props.size != source.count():
        raise ValueError("property rows do not match projected geometry")
    if contributors is None:
        contributors = port_p2_contributors(source, result, component_last)
    elif contributors.component_last != component_last:
        raise ValueError("contributor groups of another kind")
    cdef p2_groups* held = &contributors.groups
    cdef NumericProps out = NumericProps(held.start.size() - 1)
    cdef size_t col, pos
    for name in props.names():
        col = props._positions[name]
        pos = out._values.size()
        out._positions[name] = pos
        out._values.push_back(vector[double]())
        out._text.push_back(vector[string]())
        out._present.push_back(vector[uint8_t]())
        if name in props._string_names:
            out._string_names.add(name)
            with nogil:
                p2_reduce_strings(props._text[col], props._present[col], held.start, held.rows,
                                  out._text[pos], out._present[pos])
        else:
            with nogil:
                out._values[pos] = p2_reduce_numbers(props._values[col], held.start, held.rows)
    return _p2_property_wrap(out)


def port_p2_property_column(values, Py_ssize_t size):
    """Admit caller property buffers or broadcast one scalar in compiled code."""
    cdef Py_ssize_t i
    cdef double value
    cdef double[::1] view
    if isinstance(values, np.ndarray) and values.ndim == 1:
        if values.size != size:
            raise ValueError("a property column has one value per row")
        if values.dtype == object:
            return values.astype(object), "string"
        return values.astype(np.float64), "number"
    if isinstance(values, str):
        out = np.empty(size, dtype=object)
        for i in range(size):
            out[i] = values
        return out, "string"
    if not isinstance(values, (bool, int, float, np.number)):
        raise TypeError("properties must be numbers or strings")
    value = float(values)
    out = np.empty(size, dtype=np.float64)
    view = out
    with nogil:
        for i in range(size):
            view[i] = value
    return out, "number"


def port_p2_property_list(column):
    """Export a property column, representing absent numbers as None."""
    cdef Py_ssize_t i
    if column.dtype == object:
        return column.tolist()
    cdef const double[::1] values = np.ascontiguousarray(column, dtype=np.float64)
    return [None if isnan(values[i]) else values[i] for i in range(values.shape[0])]


cdef extern from "port/p2/operations.hpp" namespace "davinci::port::p2" nogil:
    unique_ptr[CPolygonSet] p2_raw_sized "davinci::port::p2::raw_sized"(
        CPolygonSet&, int64_t, int64_t, int32_t) except +
    unique_ptr[CPolygonSet] p2_raw_holes "davinci::port::p2::raw_holes"(CPolygonSet&) except +
    int64_t p2_raw_sized_frame_answer_count "davinci::port::p2::raw_sized_frame_answer_count"()
    pair[int64_t, int64_t] p2_coverage_work "davinci::port::p2::coverage_work"()
    int64_t p2_source_boolean_calls "davinci::port::p2::source_boolean_engine_call_count"()


def port_p2_source_boolean_engine_calls():
    """Return the whole-layer engine calls source_boolean has made (scaling tests)."""
    return p2_source_boolean_calls()


def port_p2_coverage_work():
    """Return (vertices handed to all counted sweeps, the most one sweep took) -- scaling tests."""
    cdef pair[int64_t, int64_t] got = p2_coverage_work()
    return got.first, got.second


def port_p2_raw_sized_frame_answers():
    """Return how many raw sizings one per-frame sizer call answered (route proof in tests)."""
    return p2_raw_sized_frame_answer_count()


def port_p2_raw_sized(Region a, int64_t dx, int64_t dy, int32_t mode):
    """Size independent raw polygons without merging between rows."""
    cdef unique_ptr[CPolygonSet] result
    with nogil:
        result = p2_raw_sized(a._impl.get()[0], dx, dy, mode)
    return Region.wrap(move(result), a.layer_key)


def port_p2_raw_holes(Region a):
    """Extract each raw polygon's holes independently."""
    cdef unique_ptr[CPolygonSet] result
    with nogil:
        result = p2_raw_holes(a._impl.get()[0])
    return Region.wrap(move(result), a.layer_key)


cdef extern from "port/p2/operations.hpp" namespace "davinci::port::p2" nogil:
    unique_ptr[CEdgeSet] p2_edge_relation "davinci::port::p2::edge_relation"(
        CEdgeSet&, CEdgeSet&, const p2_string&, int64_t, int64_t) except +
    unique_ptr[CEdgeSet] p2_edge_relation "davinci::port::p2::edge_relation"(
        CEdgeSet&, CPolygonSet&, const p2_string&, int64_t, int64_t) except +


def port_p2_edge_relation(Edges a, b, str operation, int64_t lo=1, int64_t hi=-1):
    """Select native edges against polygon or edge columns."""
    cdef p2_string op = operation.encode('utf8')
    cdef unique_ptr[CEdgeSet] result
    cdef Edges eb
    cdef Region pb
    if isinstance(b, Edges):
        eb = b
        with nogil:
            result = p2_edge_relation(a._impl.get()[0], eb._impl.get()[0], op, lo, hi)
    else:
        pb = b
        with nogil:
            result = p2_edge_relation(a._impl.get()[0], pb._impl.get()[0], op, lo, hi)
    return Edges.wrap(move(result), a.layer_key)


cdef extern from "port/p2/expression.hpp" namespace "davinci::port::p2" nogil:
    cppclass P2ExpressionNode "davinci::port::p2::ExpressionNode":
        p2_string op
        p2_string text
        double number
        int64_t column
        vector[int64_t] inputs
    cppclass P2ExpressionColumn "davinci::port::p2::ExpressionColumn":
        cppbool text_kind
        cppbool text_numeric
        vector[double] numbers
        vector[string] strings
        vector[uint8_t] present
    vector[int64_t] p2_expression_rows "davinci::port::p2::expression_rows"(
        CPolygonSet&, const vector[P2ExpressionNode]&, const vector[P2ExpressionColumn]&, int64_t, cppbool) except +
    void p2_image_columns "davinci::port::p2::image_columns"(
        vector[P2ExpressionColumn]&, size_t, const vector[int64_t]&) except +
    pair[int64_t, int64_t] p2_expression_work "davinci::port::p2::expression_work"()


cdef extern from "machine/column_ops.hpp" namespace "davinci::machine::math" nogil:
    cppclass P2ColumnOps "davinci::machine::math::ColumnOps":
        P2ColumnOps() except +


cdef extern from "port/ring_measures.hpp" namespace "davinci::port" nogil:
    int64_t ring_hole_loop_work "davinci::port::hole_loop_work"()
    vector[int64_t] ring_row_hole_loops "davinci::port::row_hole_loops"(
        P2ColumnOps&, const int64_t*, const int64_t*, const vector[int64_t]&, const vector[int64_t]&,
        int64_t) except +


def port_row_hole_loops(x, y, sizes):
    """Each ring's hole count, KLayout's (port/ring_measures row_hole_loops, one ring per row).

    Parameters
    ----------
    x, y : numpy.ndarray
        int64 vertex columns, rings back to back.
    sizes : numpy.ndarray
        Vertices per ring.

    Returns
    -------
    numpy.ndarray
        int64, one hole count per ring.
    """
    xa = np.ascontiguousarray(x, dtype=np.int64).reshape(-1)
    ya = np.ascontiguousarray(y, dtype=np.int64).reshape(-1)
    ca = np.ascontiguousarray(sizes, dtype=np.int64).reshape(-1)
    if xa.shape[0] != ya.shape[0] or int(ca.sum()) != xa.shape[0] or (ca.shape[0] and int(ca.min()) < 0):
        raise ValueError("row_hole_loops: sizes do not tile the vertices")
    if xa.shape[0] == 0:
        return facade_sequence(ca.shape[0])
    cdef const int64_t[::1] xs = xa
    cdef const int64_t[::1] ys = ya
    cdef vector[int64_t] off = facade_offsets(ca)
    cdef vector[int64_t] ring_row = facade_sequence(ca.shape[0], increment=True)
    cdef P2ColumnOps ops
    cdef vector[int64_t] got
    cdef const int64_t* px = &xs[0]
    cdef const int64_t* py = &ys[0]
    with nogil:
        got = ring_row_hole_loops(ops, px, py, off, ring_row, <int64_t>ring_row.size())
    return np.asarray(got, dtype=np.int64)


def port_p2_expression_work():
    """Return (whole-column node evaluations, perimeter edges measured) since load -- scaling tests."""
    cdef pair[int64_t, int64_t] got = p2_expression_work()
    return got.first, got.second


def port_hole_loop_work():
    """Return the boundary runs the hole count linked since load -- scaling tests."""
    return ring_hole_loop_work()


cdef class _P2VariableColumn:
    cdef int64_t index


cdef P2ExpressionColumn _p2_variable_column(value, Py_ssize_t size):
    cdef P2ExpressionColumn column
    values=np.asarray(value)
    if values.ndim>1 or (values.ndim==1 and values.shape[0]!=size):
        raise ValueError("an expression variable column has one value per row")
    column.text_kind=values.dtype.kind in ("O","U")
    column.text_numeric=values.dtype.kind=="U"
    cdef Py_ssize_t i
    cdef const double[::1] numeric
    if not column.text_kind:
        numeric=np.ascontiguousarray(values.reshape(-1),dtype=np.float64)
        column.numbers.resize(size)
        for i in range(size): column.numbers[i]=numeric[0 if values.ndim==0 else i]
    else:
        column.numbers.resize(size)
        column.strings.resize(size)
        column.present.resize(size,0)
        if values.ndim==0:
            value=values.item()
        for i in range(size):
            item=value if values.ndim==0 else values[i]
            if item is None:
                continue
            if isinstance(item,str):
                column.strings[i]=item.encode('utf8')
                column.present[i]=1
            elif isinstance(item,(bool,int,float,np.number)):
                column.numbers[i]=float(item)
                column.present[i]=2
            else:
                raise TypeError("an expression variable contains unsupported objects")
    return column


cdef dict _p2_variables(variables, vector[P2ExpressionColumn]& columns, Py_ssize_t size):
    result={}
    cdef _P2VariableColumn marker
    for name,value in (variables or {}).items():
        if isinstance(value,(str,bool,int,float,np.number)):
            result[name]=value
        else:
            marker=_P2VariableColumn()
            marker.index=columns.size()
            columns.push_back(_p2_variable_column(value,size))
            result[name]=marker
    return result


cdef int64_t _p2_expression_node(node, vector[P2ExpressionNode]& program,
                                dict variables, dict locals_, NumericProps props) except -1:
    from davinci.expressions import ExpressionError, _path

    cdef P2ExpressionNode compiled
    cdef int64_t index
    kind = node[0]
    compiled.op = kind.encode('utf8')
    if kind == "num":
        compiled.number = node[1]
    elif kind == "str":
        compiled.text = node[1].encode('utf8')
    elif kind == "name":
        name = node[1]
        if name in locals_:
            return locals_[name]
        if name in variables:
            value = variables[name]
            if isinstance(value,_P2VariableColumn):
                compiled.op=b"column"
                compiled.column=(<_P2VariableColumn>value).index
                program.push_back(compiled)
                return program.size()-1
            return _p2_expression_node(("str" if isinstance(value, str) else "num", value), program, variables, locals_, props)
        if name == "skip":
            compiled.op = b"skip"
        elif name in props._positions:
            compiled.op = b"column"
            compiled.column = props._positions[name]
        else:
            raise ExpressionError(f"{name!r} is not a variable, a property or anything this expression language provides")
    elif kind == "attr":
        path = _path(node)
        if path is None or path[0] != "shape":
            raise ExpressionError("only shape measurements support dotted access")
        text = '.'.join(path)
        if text not in ("shape.area", "shape.perimeter", "shape.holes", "shape.bbox.width", "shape.bbox.height"):
            raise ExpressionError("unknown shape measurement")
        compiled.op = b"shape"
        compiled.text = text.encode('utf8')
    elif kind in ("bin", "un"):
        compiled.text = node[1].encode('utf8')
        for child in node[2:]:
            compiled.inputs.push_back(_p2_expression_node(child, program, variables, locals_, props))
    elif kind == "if":
        for child in node[1:]:
            compiled.inputs.push_back(_p2_expression_node(child, program, variables, locals_, props))
    elif kind == "seq":
        for child in node[1]:
            compiled.inputs.push_back(_p2_expression_node(child, program, variables, locals_, props))
    elif kind == "var":
        index = _p2_expression_node(node[2], program, variables, locals_, props)
        locals_[node[1]] = index
        return index
    elif kind == "call":
        return _p2_expression_call(node, program, variables, locals_, props)
    else:
        raise ExpressionError("unknown expression syntax")
    program.push_back(compiled)
    return program.size()-1


cdef int64_t _p2_expression_call(node, vector[P2ExpressionNode]& program,
                                dict variables, dict locals_, NumericProps props) except -1:
    from davinci.expressions import ExpressionError, _literal

    cdef P2ExpressionNode compiled
    name, args = node[1], node[2]
    if name == "value":
        if len(args) != 1:
            raise ExpressionError("value(name) takes exactly one name")
        key = _literal(args[0], "value")
        compiled.op = b"column" if key in props._positions else b"missing"
        if key in props._positions:
            compiled.column = props._positions[key]
    elif name == "skip":
        if len(args) > 1:
            raise ExpressionError("skip takes one argument at most")
        compiled.op = b"skip"
        if args:
            compiled.inputs.push_back(_p2_expression_node(args[0], program, variables, locals_, props))
    elif name == "put":
        if len(args) != 2:
            raise ExpressionError("put(name, value) takes a name and a value")
        _literal(args[0], "put")
        return _p2_expression_node(args[1], program, variables, locals_, props)
    else:
        raise ExpressionError(f"{name}() is not part of the expression language")
    program.push_back(compiled)
    return program.size()-1


def port_p2_expression_rows(Region source, tree, properties, variables, int64_t dbu,
                          bint rejected=False, original=None, int64_t stored_rows=0):
    """Compile parsed syntax and execute it over native geometry columns."""
    cdef NumericProps props = NumericProps.from_props(properties, source.count(), numeric_only=False)
    cdef vector[P2ExpressionNode] program
    cdef vector[P2ExpressionColumn] columns
    cdef P2ExpressionColumn column
    cdef size_t i
    columns.resize(props._values.size())
    for name in props.names():
        i = props._positions[name]
        columns[i].text_kind = name in props._string_names
        columns[i].numbers = props._values[i]
        columns[i].strings = props._text[i]
        columns[i].present = props._present[i]
    cdef size_t first_variable = columns.size()
    translated=_p2_variables(variables,columns,source.count() if original is None else stored_rows)
    cdef vector[int64_t] image_source
    if original is not None:
        image_source = original
        with nogil:
            p2_image_columns(columns, first_variable, image_source)
    _p2_expression_node(tree, program, translated, {}, props)
    cdef vector[int64_t] rows
    try:
        with nogil:
            rows = p2_expression_rows(source._impl.get()[0], program, columns, dbu, rejected)
    except ValueError as error:
        if "expression arithmetic requires numbers" in str(error):
            from davinci.expressions import ExpressionError

            raise ExpressionError(str(error)) from error
        raise
    return _copy64(rows)


cdef class P2Props(NumericProps):
    """Native property store with copy support for facade metadata."""

    def missing(self, name):
        return port_p2_property_column(float('nan'), self.size)[0]

    def __deepcopy__(self, memo):
        result = self.copy()
        memo[id(self)] = result
        return result

    def copy(self):
        return _p2_property_wrap(NumericProps.copy(self))

    def select(self, rows):
        return _p2_property_wrap(NumericProps.select(self, rows))

    def concat(self, other):
        return _p2_property_wrap(NumericProps.concat(self, other))

    def join_max(self, group, n_group):
        return _p2_property_wrap(NumericProps.join_max(self, group, n_group))


cdef P2Props _p2_property_wrap(NumericProps store):
    cdef P2Props out = P2Props(store.size)
    out._positions = store._positions
    out._string_names = store._string_names
    out._values.swap(store._values)
    out._text.swap(store._text)
    out._present.swap(store._present)
    return out


def port_p2_check_windows(x, y, sizes, starts):
    """Check all ring windows in compiled integer arithmetic."""
    species = (np.uint8, np.int8, np.int16, np.int32, np.int64, np.uint16, np.uint32)
    if x.ndim != 1 or y.ndim != 1 or x.shape[0] != y.shape[0]:
        raise ValueError("C++ bridge x/y must be equal one-dimensional columns")
    if x.dtype != y.dtype or x.dtype not in (np.int32, np.int64):
        raise TypeError("C++ bridge x/y must share dynamic int32 or int64 width")
    if sizes.dtype not in species or starts.dtype not in species:
        raise TypeError("polygon sizes/starts must be integer index/count columns")
    if sizes.ndim != 1 or starts.ndim != 1 or sizes.shape[0] != starts.shape[0]:
        raise ValueError("polygon sizes/starts must be equal 1-D columns")
    cdef const int64_t[::1] ss = np.ascontiguousarray(sizes, dtype=np.int64)
    cdef const int64_t[::1] oo = np.ascontiguousarray(starts, dtype=np.int64)
    cdef Py_ssize_t i
    cdef int64_t nv = x.shape[0]
    for i in range(ss.shape[0]):
        if ss[i] < 0 or oo[i] < 0:
            raise ValueError("polygon sizes/starts cannot be negative")
    for i in range(ss.shape[0]):
        if oo[i] > nv or ss[i] > nv-oo[i]:
            raise ValueError("polygon window lies outside the vertex columns")
    for i in range(1, ss.shape[0]):
        if oo[i] < oo[i-1]+ss[i-1]:
            raise ValueError("polygon windows must be ordered and non-overlapping")


def port_p2_edge_columns(x1, y1, x2, y2):
    """Admit four coordinate buffers into one native edge row table."""
    cdef const int64_t[::1] a = np.ascontiguousarray(x1, dtype=np.int64)
    cdef const int64_t[::1] b = np.ascontiguousarray(y1, dtype=np.int64)
    cdef const int64_t[::1] c = np.ascontiguousarray(x2, dtype=np.int64)
    cdef const int64_t[::1] d = np.ascontiguousarray(y2, dtype=np.int64)
    if a.shape[0] != b.shape[0] or a.shape[0] != c.shape[0] or a.shape[0] != d.shape[0]:
        raise ValueError("edge column length mismatch")
    out = np.empty((a.shape[0], 4), dtype=np.int64)
    cdef int64_t[:, ::1] table = out
    cdef Py_ssize_t i
    with nogil:
        for i in range(a.shape[0]):
            table[i, 0] = a[i]
            table[i, 1] = b[i]
            table[i, 2] = c[i]
            table[i, 3] = d[i]
    return out


cdef extern from "port/p2/operations.hpp" namespace "davinci::port::p2" nogil:
    unique_ptr[CPolygonSet] p2_sized "davinci::port::p2::sized"(
        CPolygonSet&, int64_t, int64_t, int32_t) except +


def port_p2_sized(Region a, int64_t dx, int64_t dy, int32_t mode):
    """Size native polygons with translation for large absolute coordinates."""
    cdef unique_ptr[CPolygonSet] result
    with nogil:
        result = p2_sized(a._impl.get()[0], dx, dy, mode)
    return Region.wrap(move(result), a.layer_key)


cdef extern from "port/p2/operations.hpp" namespace "davinci::port::p2" nogil:
    unique_ptr[CPolygonSet] p2_source_boolean "davinci::port::p2::source_boolean"(
        CPolygonSet&, CPolygonSet&, const p2_string&, cppbool) except +


def port_p2_source_boolean(Region a, Region b, str operation, bint swap_and=True):
    """Clip deep source items independently, retaining their multiplicity."""
    cdef p2_string op = operation.encode('utf8')
    cdef unique_ptr[CPolygonSet] result
    with nogil:
        result = p2_source_boolean(a._impl.get()[0], b._impl.get()[0], op, swap_and)
    return Region.wrap(move(result), a.layer_key)



def port_p2_compose_rows(parent, within):
    """Compose reference positions using checked native integer indexing."""
    cdef const int64_t[::1] source = np.ascontiguousarray(parent, dtype=np.int64)
    cdef const int64_t[::1] index = np.ascontiguousarray(within, dtype=np.int64)
    result = np.empty(index.shape[0], dtype=np.int64)
    cdef int64_t[::1] output = result
    cdef Py_ssize_t i
    for i in range(index.shape[0]):
        if index[i] < 0 or index[i] >= source.shape[0]:
            raise IndexError("row position outside its owner")
        output[i] = source[index[i]]
    return result


def port_p2_join_column(left, right, bint keep=True):
    """Concatenate one integer metadata column or clear unrelated provenance."""
    cdef const int64_t[::1] a = np.ascontiguousarray(left, dtype=np.int64)
    cdef const int64_t[::1] b = np.ascontiguousarray(right, dtype=np.int64)
    result = np.empty(a.shape[0]+b.shape[0], dtype=np.int64)
    cdef int64_t[::1] output = result
    cdef Py_ssize_t i
    with nogil:
        for i in range(a.shape[0]):
            output[i] = a[i] if keep else 0
        for i in range(b.shape[0]):
            output[a.shape[0]+i] = b[i] if keep else 0
    return result


def port_p2_project_edges(core, table, variants):
    """Place deep edge rows through every image of their cells, whole layer at once.

    Parameters
    ----------
    core : CoreLayout
        The layout whose placement tree places the rows.
    table : array
        ``(n, 4)`` int64 edge rows ``x1 y1 x2 y2``, each in its row's cell's frame.
    variants : array
        int64 variant per row; it names the row's cell (the coordinates are
        not transformed by it again).

    Returns
    -------
    tuple
        ``(rows, source)``: ``(m, 4)`` int64 placed edges and the input row
        of each.

    Notes
    -----
    One call of the placement tree's whole-layer expansion (the kernel
    1.2.0's flatten called), with each edge a two-vertex ring: every cell's
    images are composed once and each written for all of the cell's rows,
    a two-vertex row reversed under a mirrored image, every point placed
    with one rounding per chain. This replaces a hierarchy-path walk per
    output image (images x depth), for every plan, not only bent ones.
    Memory: 32 B per placed edge plus 8 B for its source row.
    """
    from davinci.placement import host_plan
    from davinci.settings import settings

    plan = retained_plan(host_plan(core), variants)
    return _p2_expand_edges(core, table, variants, plan, settings.threads or 1)


def _p2_expand_edges(core, table, variants, plan, int threads=1):
    """Pack edge rows as two-vertex rings, expand them natively, unpack the placed edges."""
    from davinci.placement import layout_tree, _memory_box_bytes

    cdef const int64_t[:, ::1] coords = np.ascontiguousarray(table, dtype=np.int64)
    cdef const int64_t[::1] owner = np.ascontiguousarray(variants, dtype=np.int64)
    cdef Py_ssize_t variant_count = len(plan['cell_of'])
    cdef Py_ssize_t i, n = coords.shape[0]
    if coords.shape[1] != 4 or n != owner.shape[0]:
        raise ValueError("one variant per four-column edge row is required")
    x, y = np.empty(2*n, dtype=np.int64), np.empty(2*n, dtype=np.int64)
    starts, sizes = np.empty(n, dtype=np.int64), np.empty(n, dtype=np.int64)
    cdef int64_t[::1] xv=x, yv=y, sv=starts, nv=sizes
    with nogil:
        for i in range(n):
            if owner[i] < 0 or owner[i] >= variant_count:
                raise ValueError("edge variant outside its registry")
            # Computed edges are already in their containing cell's frame.
            # The variant supplies that cell, not another linear transform.
            xv[2*i], yv[2*i] = coords[i,0], coords[i,1]
            xv[2*i+1], yv[2*i+1] = coords[i,2], coords[i,3]
            sv[i], nv[i] = 2*i, 2
    _, px, py, source = layout_tree(core).expand(
        x, y, starts, sizes, np.asarray(variants, dtype=np.uint32),
        with_source=True, host=True, threads=threads, budget=_memory_box_bytes())
    cdef const int64_t[::1] ax=px, ay=py
    out=np.empty((len(source),4),dtype=np.int64)
    cdef int64_t[:, ::1] answer=out
    with nogil:
        for i in range(answer.shape[0]):
            answer[i,0], answer[i,1] = ax[2*i], ay[2*i]
            answer[i,2], answer[i,3] = ax[2*i+1], ay[2*i+1]
    return out, source


cdef extern from "port/p2/operations.hpp" namespace "davinci::port::p2" nogil:
    vector[int64_t] p2_selected_rows "davinci::port::p2::selected_rows"(
        CPolygonSet&, CPolygonSet&) except +


def port_p2_selected_rows(Region source, Region selected):
    """Recover source positions without collapsing duplicate raw rows."""
    cdef vector[int64_t] rows
    with nogil:
        rows=p2_selected_rows(source._impl.get()[0],selected._impl.get()[0])
    return _copy64(rows)


def port_p2_window_rings(x, y, starts, sizes):
    """Pack stored ring windows in their original local frames."""
    cdef const int64_t[::1] xx=np.ascontiguousarray(x,dtype=np.int64)
    cdef const int64_t[::1] yy=np.ascontiguousarray(y,dtype=np.int64)
    cdef const int64_t[::1] ss=np.ascontiguousarray(sizes,dtype=np.int64)
    cdef const int64_t[::1] oo=np.ascontiguousarray(starts,dtype=np.int64)
    if xx.shape[0]!=yy.shape[0] or ss.shape[0]!=oo.shape[0]:
        raise ValueError("ring column length mismatch")
    cdef int64_t total=0, at=0, i, j
    for i in range(ss.shape[0]):
        if ss[i]<0 or oo[i]<0 or oo[i]>xx.shape[0] or ss[i]>xx.shape[0]-oo[i]:
            raise ValueError("ring window outside its vertices")
        if ss[i]>((1 << 63)-1)-total:
            raise OverflowError("ring stream exceeds the index width")
        total+=ss[i]
    ox=np.empty(total,dtype=np.int64)
    oy=np.empty(total,dtype=np.int64)
    cdef int64_t[::1] px=ox
    cdef int64_t[::1] py=oy
    with nogil:
        for i in range(ss.shape[0]):
            for j in range(ss[i]):
                px[at]=xx[oo[i]+j]
                py[at]=yy[oo[i]+j]
                at+=1
    return ox,oy,np.asarray(sizes,dtype=np.int64)


def port_p2_membership_positions(values, members, bint negate=False):
    """Select projected positions by their stored source-row identities."""
    cdef const int64_t[::1] v=np.ascontiguousarray(values,dtype=np.int64)
    cdef const int64_t[::1] m=np.ascontiguousarray(members,dtype=np.int64)
    cdef vector[int64_t] rows
    cdef int64_t i, lo, hi, mid
    cdef bint found
    with nogil:
        for i in range(v.shape[0]):
            lo=0
            hi=m.shape[0]
            while lo<hi:
                mid=lo+(hi-lo)//2
                if m[mid]<v[i]: lo=mid+1
                else: hi=mid
            found=lo<m.shape[0] and m[lo]==v[i]
            if found!=negate: rows.push_back(i)
    return _copy64(rows)



def port_p2_positions(int64_t size):
    """Generate an ordered native row-identity column."""
    if size<0:
        raise ValueError("row count must be non-negative")
    result=np.empty(size,dtype=np.int64)
    cdef int64_t[::1] rows=result
    cdef int64_t i
    with nogil:
        for i in range(size): rows[i]=i
    return result



def port_p2_merge_members(Region source, Region merged, P2Contributors contributors=None):
    """Name the first contributing row of each merged polygon (from ``contributors`` when held)."""
    if contributors is None:
        contributors = port_p2_contributors(source, merged)
    elif contributors.component_last:
        raise ValueError("contributor groups of another kind")
    cdef p2_groups* groups = &contributors.groups
    cdef size_t n = groups.start.size() - 1
    cdef vector[int64_t] rows = vector[int64_t](n)
    cdef size_t i
    cdef bint empty = False
    with nogil:
        for i in range(n):
            if groups.start[i + 1] == groups.start[i]:
                empty = True
                break
            rows[i] = groups.rows[groups.start[i]]
    if empty:
        raise ValueError("merged polygon has no contributing source")
    return _copy64(rows)


def port_p2_constant(int64_t size, int64_t value):
    """Return one native constant index column for frame attribution."""
    if size < 0:
        raise ValueError("column size cannot be negative")
    cdef vector[int64_t] values
    with nogil:
        values = vector[int64_t](size, value)
    return _copy64(values)


cdef extern from "port/p2/operations.hpp" namespace "davinci::port::p2" nogil:
    unique_ptr[CEdgeSet] p2_clip "davinci::port::p2::clip"(
        CEdgeSet&, CPolygonSet&, const p2_string&) except +
    unique_ptr[CEdgeSet] p2_clip_material "davinci::port::p2::clip"(
        CEdgeSet&, CPolygonSet&, const p2_string&, CPolygonSet*) except +


def port_p2_clip(Edges edges, Region region, str operation, Region material=None):
    """Clip whole edge columns, scanning when optional indexes cannot fit.

    ``material``, when given, is ``region``'s merge already held by the
    caller; the parts then classify against it instead of merging again.
    """
    cdef p2_string op=operation.encode('ascii')
    cdef unique_ptr[CEdgeSet] answer
    cdef CPolygonSet* held = NULL
    if material is not None:
        held = material._impl.get()
    with nogil:
        if held == NULL:
            answer=p2_clip(edges._impl.get()[0], region._impl.get()[0], op)
        else:
            answer=p2_clip_material(edges._impl.get()[0], region._impl.get()[0], op, held)
    return Edges.wrap(move(answer), edges.layer_key)


cdef extern from "bridge/edge_clip.hpp" namespace "davinci::bridge" nogil:
    cdef cppclass CPreparedEdgeClip "davinci::bridge::PreparedEdgeClip":
        unique_ptr[CEdgeSet] run(CPolygonSet&) except +
    cdef cppclass CClipCutters "davinci::bridge::ClipCutters":
        size_t bytes()
    unique_ptr[CClipCutters] p2_clip_cutters "davinci::bridge::clip_cutters"(
        CPolygonSet&, const CRingSpan&) except +


cdef extern from "port/p2/operations.hpp" namespace "davinci::port::p2" nogil:
    unique_ptr[CEdgeSet] p2_clip_ring_cutters "davinci::port::p2::clip_ring_cutters"(
        CEdgeSet&, const CRingSpan&, const p2_string&, CPolygonSet&) except +
    unique_ptr[CPreparedEdgeClip] p2_prepare_clip_ring_cutters "davinci::port::p2::prepare_clip_ring_cutters"(
        CEdgeSet&, const CRingSpan&, const p2_string&, CPolygonSet&, bint, bint) except +
    unique_ptr[CPreparedEdgeClip] p2_prepare_clip_held_cutters "davinci::port::p2::prepare_clip_held_cutters"(
        CEdgeSet&, const CClipCutters&, const p2_string&, bint) except +


cdef class ClipCutters:
    """An argument's cutters for the parts, found once from all of its rows (``port_p2_clip_cutters``)."""

    cdef unique_ptr[CClipCutters] _impl

    def nbytes(self):
        """The bytes the cutters hold.

        Returns
        -------
        int
            Their segments' and points' storage.
        """
        return self._impl.get().bytes()


def port_p2_clip_cutters(rings, Region material):
    """An argument's cutters, kept to prepare any subject's parts clip without its rows.

    Parameters
    ----------
    rings : tuple
        ``(x, y, sizes)``: ALL of the argument's rows as drawn (int32 or
        int64), the rows ``material`` merges.
    material : Region
        Their merge.

    Returns
    -------
    ClipCutters or None
        Every cutting segment and every raw vertex that can add a cut, with
        no subject's near filter (``bridge::clip_cutters``); None when a
        coordinate leaves int32.
    """
    cdef CRingSpan span
    held = []
    _p1_ring_span(span, rings, held)
    cdef unique_ptr[CClipCutters] found
    with nogil:
        found = p2_clip_cutters(material._impl.get()[0], span)
    if found.get() == NULL:
        return None
    out = ClipCutters.__new__(ClipCutters)
    (<ClipCutters>out)._impl = move(found)
    return out


def port_p2_clip_prepare_held(Edges edges, ClipCutters cutters, str operation, bint outline=False):
    """:func:`port_p2_clip_prepare` with the argument's cutters already found: no rows are read.

    Parameters
    ----------
    edges : Edges
        The subject edges.
    cutters : ClipCutters
        The argument's (:func:`port_p2_clip_cutters`); not needed after this.
    operation : str
        ``"inside_part"`` or ``"outside_part"``.
    outline : bool, optional
        As :func:`port_p2_clip_prepare`'s.

    Returns
    -------
    PreparedClip or None
        The prepared clip, whose ``run(material)`` answers the same pieces as
        a preparation from all of the argument's rows; None for another
        operation.
    """
    cdef p2_string op = operation.encode('ascii')
    cdef unique_ptr[CPreparedEdgeClip] prepared
    with nogil:
        prepared = p2_prepare_clip_held_cutters(edges._impl.get()[0], cutters._impl.get()[0], op, outline)
    if prepared.get() == NULL:
        return None
    out = PreparedClip.__new__(PreparedClip)
    (<PreparedClip>out)._impl = move(prepared)
    (<PreparedClip>out).layer_key = edges.layer_key
    (<PreparedClip>out)._edges = edges
    return out


cdef class PreparedClip:
    """A parts clip with its cuts prepared (``port_p2_clip_prepare``); :meth:`run` clips once."""

    cdef unique_ptr[CPreparedEdgeClip] _impl
    cdef uint32_t layer_key
    # the subject edges: the preparation keeps no copy of them, the run reads them again
    cdef object _edges

    def run(self, Region material):
        """The kept pieces against the material given to the preparation.

        Returns
        -------
        Edges
            The pieces; the prepared cuts are released by the call.
        """
        if self._impl.get() == NULL:
            raise RuntimeError("a prepared clip runs once")
        cdef unique_ptr[CEdgeSet] answer
        with nogil:
            answer = self._impl.get().run(material._impl.get()[0])
        self._impl.reset()
        self._edges = None
        return Edges.wrap(move(answer), self.layer_key)


def port_p2_clip_prepare(Edges edges, rings, str operation, Region material, bint outline=False,
                         bint whole=False):
    """Prepare :func:`port_p2_clip_rows`'s clip; the ring stream is not read again after this.

    Parameters
    ----------
    outline : bool, optional
        The caller knows ``edges`` are a merged polygon set's edges (their
        provenance): when every one is axis-parallel too -- checked as the
        clip runs -- their endpoints are not keyed as cuts, as none can lie
        strictly inside another (``bridge::prepare_edge_clip``).
    whole : bool, optional
        The caller knows ``rings`` are ALL of the argument's rows, so their
        box covers ``material`` (their merge): the outline is then read
        without testing it against the stream's box.

    Returns
    -------
    PreparedClip or None
        The prepared clip, whose ``run(material)`` answers what
        ``port_p2_clip_rows`` would; None where that answers None. The caller
        may drop its ring stream before running it.
    """
    cdef CRingSpan span
    held = []
    _p1_ring_span(span, rings, held)
    cdef p2_string op = operation.encode('ascii')
    cdef unique_ptr[CPreparedEdgeClip] prepared
    with nogil:
        prepared = p2_prepare_clip_ring_cutters(edges._impl.get()[0], span, op, material._impl.get()[0], outline,
                                                whole)
    if prepared.get() == NULL:
        return None
    out = PreparedClip.__new__(PreparedClip)
    (<PreparedClip>out)._impl = move(prepared)
    (<PreparedClip>out).layer_key = edges.layer_key
    (<PreparedClip>out)._edges = edges
    return out


def port_p2_clip_rows(Edges edges, rings, str operation, Region material):
    """``inside_part`` / ``outside_part`` with the argument's rows as a ring stream beside its merge.

    Parameters
    ----------
    edges : Edges
        The subject edges.
    rings : tuple
        ``(x, y, sizes)`` of the argument's rows as drawn (int32 or int64).
    operation : str
        ``"inside_part"`` or ``"outside_part"``.
    material : Region
        The argument's merge.

    Returns
    -------
    Edges or None
        The kept pieces, the same as :func:`port_p2_clip` with the rows as a
        region; None when the stream leaves int32 or for another operation
        (the caller clips with the region then). No ring set or ring index is
        built over the rows (``bridge::clip_edges_with_ring_cutters``).
    """
    cdef CRingSpan span
    held = []
    _p1_ring_span(span, rings, held)
    cdef p2_string op = operation.encode('ascii')
    cdef unique_ptr[CEdgeSet] answer
    with nogil:
        answer = p2_clip_ring_cutters(edges._impl.get()[0], span, op, material._impl.get()[0])
    if answer.get() == NULL:
        return None
    return Edges.wrap(move(answer), edges.layer_key)


def port_p2_clip_stats(bint reset=False):
    """The boundary-preserving clips' counts, for tests that count the work.

    Returns
    -------
    list of int
        ``[distinct points keyed (subject endpoints and cutting-ring vertices),
        point cuts found, lookup work (binary searches plus keys walked),
        cutting-ring edges, cutting segments indexed (off the merged outline
        and near a subject edge), cutting segments considered (off the merged
        outline), cuts those segments made, subject edges copied whole into
        memory, bands the off-outline segments were found in, raw vertices kept
        as cut points (no segment end or merged vertex at them), subject edges
        the crossing pass tested, subject edges it looked the segments up for,
        clips whose subject endpoints were not keyed (a merged axis-parallel
        outline), raw vertices found before the near filter and the segment
        ends (the points tested), the material's outline intervals gathered
        (near the stream, on a line holding a raw interval)]`` since the last
        reset
        (``bridge::edge_clip_stats``).
    """
    return list(edge_clip_stats(reset))


cdef extern from "port/p2/operations.hpp" namespace "davinci::port::p2" nogil:
    bint p2_regular_sizing "davinci::port::p2::regular_sizing"(
        const double*, const double*, size_t, bint) noexcept


def port_p2_regular_sizing(dict plan, int64_t dx, int64_t dy):
    """Decide sizing's placement admission over complete native columns."""
    cdef const double[::1] angles = np.ascontiguousarray(plan['ct_angle'], dtype=np.float64)
    cdef const double[::1] magnifications = np.ascontiguousarray(plan['ct_mag'], dtype=np.float64)
    cdef size_t n = angles.shape[0]
    if magnifications.shape[0] != angles.shape[0]:
        raise ValueError("sizing placement columns have unequal lengths")
    cdef const double* a = &angles[0] if n else NULL
    cdef const double* m = &magnifications[0] if n else NULL
    cdef bint regular
    with nogil:
        regular = p2_regular_sizing(a, m, n, dx != dy)
    return bool(regular)


cdef extern from "port/p2/operations.hpp" namespace "davinci::port::p2" nogil:
    int64_t p2_single_cell "davinci::port::p2::single_cell"(
        const int64_t*, size_t, const int64_t*, size_t, const int64_t*, size_t,
        const int64_t*, const int64_t*, size_t, int64_t) except +


def port_p2_single_cell(plan, first, second):
    """Admit two identity-owned streams of one singly placed cell in C++."""
    cdef const int64_t[::1] a=np.ascontiguousarray(first,dtype=np.int64)
    cdef const int64_t[::1] b=np.ascontiguousarray(second,dtype=np.int64)
    cdef const int64_t[::1] cells=np.ascontiguousarray(plan['cell_of'],dtype=np.int64)
    cdef const int64_t[::1] identities=np.ascontiguousarray(plan['ident'],dtype=np.int64)
    cdef const int64_t[::1] multiplicity=np.ascontiguousarray(plan['_flat_multiplicity'],dtype=np.int64)
    if identities.shape[0] != multiplicity.shape[0]:
        raise ValueError("single-cell admission: unequal cell columns")
    if not a.shape[0] or not b.shape[0] or not cells.shape[0] or not identities.shape[0]:
        return -1
    cdef int64_t result, top=int(plan['top'])
    with nogil:
        result=p2_single_cell(&a[0],a.shape[0],&b[0],b.shape[0],&cells[0],cells.shape[0],
                              &identities[0],&multiplicity[0],identities.shape[0],top)
    return result


def port_p2_project_region(core, Region region, int64_t variant):
    """Project one native region through the checked placement expansion."""
    from davinci.placement import layout_tree, _memory_box_bytes

    x, y, sizes = region.rings()
    cdef const int64_t[::1] counts = sizes
    starts = np.empty(len(sizes), dtype=np.int64)
    owners = np.empty(len(sizes), dtype=np.uint32)
    cdef int64_t[::1] offsets = starts
    cdef uint32_t[::1] own = owners
    cdef int64_t at = 0
    cdef Py_ssize_t i
    if variant < 0 or variant > 4294967295:
        raise ValueError("region projection variant is outside its registry")
    with nogil:
        for i in range(counts.shape[0]):
            offsets[i] = at
            own[i] = variant
            at += counts[i]
    sizes, x, y = layout_tree(core).expand(
        x, y, starts, sizes, owners, host=True, threads=1, budget=_memory_box_bytes())
    return Region.from_rings(region.layer_key, x, y, sizes, merge=False)


cdef extern from "bridge/rings.hpp" namespace "davinci::bridge" nogil:
    pair[unique_ptr[CPolygonSet], unique_ptr[CPolygonSet]] p2_original_boolean "davinci::bridge::boolean_original_split"(
        CPolygonSet&, CPolygonSet&, int32_t) except +
    bint p2_has_sloped_edge "davinci::bridge::has_sloped_edge"(CPolygonSet&) except +
    bint p2_rings_sloped32 "davinci::bridge::rings_have_sloped_edge"(
        const int32_t*, const int32_t*, const int64_t*, size_t) except +
    bint p2_rings_sloped64 "davinci::bridge::rings_have_sloped_edge"(
        const int64_t*, const int64_t*, const int64_t*, size_t) except +
    pair[unique_ptr[CPolygonSet], unique_ptr[CPolygonSet]] p2_contour_boolean "davinci::bridge::boolean_contour_split"(
        CPolygonSet&, CPolygonSet&, CPolygonSet&, CPolygonSet&, int32_t) except +


def port_p2_rows_sloped(x, y, sizes):
    """Whether a stored ring stream (int32 or int64 vertices, int64 sizes) holds a sloped edge; columns borrowed."""
    import numpy as np
    cdef const int32_t[::1] x32
    cdef const int32_t[::1] y32
    cdef const int64_t[::1] x64
    cdef const int64_t[::1] y64
    cdef const int64_t[::1] ss = np.ascontiguousarray(sizes, dtype=np.int64)
    cdef size_t n = ss.shape[0]
    cdef bint answer
    if n == 0:
        return False
    if np.asarray(x).dtype == np.int32 and np.asarray(y).dtype == np.int32:
        x32 = np.ascontiguousarray(x)
        y32 = np.ascontiguousarray(y)
        with nogil:
            answer = p2_rings_sloped32(&x32[0], &y32[0], &ss[0], n)
    else:
        x64 = np.ascontiguousarray(x, dtype=np.int64)
        y64 = np.ascontiguousarray(y, dtype=np.int64)
        with nogil:
            answer = p2_rings_sloped64(&x64[0], &y64[0], &ss[0], n)
    return bool(answer)


def port_p2_contour_boolean(Region a_rows, Region b_rows, Region a_merged, Region b_merged, str operation):
    """Sweep the groups holding a sloped edge as drawn, the rest from the merged operands."""
    cdef dict codes = {"and": 1, "not": 2, "or": 3, "xor": 4}
    if operation not in codes:
        raise ValueError(f"unknown boolean {operation!r}")
    cdef int32_t code = codes[operation]
    cdef pair[unique_ptr[CPolygonSet], unique_ptr[CPolygonSet]] result
    with nogil:
        result = p2_contour_boolean(a_rows._impl.get()[0], b_rows._impl.get()[0],
                                    a_merged._impl.get()[0], b_merged._impl.get()[0], code)
    pieces = Region.wrap(move(result.first), a_merged.layer_key)
    if result.second.get() == NULL:
        return pieces, None
    return pieces, Region.wrap(move(result.second), a_merged.layer_key)


def port_p2_has_sloped_edge(Region region):
    """Whether the region holds an edge neither horizontal nor vertical."""
    cdef bint answer
    with nogil:
        answer = p2_has_sloped_edge(region._impl.get()[0])
    return bool(answer)


def port_p2_original_boolean(Region a, Region b, str operation):
    """Sweep original contour groups without rounding an operand merge first."""
    cdef dict codes = {"and": 1, "not": 2, "or": 3, "xor": 4}
    if operation not in codes:
        raise ValueError(f"unknown boolean {operation!r}")
    cdef int32_t code = codes[operation]
    cdef pair[unique_ptr[CPolygonSet], unique_ptr[CPolygonSet]] result
    with nogil:
        result = p2_original_boolean(a._impl.get()[0], b._impl.get()[0], code)
    pieces = Region.wrap(move(result.first), a.layer_key)
    if result.second.get() == NULL:
        return pieces, None
    return pieces, Region.wrap(move(result.second), a.layer_key)


cdef extern from "port/p2/labelled_merge.hpp" namespace "davinci::port::p2" nogil:
    cdef cppclass P2LabelledMerge "davinci::port::p2::LabelledMerge":
        vector[int64_t] x, y, sizes, frame, label
        int32_t refusal
    P2LabelledMerge p2_labelled_merge32 "davinci::port::p2::labelled_merge_per_frame<int32_t>"(
        uint32_t, const int32_t*, const int32_t*, const int64_t*, size_t, uint64_t,
        const int64_t*, const int64_t*, const int64_t*, size_t, int) except +
    P2LabelledMerge p2_labelled_merge64 "davinci::port::p2::labelled_merge_per_frame<int64_t>"(
        uint32_t, const int64_t*, const int64_t*, const int64_t*, size_t, uint64_t,
        const int64_t*, const int64_t*, const int64_t*, size_t, int) except +


def port_p2_labelled_merge(uint32_t layer_key, x, y, sizes, frame, ring_row, row_label, int threads=0):
    """Merge resolved rings frame by frame and label each merged ring natively.

    Parameters
    ----------
    layer_key : int
        ``layer << 16 | datatype``.
    x, y : numpy.ndarray
        The resolved rings' vertices, int32 or int64 (one width for both).
    sizes, frame, ring_row : numpy.ndarray
        int64 per ring: vertices, the frame it resolves in, and the row of
        ``row_label`` it came from.
    row_label : numpy.ndarray
        int64 label per source row.
    threads : int
        Worker threads; 0 takes the run's OpenMP default.

    Returns
    -------
    tuple
        ``((x, y, sizes), frame, label, 0)`` -- int64 columns, one clockwise
        ring per merged polygon, frames ascending -- or ``(None, None, None,
        refusal)`` when a frame's merge was refused.
    """
    cdef const int64_t[::1] ss = np.ascontiguousarray(sizes, dtype=np.int64)
    cdef const int64_t[::1] fs = np.ascontiguousarray(frame, dtype=np.int64)
    cdef const int64_t[::1] rs = np.ascontiguousarray(ring_row, dtype=np.int64)
    cdef const int64_t[::1] ls = np.ascontiguousarray(row_label, dtype=np.int64)
    xs, ys = np.asarray(x), np.asarray(y)
    if xs.shape[0] != ys.shape[0] or (xs.size and xs.dtype != ys.dtype):
        raise ValueError("labelled merge: x and y must share one length and width")
    if fs.shape[0] != ss.shape[0] or rs.shape[0] != ss.shape[0]:
        raise ValueError("labelled merge: frame and row columns need one entry per ring")
    if xs.dtype not in (np.int32, np.int64):
        xs = np.ascontiguousarray(xs, dtype=np.int64)
        ys = np.ascontiguousarray(ys, dtype=np.int64)
    cdef const int32_t[::1] x32
    cdef const int32_t[::1] y32
    cdef const int64_t[::1] x64
    cdef const int64_t[::1] y64
    cdef const int32_t* px32 = NULL
    cdef const int32_t* py32 = NULL
    cdef const int64_t* px64 = NULL
    cdef const int64_t* py64 = NULL
    cdef const int64_t* ps = NULL
    cdef const int64_t* pf = NULL
    cdef const int64_t* pr = NULL
    cdef const int64_t* pl = NULL
    if ss.shape[0]:
        ps, pf, pr = &ss[0], &fs[0], &rs[0]
    if ls.shape[0]:
        pl = &ls[0]
    cdef size_t rings = <size_t>ss.shape[0], rows = <size_t>ls.shape[0]
    cdef uint64_t vertices = <uint64_t>xs.shape[0]
    cdef bint narrow = xs.dtype == np.int32
    cdef P2LabelledMerge got
    if narrow:
        x32 = np.ascontiguousarray(xs)
        y32 = np.ascontiguousarray(ys)
        if vertices:
            px32, py32 = &x32[0], &y32[0]
        with nogil:
            got = p2_labelled_merge32(layer_key, px32, py32, ps, rings, vertices, pf, pr, pl, rows, threads)
    else:
        x64 = np.ascontiguousarray(xs)
        y64 = np.ascontiguousarray(ys)
        if vertices:
            px64, py64 = &x64[0], &y64[0]
        with nogil:
            got = p2_labelled_merge64(layer_key, px64, py64, ps, rings, vertices, pf, pr, pl, rows, threads)
    if got.refusal != 0:
        return None, None, None, got.refusal
    return (_copy64(got.x), _copy64(got.y), _copy64(got.sizes)), _copy64(got.frame), _copy64(got.label), 0


cdef extern from "api/polygon_set.hpp" namespace "davinci::api" nogil:
    uint64_t p2_merge_normalize_unions "davinci::api::merge_normalize_unions"()
    uint64_t p2_merge_normalize_union_paths "davinci::api::merge_normalize_union_paths"()


def port_merge_normalize_counts():
    """The global unions a region's merge normalisation has run in this process.

    Returns
    -------
    tuple
        ``(unions, input_paths)``: a command that reads an already merged
        region in place adds nothing to either.
    """
    return int(p2_merge_normalize_unions()), int(p2_merge_normalize_union_paths())
