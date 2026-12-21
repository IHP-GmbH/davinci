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


cdef class _P2Syntax:
    def __cinit__(self):
        self.identifiers, self.scalars = {}, {}

    cdef size_t intern(self, name) except *:
        return self.identifiers.setdefault(name, len(self.identifiers))


cdef void _p2_variable_column(P2ExpressionColumn& out, value, Py_ssize_t size) except *:
    cdef list held = []
    cdef P8Column numbers
    cdef Py_buffer buf
    cdef bint scalar = False, swapped
    cdef size_t invalid, characters
    value = _p2_current_column(value)
    if isinstance(value, _PinnedColumn):
        numbers = _p8_column(value, held)
        if numbers.size != size:
            raise ValueError("an expression variable column has one value per row")
    else:
        values = np.asarray(value)
        if values.ndim > 1 or (values.ndim == 1 and values.shape[0] != size):
            raise ValueError("an expression variable column has one value per row")
        scalar = values.ndim == 0
        if values.dtype.kind == "U" and not scalar:
            characters = values.itemsize // 4
            swapped = not values.dtype.isnative
            PyObject_GetBuffer(values, &buf, PyBUF_STRIDES)
            try:
                with nogil:
                    invalid = p2_variable_unicode(out, <const char*>buf.buf, buf.strides[0], characters, size, swapped)
            finally:
                PyBuffer_Release(&buf)
            if invalid != <size_t>size:
                values[invalid].encode("utf8")
            return
        if values.dtype.kind in ("O", "U"):
            p2_variable_objects(out, values, values.item() if scalar else value, (bool, int, float, np.number),
                                size, scalar, values.dtype.kind == "U")
            return
        if values.dtype.name not in _P8_TYPES:
            values = np.asarray(values.reshape(-1), dtype=np.float64)
        numbers = _p8_column(values.reshape(-1), held)
    with nogil:
        p2_variable_numbers(out, numbers, size, scalar)


cdef void _p2_variables(_P2Syntax syntax, variables, Py_ssize_t size) except *:
    cdef P2ExpressionColumn column
    cdef size_t symbol
    for name, value in (variables or {}).items():  # one user argument per entry
        if isinstance(value, (str, bool, int, float, np.number)):
            symbol = syntax.intern(name)
            syntax.scalars[symbol] = value
            syntax.program.argument(symbol, NULL)
        else:
            column = P2ExpressionColumn()
            _p2_variable_column(column, value, size)
            symbol = syntax.intern(name)
            syntax.program.argument(symbol, &column)


cdef int64_t _p2_expression_call(_P2Syntax syntax, node, P2ExpressionNode& parsed) except -1:
    from davinci.expressions import ExpressionError, _literal

    name, args = node[1], node[2]
    if name == "value":
        if len(args) != 1:
            raise ExpressionError("value(name) takes exactly one name")
        key = _literal(args[0], "value")
        if syntax.props._slot(key) >= 0:
            parsed.column = syntax.props._required_slot(key)
        parsed.text = b"value"
    elif name == "skip":
        if len(args) > 1:
            raise ExpressionError("skip takes one argument at most")
        if args:
            parsed.inputs.push_back(_p2_expression_node(syntax, args[0]))
        parsed.text = b"skip"
    elif name == "put":
        if len(args) != 2:
            raise ExpressionError("put(name, value) takes a name and a value")
        _literal(args[0], "put")
        parsed.inputs.push_back(_p2_expression_node(syntax, args[1]))
        parsed.text = b"put"
    else:
        raise ExpressionError(f"{name}() is not part of the expression language")
    return syntax.program.lower(parsed)


cdef int64_t _p2_expression_node(_P2Syntax syntax, node) except -1:
    from davinci.expressions import ExpressionError, _path

    cdef P2ExpressionNode parsed
    cdef int64_t symbol, index
    kind = node[0]
    parsed.op = kind.encode("utf8")
    if kind == "name":
        name = node[1]
        symbol = syntax.identifiers.get(name, -1)
        index = syntax.program.reference(symbol)
        if index >= 0:
            return index
        if symbol in syntax.scalars:
            value = syntax.scalars[symbol]
            if isinstance(value, str):
                parsed.op, parsed.text = b"str", value.encode("utf8")
            else:
                parsed.op, parsed.number = b"num", value
        elif name == "skip":
            parsed.op = b"skip"
        elif syntax.props._slot(name) >= 0:
            parsed.op, parsed.column = b"column", syntax.props._required_slot(name)
        else:
            raise ExpressionError(f"{name!r} is not a variable, a property or anything this expression language provides")
    elif kind == "num":
        parsed.number = node[1]
    elif kind == "str":
        parsed.text = node[1].encode("utf8")
    elif kind == "attr":
        path = _path(node)
        if path is None or path[0] != "shape":
            raise ExpressionError("only shape measurements support dotted access")
        # Attribute spelling is user input, including Unicode surrogates.
        parsed.text = ".".join(path).encode("utf8", "surrogatepass")
        try:
            return syntax.program.lower(parsed)
        except ValueError as error:
            raise ExpressionError(str(error)) from error
    elif kind == "call":
        return _p2_expression_call(syntax, node, parsed)
    elif kind == "var":
        parsed.inputs.push_back(_p2_expression_node(syntax, node[2]))
        parsed.column = syntax.intern(node[1])
    elif kind in ("bin", "un", "if", "seq"):
        if kind in ("bin", "un"):
            parsed.text = node[1].encode("utf8")
            children = node[2:]
        else:
            children = node[1:] if kind == "if" else node[1]
        for child in children:  # syntax operands
            parsed.inputs.push_back(_p2_expression_node(syntax, child))
    else:
        raise ExpressionError("unknown expression syntax")
    return syntax.program.lower(parsed)


cdef _P2Syntax _p2_expression_program(Region source, tree, properties, variables, original, int64_t stored_rows):
    """Compile parsed syntax over a source's property and variable columns."""
    cdef _P2Syntax syntax = _P2Syntax()
    cdef NumericProps props = NumericProps.from_props(properties, source.count(), numeric_only=False)
    syntax.props = props
    if props._foreign is None and type(props) in (NumericProps, P2Props):
        syntax.program.properties(props._store)
    else:
        syntax.program.columns.resize(props._store.numbers.size())
        for name in props.names():  # foreign schema enumeration and name lookup
            syntax.program.property(props._store, props._required_slot(name))
    cdef size_t first_variable = syntax.program.columns.size()
    _p2_variables(syntax, variables, source.count() if original is None else stored_rows)
    cdef _P3Input ids
    if original is not None:
        ids = _p3_input(_p2_current_column(original))
        with nogil:
            p2_image_columns(syntax.program.columns, first_variable, ids.data.rows)
    _p2_expression_node(syntax, tree)
    return syntax


cdef object _p2_expression_error(object error):
    """The language's own error for a type fault of the program's arithmetic."""
    if "expression arithmetic requires numbers" in str(error):
        from davinci.expressions import ExpressionError

        return ExpressionError(str(error))
    return None


def port_p2_expression_rows(Region source, tree, properties, variables, int64_t dbu,
                          bint rejected=False, original=None, int64_t stored_rows=0, *, bint owned=False):
    """Compile parsed syntax and execute it over native geometry columns."""
    cdef _P2Syntax syntax = _p2_expression_program(source, tree, properties, variables, original, stored_rows)
    cdef vector[int64_t] rows
    try:
        with nogil:
            rows = syntax.program.run(source._impl.get()[0], dbu, rejected)
    except ValueError as error:
        language = _p2_expression_error(error)
        if language is not None:
            raise language from error
        raise
    return _p2_pin64(rows) if owned else _take64(rows)


def port_p2_expression_partition(Region source, tree, properties, variables, int64_t dbu,
                                 original=None, int64_t stored_rows=0, *, bint owned=False):
    """Both answers of a row predicate from one evaluation: ``(kept rows, rejected rows)``.

    The same compile and the same refusals as :func:`port_p2_expression_rows`; the
    rejected rows are every row the program does not keep.
    """
    cdef _P2Syntax syntax = _p2_expression_program(source, tree, properties, variables, original, stored_rows)
    cdef pair[vector[int64_t], vector[int64_t]] rows
    try:
        with nogil:
            rows = syntax.program.partition(source._impl.get()[0], dbu)
    except ValueError as error:
        language = _p2_expression_error(error)
        if language is not None:
            raise language from error
        raise
    if owned:
        return _p2_pin64(rows.first), _p2_pin64(rows.second)
    return _take64(rows.first), _take64(rows.second)


def _p2_predicate_images(layer):
    """Place polygon rows for a row predicate, retaining the four output columns."""
    from davinci._core import PlacementTree, _p2_predicate_projection
    from davinci.placement import layout_tree, _memory_box_bytes, _stored_rings

    tree = layout_tree(layer._layout)
    if type(tree) is not PlacementTree:
        return tree.expand(*_stored_rings(layer), with_source=True, host=True, threads=1, budget=_memory_box_bytes())
    raw = _stored_inputs(layer, True)
    budget = _memory_box_bytes()
    if _foreign_dimensions(raw):
        _refuse_schema(tree, raw, "expand", None)
    pins = _projection_pins(raw[0], raw[1], raw[2], raw[3], raw[4])
    columns = tuple(_p3_handle((<_PinnedColumn>pin).span) for pin in pins)
    return _p2_predicate_projection(tree, columns, budget)
