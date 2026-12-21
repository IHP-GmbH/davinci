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
"""Scalar-language lowering and the per-row shape measurement columns."""


cdef string _expr_text(object text, list strings, int64_t* source) except *:
    # A text with no strict UTF-8 form travels as surrogate-passed bytes, its original kept for the encode error.
    try:
        return text.encode("utf8")
    except UnicodeEncodeError:
        source[0] = len(strings)
        strings.append(text)
        return text.encode("utf8", "surrogatepass")


cdef int _expr_syntax(object node, vector[ExprSyntax]& out, list strings) except -1:
    # Flatten the parser's tuples, children first; nothing is validated here.
    cdef ExprSyntax item
    cdef vector[int] children
    tag = node[0]
    item.tag = f"{tag}".encode("utf8", "surrogatepass")
    if tag == "num":
        item.number = node[1]
    elif tag == "str" or tag == "name":
        item.text = _expr_text(node[1], strings, &item.source)
    elif tag == "attr":
        words = []
        while node[0] == "attr":
            words.append(node[2])
            node = node[1]
        item.text = _expr_text(".".join(reversed(words)), strings, &item.source)
        item.shape_root = not (node != ("name", "shape"))
    elif tag == "call":
        item.text = _expr_text(node[1], strings, &item.source)
        for argument in node[2]:  # syntax arguments
            children.push_back(_expr_syntax(argument, out, strings))
    elif tag == "seq":
        for operand in node[1]:  # syntax operands
            children.push_back(_expr_syntax(operand, out, strings))
    elif tag == "bin" or tag == "un" or tag == "var":
        item.text = _expr_text(node[1], strings, &item.source)
        for operand in node[2:]:  # syntax operands
            children.push_back(_expr_syntax(operand, out, strings))
    elif tag == "if":
        for operand in node[1:]:  # syntax operands
            children.push_back(_expr_syntax(operand, out, strings))
    item.children = children
    out.push_back(item)
    return <int>out.size() - 1


cdef class _ExprLookup:
    pass
    # The caller's scalar bindings, read only for the names the lowering meets.


cdef int _expr_lookup(void* context, const string& name, ExprVariable& out) noexcept:
    cdef _ExprLookup holder = <_ExprLookup>context
    cdef bytes raw = name
    try:
        key = raw.decode("utf8", "surrogatepass")
        if key not in holder.variables:
            return 0
        item = holder.variables[key]
        if isinstance(item, str):
            out.textual = True
            out.text = _expr_text(item, holder.strings, &out.source)
        else:
            out.number = float(item)
        return 1
    except BaseException as error:
        holder.error = error
        return -1


cdef class _ExprProgram:
    """Native instructions of one lowered scalar expression."""


    def instructions(self):
        """The instructions as ``(kind, text, number, children)`` rows, children before parents."""
        return [(node.kind.decode("utf8"), node.text.decode("utf8", "surrogatepass"), node.number,
                 list(node.children)) for node in self.nodes]  # test and diagnostic export

    @property
    def root_index(self):
        """Index of the instruction whose value is the expression's value."""
        return self.root


def port_expr_lower(tree, variables):
    """Lower a parsed scalar syntax tree against the caller's bindings, refusing as the parser's language does."""
    from davinci.expressions import ExpressionError

    cdef vector[ExprSyntax] syntax
    cdef _ExprLookup holder = _ExprLookup()
    cdef _ExprProgram program = _ExprProgram()
    cdef ExprLowered lowered
    holder.variables = variables or {}
    holder.strings = []
    cdef int root = _expr_syntax(tree, syntax, holder.strings)
    lowered = expr_lower(syntax, root, _expr_lookup, <void*>holder)
    if lowered.status == 2:
        raise holder.error
    if lowered.status == 1:
        raise ExpressionError(lowered.message.decode("utf8", "surrogatepass"))
    program.nodes = lowered.code
    program.root = lowered.root
    program.unencodable = lowered.unencodable
    program.strings = holder.strings
    return program


def port_p3_expression(Region region, code, root, props, double dbu, *, bint _owned=False):
    """Execute a lowered program (or instruction rows) over complete native property/shape columns."""
    cdef NumericProps columns = NumericProps.from_props(props, polygon_count(region._impl.get()[0]), numeric_only=False)
    cdef vector[P3ExprNode] nodes
    cdef P3ExprNode node
    cdef P3Properties schema
    cdef size_t original_rows = columns.size
    cdef vector[int64_t] out
    cdef string invalid
    cdef _ExprProgram lowered
    cdef int start
    if columns._foreign is None:
        invalid = schema.bind_native(columns._store)
        if not invalid.empty():
            invalid.decode("utf8", "surrogatepass").encode("utf8")
    else:
        schema.prepare(columns._store)
        for name, pos in columns._items():  # loop-ok: external property keys
            schema.bind(columns._store, pos, name.encode("utf8"))
    if type(code) is _ExprProgram:
        lowered = code
        if lowered.unencodable >= 0:
            lowered.strings[lowered.unencodable].encode("utf8")
        nodes = lowered.nodes
        start = lowered.root
    else:
        for kind, text, value, children in code:  # instruction rows of the bridging form
            node.kind = kind.encode()
            node.text = text.encode("utf8")
            node.number = value
            node.children = children
            nodes.push_back(node)
        start = root
    # Hold the GIL while borrowing mutable property vectors from the store.
    out = schema.evaluate(region._impl.get()[0], nodes, start, dbu, columns._store, original_rows)
    return _p3_result(out, _owned)


cdef class ShapeColumns:
    """The per-row shape measurements of one layer, each measured on first request and kept."""


    def __init__(self, layer):
        self.layer = layer
        self.columns = [None] * 5

    def column(self, key):
        """The pinned measurement column ``key`` names; ``KeyError`` for anything else."""
        slot = -1
        if isinstance(key, str):
            slot = expr_measure_slot(key.encode("utf8", "surrogatepass"))
        if slot < 0:
            raise KeyError(key)
        if self.columns[slot] is None:
            self.columns[slot] = port_p4_measure(self.layer, key, _native=True)
        return _slot_argument(self.columns[slot])


def port_expr_predicate_rows(truth, skipped):
    """The rows a truth column holds for that the skip mask kept, ascending."""
    cdef _HierColumn flags = _hier_vector(truth, _h_byte)
    cdef _HierColumn mask = _hier_vector(skipped, _h_byte)
    cdef vector[int64_t] out
    with nogil:
        out = expr_predicate_rows(<const uint8_t*>flags.native.data, flags.count,
                                  <const uint8_t*>mask.native.data, mask.count)
    return _p3_result(out, False)


def port_expr_split_rows(truth, skipped):
    """The kept rows of a predicate, and every other row, from one pass over the two columns."""
    cdef _HierColumn flags = _hier_vector(truth, _h_byte)
    cdef _HierColumn mask = _hier_vector(skipped, _h_byte)
    cdef pair[vector[int64_t], vector[int64_t]] out
    with nogil:
        out = expr_split_rows(<const uint8_t*>flags.native.data, flags.count,
                              <const uint8_t*>mask.native.data, mask.count)
    return _p3_result(out.first, False), _p3_result(out.second, True)
